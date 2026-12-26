from io import BytesIO

import pytest
import trimesh
from PIL import Image

from conftest import FakeEngine, photo, submit
from model3d.engine import install_marching_cubes_shim
from model3d.worker import process_job


def run_queue(store, engine, remove_background=None):
    order = []
    while job := store.claim_next():
        order.append(job["id"])
        process_job(store, engine, job, remove_background)
    return order


def test_upload_to_downloadable_glb(client, store):
    response = submit(client)
    assert response.status_code == 202
    job_id = response.json()["id"]
    queued = client.get(f"/api/jobs/{job_id}").json()
    assert (queued["state"], queued["queue_position"], queued["name"]) == ("queued", 1, "toy truck")
    assert client.get(f"/api/jobs/{job_id}/model").status_code == 409

    run_queue(store, FakeEngine())

    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "ready" and job["preset_used"] == "standard" and job["triangles"] > 0
    inline = client.get(f"/api/jobs/{job_id}/model")
    attachment = client.get(f"/api/jobs/{job_id}/model?download=1")
    assert inline.content == attachment.content
    assert 'filename="toy-truck.glb"' in attachment.headers["content-disposition"]
    mesh = next(iter(trimesh.load(BytesIO(inline.content), file_type="glb").geometry.values()))
    assert len(mesh.faces) == job["triangles"]
    assert Image.open(BytesIO(client.get(f"/api/jobs/{job_id}/thumbnail").content)).size == (256, 256)


def test_double_click_creates_one_job(client, store):
    first, second = submit(client, key="same-key-123"), submit(client, key="same-key-123")
    assert first.json()["id"] == second.json()["id"]
    assert client.get("/api/models").json()["total"] == 1
    assert len(list(store.settings.jobs_dir.iterdir())) == 1


def test_queue_runs_in_order_and_a_bad_input_fails_alone(client, store):
    empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    out = BytesIO()
    empty.save(out, "PNG")
    ids = [
        submit(client, photo((255, 0, 0)), key="job-aaaaaa").json()["id"],
        submit(client, out.getvalue(), key="job-bbbbbb").json()["id"],
        submit(client, photo((0, 0, 255)), key="job-cccccc").json()["id"],
    ]
    assert client.get(f"/api/jobs/{ids[2]}").json()["queue_position"] == 3

    assert run_queue(store, FakeEngine()) == ids

    states = [client.get(f"/api/jobs/{i}").json() for i in ids]
    assert [s["state"] for s in states] == ["ready", "failed", "ready"]
    assert "No subject" in states[1]["error"]
    first, third = (client.get(f"/api/jobs/{i}/model").content for i in (ids[0], ids[2]))
    assert first != third


def test_out_of_memory_retries_once_with_draft(client, store):
    job_id = submit(client).json()["id"]
    engine = FakeEngine(oom_presets={"standard"})
    run_queue(store, engine)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert (job["state"], job["preset"], job["preset_used"]) == ("ready", "standard", "draft")
    assert len(engine.seen) == 2


def test_out_of_memory_twice_keeps_the_photo(client, store):
    job_id = submit(client).json()["id"]
    run_queue(store, FakeEngine(oom_presets={"standard", "draft"}))
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == "failed" and "memory" in job["error"]
    assert client.get(job["assets"]["input"]).status_code == 200


def test_background_is_removed_at_most_once(client, store):
    calls = []

    def fake_cutout(image):
        calls.append(image.mode)
        return image.convert("RGBA")

    submit(client, photo(), key="opaque-001", remove_background="true")
    submit(client, photo(transparent=True), key="isolated-01", remove_background="true")
    run_queue(store, FakeEngine(), fake_cutout)
    assert calls == ["RGB"]


def test_rename_search_and_delete(client, store):
    job_id = submit(client).json()["id"]
    run_queue(store, FakeEngine())
    assert client.patch(f"/api/jobs/{job_id}", json={"name": "  Red\x00 truck "}).json()["name"] == "Red truck"
    assert client.get("/api/models?q=red").json()["total"] == 1
    assert client.get("/api/models?q=%25").json()["total"] == 0
    assert client.delete(f"/api/jobs/{job_id}").json() == {"result": "deleted"}
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert not store.settings.job_dir(job_id).exists()


def test_deleting_a_running_job_waits_for_the_worker(client, store):
    job_id = submit(client).json()["id"]
    job = store.claim_next()
    assert client.delete(f"/api/jobs/{job_id}").json() == {"result": "deferred"}
    assert store.settings.job_dir(job_id).exists()
    process_job(store, FakeEngine(), job)
    assert not store.settings.job_dir(job_id).exists()
    assert client.get("/api/models").json()["total"] == 0


def test_interrupted_job_is_requeued_once(client, store):
    job_id = submit(client).json()["id"]
    store.claim_next()
    store.recover_interrupted()
    assert store.get(job_id)["state"] == "queued"
    store.claim_next()
    store.recover_interrupted()
    assert store.get(job_id)["state"] == "failed"


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"not an image", 400), (b"\x00" * (10 * 1024 * 1024 + 1), 413)],
)
def test_bad_uploads_are_rejected(client, data, status):
    assert submit(client, data).status_code == status
    assert client.get("/api/models").json()["total"] == 0


def test_gif_and_oversized_images_are_rejected(client):
    gif = BytesIO()
    Image.new("RGB", (8, 8)).save(gif, "GIF")
    assert submit(client, gif.getvalue()).status_code == 415
    huge = BytesIO()
    Image.new("1", (6000, 4100)).save(huge, "PNG")
    assert submit(client, huge.getvalue()).status_code == 413


def test_exif_orientation_is_applied_and_metadata_dropped(client, store):
    image = Image.new("RGB", (40, 20), "red")
    exif = image.getexif()
    exif[274] = 6  # rotate 90 degrees
    exif[315] = "a private author name"
    out = BytesIO()
    image.save(out, "JPEG", exif=exif)
    job_id = submit(client, out.getvalue()).json()["id"]
    saved = Image.open(store.settings.job_dir(job_id) / "input.png")
    assert saved.size == (20, 40) and not saved.getexif()


def test_other_sites_and_hosts_are_refused(client):
    assert client.get("/api/health", headers={"host": "evil.example"}).status_code == 400
    assert client.get("/api/health", headers={"origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/health", headers={"origin": "http://localhost"}).status_code == 200


def test_ids_cannot_reach_other_files(client):
    for bad in ("..%2F..%2Fstudio.sqlite3", "0" * 31, "g" * 32):
        assert client.get(f"/api/jobs/{bad}/model").status_code == 404


def test_health_reports_an_absent_worker(client):
    body = client.get("/api/health").json()
    assert body["worker"]["state"] == "offline" and body["engines"] == []


def test_marching_cubes_returns_on_the_volume_device():
    """On a GPU the vertices must come back on the GPU; "meta" stands in for it here."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("skimage")
    install_marching_cubes_shim()
    from torchmcubes import marching_cubes

    grid = torch.linspace(-1, 1, 8)
    x, y, z = torch.meshgrid(grid, grid, grid, indexing="ij")
    sphere = x**2 + y**2 + z**2 - 0.5

    class OnAnotherDevice:
        device = torch.device("meta")

        def detach(self):
            return self

        def cpu(self):
            return sphere

    vertices, faces = marching_cubes(OnAnotherDevice(), 0.0)
    assert vertices.device.type == faces.device.type == "meta"
