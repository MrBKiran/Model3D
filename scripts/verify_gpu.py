"""Prove the GPU pipeline on this machine and write a report.

    python scripts/verify_gpu.py
    python scripts/verify_gpu.py --image truck.jpg --image mug.jpg

It generates two models through the same code the app uses, with outside network
access blocked, and saves them with measured times and GPU memory to output/check/.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, reenter_venv


def block_outside_network() -> None:
    """Any connection that is not to this computer fails, to show none is needed."""
    real_connect = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else "127.0.0.1"
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise OSError(f"Network access is blocked during verification ({host}).")
        return real_connect(self, address)

    socket.socket.connect = connect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", action="append", type=Path, help="a photo to test (give it twice for two)")
    parser.add_argument("--preset", choices=["draft", "standard"], default="standard")
    parser.add_argument("--cpu", action="store_true", help="run without a GPU (slow; not a GPU verification)")
    args = parser.parse_args()
    reenter_venv(__file__)
    if args.cpu:
        os.environ["MODEL3D_DEVICE"] = "cpu"
    os.environ["HF_HUB_OFFLINE"] = "1"

    from model3d.config import Settings, apply_cache_env

    output = ROOT / "output" / "check"
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    os.environ["MODEL3D_DATA_DIR"] = str(output / "data")
    settings = Settings()
    apply_cache_env(settings)
    images = args.image or [settings.vendor_dir / "examples" / n for n in ("chair_p.webp", "teapot.webp")]
    for path in images:
        if not path.is_file():
            sys.exit(f"Image not found: {path}")

    lines = ["# Verification report", "", f"- Machine: {platform.platform()}, Python {platform.python_version()}"]

    import torch

    lines.append(f"- PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}")
    if not args.cpu:
        if shutil.which("nvidia-smi"):
            query = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]
            lines.append(f"- nvidia-smi: {subprocess.run(query, capture_output=True, text=True).stdout.strip()}")
        if not torch.cuda.is_available():
            sys.exit("FAILED: CUDA is unavailable in this Python environment.")
        x = torch.ones((128, 128), device="cuda")
        assert (x @ x)[0, 0].item() == 128
        lines.append(
            f"- GPU: {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}"
            " (basic CUDA operation passed)"
        )
    else:
        lines.append("- **CPU run. This does not verify any GPU.**")

    block_outside_network()
    from model3d.db import LOCAL_OWNER, Store
    from model3d.engine import TripoSREngine
    from model3d.images import decode_upload
    from model3d.worker import process_job

    started = time.perf_counter()
    engine = TripoSREngine(settings)
    lines.append(f"- Model load: {time.perf_counter() - started:.1f} s (outside network blocked)")
    lines += ["", f"Preset requested: {args.preset}", ""]
    lines.append("| Image | Result | Preset used | Seconds by stage | Peak VRAM | Vertices | Triangles | GLB |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")

    store, digests, failed = Store(settings), [], False
    for index, path in enumerate(images):
        job_id = store.new_id()
        directory = settings.job_dir(job_id)
        directory.mkdir(parents=True)
        decode_upload(path.read_bytes()).save(directory / "input.png", "PNG")
        store.create(job_id, LOCAL_OWNER, f"verify-{index:04d}", path.stem, args.preset, True)
        process_job(store, engine, store.claim_next())
        job = store.get(job_id)
        if job["state"] != "ready":
            failed = True
            lines.append(f"| {path.name} | FAILED: {job['error']} | | | | | | |")
            continue
        import json

        stats = json.loads(job["stats"])
        target = output / f"{index + 1}-{path.stem}.glb"
        shutil.copyfile(directory / "model.glb", target)
        digests.append(hashlib.sha256(target.read_bytes()).hexdigest())
        seconds = ", ".join(f"{k} {v:.1f}" for k, v in stats["seconds"].items())
        peak = f"{stats['peak_vram_mb']} MB" if stats["peak_vram_mb"] is not None else "n/a"
        lines.append(
            f"| {path.name} | OK | {job['preset_used']} | {seconds} | {peak} | {job['vertices']:,} |"
            f" {job['triangles']:,} | {stats['glb_bytes'] / 1e6:.1f} MB |"
        )

    if len(digests) > 1 and len(set(digests)) != len(digests):
        failed = True
        lines += ["", "FAILED: two different images produced identical models."]
    lines += ["", "Open the .glb files in Blender or another viewer to check colour and orientation."]
    report = "\n".join(lines) + "\n"
    (output / "report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {output}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
