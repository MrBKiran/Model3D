"""One-time setup: virtual environment, PyTorch, model files and the interface.

    python scripts/install.py          (NVIDIA GPU)
    python scripts/install.py --cpu    (no GPU: works, but very slowly)
    python scripts/install.py --full-3d  (adds Full 3D: Windows, NVIDIA, 10 GB more)

This is the only step that needs the internet. It downloads several GB.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
import venv
import zipfile
from pathlib import Path

from common import ROOT, VENV, VENV_PYTHON

# cu128 builds support Blackwell GPUs (RTX 50 series) and need NVIDIA driver 570 or newer.
# Newer CUDA builds exist, but they ask for newer drivers. 2.11.0 is the latest cu128 build.
TORCH_VERSION = "2.11.0"
TORCHVISION_VERSION = "0.26.0"  # the one built for that PyTorch; only Figure needs it
TORCH_INDEX = {"gpu": "https://download.pytorch.org/whl/cu128", "cpu": "https://download.pytorch.org/whl/cpu"}

# Pinned revisions, so a later upload cannot change what runs on your machine.
TRIPOSR_CODE = ("stabilityai/TripoSR", "f84354eb350eb07a108faf33a6bc564d455f9764")  # Hugging Face Space holding the `tsr` package (MIT)
TRIPOSR_MODEL = ("stabilityai/TripoSR", "5b521936b01fbe1890f6f9baed0254ab6351c04a")  # weights (MIT)
TRIPOSR_SHA256 = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
DINO_CONFIG = "facebook/dino-vitb16"  # only its small config.json is used

# Full 3D: trellis.cpp v0.8.1 (MIT) as published by its author, and TRELLIS.2 (MIT) in q8.
# The image encoder in the model set, DINOv3, has Meta's own licence:
# https://ai.meta.com/resources/models-and-libraries/dinov3-license/
TRELLIS_PROGRAM = "https://github.com/pwilkin/trellis.cpp/releases/download/v0.8.1/trellis-cuda-windows-x64.zip"
TRELLIS_PROGRAM_SHA256 = "d2ea7b57174d3bff438064faf0b5fbcc55c29c31e6bba5f41030936fa366ed48"
TRELLIS_MODEL = ("ilintar/trellis2-gguf", "b351a711f70feb136c98297c501a69b28586e594")
TRELLIS_SHA256 = {
    "dinov3.gguf": "0dd4ffd4b46a248f5b7d49c35275d68461fbf73f57ddb4c1fa8afb4f7bb45a0d",
    "ss_flow.gguf": "ea6d8a42b20661a5c6a52e5ffbdc1df7aca9b212792193873b418c69f871422c",
    "ss_dec.gguf": "2790b5eecb261cc877d9bf175ce2bd6dd48cd65be8c042c5f5bc023dfca01cf7",
    "shape_flow_512.gguf": "29b639f4ff22ded8f91b619376a835f64b9874b0ebcadb9ac6c305195bf5d1f9",
    "shape_dec.gguf": "0de7c7a675022dd8696d526a9279e5a50b2a35c8a79452f434a72dc53d40f169",
    "tex_flow_512.gguf": "389a2cbdda59d53b21e5989650d9d36b7ac603266eaef06712cd07a9fc377210",
    "tex_dec.gguf": "88b4fced46455e02f316664d5c43584a311921dd9a1cdc1b7b7d981cca9214d4",
    "shape_flow_1024.gguf": "997e9fc10ab95fda11c4cd1cbaf425101980ac36a2ef80e9c83e0b9c4bfc9680",
    "tex_flow_1024.gguf": "cb2cb3aee74ba09c018f918ed8c146bc7e4f96335b61fa0d1fc1ff1a7811e6da",
}


def run(*command, **kwargs) -> None:
    print("›", " ".join(str(c) for c in command))
    subprocess.check_call([str(c) for c in command], **kwargs)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path) -> None:
    """Download `url`, carrying on from a partial file left by an interrupted run."""
    partial = target.with_suffix(target.suffix + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        resumed = response.status == 206
        total = int(response.headers.get("Content-Length", 0)) + (have if resumed else 0)
        done, shown = have if resumed else 0, -1
        with open(partial, "ab" if resumed else "wb") as file:
            while block := response.read(1 << 20):
                file.write(block)
                done += len(block)
                if total and done * 10 // total > shown:
                    shown = done * 10 // total
                    print(f"  {done >> 20} of {total >> 20} MB")
    partial.replace(target)


def download_full_3d() -> None:
    """Runs inside the virtual environment."""
    sys.path.insert(0, str(ROOT / "backend"))
    from model3d.config import Settings
    from model3d.trellis import CASCADE_FILES, MODEL_FILES, Trellis

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")  # large files on slow links
    from huggingface_hub import hf_hub_download

    settings = Settings()
    full = Trellis(settings)
    if not full.program.is_file():
        print("Downloading the Full 3D program (0.7 GB)…")
        full.program.parent.mkdir(parents=True, exist_ok=True)
        archive = settings.trellis_dir / "program.zip"
        if not archive.is_file():
            fetch(TRELLIS_PROGRAM, archive)
        if sha256(archive) != TRELLIS_PROGRAM_SHA256:
            archive.unlink()
            sys.exit("The downloaded program does not match the expected checksum. Run setup again.")
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                if member.is_dir() or Path(member.filename).name != member.filename or "\\" in member.filename:
                    continue  # the release is a flat folder; never write anywhere else
                with bundle.open(member) as source, open(full.program.parent / member.filename, "wb") as target:
                    shutil.copyfileobj(source, target)
        archive.unlink()

    print("Downloading the TRELLIS.2 models (9 GB)…")
    for name in (*MODEL_FILES, *CASCADE_FILES):
        path = full.models / name
        if path.is_file() and sha256(path) == TRELLIS_SHA256[name]:
            continue
        hf_hub_download(TRELLIS_MODEL[0], f"q8/{name}", revision=TRELLIS_MODEL[1], local_dir=full.models.parent)
        if sha256(path) != TRELLIS_SHA256[name]:
            path.unlink()
            sys.exit(f"{name} does not match the expected checksum. Run setup again.")


def download_figure() -> None:
    """Runs inside the virtual environment."""
    sys.path.insert(0, str(ROOT / "backend"))
    from model3d.config import Settings
    from model3d.hunyuan import (
        CODE_COMMIT, CODE_REPO, WEIGHTS_FILES, WEIGHTS_FOLDER, WEIGHTS_REPO, WEIGHTS_SHA256, Hunyuan,
    )

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import hf_hub_download

    figure = Hunyuan(Settings())
    if not (figure.code / "hy3dgen").is_dir():
        git = shutil.which("git")
        if git is None:
            sys.exit("Git is needed to download the Figure code: install it, then run setup again.")
        figure.code.mkdir(parents=True, exist_ok=True)
        run(git, "init", "-q", cwd=figure.code)
        run(git, "fetch", "-q", "--depth", "1", CODE_REPO, CODE_COMMIT, cwd=figure.code)
        run(git, "checkout", "-q", CODE_COMMIT, cwd=figure.code)

    model = figure.weights / "model.fp16.safetensors"
    print("Checking the Figure model…" if model.is_file() else "Downloading the Figure model (4.9 GB)…")
    for name in WEIGHTS_FILES:
        if not (figure.weights / name).is_file():
            hf_hub_download(
                WEIGHTS_REPO[0], f"{WEIGHTS_FOLDER}/{name}", revision=WEIGHTS_REPO[1], local_dir=figure.weights.parent
            )
    if sha256(model) != WEIGHTS_SHA256:
        model.unlink()
        sys.exit("The Figure model does not match the expected checksum. Run setup again.")


def download_models() -> None:
    """Runs inside the virtual environment."""
    sys.path.insert(0, str(ROOT / "backend"))
    from model3d.config import Settings, apply_cache_env

    settings = Settings()
    apply_cache_env(settings)
    from huggingface_hub import hf_hub_download, snapshot_download

    print("Downloading the TripoSR code and sample images…")
    snapshot_download(
        TRIPOSR_CODE[0], repo_type="space", revision=TRIPOSR_CODE[1], local_dir=settings.vendor_dir,
        allow_patterns=["tsr/*.py", "examples/chair_p.webp", "examples/teapot.webp"],  # "*" spans folders
    )
    print("Downloading the TripoSR weights (1.7 GB)…")
    target = settings.weights_dir / "triposr"
    for name in ("config.yaml", "model.ckpt"):
        hf_hub_download(TRIPOSR_MODEL[0], name, revision=TRIPOSR_MODEL[1], local_dir=target)
    if sha256(target / "model.ckpt") != TRIPOSR_SHA256:
        (target / "model.ckpt").unlink()
        sys.exit("The downloaded weights do not match the expected checksum. Run setup again.")
    hf_hub_download(DINO_CONFIG, "config.json")

    print("Downloading the background-removal model…")
    from rembg import new_session

    new_session("u2net", providers=["CPUExecutionProvider"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu", action="store_true", help="install the CPU build of PyTorch")
    parser.add_argument("--torch-index", help="install PyTorch from another package index, such as a mirror")
    parser.add_argument("--skip-frontend", action="store_true")
    parser.add_argument("--full-3d", action="store_true", help="also install Full 3D (Windows with an NVIDIA GPU)")
    parser.add_argument("--figure", action="store_true", help="also install the Figure preset (NVIDIA GPU)")
    parser.add_argument("--models-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--full-3d-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--figure-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.models_only:
        return download_models()
    if args.full_3d_only:
        return download_full_3d()
    if args.figure_only:
        return download_figure()
    if args.figure and args.cpu:
        sys.exit("Figure needs an NVIDIA GPU.")
    if args.full_3d and (os.name != "nt" or args.cpu):
        sys.exit("Full 3D is set up only for Windows with an NVIDIA GPU.")

    if not (3, 12) <= sys.version_info[:2] <= (3, 13):
        sys.exit("Use Python 3.12 or 3.13 (on Windows: `py -3.12 scripts/install.py`).")
    if not VENV_PYTHON.exists():
        venv.create(VENV, with_pip=True)
    pip = [VENV_PYTHON, "-m", "pip", "install"]
    run(*pip, "--upgrade", "pip")
    index = args.torch_index or TORCH_INDEX["cpu" if args.cpu else "gpu"]
    run(*pip, f"torch=={TORCH_VERSION}", "--index-url", index)
    run(*pip, "-r", ROOT / "backend" / "requirements.txt")
    run(VENV_PYTHON, __file__, "--models-only")
    if args.full_3d:
        run(VENV_PYTHON, __file__, "--full-3d-only")
    if args.figure:
        run(*pip, f"torchvision=={TORCHVISION_VERSION}", "--index-url", index)
        run(*pip, "-r", ROOT / "backend" / "requirements-figure.txt")
        run(VENV_PYTHON, __file__, "--figure-only")

    if not args.skip_frontend:
        npm = shutil.which("npm")
        if npm is None:
            print("Node.js 22 or newer is needed to build the interface: install it, then run setup again.")
        else:
            run(npm, "ci", cwd=ROOT / "frontend")
            run(npm, "run", "build", cwd=ROOT / "frontend")

    print("\nSetup finished.\n  Check the GPU:  python scripts/verify_gpu.py\n  Start the app:  python scripts/run.py")


if __name__ == "__main__":
    main()
