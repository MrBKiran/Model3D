"""One-time setup: virtual environment, PyTorch, model files and the interface.

    python scripts/install.py          (NVIDIA GPU)
    python scripts/install.py --cpu    (no GPU: works, but very slowly)

This is the only step that needs the internet. It downloads several GB.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import venv

from common import ROOT, VENV, VENV_PYTHON

# cu128 builds support Blackwell GPUs (RTX 50 series) and need NVIDIA driver 570 or newer.
# Newer CUDA builds exist, but they ask for newer drivers. 2.11.0 is the latest cu128 build.
TORCH_VERSION = "2.11.0"
TORCH_INDEX = {"gpu": "https://download.pytorch.org/whl/cu128", "cpu": "https://download.pytorch.org/whl/cpu"}

# Pinned revisions, so a later upload cannot change what runs on your machine.
TRIPOSR_CODE = ("stabilityai/TripoSR", "f84354eb350eb07a108faf33a6bc564d455f9764")  # Hugging Face Space holding the `tsr` package (MIT)
TRIPOSR_MODEL = ("stabilityai/TripoSR", "5b521936b01fbe1890f6f9baed0254ab6351c04a")  # weights (MIT)
TRIPOSR_SHA256 = "429e2c6b22a0923967459de24d67f05962b235f79cde6b032aa7ed2ffcd970ee"
DINO_CONFIG = "facebook/dino-vitb16"  # only its small config.json is used


def run(*command, **kwargs) -> None:
    print("›", " ".join(str(c) for c in command))
    subprocess.check_call([str(c) for c in command], **kwargs)


def download_models() -> None:
    """Runs inside the virtual environment."""
    import hashlib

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
    digest = hashlib.sha256()
    with open(target / "model.ckpt", "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != TRIPOSR_SHA256:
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
    parser.add_argument("--models-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.models_only:
        return download_models()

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
