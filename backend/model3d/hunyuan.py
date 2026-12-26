"""Figure: Hunyuan3D-2 gives the shape of people, drawings and characters.

TRELLIS.2 (Full 3D) tends to turn a drawing into a flat card; Hunyuan3D-2 builds a figure.
Its code, weights and two packages are a separate download (`python scripts/install.py
--figure`). It runs in a process of its own, so all its memory comes back when it ends.

Its licence (Tencent Hunyuan 3D 2.0 Community License) does not apply in the European
Union, the United Kingdom or South Korea.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .config import Settings
from .engine import OutOfMemory

CODE_REPO = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git"
CODE_COMMIT = "f8db63096c8282cb27354314d896feba5ba6ff8a"
WEIGHTS_REPO = ("tencent/Hunyuan3D-2", "9cd649ba6913f7a852e3286bad86bfa9a2d83dcf")
WEIGHTS_FOLDER = "hunyuan3d-dit-v2-0"
WEIGHTS_FILES = ("config.yaml", "model.fp16.safetensors")
WEIGHTS_SHA256 = "360bc281fc956d4acac0c3d36d5ec0ebf8cdddbf4b8892e894d12419388d479b"
TIMEOUT_SECONDS = 30 * 60
SETUP_HINT = "Figure is not installed. Run `python scripts/install.py --figure`."


class Hunyuan:
    packages = ("diffusers", "torchvision", "cv2")

    def __init__(self, settings: Settings):
        self.code = settings.hunyuan_dir / "code"
        self.weights = settings.hunyuan_dir / "weights" / WEIGHTS_FOLDER

    def available(self) -> bool:
        files = [self.code / "hy3dgen" / "shapegen" / "pipelines.py", *(self.weights / f for f in WEIGHTS_FILES)]
        return all(f.is_file() for f in files) and all(importlib.util.find_spec(p) for p in self.packages)

    def command(self, image: Path, output: Path, seed: int) -> list[str]:
        return [
            sys.executable, "-m", "model3d.hunyuan_run",
            str(self.code), str(self.weights), str(image), str(output), str(seed),
        ]

    def generate(self, image: Path, output: Path, log: Path, seed: int) -> None:
        """A cut-out PNG in, an untextured PLY mesh out. The run's messages go to `log`."""
        if not self.available():
            raise ValueError(SETUP_HINT)
        output.unlink(missing_ok=True)
        backend = str(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": backend}
        with open(log, "wb") as messages:
            try:
                code = subprocess.run(
                    self.command(image, output, seed), stdout=messages, stderr=subprocess.STDOUT,
                    env=env, timeout=TIMEOUT_SECONDS, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                raise ValueError("Figure took over 30 minutes and was stopped.") from None
            except OSError as error:
                raise ValueError(f"Figure could not start: {error.strerror or error}.") from None
        if code == 0 and output.is_file():
            return
        tail = log.read_bytes()[-4000:].decode("utf-8", "replace").lower()
        if any(sign in tail for sign in ("out of memory", "not enough memory", "memoryerror", "paging file")):
            raise OutOfMemory(tail)
        raise ValueError(f"Figure stopped with an error (code {code}). Its log is {log.name} in the job's folder.")
