"""Full 3D: TRELLIS.2 through the trellis.cpp command line, which builds every side.

The program and its models are a separate download (`python scripts/install.py --full-3d`),
and the rest of the app works without them. It needs an NVIDIA GPU.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .config import Settings
from .engine import OutOfMemory

# The 512-resolution set in q8: what fits an 8 GB card.
MODEL_FILES = (
    "dinov3.gguf",
    "ss_flow.gguf",
    "ss_dec.gguf",
    "shape_flow_512.gguf",
    "shape_dec.gguf",
    "tex_flow_512.gguf",
    "tex_dec.gguf",
)
TIMEOUT_SECONDS = 30 * 60
SETUP_HINT = "Full 3D is not installed. Run `python scripts/install.py --full-3d`."


class Trellis:
    def __init__(self, settings: Settings):
        name = "trellis-cli.exe" if os.name == "nt" else "trellis-cli"
        self.program = settings.trellis_dir / "bin" / name
        self.models = settings.trellis_dir / "models" / "q8"

    def available(self) -> bool:
        return self.program.is_file() and all((self.models / f).is_file() for f in MODEL_FILES)

    def command(self, image: Path, output: Path, seed: int) -> list[str]:
        return [
            str(self.program), str(image), str(output),
            "--models", str(self.models),
            "--res", "512",
            "--seed", str(seed),  # recorded with the job, so a result can be repeated
            "--no-fa",  # the setting the results checked so far on an RTX 5050 were made with
            "--webp", "off",  # plain PNG textures, readable everywhere
            "--require-gpu",  # fail rather than fall back to hours on the CPU
            "--verbose",
        ]

    def generate(self, image: Path, output: Path, log: Path, seed: int) -> None:
        """A cut-out PNG in, a textured GLB out. The program's messages go to `log`."""
        if not self.available():
            raise ValueError(SETUP_HINT)
        output.unlink(missing_ok=True)
        with open(log, "wb") as messages:
            try:
                code = subprocess.run(
                    self.command(image, output, seed), stdout=messages, stderr=subprocess.STDOUT,
                    timeout=TIMEOUT_SECONDS, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                raise ValueError("Full 3D took over 30 minutes and was stopped.") from None
            except OSError as error:
                raise ValueError(f"Full 3D could not start: {error.strerror or error}.") from None
        if code == 0 and output.is_file():
            return
        tail = log.read_bytes()[-4000:].decode("utf-8", "replace").lower()
        if "out of memory" in tail or "failed to allocate" in tail:
            raise OutOfMemory(tail)
        raise ValueError(f"Full 3D stopped with an error (code {code}). Its log is {log.name} in the job's folder.")
