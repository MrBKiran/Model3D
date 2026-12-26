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

# q8 weights, which are about half the size of the originals.
MODEL_FILES = (
    "dinov3.gguf",
    "ss_flow.gguf",
    "ss_dec.gguf",
    "shape_flow_512.gguf",
    "shape_dec.gguf",
    "tex_flow_512.gguf",
    "tex_dec.gguf",
)
# With these too, the shape is refined at 1024 instead of stopping at 512: much finer detail.
CASCADE_FILES = ("shape_flow_1024.gguf", "tex_flow_1024.gguf")
# Triangles kept in the result. The program's own defaults (150k at 512, 300k at 1024)
# smooth away bolts, seams and lettering that the model did generate.
FACES = {512: 300_000, 1024: 800_000}
TIMEOUT_SECONDS = 45 * 60
SETUP_HINT = "Full 3D is not installed. Run `python scripts/install.py --full-3d`."


class Trellis:
    def __init__(self, settings: Settings):
        name = "trellis-cli.exe" if os.name == "nt" else "trellis-cli"
        self.program = settings.trellis_dir / "bin" / name
        self.models = settings.trellis_dir / "models" / "q8"

    def available(self) -> bool:
        return self.program.is_file() and all((self.models / f).is_file() for f in MODEL_FILES)

    def resolutions(self) -> list[int]:
        """Finest first: the next one is tried if the GPU runs out of memory."""
        fine = all((self.models / f).is_file() for f in CASCADE_FILES)
        return [1024, 512] if fine else [512]

    def command(self, image: Path, output: Path, seed: int, resolution: int) -> list[str]:
        command = [
            str(self.program), str(image), str(output),
            "--models", str(self.models),
            "--res", str(resolution),
            "--faces", str(FACES[resolution]),
            "--seed", str(seed),  # recorded with the job, so a result can be repeated
            "--webp", "off",  # plain PNG textures, readable everywhere
            "--require-gpu",  # fail rather than fall back to hours on the CPU
            "--verbose",
        ]
        # 1024 needs the program's fast attention to fit in memory. At 512 it stays off:
        # the results checked on an RTX 5050 at that size were made without it.
        return command if resolution > 512 else [*command, "--no-fa"]

    def generate(self, image: Path, output: Path, log: Path, seed: int, resolution: int) -> None:
        """A cut-out PNG in, a textured GLB out. The program's messages go to `log`."""
        if not self.available():
            raise ValueError(SETUP_HINT)
        output.unlink(missing_ok=True)
        with open(log, "wb") as messages:
            try:
                code = subprocess.run(
                    self.command(image, output, seed, resolution), stdout=messages, stderr=subprocess.STDOUT,
                    timeout=TIMEOUT_SECONDS, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                raise ValueError("Full 3D took over 45 minutes and was stopped.") from None
            except OSError as error:
                raise ValueError(f"Full 3D could not start: {error.strerror or error}.") from None
        if code == 0 and output.is_file():
            return
        tail = log.read_bytes()[-4000:].decode("utf-8", "replace").lower()
        if "out of memory" in tail or "failed to allocate" in tail:
            raise OutOfMemory(tail)
        raise ValueError(f"Full 3D stopped with an error (code {code}). Its log is {log.name} in the job's folder.")
