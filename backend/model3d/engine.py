"""The TripoSR adapter. Only the worker process imports this and loads the model."""

from __future__ import annotations

import gc
import sys
import types
from typing import Any

import numpy as np
from PIL import Image

from .config import Preset, Settings

SETUP_HINT = "Run `python scripts/install.py` to download the model."


class EngineUnavailable(Exception):
    pass


class OutOfMemory(Exception):
    pass


def install_marching_cubes_shim() -> None:
    """TripoSR imports `torchmcubes`, a CUDA extension that must be compiled from source.

    This stands in for it with scikit-image's prebuilt marching cubes, so no C++ or CUDA
    toolkit is needed. Meshing runs on the CPU; the network still runs on the GPU.
    """
    import torch
    from skimage import measure

    def marching_cubes(volume, isovalue):
        verts, faces, _, _ = measure.marching_cubes(volume.detach().cpu().numpy(), float(isovalue))
        # Like torchmcubes, return (z, y, x) vertices on the volume's own device: TripoSR
        # flips them back and then samples colours at them on the GPU.
        return (
            torch.from_numpy(verts[:, ::-1].copy()).float().to(volume.device),
            torch.from_numpy(faces.astype(np.int64)).to(volume.device),
        )

    module = types.ModuleType("torchmcubes")
    module.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = module


def orient_for_gltf(vertices: np.ndarray) -> np.ndarray:
    """TripoSR is Z-up and looks along -X. glTF is Y-up with the front facing +Z."""
    return vertices[:, [1, 2, 0]]


class TripoSREngine:
    name = "TripoSR"

    def __init__(self, settings: Settings):
        weights = settings.weights_dir / "triposr"
        missing = [
            p for p in (settings.vendor_dir / "tsr" / "system.py", weights / "model.ckpt", weights / "config.yaml")
            if not p.is_file()
        ]
        if missing:
            raise EngineUnavailable(f"Model files are missing ({missing[0].name}). {SETUP_HINT}")
        try:
            import torch
        except ImportError:
            raise EngineUnavailable("PyTorch is not installed. Run `python scripts/install.py`.") from None

        device = settings.device or ("cuda:0" if torch.cuda.is_available() else "")
        if not device:
            raise EngineUnavailable("No CUDA GPU is visible to PyTorch. Check `nvidia-smi` and the setup notes.")
        self.torch = torch
        self.device = device

        install_marching_cubes_shim()
        if str(settings.vendor_dir) not in sys.path:
            sys.path.insert(0, str(settings.vendor_dir))
        from tsr.system import TSR

        model = TSR.from_pretrained(str(weights), config_name="config.yaml", weight_name="model.ckpt")
        self.model = model.to(device).eval()

    def info(self) -> dict[str, Any]:
        torch = self.torch
        if self.device.startswith("cuda"):
            props = torch.cuda.get_device_properties(self.device)
            return {"device": self.device, "gpu": props.name, "vram_total_mb": props.total_memory // 2**20}
        return {"device": self.device, "gpu": None, "vram_total_mb": None}

    def reset_peak_memory(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mb(self) -> int | None:
        if self.device.startswith("cuda"):
            return self.torch.cuda.max_memory_allocated(self.device) // 2**20
        return None

    def offload(self) -> None:
        """Move this model out of GPU memory while another program needs all of it."""
        if self.device.startswith("cuda"):
            self.model.to("cpu")
            self.release()

    def restore(self) -> None:
        if self.device.startswith("cuda"):
            self.model.to(self.device)

    def release(self) -> None:
        gc.collect()
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()

    def _guard(self, work):
        try:
            with self.torch.no_grad():
                return work()
        except RuntimeError as error:
            if "out of memory" in str(error).lower():
                raise OutOfMemory(str(error)) from None
            raise

    def reconstruct(self, image: Image.Image):
        """One network pass: a 512px image on grey to the triplane scene code."""
        return self._guard(lambda: self.model([image], device=self.device))

    def extract(self, scene_codes, preset: Preset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def work():
            self.model.renderer.set_chunk_size(preset.chunk)
            mesh = self.model.extract_mesh(scene_codes, resolution=preset.resolution)[0]
            if len(mesh.faces) == 0:
                raise ValueError("The model produced no surface for this image.")
            if mesh.volume < 0:  # make faces point outwards
                mesh.invert()
            vertices = orient_for_gltf(np.asarray(mesh.vertices, dtype=np.float32))
            colors = np.asarray(mesh.visual.vertex_colors, dtype=np.float32)[:, :3] / 255.0
            return vertices, np.asarray(mesh.faces, dtype=np.uint32), colors

        return self._guard(work)
