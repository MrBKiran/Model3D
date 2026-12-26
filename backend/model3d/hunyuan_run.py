"""The process that runs Hunyuan3D-2's shape model. Started by hunyuan.py:

    python -m model3d.hunyuan_run CODE WEIGHTS IMAGE OUTPUT SEED
"""

from __future__ import annotations

import sys
import types
from pathlib import Path


def main() -> None:
    code, weights, image, output, seed = sys.argv[1:]
    sys.path.insert(0, code)
    # The package imports PyMeshLab for mesh clean-up that is not used here (it is GPL).
    stand_in = types.ModuleType("pymeshlab")
    stand_in.MeshSet = object
    sys.modules["pymeshlab"] = stand_in

    import torch
    from PIL import Image

    from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    folder = Path(weights)
    torch.set_default_dtype(torch.float16)  # build the networks at half size, to spare RAM
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        str(folder / "model.fp16.safetensors"), str(folder / "config.yaml"),
        device="cuda", dtype=torch.float16, use_safetensors=True,
    )
    torch.set_default_dtype(torch.float32)
    mesh = pipeline(
        image=Image.open(image).convert("RGBA"), num_inference_steps=50,
        octree_resolution=384, num_chunks=20000, generator=torch.manual_seed(int(seed)),
    )[0]
    if mesh is None:
        sys.exit("The model produced no surface for this image.")
    mesh.export(output)


if __name__ == "__main__":
    main()
