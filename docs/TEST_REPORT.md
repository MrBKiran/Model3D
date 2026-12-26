# Test report, 26 December 2026

The GPU pipeline was verified on the RTX 5050 laptop (section 4). Sections 1 to 3 were
run without any NVIDIA GPU and say nothing about it.

Test machine: a cloud Linux container with 4 virtual CPUs and 16 GB of RAM, Python
3.12.3, PyTorch 2.11.0 running on the CPU, and headless Chromium.

There are four kinds of evidence here, kept apart on purpose.

## 1. Automated tests (stand-in engine, no TripoSR)

- `pytest backend/tests`: 16 passed. Upload checks, duplicate-click protection,
  queue order, one bad job failing alone, out-of-memory retry with Draft, rename,
  search, delete (also while running), recovery after a worker crash, Host and Origin
  checks.
- `npm test`: 8 passed. Triplane sampling, marching cubes, mesh extraction, GLB
  writing, image framing.

The sample toy truck in the app is hand-built geometry, not model output.

## 2. Real TripoSR runs on the CPU (local app)

`scripts/install.py` was run from an empty checkout. PyTorch came from PyPI with
`--torch-index` because this container could not reach the PyTorch wheel server, so
the `download.pytorch.org` install step itself has not been run.

`scripts/verify_gpu.py --cpu`, with outside network access blocked (model load 8.6 s):

| Image | Preset | Cutout | Reconstruct | Mesh | Triangles | GLB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Coffee cup photo (real, with background) | Standard 256 | 0.5 s | 7.3 s | 13.9 s | 94,800 | 2.7 MB |
| Chair | Standard 256 | 0.3 s | 7.2 s | 13.7 s | 79,888 | 2.2 MB |
| Chair | Draft 192 | 0.7 s | 7.5 s | 7.1 s | 44,730 | 1.3 MB |
| Teapot | Draft 192 | 0.3 s | 7.4 s | 7.2 s | 45,368 | 1.3 MB |

These CPU times say nothing about GPU speed or memory.

The whole app, driven in a browser with the real model:

- Upload showed the cutout first; the saucer and spoon survived and the wooden table
  was removed.
- A double click on Generate made one job. Reloading the page did not make another.
- A batch of three ran one after another. The empty image failed on its own with
  "No subject was found"; the other two finished.
- The downloaded GLB was byte-identical before and after Clay and Wireframe.
- Rename, search and confirmed delete worked. After a restart the same files opened
  again, and stopping the app left no process running.

## 3. In-browser mode with the real model

The model files matched their published SHA-256 checksums. Cutout (U^2-Net-p),
generation, download and the library after a reload worked on the **CPU fallback**:
about 1 minute to reconstruct plus a few seconds to mesh. That was with a local copy of
the model, so download time is not measured, and with the headers that let the CPU
fallback use several cores. GitHub Pages does not send those headers, so expect the
fallback to be much slower there.

Agreement with the PyTorch engine, from the same cutout at grid 192:

- Network output (triplane) cosine similarity: 0.99999.
- Surface distance between the two meshes: 0.0037 on average, against 0.0031 for two
  samplings of the same mesh (object size 0.78).
- Vertices: 26,862 in the browser, 26,682 in PyTorch.

**WebGPU path, software emulation only.** Headless Chromium has no graphics card here,
only a software imitation of one (SwiftShader). A Draft run on it finished: 11,588
vertices and 23,172 triangles, downloadable and still in the library after a reload.
Against the PyTorch mesh at grid 192 the surfaces were 0.0041 apart on average (0.0030
between two samplings of one mesh, object size 0.78) and vertex colours differed by
about 1% of full scale. Reconstruction took about 33 minutes, which reflects the
emulator and says nothing about speed on a real GPU.

## 4. Real GPU: RTX 5050 Laptop

Windows 11, Python 3.12.10, PyTorch 2.11.0+cu128, driver 610.91, 8151 MiB of VRAM.

The first run failed on every image during mesh extraction: the marching cubes
stand-in returned vertices on the CPU while the model was on the GPU. Commit a39571e
fixes it, with a regression test. CPU runs could not show this.

`scripts/verify_gpu.py` at that commit, outside network blocked (model load 10.1 s):

| Image | Preset | Total | Peak VRAM | Vertices | Triangles | GLB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chair | Standard 256 | 8.0 s | 2381 MB | 39,946 | 79,896 | 2.2 MB |
| Teapot | Standard 256 | 6.7 s | 2381 MB | 40,562 | 81,124 | 2.3 MB |

Totals add up cutout, reconstruction, meshing and export. The split the script prints
between reconstruction and meshing is not reliable on a GPU, because GPU work is
queued and only waited for during meshing.

The thumbnails looked like the chair and the teapot. The teapot, a glossy source
photo, has some grey patches. The app then started, and `/api/health` reported the
worker ready on the RTX 5050.

## 5. Full 3D (TRELLIS.2) on the RTX 5050, 2026-12-26

`trellis-cli.exe` from trellis.cpp v0.8.1 (CUDA 13.1), q8 models at resolution 512, run
by hand before it was part of the app. Seeds were random and differed between runs.

| Picture | Fast attention | Time | Model depth (longest side = 1) | Result |
| --- | --- | ---: | ---: | --- |
| Anime character drawing | on | 171.5 s | 0.064 | Flat slab. Unusable. |
| Anime character drawing | off | 130.9 s | 0.037 | Flat card with a smeared painting. Unusable. |
| Keyboard photo | off | 105.4 s | 0.107 | A full object, 100,557 vertices, 144,750 triangles, 7.6 MB. |

Peak GPU memory was 1968 MB (measured on the first run only). The keyboard had separate
keys and a plausible case, but unreadable letters, a few missing or merged keys, one key
in the wrong colour and a guessed underside.

For the flat character: all seven model files match their published checksums, no log
shows an error or a non-number, and the picture the model was given was clean. It is
already flat after the first shape stage. The cause is not known. Because the seeds
differed, the two character runs do not show what fast attention changes.

Only the automated tests, with a stand-in program, cover Full 3D inside the app. Laying
the photo over a TRELLIS.2 texture has not been tried on a real TRELLIS.2 model.

## Not tested

- A generation through the web page on the RTX 5050, and a real photo of the owner's.
- The out-of-memory retry on real hardware.
- The browser mode in Chrome or Edge with a real GPU, and on phones.
- Publishing to GitHub Pages. The workflow has never been run.
- Opening a GLB in Blender. Files were checked with trimesh and three.js.
- Paste, drag and drop, and fullscreen were not automated.
- A toy truck photo, from the original success list. None was available here.
