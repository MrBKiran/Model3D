# Model3D Studio

Turn one photo into a coloured 3D model (GLB), using free, open-source parts.
No paid API and no account.

It runs two ways from the same interface:

| | Local app | In the browser |
| --- | --- | --- |
| Where the model runs | Your NVIDIA GPU (Python worker) | The visitor's GPU, through WebGPU |
| Hosting | Your computer only (`127.0.0.1`) | Any static host, for free |
| Photos | Stay on your computer | Stay in the browser; nothing is uploaded |
| First download | About 5 GB at setup | About 485 MB on first use |
| Library | SQLite and files in `data/` | IndexedDB in that browser |
| Quality presets (mesh grid) | Draft 192, Standard 256 | Draft 128, Standard 192 |

> The AI estimates details it can't see. For best results, show the whole object
> against a plain background. Sizes, hidden parts and fitness for 3D printing are
> not guaranteed.

## Run it on your computer (RTX 5050 or similar)

You need an NVIDIA driver (`nvidia-smi` must work), Python 3.12 or 3.13,
Node.js 22.12 or newer, git, and about 10 GB of free disk. You do not need the CUDA
toolkit or a C++ compiler.

```bash
git clone https://github.com/MrBKiran/Model3D.git
cd Model3D
python scripts/install.py      # once; on Windows: py -3.12 scripts/install.py
python scripts/verify_gpu.py   # proves the GPU pipeline and writes output/check/report.md
python scripts/run.py          # then open http://127.0.0.1:8000
```

`verify_gpu.py` blocks outside network access, generates two different models,
and records load time, time per stage, peak GPU memory and file size. Test your own
photo with `--image truck.jpg`. Please keep the report: it is the first real
measurement on your hardware.

If generation runs out of GPU memory with Standard, it retries once with Draft and
says so on the model. Closing other GPU apps frees memory.

## Full 3D: every side (optional)

Draft and Standard colour what the photo shows and only estimate the rest. **Full 3D**
uses [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) through
[trellis.cpp](https://github.com/pwilkin/trellis.cpp) to build the whole object in colour.

```bash
py -3.12 scripts/install.py --full-3d   # Windows with an NVIDIA GPU, about 10 GB more
```

Restart the app, choose **Full 3D** and press Generate. Allow several minutes per picture.
It builds at resolution 1024, or at 512 if the GPU runs out of memory. The program's own
model is cut down to 150,000 to 300,000 triangles, which loses small parts, so the app
simplifies the raw mesh itself to about 1,000,000 triangles with a colour per vertex.

What to expect:

- It works from one picture, so the hidden sides are invented. They are plausible, not exact.
- Small text usually blurs on the invented sides.
- Some pictures can come out nearly flat. In early tests an anime drawing did, and the
  cause is not known yet. Pressing Generate again uses a new random seed.
- It runs a ready-made program published by the trellis.cpp author. Setup checks it against
  a pinned checksum; its contents have not been audited here.
- It runs on your computer only. The free hosted page does not offer it.

## Figure: people, drawings and characters (optional)

Full 3D can turn a drawing into a flat card. **Figure** builds the shape with
[Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) instead.

```bash
py -3.12 scripts/install.py --figure   # NVIDIA GPU, about 5 GB more
```

Restart the app, choose **Figure** and press Generate. Allow several minutes per picture;
on an RTX 5050 it used up to 6 GB of GPU memory. What to expect:

- The model makes shape only. Your picture is laid on the side it shows, and the colours of
  the other sides are copied from TripoSR's coarser model, so they are soft and estimated.
- Hair and other thin parts can come out stringy.
- Hunyuan3D-2 is **not open source**. Its
  [community licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE)
  is free to use within its terms, but does not apply in the European Union, the United
  Kingdom or South Korea. Do not install it there.

## Host it for free

The in-browser mode is a static site, so there is no server to pay for.

1. Merge the code to your default branch.
2. In the repository, open **Settings > Pages** and set **Source** to **GitHub Actions**.
3. Open **Actions > Publish to GitHub Pages > Run workflow**.

Nothing is published until you do this. What to know (checked December 2026):

- [GitHub Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits):
  1 GB site, 100 GB a month soft bandwidth, and not for running a commercial
  software-as-a-service.
- The model files (485 MB) come from the
  [cgb/triposr-onnx-webgpu](https://huggingface.co/cgb/triposr-onnx-webgpu) repository on
  Hugging Face, not from your site. This is a third-party export of TripoSR. The
  site depends on it staying online; mirror it and set `VITE_MODEL_BASE_URL` to
  remove that dependency.
- Visitors need a browser with WebGPU and a GPU with enough free memory. Without
  WebGPU it falls back to the CPU, which takes minutes.
- [Cloudflare Pages](https://developers.cloudflare.com/pages/platform/limits/) caps files
  at 25 MiB, and the ONNX runtime file is about 27 MiB, so use GitHub Pages.
- No free tier is promised forever. A static site is the easiest thing to move.

Other options, not set up here:

- [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) gives a free
  cloud GPU with a small daily quota per visitor (2 minutes signed out, 5 signed
  in). It needs a Gradio app.
- Your own PC as the server needs sign-in, quotas and a tunnel first. The app
  deliberately listens only on `127.0.0.1` today.

## Develop and test

```bash
pip install -r backend/requirements-dev.txt   # inside .venv
pytest backend/tests                          # API and worker, with a stand-in engine
cd frontend && npm ci && npm test && npm run build
npm run dev                                   # proxies /api to 127.0.0.1:8000
```

The automated tests never run TripoSR. See [docs/TEST_REPORT.md](docs/TEST_REPORT.md)
for what has been run for real and what has not.

## How it fits together

- `backend/model3d/api.py`: FastAPI. Validates uploads, queues jobs, serves files.
  It never loads the 3D model.
- `backend/model3d/worker.py`: one process, one loaded model, one job at a time.
- `backend/model3d/engine.py`: the TripoSR adapter. Marching cubes is done by
  scikit-image, so nothing has to be compiled.
- `backend/model3d/cutout.py`: background removal (U^2-Net) on the CPU.
- `backend/model3d/texture.py`: finds where the camera stood and puts the photo's own
  pixels on the side it shows. Hidden sides keep the network's colours. Local app only.
- `backend/model3d/trellis.py`: runs the optional Full 3D program.
- `backend/model3d/detail.py`: simplifies Full 3D's raw mesh and puts it the right way round.
- `backend/model3d/hunyuan.py`, `figure.py`: the optional Figure preset.
- `frontend/src/engine/`: the same pipeline in a web worker with ONNX Runtime Web.
- `frontend/src/theme/`: the Astryx theme. See [docs/DESIGN.md](docs/DESIGN.md).

## Third-party parts

| Part | Used for | Licence |
| --- | --- | --- |
| [TripoSR](https://github.com/VAST-AI-Research/TripoSR) | Image to 3D | MIT |
| [triposr-onnx-webgpu](https://huggingface.co/cgb/triposr-onnx-webgpu) | TripoSR for browsers | MIT (encoder Apache-2.0) |
| [rembg](https://github.com/danielgatis/rembg), [U^2-Net](https://github.com/xuebinqin/U-2-Net) | Cutout | MIT, Apache-2.0 |
| three.js, React, ONNX Runtime | Interface and browser inference | MIT |
| [Astryx](https://github.com/meta/astryx) | Design system | MIT |
| Figtree font (ships with Astryx's theme) | Interface text | SIL OFL 1.1 |
| FastAPI, PyTorch, trimesh, scikit-image | Server and worker | MIT or BSD |
| [fast-simplification](https://github.com/pyvista/fast-simplification) | Simplifying Full 3D and Figure meshes | MIT |
| [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) | Figure (optional) | [Tencent Hunyuan community licence](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE) (not open source; excludes EU, UK, South Korea) |
| [Diffusers](https://github.com/huggingface/diffusers), OpenCV | Figure (optional) | Apache-2.0 |
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B), [trellis.cpp](https://github.com/pwilkin/trellis.cpp) | Full 3D (optional) | MIT |
| DINOv3, inside the [Full 3D model set](https://huggingface.co/ilintar/trellis2-gguf) | Full 3D's image reader | [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) (free to use, not open source) |

Stable Fast 3D (textured output) is left out: its weights are gated and its licence
is not an open-source one.
