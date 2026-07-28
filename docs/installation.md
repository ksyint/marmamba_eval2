# Installation

Three paths. Pick by what you need to run.

| | conda | pip + venv | Docker |
| --- | --- | --- | --- |
| GPU evaluation, all four models | yes | yes | yes |
| MARMamba (needs `mamba_ssm`) | yes | yes, if `nvcc` is present | yes |
| Tests, config work, re-scoring | yes | yes | yes (CPU image) |
| Reproducible across machines | partly | no | yes |

The single biggest source of friction is `mamba_ssm`, which compiles CUDA
kernels at install time. **Only MARMamba needs it.** Upstream, all four model
files import it at module level, so it was a hard requirement even to evaluate
MARViT; this fork makes the import lazy, so if you are not evaluating MARMamba
you can skip that step entirely.

---

## 1. conda (recommended for GPU work)

```bash
conda env create -f environment.yml
conda activate mareval
pip install -e .
```

That gives you torch 2.3.0 + CUDA 12.1 and the three non-Mamba backbones. For
MARMamba, add the kernels **after** torch is in place:

```bash
pip install -r requirements/mamba.txt --no-build-isolation
```

`--no-build-isolation` is not optional. Without it pip builds `mamba-ssm` in a
fresh environment that has no torch, and the failure is reported as a confusing
error inside `torch.utils.cpp_extension`.

Verify:

```bash
python scripts/check_setup.py
```

## 2. pip + venv

```bash
python -m venv .venv && source .venv/bin/activate

# torch first -- these wheels are on PyTorch's index, not PyPI.
# The upstream requirements.txt lists "torch==2.3.0+cu121" with no index URL,
# which fails on a clean machine.
pip install -r requirements/torch-cu121.txt \
    --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements/models.txt
pip install -e . --no-deps

# MARMamba only:
pip install -r requirements/mamba.txt --no-build-isolation
```

### CPU-only / no GPU at all

Everything except running a model works with just the base layer:

```bash
pip install -r requirements/base.txt -r requirements/dev.txt
pip install -e . --no-deps
pytest tests -q
```

That covers dataset verification, config work, re-scoring saved images with
`scripts/rescore.py`, and building comparison tables — useful when the GPU
box is busy.

## 3. Docker

```bash
docker build -f docker/Dockerfile -t mareval:cuda .
docker run --gpus all --rm -it \
  -v "$PWD/checkpoints:/workspace/checkpoints:ro" \
  -v "$PWD/data:/workspace/data:ro" \
  -v "$PWD/results:/workspace/results" \
  mareval:cuda \
  python scripts/evaluate_syn.py -m marmamba --data-root /workspace/data/SynDeepLesion
```

Or with compose:

```bash
docker compose -f docker/docker-compose.yml run --rm mareval python scripts/check_setup.py
docker compose -f docker/docker-compose.yml run --rm mareval-cpu pytest tests -q
```

Notes:

* The image is built on `nvidia/cuda:...-devel`, not `-runtime`. `mamba-ssm`
  needs `nvcc`, which the runtime image does not ship.
* Skip the several-minute Mamba compile with
  `--build-arg BUILD_MAMBA=false` if you only need the other three backbones.
* `TORCH_CUDA_ARCH_LIST` in the Dockerfile covers sm_70 through sm_90. Trim it
  to your own GPU to cut build time substantially.
* `--gpus all` and `nvidia-container-toolkit` on the host are required.
* Weights and datasets are bind-mounted read-only; they never enter an image
  layer.

---

## Environment tips

**Match CUDA to your driver, not to this document.** `nvidia-smi` prints the
maximum CUDA version your driver supports. If it says 11.8, install the cu118
torch wheels and rebuild `mamba-ssm` against them; a mismatch shows up as
`undefined symbol` at import.

**`MAX_JOBS` controls the Mamba build.** The default parallelism can exhaust
RAM on a small machine. `MAX_JOBS=4 pip install mamba-ssm==2.2.4
--no-build-isolation` is a safe starting point.

**`opencv-python` vs `opencv-python-headless`.** On a server without X11, the
GUI build fails to import with a `libGL.so.1` error. Both Docker images install
the headless variant; on bare metal either
`apt-get install libgl1 libglib2.0-0` or switch to headless.

**Pin the checkpoint provenance.** Results files record the library version,
the resolved checkpoint path and its size, so a `summary.json` says exactly
which weights produced it.

**LPIPS downloads on first use.** The VGG backbone is fetched to
`~/.cache/torch`. On an offline machine, pre-populate that cache or run with
`--no-lpips`.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: mamba_ssm` | Only MARMamba needs it. Evaluate another backbone, or `pip install -r requirements/mamba.txt --no-build-isolation`. |
| `mamba-ssm` build fails on `torch.utils.cpp_extension` | Build isolation is on. Add `--no-build-isolation`, with torch already installed. |
| `undefined symbol: ...` importing `mamba_ssm` | Built against a different torch/CUDA than the one loaded. Reinstall `mamba-ssm` after the final torch install. |
| `ImportError: libGL.so.1` | `apt-get install libgl1 libglib2.0-0`, or use `opencv-python-headless`. |
| `RuntimeError: device='cuda' was requested but ... is False` | Torch cannot see the GPU. Check `nvidia-smi`, and `--gpus all` in Docker. |
| `no checkpoint for MARViT in checkpoints` | Weights absent. See `checkpoints/README.md`; only MARMamba's are released. |
| `does not match the architecture` with many missing keys | Architecture hyper-parameters differ from the checkpoint's. See `checkpoints/README.md`. |
| CUDA out of memory | Evaluation is already batch size 1. Lower `--set data.size=256`, or free the GPU. |
| Every PSNR is `inf` | Prediction identical to target — usually the metal mask blanked both. Check `eval.test_mode`. |
| Latencies much higher than the paper | Expected. This repo synchronises CUDA before timing; upstream did not. See `docs/metrics.md`. |
