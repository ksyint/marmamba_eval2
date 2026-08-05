# Dependency layers

Split so that you install only what your evaluation actually needs.

| File | Installs | Needed for |
| --- | --- | --- |
| `base.txt` | numpy, scipy, opencv, h5py, omegaconf, nibabel | dataset loading, metrics, configs, the whole test suite |
| `torch-cu121.txt` | torch 2.3.0 + torchvision, CUDA 12.1 | running any model |
| `models.txt` | timm, einops, lpips, thop | the four backbones, LPIPS, MACs |
| `mamba.txt` | causal-conv1d, mamba-ssm 2.2.4 | **MARMamba only** |
| `dev.txt` | pytest, ruff | contributing |

```bash
# 1. torch first -- the wheels live on PyTorch's own index, not PyPI
pip install -r requirements/torch-cu121.txt \
    --index-url https://download.pytorch.org/whl/cu121

# 2. the backbones and metrics
pip install -r requirements/models.txt

# 3. only if you are evaluating MARMamba
pip install -r requirements/mamba.txt --no-build-isolation
```

Two things worth knowing before you start:

* **`mamba_ssm` compiles CUDA kernels.** It needs `nvcc` and a CUDA toolkit
  matching your torch build, takes several minutes, and fails on a machine
  with no GPU. If you only need MARViT, MARformer or MARPVT, skip step 3
  entirely — this fork made the import lazy precisely so you can.
* **`--no-build-isolation` matters.** Without it, pip builds `mamba-ssm` in a
  fresh environment that has no torch, and the build fails while reporting a
  confusing error about `torch.utils.cpp_extension`.
