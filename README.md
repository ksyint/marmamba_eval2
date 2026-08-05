# mareval (extended metric fork)

**Evaluation-only toolkit for the MARMamba CT metal-artifact-reduction models.**

> **This fork adds four metric families and a paired-statistics layer** on top
> of the upstream PSNR/SSIM/RMSE/LPIPS, and restores the `mareval/data/`
> package that the `eval2` branch lost to a `.gitignore` bug. The default
> output is unchanged — the new metrics are opt-in and can only add columns.
> See [docs/metrics.md](docs/metrics.md) for what was added and why, and
> [docs/changes_from_upstream.md](docs/changes_from_upstream.md) for the
> complete list.

Reference implementation of the evaluation protocol from *Balancing Efficiency
and Restoration: Lightweight Mamba-Based Model for CT Metal Artifact Reduction*
(IEEE TRPMS, [paper](https://ieeexplore.ieee.org/document/11437542)), extracted
from the original repository and reorganised so that **all four backbones run
from one command with weights picked up from a directory**.

No training code. This repository runs inference, scores it, and profiles
efficiency.

---

## In one minute

```bash
# 1. install (CPU-only path -- enough for the tests and dataset checks)
pip install -r requirements/base.txt -r requirements/dev.txt
pip install -e . --no-deps

# 2. confirm the setup: deps, GPU, which checkpoints are present, configs
python scripts/check_setup.py

# 3. check the dataset before spending an hour on it
python tools/data/verify_data.py --dataset syn --root /data/SynDeepLesion --deep

# 4. evaluate
python scripts/evaluate_syn.py -m marmamba --data-root /data/SynDeepLesion
```

For GPU evaluation see [docs/installation.md](docs/installation.md) — in
particular the `mamba_ssm` section, which is the one genuinely fiddly step.

## The four models

| Name | Class | Weights shipped | Needs `mamba_ssm` |
| --- | --- | --- | --- |
| `marmamba` | `MambaFormer` | yes (`checkpoints/MARMamba_ckpt`) | **yes** |
| `marvit` | `ViTFormer` | no | no |
| `marformer` | `MARformer` | no | no |
| `marpvt` | `PVTFormer` | no | no |

```bash
python scripts/evaluate_syn.py -m marvit --data-root /data/SynDeepLesion
python scripts/evaluate_syn.py -m marpvt --checkpoint /mnt/weights/run7/best.pth ...
```

Only MARMamba's weights were released upstream. Drop the others into
`checkpoints/` under any conventional name and they are found automatically —
see [checkpoints/README.md](checkpoints/README.md). Efficiency comparisons need
no weights at all:

```bash
python scripts/profile_models.py --no-weights
```

> **`mamba_ssm` is only needed for MARMamba.** Upstream all four model files
> import it at module level, but in three of them the Mamba block sits inside a
> commented-out region and is never used. That import is lazy here, so you can
> evaluate MARViT / MARformer / MARPVT without the CUDA compile.

## Commands

| Command | Does |
| --- | --- |
| `scripts/check_setup.py` | dependencies, GPU, checkpoints, configs, datasets |
| `scripts/evaluate_syn.py` | SynDeepLesion — metrics per metal size (`--metrics`) |
| `scripts/evaluate_clinic.py` | CLINIC-metal — qualitative figures (no ground truth exists) |
| `scripts/profile_models.py` | parameters, MACs, latency, peak memory |
| `scripts/compare_models.py` | cross-run comparison table |
| `scripts/rescore.py` | re-score saved images without re-running the model |
| `scripts/compare_paired.py` | paired CIs, FDR, promotion gate between two runs |
| `tools/data/verify_data.py` | dataset layout and integrity |

Full reference: [docs/usage.md](docs/usage.md).

## Output

```
results/marmamba_no_metal_20260728-101500/
├── summary.json      grouped mean ± std, latency, environment, resolved config
├── per_image.csv     one row per (case, metal mask) pair
├── report.md         the markdown table
└── Large/{output,gt,mask}/*.png      (Medium/, Small/, Tiny/ likewise)
```

```
| Group  |   N | PSNR         | SSIM            | RMSE        | LPIPS           |
| ------ | --: | -----------: | --------------: | ----------: | --------------: |
| Large  | 600 | 38.42 ± 2.11 | 0.9821 ± 0.0093 | 3.41 ± 0.88 | 0.0412 ± 0.0121 |
...
```

*(illustrative layout, not measured numbers)*

## Docker

```bash
docker compose -f docker/docker-compose.yml run --rm mareval-cpu pytest tests -q
docker compose -f docker/docker-compose.yml run --rm mareval \
    python scripts/evaluate_syn.py -m marmamba --data-root /workspace/data/SynDeepLesion
```

The CUDA image builds `mamba-ssm` from source; skip it with
`--build-arg BUILD_MAMBA=false` if you only need the other three backbones.

## Datasets

Neither is redistributed. Both are gated.

| | Purpose | Ground truth | Source |
| --- | --- | --- | --- |
| SynDeepLesion | quantitative | yes (synthetic) | [hongwang01/SynDeepLesion](https://github.com/hongwang01/SynDeepLesion) |
| CLINIC-metal | qualitative | **no** | [CTPelvic1K](https://github.com/MIRACLE-Center/CTPelvic1K) |

Layouts, download steps and verification: [docs/datasets.md](docs/datasets.md).

## Metrics

Five families. `core` is the default and reproduces the published protocol
exactly; the rest are opt-in and only ever append columns.

| Family | Metrics |
| --- | --- |
| `core` | PSNR, SSIM, RMSE |
| `perceptual` | LPIPS, DISTS |
| `fullref` | MS-SSIM, FSIM, VIFp, GMSD, HaarPSI |
| `ct` | HU-MAE, HU-Bias, ArtifactIndex, NoiseSDRatio, NPS-fav, LFErrorFrac, EPI, PrattFOM, SharpnessRatio |
| `spatial` | RingMAE, TissueMAE, BandMAE-{near,mid,far}, LocalSSIM, GradRMSE, GradCosine, StreakIndex |

```bash
python scripts/evaluate_syn.py -m marmamba --data-root ... --metrics core fullref ct spatial
python scripts/compare_paired.py results/mine results/theirs --cluster case_id --cluster patient
```

Why: on this benchmark SSIM has saturated (0.995 for everyone, the top two
methods 0.0018 apart), and **every core metric rewards over-smoothing** — deep
CT denoisers have been measured gaining 2-4 dB PSNR while *reducing* lesion
detectability under a channelised Hotelling observer. The `fullref` family is
chosen from metrics scored against radiologist ratings; `ct` measures HU
accuracy, noise texture and edge preservation; `spatial` conditions the error
on distance from the implant, where the difficulty actually is.

`compare_paired.py` is the other half: paired bootstrap intervals at slice
**and patient** cluster levels, Benjamini-Hochberg across the endpoint family,
and an all-endpoints promotion gate that exits non-zero when it fails. Adding
endpoints without it makes overclaiming easier, not harder.

Full rationale, references and the reproducibility checklist:
[docs/metrics.md](docs/metrics.md).

## Two things that affect your numbers

**`--test-mode`** — `no_metal` (default) zeroes the metal region in both
prediction and target before scoring, which is the paper's headline setting.
`has_metal` scores the full image and gives systematically higher numbers. The
two are not comparable.

**`eval.metric_source`** — `png` (default) reproduces the published protocol,
which writes 8-bit PNGs and re-reads them before scoring. It is lossy but it is
what produced the paper's numbers. `tensor` is lossless and slightly different;
never mix the two in one comparison.

Details, plus why latencies here are higher than upstream's (upstream timed
CUDA without synchronising): [docs/metrics.md](docs/metrics.md).

## Tests

```bash
pytest tests -q      # 199 tests, no GPU / torch / dataset required
```

The suite builds miniature SynDeepLesion and CLINIC-metal trees with the real
directory structures and HDF5/NIfTI keys, so the loaders, metric pipeline,
config layer and checkpoint discovery are all exercised on any machine. Tests
needing a real forward pass are marked `@pytest.mark.torch` and skip when torch
is absent.

## What changed from upstream

Model definitions and the PSNR/SSIM implementations are vendored unchanged.
The fixes are portability and correctness ones — the `module.` prefix in the
released checkpoint, unsynchronised CUDA timing, `mamba_ssm` required for
models that do not use it, a wrong CLINIC path silently producing an empty run.
Each is listed with its reason, along with what was deliberately *not* changed,
in [docs/changes_from_upstream.md](docs/changes_from_upstream.md).

## Verification status

Honest accounting of what has actually been run:

| | Status |
| --- | --- |
| Dataset loaders, mask grouping, verification | tested against synthetic fixtures |
| Metrics, both scoring paths, aggregation | tested, including in-memory vs on-disk agreement |
| Extended metric families | tested, including that they separate three equal-RMSE failure modes the core metrics cannot rank |
| Paired statistics, clustering, FDR, gate | tested, including a case where the naive interval claims significance and the patient-clustered one does not |
| Config composition, validation, CLI parsing | tested |
| Checkpoint discovery, `module.` stripping, payload unwrapping | tested, including against the real shipped checkpoint |
| **Model forward passes, GPU inference, LPIPS, DISTS, MACs** | **not executed** — no GPU, torch or `mamba_ssm` in the authoring environment |

The last row means the model-loading and inference code paths are reviewed but
unrun. Start with `--limit 2 --no-lpips` on a real machine before launching a
full evaluation.

## Citation

```bibtex
@article{marmamba2026,
  title   = {Balancing Efficiency and Restoration: Lightweight Mamba-Based Model
             for CT Metal Artifact Reduction},
  journal = {IEEE Transactions on Radiation and Plasma Medical Sciences},
  year    = {2026},
  url     = {https://ieeexplore.ieee.org/document/11437542}
}
```

## License

MIT for the code in this repository (see [LICENSE](LICENSE)). Vendored upstream
sources, model weights and datasets keep their own terms — see
[NOTICE](NOTICE).
