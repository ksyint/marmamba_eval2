# Changes from the upstream repository

This is an evaluation-only fork. Training code (`train_step.py`, `run.py`,
`utils/train_data_functions.py`, `MARTrainDataset`) is removed; nothing here
updates a weight.

The model definitions and the PSNR/SSIM implementations are vendored
**unchanged**, so results stay comparable. Everything below is either a bug
fix, a portability fix, or a restructuring — each with the reason it was
needed.

## Bugs fixed

**`nn.DataParallel` was required to load the weights.** The released
checkpoint was saved from a `DataParallel`-wrapped model, so all 1,489 keys
carry a `module.` prefix. Upstream compensates by wrapping the model in
`DataParallel` at test time, which forces a CUDA context and makes CPU loading
impossible. The prefix is now stripped instead; `--data-parallel` still enables
multi-GPU when you want it.

**Latency measurement did not measure latency.** `time.time()` around
`model(input)` with no `torch.cuda.synchronize()` times the kernel *launch*,
not the execution, because CUDA calls are asynchronous. Timing now synchronises
and runs warm-up iterations first. Expect larger — and correct — numbers.

**Re-scoring saved images double-converted them.** Not present upstream, but
introduced and caught here while building `scripts/rescore.py`: an already-uint8
image passed back through the float converter had its 0–255 values clipped to
0–1. Both `to_uint8_bgr` and `to_float_gray` now detect uint8 input. A test
asserts that in-memory and on-disk scoring agree exactly.

**A wrong CLINIC-metal path produced an empty run, not an error.** Upstream
called `os.makedirs(data_path, exist_ok=True)` on the *input* directory, so a
typo created it and the loop over an empty directory finished successfully. A
missing or empty data directory is now an error.

**Re-running a SynDeepLesion evaluation crashed.** `os.makedirs(args.save_place)`
without `exist_ok=True` raised on the second run. Runs now write to timestamped
directories, so they never collide in the first place.

**`test_flop.py` imported an undeclared dependency.** `torchmeter` is not in
`requirements.txt`. Profiling now uses `thop`, which is, and skips gracefully
with a message if it is absent.

**`requirements.txt` was not installable.** `torch==2.3.0+cu121` does not exist
on the default PyPI index. The torch requirements are split out with the index
URL documented.

## Portability

**`mamba_ssm` is no longer needed for three of the four models.** All four
model files import it at module level, but only MARMamba uses it — in
`vit.py` and `pvt.py` the `MambaAttention` class sits inside a triple-quoted
region, and `marformer.py` never references it. The import is now lazy, with an
actionable error if MARMamba is built without it. This removes a mandatory CUDA
compile for anyone evaluating the other backbones.

**`.cuda()` is no longer hard-coded.** Device selection goes through
`resolve_device`, which honours `--device`, falls back to CPU with a warning,
and errors clearly if CUDA is requested but unavailable.

**`calculate_rmse` no longer imports torch.** It routed a mean and a square
root through torch tensors; it is numpy now, with identical arithmetic. The
metric layer, the dataset loaders and the config layer therefore import on a
machine with no torch at all — which is what makes the test suite runnable
anywhere.

## Restructuring

**One evaluation path instead of two copies.** `test_metal_image` and
`test_full_image` were byte-identical apart from two lines. They are one
function parameterised by `test_mode`.

**All four models addressable by name.** Upstream hard-codes
`MambaFormer(in_channels=1)` in each test script, so evaluating MARViT means
editing the script. There is now a registry, and `-m marvit` is enough.

**Checkpoints discovered by convention.** Drop weights in `checkpoints/` under
any of several conventional names and they are found; the error message when
they are not lists what was searched for and what was present.

**Scoring pairs by filename.** Upstream zips two `sorted(os.listdir(...))`
lists, which pairs correctly only while both directories hold exactly the same
names. Pairing is now explicit, and unpaired files are reported and skipped.

**Configuration instead of edited constants.** Layered YAML with dotlist
overrides, validated before anything heavy loads, and the resolved config is
recorded in every `summary.json`.

**Structured output.** `summary.json`, `per_image.csv` and `report.md` per run,
plus a cross-run comparison table. Upstream appended to a `log.txt`.

**LPIPS is optional and lazy.** Upstream builds the VGG backbone at import
time, so even `--help` downloaded and allocated it.

## Deliberately preserved

These look like defects but are kept, because changing them would silently move
the numbers away from the published ones:

* **PNG round-trip scoring.** Quantising to 8 bits before scoring is lossy, but
  it is how the paper's numbers were produced. It is the default;
  `metric_source=tensor` is the opt-in lossless path.
* **Fractional mask boundaries.** Masks are bilinearly resized and compared with
  `mask == 1`, so only fully-enclosed metal is excluded and the soft rim is
  scored. A test pins this behaviour.
* **The SwinIR PSNR/SSIM implementations**, including the Y-channel conversion.
* **The default seed (19)** and the 416x416 evaluation resolution.

---

# Changes in this fork (extended metrics)

Everything below is additive or a fix. The default evaluation output is
unchanged: `score_pair` with no `metrics=` argument still returns exactly
PSNR, SSIM and RMSE, and a test pins that.

## Fixed: `mareval/data/` was never committed

`.gitignore` carried a bare `data/` pattern. Git matches an unanchored
directory pattern at **any** depth, so `mareval/data/` was excluded along with
the intended top-level dataset directory. On the `eval2` branch this meant
`scripts/evaluate_syn.py`, `scripts/evaluate_clinic.py`,
`scripts/check_setup.py` and `tests/unit/test_data.py` all imported a package
that did not exist — a fresh clone could not run anything.

Two changes:

- the pattern is now `/data/`, anchored to the repository root;
- `mareval/data/{__init__,syn_deeplesion,clinic_metal,verify}.py` are
  reconstructed and tracked.

The reconstruction is pinned by the 26 tests that were already in
`tests/unit/test_data.py` and had never been able to run: mask grouping, the
`limit`-truncates-cases behaviour, manifest validation, the fractional mask rim
left by bilinear resizing, the HU/attenuation conversion, CLINIC-metal
thresholding, and the "a wrong path raises instead of being created" fix.

## Fixed: `dump_csv` truncated columns to the first row's keys

`csv.DictWriter` was constructed from `rows[0].keys()`. Any metric present in
later rows but absent from the first was silently dropped from the CSV. It now
takes the union of keys in first-seen order. This was latent upstream and
becomes reachable with per-image metrics that can be absent on some images.

## Added: four metric families

New modules under `mareval/metrics/`:

| Module | Contents | torch |
| --- | --- | --- |
| `fullref.py` | MS-SSIM, FSIM, VIFp, GMSD, HaarPSI | no |
| `ct.py` | `HUTransform`, HU accuracy, artifact index, noise SD ratio, NPS, edge preservation, Pratt FOM, sharpness ratio | no |
| `spatial.py` | distance-banded MAE, ring MAE, tissue MAE, local SSIM, gradient RMSE/cosine, streak index | no |
| `deep.py` | DISTS | yes (`piq`, optional) |

`aggregate.py` gains `METRIC_FAMILIES`, `resolve_metric_names`, and directions
and formats for every new metric. `evaluate.py` gains `metrics=`, `mask=`,
`hu_transform=` and `dists_scorer=` parameters, all defaulting to the previous
behaviour.

Rationale and references: [metrics.md](metrics.md). In short — SSIM has
saturated on this benchmark, and every core metric rewards over-smoothing, a
failure mode measured directly for deep CT denoisers against a channelised
Hotelling observer.

## Added: paired statistics

`mareval/metrics/stats.py` and `scripts/compare_paired.py`. Pairs two runs by
`sample_id`, and reports per endpoint: paired mean difference, win rate,
percentile bootstrap CI at each requested cluster level, Wilcoxon p-value with
Benjamini-Hochberg correction across the family, and an all-endpoints promotion
gate. Exits non-zero when the gate fails.

The cluster bootstrap exists because SynDeepLesion is `200 slices x 10 masks`
from 12 patients; resampling cases independently understates the standard error
on a nested design. A test constructs a case where the naive interval excludes
zero and the patient-clustered one does not.

## Deliberately not changed

- **PSNR/SSIM/RMSE implementations.** Still the vendored SwinIR code, unchanged,
  so the numbers stay comparable with the published tables.
- **`metric_source='png'` as the default.** Still lossy, still what produced the
  published numbers. Every new family sees whichever representation this
  selects, so a row is internally consistent.
- **The fractional mask rim under `test_mode='no_metal'`.** Still excluded only
  where `mask == 1`. The `spatial` family treats any non-zero value as metal for
  *distance* purposes, which is a different question and is documented as such.
- **Hounsfield conversion.** Defaults to identity. Metric names carry a `[HU]`
  suffix only when a real scale has been configured, because guessing the
  dataset's attenuation scaling would produce authoritative-looking numbers in
  the wrong unit.
