# Metrics and protocol

What is computed, how, and which choices affect comparability with the
published tables.

The repository ships **five metric families**. Only `core` is on by default,
and it is unchanged from the published protocol. Everything else is opt-in by
name, so enabling a family can add columns but can never move PSNR, SSIM or
RMSE.

```bash
python scripts/evaluate_syn.py -m marmamba --data-root ... --metrics core
python scripts/evaluate_syn.py -m marmamba --data-root ... --metrics core fullref ct spatial
python scripts/evaluate_syn.py -m marmamba --data-root ... --metrics all
```

| Family | Metrics | Needs |
| --- | --- | --- |
| `core` | PSNR, SSIM, RMSE | — |
| `perceptual` | LPIPS, DISTS | `lpips`, `piq` |
| `fullref` | MS-SSIM, FSIM, VIFp, GMSD, HaarPSI | — (numpy/scipy) |
| `ct` | HU-MAE, HU-Bias, ArtifactIndex, NoiseSDRatio, NPS-fav, LFErrorFrac, EPI, PrattFOM, SharpnessRatio | — |
| `spatial` | RingMAE, TissueMAE, BandMAE-{near,mid,far}, LocalSSIM, GradRMSE, GradCosine, StreakIndex | metal mask |

---

## Why more than PSNR and SSIM

Two facts about this benchmark motivate everything below.

**SSIM has saturated.** The published MAR table separates the top two methods
by 0.0018 SSIM at a level of 0.995. At that point the metric has almost no
dynamic range left, and what range it has is spent on background: a 416x416
abdominal slice is mostly air and uniform soft tissue, none of which any method
gets wrong. The number is real, but it is not measuring the part of the image
anyone would look at.

**Every core metric rewards over-smoothing.** A restoration that erases the
artifact *and* the underlying texture improves PSNR, improves RMSE, and usually
improves SSIM. This is not hypothetical: deep CT denoisers have been measured
beating low-dose input by 2-4 dB PSNR while scoring *worse* on a Laguerre-Gauss
channelised Hotelling observer, i.e. while making lesions harder to detect.
LPIPS does not fix it — in a task-based sparse-view study LPIPS predicted the
wrong ranking for diagnostic accuracy too.

So the additions are chosen along two axes: metrics with *measured* agreement
with radiologist judgement, and metrics that measure CT physics the
natural-image family ignores.

A quick demonstration, from `tests/unit/test_metrics_extended.py`. Three
degradations of the same slice, scaled to identical RMSE — a residual streak,
isotropic grain, and over-smoothing — land within 1 dB of each other in PSNR.
`StreakIndex` ranks the streak highest; `SharpnessRatio` puts the blur below
0.95 and the grain above 1.0. The core metrics cannot separate them at all.

---

## `fullref` — perceptual full-reference metrics

Selected because independent studies scored them against **radiologist**
judgements of reconstructed medical images, rather than against natural-image
opinion scores.

| Metric | Direction | What it adds |
| --- | --- | --- |
| MS-SSIM | higher | SSIM across five octaves. A residual streak is low-frequency; single-scale SSIM with an 11-pixel window is nearly blind to it. |
| FSIM | higher | Phase congruency (contrast-invariant, so it tracks whether a structure *is there*) times gradient magnitude (how sharply it is rendered). |
| VIFp | higher | An information *ratio*, so it does not saturate near a good reconstruction, and it penalises over-smoothing directly. |
| GMSD | lower | The standard *deviation* of the gradient-similarity map, not its mean — so it responds to localised damage that a mean absorbs. |
| HaarPSI | higher | Weights each pixel by wavelet response, so flat background contributes little. |

Evidence: Mason et al. (IEEE TMI, 2020) found VIF and FSIM best correlated with
expert scores of reconstructed MR images; Kastryulin et al. (Medical Image
Analysis, 2023) collected 14,700 ratings from seven radiologists and found
DISTS, HaarPSI and VSI reliable across noise, contrast and artifact criteria
where PSNR and SSIM were not. Recent low-dose CT diffusion papers report FSIM
and VIF alongside PSNR/SSIM/RMSE for the same reason.

All five are pure numpy/scipy, so `mareval.metrics` still imports without
torch. MS-SSIM reduces its level count on images too small for five scales and
reports the count used; **runs at different level counts are not comparable.**

## `perceptual` — deep metrics

LPIPS was already here. DISTS is added because it is not a duplicate: LPIPS
compares deep features position by position, so a texture that is statistically
right but spatially resampled reads as an error, while DISTS adds a texture
term matching feature statistics. For CT that is the difference between "the
parenchyma has plausible grain" and "each noise speck landed in the same
place". DISTS needs `piq`; enable with `--dists`.

## `ct` — CT physics

| Metric | Direction | What it catches |
| --- | --- | --- |
| HU-MAE | lower | Magnitude of CT-number error. |
| HU-Bias | lower (folded from signed) | A *systematic* shift. A method rendering soft tissue 15 HU too dense barely moves PSNR; 15 HU is the difference between a normal and a fatty liver. |
| ArtifactIndex | lower | Excess standard deviation in tissue that should be uniform — the standard MAR endpoint. Not gameable by blurring: blurring pushes variance *below* the target's and the absolute value sends AI back up. |
| NoiseSDRatio | lower (folded, **1.0 ideal**) | Below 1 the output is smoother than the truth, above 1 noisier. Both are errors. |
| NPS-fav | lower | Mean radial frequency of the *error* power spectrum. Low means broad shading and streak; high means fine grain. |
| LFErrorFrac | lower | Share of error power below 0.15 cyc/px — a direct read on surviving streak. |
| EPI | higher | Correlation of high-pass images: is the *same* detail present, not merely some detail. |
| PrattFOM | higher | Penalises edges that are *displaced*, not just missing — the "plausible but wrong anatomy" failure. |
| SharpnessRatio | lower (folded, **1.0 ideal**) | Gradient-energy ratio. The cheapest over-smoothing detector here. |

`NoiseSDRatio`, `SharpnessRatio` and `HU-Bias` are two-sided. The reported
column is folded (`|1 - ratio|`, `|bias|`) so "lower is better" holds for
ranking; the signed value survives in `per_image.csv` under a `_raw` suffix.

Noise statistics are measured as the **median local variance** over small
windows inside an auto-selected flat region, not as one variance over the whole
region. The flat mask is a union of disjoint patches at different tissue
levels, so a global variance would be dominated by the differences *between*
patches rather than by the noise inside them. The region is always derived from
the **target**, never a prediction — otherwise an over-smoothed output would
nominate its own flattened regions and score itself favourably.

### Hounsfield units

`eval.hu.mode` defaults to `identity`, which reports in the stored unit and is
the only setting correct without knowing how the dataset was scaled. Metric
names gain a `[HU]` suffix **only** once a real scale is configured:

```yaml
eval:
  hu: {mode: mu_water, scale: 0.002, mu_water: 0.192}   # attenuation domain
  hu: {mode: linear, slope: 1000.0, intercept: -1000.0} # DICOM rescale
```

Guessing this silently produces authoritative-looking numbers in the wrong
unit, which is why it is explicit and why the suffix records the choice.

## `spatial` — where the error is

A metal artifact is not spatially uniform: severe within a centimetre of the
implant, decaying outward, with streaks crossing the field. A global mean over
416x416 averages the hard part into 170,000 easy pixels.

| Metric | Direction | Region |
| --- | --- | --- |
| RingMAE | lower | Annulus 1-15 px outside the implant — where dark bands and rim artifact sit. |
| TissueMAE | lower | Everything that is not metal. |
| BandMAE-near/mid/far | lower | 0-10, 10-30, 30+ px. The *shape* of the decay is the diagnosis: steep means localised residual, flat means the correction was smeared across the slice. |
| LocalSSIM | higher | The same 11-pixel Gaussian SSIM estimator, averaged only within 40 px of the metal. This is the single change that un-saturates SSIM here. |
| GradRMSE | lower | Edge strength near the metal. |
| GradCosine | higher | Edge *direction*, magnitude-invariant. A streak crossing a vessel rotates the local gradient without changing its strength. |
| StreakIndex | lower | Angular concentration of the residual's Fourier power. Streaks are oriented; noise is not. The one metric that tells surviving streak from equal-power grain. |

Without a metal mask every spatial metric returns **NaN**, not a default. The
aggregator counts NaNs separately, so a run without masks is visible in the
output instead of quietly wrong. `scripts/rescore.py` picks up masks from
`<root>/<Group>/mask/*.png` if `evaluate_syn.py` saved them.

---

## Paired statistics: `scripts/compare_paired.py`

More endpoints make a paper *easier* to overclaim on, not harder — thirteen
endpoints give thirteen chances for one to come out ahead. This script is the
other half.

```bash
python scripts/compare_paired.py results/method results/baseline \
    --cluster case_id --cluster patient --replicates 10000
```

It pairs two `per_image.csv` files by `sample_id` and reports, per endpoint: the
paired mean difference, win rate, bootstrap CI at each cluster level, a
Wilcoxon p-value adjusted for multiplicity, and the all-endpoints gate. Exit
code is 0 if the gate passes and 1 if not, so it works in CI.

**Pairing** removes between-slice variance, which is enormous on this benchmark
(easy abdomen versus a hip full of hardware) and identical for both methods.

**Clustering** matters because SynDeepLesion is `200 slices x 10 masks` drawn
from 12 patients. Those 2,000 cases are not 2,000 independent observations.
Resampling cases independently understates the standard error; the bootstrap
here resamples whole clusters. A claim that holds at `case_id` but not at
`patient` is a claim about masks, not about patients, and the two are labelled
separately so that cannot be blurred. The test suite pins a synthetic case
where the naive interval excludes zero and the patient-clustered one does not.

**Multiplicity**: with thirteen endpoints at 5%, the chance at least one
favours a method by luck is about half. Benjamini-Hochberg controls the false
discovery rate; `promotion_gate` implements the stricter
every-endpoint-must-pass rule, and names exactly which bound blocked it.

---

## `test_mode`: what counts as the image

**`no_metal` (default, and the paper's headline setting).** The metal region
is zeroed in both prediction and ground truth before scoring. The metal itself
is not something the network is asked to restore, so including it inflates
every method's numbers by the same uninformative amount.

**`has_metal`.** The full image is scored.

```bash
python scripts/evaluate_syn.py -m marmamba --data-root ... --test-mode has_metal
```

The two are not comparable with each other. `has_metal` numbers are
systematically higher because the metal region is identical in both images.

A subtlety worth knowing: the masks are stored at 512x512 and bilinearly
resized to 416x416, so boundary pixels come out fractional. The exclusion test
is `mask == 1`, which means **only fully-enclosed metal is excluded** and the
soft rim is scored like any other pixel. That is upstream behaviour and it is
preserved deliberately; a test pins it so a future switch to nearest-neighbour
resizing cannot silently move the numbers.

The `spatial` family treats the rim differently — anything above zero counts as
metal for *distance* purposes, because otherwise the highest-error pixels land
in the wrong band.

## `metric_source`: what the metrics see

**`png` (default).** Predictions and targets are written to 8-bit PNGs and read
back with `cv2.imread(..., IMREAD_COLOR)` before scoring, exactly as upstream
does. This quantises the float output to 256 levels and replicates the single
grey channel into BGR, after which `test_y_channel=True` converts back to luma.

It is lossy. It is also what produced the published numbers, so it is the
default and the only setting you should use when comparing against the paper.

**`tensor`.** Scores the float tensors directly, with no quantisation and no
luma conversion. Cleaner, and typically differs by a few tenths of a dB.

```bash
python scripts/evaluate_syn.py -m marmamba --set eval.metric_source=tensor
```

**Never mix the two in one comparison.** A model scored with `tensor` will
look different from one scored with `png` for reasons that have nothing to do
with the model. Every family above sees whichever representation this selects,
so the whole row is internally consistent.

## Aggregation

Per-image records are written to `per_image.csv`; `summary.json` carries mean ±
std per metal-size group plus an `All` row, and records which metric families
were computed.

Non-finite values are excluded rather than propagated. A prediction identical
to its target gives infinite PSNR, and a single such image would otherwise make
the whole group's mean infinite. The count of dropped values is reported
alongside, so the exclusion is visible. The same mechanism absorbs a metric
that could not be computed on a given image — a crop too small for HaarPSI,
say — which is reported as NaN rather than aborting the run.

Because per-image records are kept, a group can be re-cut without re-running
inference:

```bash
python scripts/rescore.py results/<run> --lpips                    # add LPIPS
python scripts/rescore.py results/<run> --metrics fullref ct spatial
```

## Latency

**This repository's latency numbers are larger than upstream's, and that is
the point.**

Upstream brackets `model(input)` with `time.time()` and no synchronisation.
CUDA launches are asynchronous, so what that measures is how long it took to
*enqueue* the kernels — not to run them. Here every timed region is wrapped in
`torch.cuda.synchronize()`, and warm-up iterations run first, because the first
forward pass on a GPU also pays for cuDNN autotuning and lazy kernel loading.

The first measured image is additionally dropped from the summary, since it
still absorbs some one-off cost even after warm-up.

Because of this, do not compare a latency from this repo against the paper's
Table directly. Compare models measured the same way:

```bash
python scripts/profile_models.py --no-weights
```

That reports parameters, MACs, latency and peak memory for all four backbones
under identical conditions. MACs, latency and memory depend only on the
architecture, not the weight values, which is why `--no-weights` is valid and
lets the three backbones without released checkpoints still be compared.

`thop` counts MACs, not FLOPs; the two differ by a factor of two and are often
conflated. Both are reported.

## What is deliberately not implemented

**NQM** appears alongside FSIM and VIF in some low-dose CT papers. It is not
here because the published ports disagree on the contrast-sensitivity
decomposition, so a number computed here would not be comparable with a number
quoted from another paper — which is the only reason to report it. FSIM and VIF
cover the same ground with better-attested radiologist agreement.

**Task-based detectability** (channelised Hotelling observer, `d'`, LCD/AUC) is
the strongest available evidence that a restoration preserves diagnostic
content, and it is what would settle the over-smoothing question outright. It
needs repeated scans of a signal-present/signal-absent phantom, which
SynDeepLesion does not contain — the metrics in `ct` are the best proxies
available from paired patient data, not a substitute. If a phantom acquisition
becomes available this is the first thing to add.

**No-reference metrics** (BRISQUE, NIQE) are omitted because ground truth
exists here; they are for CLINIC-metal, which has none, and where the current
protocol is qualitative figures only.

## Reproducibility checklist

- [ ] `eval.metrics` — `[core]` for the published protocol; record it either way
- [ ] `eval.test_mode` — `no_metal` for the headline table
- [ ] `eval.metric_source` — `png` for comparability
- [ ] `eval.hu.mode` — `identity` unless a real scale is known; a `[HU]` suffix
      in the output means one was configured
- [ ] `data.size` — 416, the resolution the checkpoints were trained at
- [ ] MS-SSIM level count, if scoring anything smaller than 176 px
- [ ] `seed` — 19 upstream; evaluation is deterministic given a checkpoint, but
      LPIPS and cuDNN algorithm selection are not bit-identical without
      `--set deterministic=true`
- [ ] bootstrap `--seed` and `--replicates`, for any reported interval
- [ ] the checkpoint path and its size, both recorded in `summary.json`
- [ ] whether LPIPS was on: a run with `--no-lpips` has no LPIPS column, not a
      zero
