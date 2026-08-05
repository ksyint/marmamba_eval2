# mareval

**Evaluation-only toolkit for the MARMamba CT metal-artifact-reduction models.**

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
| `scripts/evaluate_syn.py` | SynDeepLesion — PSNR / SSIM / RMSE / LPIPS per metal size |
| `scripts/evaluate_clinic.py` | CLINIC-metal — qualitative figures (no ground truth exists) |
| `scripts/profile_models.py` | parameters, MACs, latency, peak memory |
| `scripts/compare_models.py` | cross-run comparison table |
| `scripts/rescore.py` | re-score saved images without re-running the model |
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
pytest tests -q      # 123 tests, ~3 s, no GPU / torch / dataset required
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
| Config composition, validation, CLI parsing | tested |
| Checkpoint discovery, `module.` stripping, payload unwrapping | tested, including against the real shipped checkpoint |
| **Model forward passes, GPU inference, LPIPS, MACs** | **not executed** — no GPU, torch or `mamba_ssm` in the authoring environment |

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

---
---

# Appendix A — Added metrics, with their definitions

*Everything below is an extension. Nothing above this line has been changed:
the default evaluation output is still PSNR, SSIM and RMSE, and a test pins
that `score_pair()` with no `metrics=` argument returns exactly those three.
The families here are opt-in and can only append columns.*

```bash
python scripts/evaluate_syn.py -m marmamba --data-root ... --metrics core fullref ct spatial
python scripts/compare_paired.py results/mine results/theirs --cluster case_id --cluster patient
```

## A.0 Why these were added

Two properties of this benchmark drive the whole selection.

**SSIM has saturated.** The MARMamba table separates the top two methods by
0.0018 SSIM at a level of 0.995. A 416×416 abdominal slice is mostly air and
uniform soft tissue that no method gets wrong, so the statistic is dominated by
pixels nobody would read.

**Every core metric rewards over-smoothing.** A restoration that erases the
artifact *and* the texture underneath improves PSNR, improves RMSE, and usually
improves SSIM. This is measured, not hypothetical: deep CT denoisers have been
reported gaining 2–4 dB PSNR over low-dose input while scoring *worse* on a
Laguerre–Gauss channelised Hotelling observer. LPIPS does not repair it either —
in a task-based sparse-view study it predicted the wrong ranking for diagnostic
accuracy.

So the additions run along two axes: metrics with *measured* agreement with
radiologist judgement, and metrics that quantify CT physics the natural-image
family ignores.

### Notation

| Symbol | Meaning |
| --- | --- |
| $x$ | reference (ground-truth) image, single channel |
| $\hat{x}$ | prediction |
| $M$ | binary metal mask |
| $\Omega$ | evaluation region (body, or a distance band) |
| $L$ | dynamic range, 255 on the scoring scale |
| $u_w$ | normalised $w\times w$ box kernel |
| $\nabla$ | spatial gradient, $\nabla f=(\partial_x f,\partial_y f)$ |
| $\gamma$ | Hounsfield gain (§A.2) |
| $\mathbb{1}[\cdot]$ | indicator |

Everything is computed on whatever representation `eval.metric_source`
selects, so an entire table row describes the same pixels.

---

## A.1 `fullref` — perceptual full-reference metrics

`mareval/metrics/fullref.py`. Pure numpy/scipy, so the metric layer still
imports without torch.

Local statistics use an $11\times11$ Gaussian window $G$ with $\sigma=1.5$,
evaluated only where it is fully supported:

$$\mu_f = G * f,\qquad \sigma_f^2 = G*f^2 - \mu_f^2,\qquad \sigma_{fg}=G*(fg)-\mu_f\mu_g$$

### MS-SSIM — `calculate_ms_ssim`

Wang, Simoncelli & Bovik, Asilomar 2003. Split SSIM into luminance and
contrast–structure,

$$l=\frac{2\mu_{\hat x}\mu_x+C_1}{\mu_{\hat x}^2+\mu_x^2+C_1},
\qquad
cs=\frac{2\sigma_{\hat x x}+C_2}{\sigma_{\hat x}^2+\sigma_x^2+C_2},$$

with $C_1=(0.01L)^2$, $C_2=(0.03L)^2$, and evaluate across $J$ octaves, each
scale obtained by $2\times2$ box filtering then decimation:

$$\mathrm{MSSSIM}=\bar l_J^{\,\beta_J}\prod_{j=1}^{J}\overline{cs}_j^{\,\beta_j},
\qquad \beta=(0.0448,\,0.2856,\,0.3001,\,0.2363,\,0.1333)$$

*Why:* a residual streak is a low-frequency structure. Single-scale SSIM with an
11-pixel window is nearly blind to it; five octaves are not. On an image too
small for five scales, $J$ is reduced and reported by `ms_ssim_levels` —
**runs with different $J$ are not comparable.**

### FSIM — `calculate_fsim`

Zhang et al., IEEE TIP 2011. Phase congruency $PC$ (Kovesi's PC2 moment form
over 4 log-Gabor scales × 4 orientations) and Scharr gradient magnitude $G$:

$$S_{PC}=\frac{2\,PC_{\hat x}PC_x+T_1}{PC_{\hat x}^2+PC_x^2+T_1},
\qquad
S_{G}=\frac{2\,G_{\hat x}G_x+T_2}{G_{\hat x}^2+G_x^2+T_2}$$

$$\mathrm{FSIM}=\frac{\sum_{u} S_{PC}(u)\,S_G(u)\,PC_m(u)}{\sum_{u}PC_m(u)},
\qquad PC_m=\max(PC_{\hat x},PC_x)$$

with $T_1=0.85$, $T_2=160$.

*Why:* phase congruency is contrast-invariant, so it tracks whether a structure
*is there* rather than how strongly it is drawn — a method is not rewarded
merely for steepening an edge. Mason et al. (IEEE TMI 2020) found FSIM and VIF
best correlated with radiologist scores of reconstructed images.

### VIFp — `calculate_vif`

Sheikh & Bovik, IEEE TIP 2006, pixel-domain multiscale form. Per subband,
$g=\sigma_{x\hat x}/\sigma_x^2$ and $\sigma_v^2=\sigma_{\hat x}^2-g\,\sigma_{x\hat x}$:

$$\mathrm{VIF}=\frac{\sum_j\sum_{u}\log_{10}\!\left(1+\dfrac{g^2\sigma_x^2}{\sigma_v^2+\sigma_n^2}\right)}
{\sum_j\sum_{u}\log_{10}\!\left(1+\dfrac{\sigma_x^2}{\sigma_n^2}\right)},\qquad \sigma_n^2=2$$

*Why:* it is a **ratio of mutual informations**, so it does not compress near a
good reconstruction the way SSIM does, and erasing texture costs information
even when RMSE improves. A test pins that VIF penalises blur more than
RMSE-matched noise.

### GMSD — `calculate_gmsd`

Xue et al., IEEE TIP 2014. With Prewitt gradient magnitudes $g_{\hat x},g_x$ on
the $2\times$-decimated image,

$$\mathrm{GMS}(u)=\frac{2g_{\hat x}(u)g_x(u)+T}{g_{\hat x}(u)^2+g_x(u)^2+T},
\qquad
\mathrm{GMSD}=\sqrt{\frac1N\sum_u\big(\mathrm{GMS}(u)-\overline{\mathrm{GMS}}\big)^2}$$

with $T=170$. Lower is better.

*Why:* the reported value is the **standard deviation**, not the mean. A MAR
method can be excellent across the whole abdomen and fail in the centimetre
beside the implant; a mean absorbs that, a deviation reports it.

### HaarPSI — `calculate_haarpsi`

Reisenhofer et al., Signal Processing: Image Communication 2018. With $g^{(k)}$
the $k$-th scale 2D Haar response in each orientation $o\in\{h,v\}$,

$$\mathrm{HS}_o=\frac12\sum_{k=1}^{2}\frac{2|g^{(k)}_{\hat x,o}||g^{(k)}_{x,o}|+C}{|g^{(k)}_{\hat x,o}|^2+|g^{(k)}_{x,o}|^2+C},
\qquad
W_o=\max\big(|g^{(3)}_{\hat x,o}|,|g^{(3)}_{x,o}|\big)$$

$$\mathrm{HaarPSI}=\left(\sigma_\alpha^{-1}\!\left(\frac{\sum_{o,u}\sigma_\alpha(\mathrm{HS}_o)\,W_o}{\sum_{o,u}W_o}\right)\right)^{2},
\qquad \sigma_\alpha(t)=\frac{1}{1+e^{-\alpha t}}$$

with $C=30$, $\alpha=4.2$.

*Why:* the weight $W$ is a wavelet response, so flat background contributes
almost nothing — the opposite of SSIM's behaviour on these mostly-empty slices.
It was among the metrics that stayed correlated with radiologist ratings in
Kastryulin et al. (Medical Image Analysis 2023, 14,700 expert ratings).

### DISTS — `mareval/metrics/deep.py`

Ding et al., IEEE TPAMI 2022, via `piq`. Not a duplicate of LPIPS: LPIPS
compares deep features position by position, so a texture that is
statistically right but spatially resampled reads as error, whereas DISTS adds
a term matching **global feature statistics**. For CT that is the difference
between "the parenchyma has plausible grain" and "every noise speck landed in
the same place".

---

## A.2 `ct` — CT physics

`mareval/metrics/ct.py`.

### Hounsfield transform — `HUTransform`

Error metrics are affine-equivariant, so only the **gain** matters and the
intercept cancels:

$$\gamma=\begin{cases}
1 & \texttt{identity}\ \text{(default)}\\
\text{slope} & \texttt{linear}\\
1000\cdot\text{scale}/\mu_{\mathrm{water}} & \texttt{mu\_water}
\end{cases}$$

The default is deliberately the identity. Guessing a dataset's attenuation
scaling produces authoritative-looking numbers in the wrong unit, so a `[HU]`
suffix appears on a metric name **only** once a real scale is configured.

### HU accuracy — `calculate_hu_error`

$$\mathrm{HU\text{-}MAE}=\frac{\gamma}{|\Omega|}\sum_{u\in\Omega}\big|\hat x(u)-x(u)\big|,
\qquad
\mathrm{HU\text{-}Bias}=\left|\frac{\gamma}{|\Omega|}\sum_{u\in\Omega}\big(\hat x(u)-x(u)\big)\right|$$

*Why both:* a method rendering all soft tissue 15 HU too dense has bias $+15$
and can still show a smaller MAE than a method whose errors are large but
centred. Only the first is a systematic CT-number inaccuracy. PSNR reports
neither; a test pins that a pure $+12$ offset and RMSE-matched symmetric noise
give PSNR within 1.5 dB while HU-Bias separates them by an order of magnitude.

### ROI noise statistics — `local_variance`, `_roi_variance`

$$v_w[f](u)=\big(u_w*f^2\big)(u)-\big((u_w*f)(u)\big)^2,
\qquad
V(f;\Omega)=\operatorname*{median}_{u\in\Omega} v_w[f](u)$$

*Why a median of local variances, not one global variance:* the homogeneous
mask $\Omega_{\text{flat}}$ is a union of disjoint flat patches at *different*
tissue levels, so a single variance over it is dominated by the differences
**between** patches rather than the noise **inside** them. This was a real bug
during development — the first implementation reported a noise SD ratio of 0.99
for a Gaussian-blurred image whose true ratio is 0.11.

$\Omega_{\text{flat}}$ is the flattest 40% of in-body pixels by local standard
deviation, eroded by one step, and is derived **from the target only** —
otherwise an over-smoothed prediction would nominate its own flattened regions
and score itself favourably.

### Artifact index — `calculate_artifact_index`

$$\mathrm{AI}=\gamma\sqrt{\big|\,V(\hat x;\Omega_{\text{flat}})-V(x;\Omega_{\text{flat}})\,\big|}$$

The standard MAR endpoint. The absolute value is what makes it
non-gameable: blurring pushes the prediction variance *below* the target's, and
$|\cdot|$ sends AI back up rather than to zero.

### Noise SD ratio — `calculate_noise_sd_ratio`

$$\rho_n=\sqrt{\frac{V(\hat x;\Omega_{\text{flat}})}{V(x;\Omega_{\text{flat}})}},
\qquad \text{reported as } |1-\rho_n|$$

Two-sided, and that is the point: $\rho_n<1$ is over-smoothing, $\rho_n>1$ is
residual artifact or injected noise, and both are errors. The folded value is
what the tables rank; the raw $\rho_n$ survives in `per_image.csv` as
`NoiseSDRatio_raw`.

### Noise power spectrum — `calculate_nps_profile`, `calculate_noise_frequency`

Let $e=(\hat x-x)\cdot\mathbb{1}_\Omega$, mean-subtracted inside $\Omega$, and
$w$ a separable Hann window. With $P(f_x,f_y)=|\mathcal{F}\{e\,w\}|^2/(MN)$ and
$\bar P(f)$ its radial average over annuli in $f=\sqrt{f_x^2+f_y^2}$:

$$f_{\mathrm{av}}=\frac{\sum_f f\,\bar P(f)}{\sum_f \bar P(f)},
\qquad
\mathrm{LFErrorFrac}=\frac{\sum_{f\le f_c}\bar P(f)}{\sum_f \bar P(f)},\quad f_c=0.15\ \text{cyc/px}$$

*Why:* two methods with identical RMSE can leave completely different errors —
fine grain, or broad shading and streak across the abdomen. The second is much
worse to read, and no pixel-wise metric distinguishes them. A test pins
$f_{\mathrm{av}}^{\text{shading}}<f_{\mathrm{av}}^{\text{grain}}$ and
$\mathrm{LFErrorFrac}^{\text{shading}}>\mathrm{LFErrorFrac}^{\text{grain}}$.

### Edge preservation — `calculate_edge_preservation`

Pearson correlation of Laplacian high-pass images over $\Omega$:

$$\mathrm{EPI}=\frac{\sum_{u\in\Omega}\big(\Delta\hat x-\overline{\Delta\hat x}\big)\big(\Delta x-\overline{\Delta x}\big)}
{\sqrt{\sum\big(\Delta\hat x-\overline{\Delta\hat x}\big)^2\sum\big(\Delta x-\overline{\Delta x}\big)^2}}$$

Asks whether the **same** detail is present, not merely whether some detail is.

### Pratt's figure of merit — `calculate_pratt_fom`

With edge sets $E_{\hat x},E_x$ thresholded at the 95th percentile of each
image's own gradient magnitude, and $d_i$ the distance from the $i$-th detected
edge pixel to the nearest reference edge:

$$\mathrm{FOM}=\frac{1}{\max(|E_{\hat x}|,|E_x|)}\sum_{i=1}^{|E_{\hat x}|}\frac{1}{1+\alpha d_i^2},\qquad \alpha=\tfrac19$$

*Why:* it penalises edges that are **displaced**, not only missing. That
separates the two ways MAR fails near an implant — erasing a bone cortex, and
shifting it. Both look similar in RMSE; only the second leaves the anatomy
plausible but wrong, which is the more dangerous failure.

### Sharpness ratio — `calculate_sharpness_ratio`

$$\rho_s=\frac{\sqrt{\langle\|\nabla\hat x\|^2\rangle_\Omega}}{\sqrt{\langle\|\nabla x\|^2\rangle_\Omega}},
\qquad \text{reported as } |1-\rho_s|$$

The cheapest over-smoothing detector here, two-sided like $\rho_n$. A denoiser
tuned for PSNR reliably lands below 1.

---

## A.3 `spatial` — where the error is

`mareval/metrics/spatial.py`. Let $d(u)=\mathrm{dist}(u,M)$ be the Euclidean
distance transform to the metal, and $\mathrm{MAE}(\Omega)=\frac{1}{|\Omega|}\sum_{u\in\Omega}|\hat x(u)-x(u)|$.

| Metric | Definition |
| --- | --- |
| RingMAE | $\mathrm{MAE}\big(\{1\le d\le 15\}\big)$ |
| TissueMAE | $\mathrm{MAE}\big(\complement\,\mathrm{dilate}_2(M)\big)$ |
| BandMAE-$k$ | $\mathrm{MAE}\big(\{b_{k-1}<d\le b_k\}\setminus M\big)$, $b=(0,10,30,\infty)$ |
| LocalSSIM | $\displaystyle\frac{\sum_{u\in\{d\le40\}\setminus M} S(u)}{|\{d\le40\}\setminus M|}$, $S$ the SSIM map |
| GradRMSE | $\sqrt{\big\langle(\|\nabla\hat x\|-\|\nabla x\|)^2\big\rangle_\Omega}$ |
| GradCosine | $\displaystyle\frac{\sum_\Omega\|\nabla x\|\cdot\frac{\langle\nabla\hat x,\nabla x\rangle}{\|\nabla\hat x\|\|\nabla x\|+\varepsilon}}{\sum_\Omega\|\nabla x\|}$ |

*Why:* a global mean over $416\times416$ averages the hard centimetre around
the implant into 170,000 easy background pixels. **LocalSSIM uses the identical
11-pixel Gaussian estimator as the vendored `calculate_ssim`** — the only
change is the averaging region, and that single change is what un-saturates
SSIM here.

**GradCosine** measures direction, not magnitude, so it is invariant to
contrast: a streak crossing a vessel rotates the local gradient without
necessarily changing its strength, and GradRMSE would miss that.

**BandMAE is reported as a profile because the shape of the decay is the
diagnosis.** Steeply decaying means localised residual artifact; flat means the
correction was smeared across the whole slice, which is what a global metric
cannot see.

### Streak index — `calculate_streak_index`

Metal streaks are *oriented*; residual noise is not. Take the error inside
$\{d\le120\}\setminus M$, window it, and bin its Fourier power by orientation
$\theta=\angle(f_x,f_y)\bmod\pi$ into $B=180$ bins, discarding $|f|\le0.02$
(that band carries shading, not streak):

$$h_b=\!\!\sum_{\substack{(f_x,f_y)\in b\\ |f|>0.02}}\!\!P(f_x,f_y),
\qquad p_b=\frac{h_b}{\sum_{b'}h_{b'}},
\qquad
\mathrm{StreakIndex}=\frac{\operatorname{std}(p)}{1/B}=B\operatorname{std}(p)$$

Zero for perfectly isotropic error, growing as power concentrates into a few
directions. This is the one metric here that tells mild residual streak from
equal-power grain — and the streak is the one that mimics anatomy.

### The test that justifies the whole appendix

`tests/unit/test_metrics_extended.py::test_equal_rmse_failure_modes_are_separated_by_the_new_families`
builds three degradations of one slice scaled to **identical RMSE** — a
residual streak, isotropic grain, and over-smoothing — and asserts that their
PSNRs fall within 1 dB of each other while `StreakIndex` ranks the streak
highest and `SharpnessRatio` puts the blur below 0.95 and the grain above 1.0.
Measured values on the test phantom:

| | PSNR | StreakIndex | SharpnessRatio (raw) | LFErrorFrac |
| --- | ---: | ---: | ---: | ---: |
| residual streak | 38.68 | **1.17** | 1.00 | 1.00 |
| isotropic grain | 38.52 | 0.29 | 1.15 | 0.30 |
| over-smoothing | 38.51 | 0.40 | **0.45** | 0.89 |

The core metrics cannot rank these. That is the argument.

---

## A.4 `stats` — turning endpoints into a claim

`mareval/metrics/stats.py`, `scripts/compare_paired.py`. **More endpoints make
overclaiming easier, not harder**: with 13 endpoints at $\alpha=0.05$, the
chance at least one favours a method by luck alone is about one half.

### Paired difference

$$\delta_i=\begin{cases}a_i-b_i & \text{metric better high}\\ b_i-a_i & \text{metric better low}\end{cases}$$

oriented so positive always favours the method under test. Pairs are matched by
`sample_id`, never by position — two runs that skipped different images produce
equal-length lists that are silently misaligned, and a misaligned paired test
is worse than no test. Non-finite pairs are dropped (an identical prediction
gives $\mathrm{PSNR}=\infty$).

### Cluster bootstrap — `bootstrap_ci`

SynDeepLesion is $200\ \text{slices}\times10\ \text{masks}$ from 12 patients.
Those 2,000 cases are **not** 2,000 independent observations. Resampling
clusters $g$ with replacement, the replicate mean is a ratio of sums, because
clusters differ in size:

$$\bar\delta^{(r)}=\frac{\sum_{g\in S_r}\sum_{i\in g}\delta_i}{\sum_{g\in S_r} n_g},
\qquad
\mathrm{CI}_{95}=\Big[Q_{2.5}\big(\bar\delta^{(r)}\big),\,Q_{97.5}\big(\bar\delta^{(r)}\big)\Big]$$

Reported at both the slice and the patient level. A claim that holds at
`case_id` but not at `patient` is a claim about masks, not about patients.
`test_a_patient_correlated_effect_can_fail_at_the_patient_level_only` pins a
case where the naive interval excludes zero and the patient-clustered one does
not — the exact overclaim two-level analysis exists to catch.

### Benjamini–Hochberg — `benjamini_hochberg`

$$\tilde p_{(k)}=\min_{j\ge k}\min\!\left(1,\ \frac{m}{j}\,p_{(j)}\right)$$

### Promotion gate — `promotion_gate`

$$\text{PASS}\iff \bigcap_{e\in\mathcal{E}}\ \bigcap_{\ell\in\mathcal{L}}\ \big\{\,L_{e,\ell}>0\,\big\}$$

Every endpoint, at every cluster level. Deliberately harsh — one endpoint
drifting the wrong way fails the whole gate — and that is what makes passing it
informative. The script exits non-zero on failure and names which bound blocked
it, so it works in CI.

---

## A.5 Deliberately not implemented

**NQM** appears beside FSIM and VIF in some low-dose CT papers. It is omitted
because published ports disagree on the contrast-sensitivity decomposition, so
a number computed here would not be comparable with a number quoted from
another paper — which is the only reason to report it.

**Task-based detectability** (channelised Hotelling observer, $d'$, LCD/AUC) is
the strongest available evidence that a restoration preserves diagnostic
content, and it is what would settle the over-smoothing question outright. It
needs repeated scans of a signal-present/signal-absent phantom, which
SynDeepLesion does not contain. The `ct` family are the best proxies available
from paired patient data, **not a substitute**. If a phantom acquisition
becomes available, this is the first thing to add.

**No-reference metrics** (BRISQUE, NIQE) belong to CLINIC-metal, which has no
ground truth and is currently qualitative-only.

---
---

# Appendix B — Review of the UNISFM manuscript (equations and arithmetic)

*A referee-style reading of* "UNISFM: A Unified Sinogram Foundation Model for
Sparse-View, Low-Dose, and Metal-Affected CT", *restricted to what can be
checked from the equations and the reported tables. Every number below is
recomputed by* `tools/review/check_paper_arithmetic.py`; *run it to reproduce
the whole appendix.*

Scope and its limits: this checks internal consistency, algebra, and whether
the stated properties follow from the stated definitions. It cannot check
whether the experiments were run as described, and it has no access to the
data, the checkpoints or the code.

```bash
python tools/review/check_paper_arithmetic.py
```

## B.0 Summary

The mathematical core is **sound**. The constructive non-regression argument is
genuine — an exact algebraic identity rather than an empirical observation —
and the compiler's restricted normal equation is correctly derived, including a
subtlety the manuscript does not comment on but gets right. Three things are
worth raising: the smoothness claim for the MAR gate is much weaker than the
figure suggests, one aggregation appears inconsistent between two columns of
Table IV, and the SSIM results are reported in the framing that makes them look
*least* impressive.

| | Finding |
| --- | --- |
| §B.1 | $H(t)$, Eq. (1), Eq. (4), Neumann iterate: all verified correct |
| §B.2 | Eq. (2)'s gate is $C^1$ but has $H''(0)=6\times10^4$ — effectively a switch, undercutting "continuous physics conditioning" |
| §B.3 | The double projection in the sparse endpoint is algebraically redundant |
| §B.4 | $w_{\mathrm{SP}}$ and $w_{\mathrm{LD}}$ are never written down; the claim "checked directly in the graph" is not reproducible from the text |
| §B.5 | Table IV MAR: PSNR and RMSE columns appear to be aggregated differently (0.271 dB discrepancy) |
| §B.6 | Category balancing changes the headline margin by 0.025 dB, not the "cannot be dominated" the text implies |
| §B.7 | Reporting $1-\mathrm{SSIM}$ would strengthen the MAR claim from "+0.0018" to "35% fewer structural errors" |
| §B.8 | The all-endpoints rule is an intersection–union test and needs **no** multiplicity correction — a point in the paper's favour it does not make |

---

## B.1 What checks out

### The smoothstep

$H(t)=\bar t^2(3-2\bar t)$ with $\bar t=\min(1,\max(0,t))$. Then
$H'(t)=6\bar t(1-\bar t)$, so

$$H(0)=0,\quad H(1)=1,\quad H'(0)=H'(1)=0$$

as claimed in §IV-A. Correct.

### Eq. (1) and the non-regression identity

With $w_j(p_k)=\mathbb{1}[j=k]$ and $\nabla_p w_j(p_k)=0$, attaching a new
endpoint $\Delta_r$ whose gate vanishes on an already-validated face gives

$$F_{\text{new}}(y,p_k)-F_{\text{old}}(y,p_k)=w_r(p_k)\Delta_r(y)=0$$

for every $y$. **This is the paper's strongest contribution and the argument is
valid.** It is worth being precise about why the *first-order* claim also
holds, which the manuscript states but does not derive:

$$\nabla_p\big[w_r\Delta_r\big]\Big|_{p_k}=\Delta_r(y)\,\underbrace{\nabla_p w_r(p_k)}_{=0}+\underbrace{w_r(p_k)}_{=0}\,\nabla_p\Delta_r=0$$

Both conditions are needed; the manuscript asserts both, so the derivation goes
through. Converting non-regression from "we retrained and it did not get worse"
into a checkable graph property is a real methodological advance, and the
bitwise verification described in §VIII is the right way to confirm the
implementation matches the algebra.

### Eq. (4) — and a subtlety the paper gets right without saying so

Linearising $R(s_0+\delta s)\approx R(s_0)+J_R\delta s$ and writing
$\delta s=P_{\mathcal T}z$, $B=J_RP_{\mathcal T}$, $r=x^\star-R(s_0)$, the
manuscript gives

$$(B^\top B+\lambda I)z=B^\top r,\qquad \delta s=P_{\mathcal T}z$$

A referee might object that minimising $\|R(s_0+\delta s)-x^\star\|^2+\lambda\|\delta s\|^2$
over $\delta s\in\mathcal T_y$ should produce $\lambda P_{\mathcal T}$, not
$\lambda I$. It does not matter. Decompose $z=z_r+z_n$ with
$z_n\in\ker P_{\mathcal T}$. Since $B^\top=P_{\mathcal T}J_R^\top$, both
$B^\top B z$ and $B^\top r$ lie in $\operatorname{range}(P_{\mathcal T})$, so
projecting the normal equation onto $\ker P_{\mathcal T}$ gives $\lambda z_n=0$,
hence $z_n=0$ and $P_{\mathcal T}z=z$. **The two forms coincide.** Verified
numerically to $4\times10^{-16}$ against a direct constrained solve. The
$\delta s=P_{\mathcal T}z$ step is therefore redundant but harmless; one
sentence would forestall the objection.

### The Neumann iterate

$$z_K=\eta\sum_{k=0}^{K-1}\big[I-\eta(B^\top B+\lambda I)\big]^kB^\top r$$

This is the Neumann series for $M^{-1}$ with $M=B^\top B+\lambda I$: since
$\sum_{k\ge0}(I-\eta M)^k=(\eta M)^{-1}$ when $\rho(I-\eta M)<1$, the limit is
$M^{-1}B^\top r$. Correct.

**A suggestion.** The manuscript says only "if $\eta$ is chosen so that
$\rho(I-\eta(B^\top B+\lambda I))<1$". The explicit admissible range is worth
stating, because it is what makes the fixed depth reproducible:

$$0<\eta<\frac{2}{\lambda+\sigma_{\max}^2(B)},\qquad
\|z_K-z_\infty\|\le\big(1-\eta\lambda\big)^K\|z_\infty\|$$

The rate is set by the *smallest* eigenvalue $\lambda$, so truncation error
decays slowly. On a synthetic problem of this shape, $K=8$ leaves ~30% relative
error and $K=64$ leaves $3.5\times10^{-4}$. That is consistent with Table X,
where MAR (8 updates) pays the **largest** compiler cost at $-0.111$ dB despite
having the highest image-endpoint PSNR — the compiler is furthest from
converged exactly where the fewest updates are used. Reporting $\lambda$,
$\eta$ and $\rho(I-\eta M)$ would let a reader verify this directly.

---

## B.2 The MAR gate is $C^1$ but is not, in practice, smooth

Eq. (2) is $w_{\mathrm{MAR}}=w_{\text{non-sparse}}\,H(m/0.01)$. The first-order
isolation is exact — $\mathrm{d}H/\mathrm{d}m|_{m=0}=0$ — so the non-regression
identity of §B.1 is unaffected. But the transition band is $m\in[0,0.01]$:

| $m$ | 0 | 0.001 | 0.0025 | 0.005 | 0.0075 | 0.01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $H(m/0.01)$ | 0.000 | 0.028 | 0.156 | **0.500** | 0.844 | 1.000 |

and the curvature at the origin is

$$\left.\frac{\mathrm{d}^2H}{\mathrm{d}m^2}\right|_{m=0}=\frac{6}{0.01^2}=6\times10^{4}$$

So the gate goes from off to fully on across one percent of corrupted rays. The
abstract and §I contrast UNISFM's "continuous acquisition descriptors" with "a
categorical task token", and Fig. 1(b) is captioned "smooth interpolation
inside the acquisition simplex" — but on the MAR axis the realised behaviour is
$\approx\mathbb{1}[m>0.01]$. **The construction is a task switch with a
mathematically exact hand-off, not a continuous interpolation**, and it would
be stronger to say so: the exact hand-off is the contribution, and it does not
need the continuity framing to stand.

This also bears directly on §IX-h. "Behaviour between those vertices is a
testable hypothesis" is the right caveat, but with a band of width 0.01 there
is effectively no between to test on the $m$ axis. A sweep of $m$ across
$[0,0.05]$ would either demonstrate useful interpolation or confirm the switch
reading; either result is publishable and the second is more honest than the
current framing.

A related structural point: the gates are not stated to form a partition of
unity. If $\sum_j w_j\not\le1$ off the vertices, interior points can
double-count endpoint residuals. Nothing in §IV rules this out, and it is the
mechanism by which interpolation would misbehave.

---

## B.3 The sparse endpoint's double projection is redundant

§IV-C gives

$$\hat x_{\mathrm{SP}}=P_{\mathcal C_y}\big(P_{\mathcal C_y}(x_B)+v_\theta\big),
\qquad \mathcal C_y=\{x:Ax=y\}$$

For an exact affine projection $P_{\mathcal C_y}(u)=u-A^{+}(Au-y)$, a short
calculation gives

$$P_{\mathcal C_y}\big(P_{\mathcal C_y}(x_B)+v\big)
=P_{\mathcal C_y}(x_B)+(I-A^{+}A)v
=P_{\mathcal C_y}(x_B+v)$$

so the inner projection can be deleted without changing the output. Verified
numerically to $1.5\times10^{-15}$.

This is not a criticism of the result — it is a request for a sentence. The
inner projection only earns its place if $P_{\mathcal C_y}$ is implemented
inexactly (iteratively, or with the clipping mentioned in the Limitations),
in which case pre-projecting genuinely improves the starting point. Given the
Limitation "sparse post-clipping can perturb exact affine feasibility", that is
probably what is happening, and saying so converts an apparent redundancy into
a deliberate numerical safeguard.

---

## B.4 The gates are not fully specified

Eq. (2) defines $w_{\mathrm{MAR}}$. $w_{\mathrm{SP}}$, $w_{\mathrm{LD}}$ and
$w_{\text{non-sparse}}$ are never written down. §IX-b claims non-regression
"can be checked directly in the graph", and §VIII reports that it was — but a
reader cannot perform that check from the manuscript, because two of the three
gates in Eq. (1) are undefined.

Note also that $w_{\text{non-sparse}}$ appears to be redundant *for the stated
identity*: at both the sparse ($m=0$) and low-dose ($m=0$) vertices the factor
$H(m/0.01)=0$ already forces $w_{\mathrm{MAR}}=0$. If $w_{\text{non-sparse}}$
exists to shape off-vertex behaviour, that is exactly the interpolation
question of §B.2 and deserves its own definition.

**Recommendation:** a three-line display giving all three gates as explicit
functions of $(a,d,m)$, plus the verification that $w_j(p_k)=\delta_{jk}$ and
$\nabla_pw_j(p_k)=0$ at each of the three registered vertices. This is the
single highest-value addition to §IV.

---

## B.5 Table IV: the MAR PSNR and RMSE columns disagree

If a single image's PSNR and RMSE are consistent, then
$\Delta\mathrm{PSNR}=20\log_{10}(r_{\text{base}}/r_{\text{ours}})$. Aggregation
breaks the identity (mean-of-logs $\ne$ log-of-mean), so exact agreement is not
expected — but the *size* of the disagreement is informative:

| Task | implied by RMSE ratio | reported $\Delta$PSNR | gap |
| --- | ---: | ---: | ---: |
| Sparse | 0.5134 dB | 0.4984 dB | $+0.015$ |
| Low dose | 0.0161 dB | 0.0146 dB | $+0.002$ |
| **MAR** | **2.2890 dB** | **2.5599 dB** | $\mathbf{-0.271}$ |

Sparse and low-dose agree to within Jensen-gap size. MAR is off by 0.271 dB —
more than ten times larger, and in the opposite direction.

The most likely explanation is that the **MAR PSNR is the equal-category mean
while the MAR RMSE is a plain mean over all 2,000 cases.** That would be a
defensible choice, but the two columns of one table would then be averaged
differently and the caption does not say so. §V-f describes the equal-category
convention for "the MAR row" without stating whether it applies to RMSE, SSIM
and LPIPS as well as PSNR.

**Recommendation:** state the aggregation for every column of Table IV and
Table VII, and if RMSE is not category-balanced, either balance it or mark it.
This is cheap to fix and it is the kind of thing that costs credibility if a
reader finds it first.

---

## B.6 Category balancing is sound but its effect is overstated

Recomputing the stratum means from Table VIII reproduces the manuscript exactly:

| Method | Large | Medium | Small | Tiny | equal mean | reported |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MARMamba | 47.059 | 47.559 | 50.763 | 51.988 | 49.3422 | 49.342 |
| UniSFM w/o tail | 47.450 | 49.699 | 53.981 | 54.579 | 51.4273 | 51.427 |
| UniSFM | 48.584 | 49.975 | 54.111 | 54.938 | 51.9020 | 51.902 |

and the tail-adaptation gains reproduce as well: $+1.1340$ dB on large metal
against a reported 1.1339, and $+0.4748$ dB on the equal mean against 0.4746.
Fig. 3's per-category bars $(+1.13,+0.28,+0.13,+0.36)$ are consistent.
**The arithmetic of §VI-C is correct throughout.**

The claim about *why* category balancing matters is where the text overreaches.
§V-g says the equal-category mean "cannot be dominated by the more frequent
easy masks", and §VI-A that it "prevents the large number of easier small-metal
masks from controlling the headline". But the strata contain 3, 2, 3 and 2
masks, so equal weighting replaces $(0.30,0.20,0.30,0.20)$ with
$(0.25,0.25,0.25,0.25)$ — a mild reweighting:

$$\Delta_{\text{equal}}=2.5598\ \mathrm{dB},\qquad
\Delta_{\text{case-weighted}}=2.5351\ \mathrm{dB},\qquad
\text{difference}=0.025\ \mathrm{dB}$$

Category balancing is still the right convention — it is what the comparator's
protocol uses and it makes the large-metal stratum legible. But it changes the
headline by 1% of the margin, and describing it as protection against
domination invites a referee to check and find that there was nothing to
protect against. Reporting both numbers would be stronger than claiming the
one.

---

## B.7 The SSIM results are reported in their weakest form

SSIM is bounded above by 1 and is saturated on this benchmark, so absolute
differences understate the improvement. The natural quantity is the structural
**dissimilarity** $1-\mathrm{SSIM}$:

| Task | SSIM | $\Delta$ absolute | $1-\mathrm{SSIM}$ | relative reduction |
| --- | --- | ---: | --- | ---: |
| MAR | $0.99490\to0.99669$ | $+0.00179$ | $0.00510\to0.00331$ | **35.1%** |
| Sparse | $0.951771\to0.953391$ | $+0.00162$ | $0.048229\to0.046609$ | 3.4% |
| Low dose | $0.976367\to0.976854$ | $+0.000487$ | $0.023633\to0.023146$ | 2.1% |

"+0.0018 SSIM" reads as noise. "A 35% reduction in residual structural
dissimilarity" is the same fact and is the one that survives a sceptical
reading. Note that the reframing is not uniformly flattering — it makes the
sparse and low-dose SSIM gains look *smaller* (3.4% and 2.1%), which is
appropriate given that §IX-e already describes the low-dose margin as
statistically rather than perceptually relevant. Reporting $1-\mathrm{SSIM}$
consistently would make the three tasks' effect sizes comparable, which is
precisely what §IX-e argues for and the current tables do not deliver.

The same argument applies to Table VII's SSIM column, where every method sits
between 0.9895 and 0.9967 and the ordering is essentially unreadable.

---

## B.8 The claim rule is stronger than the paper claims

§V-g preregisters that "every MAR hardening endpoint must have a positive lower
95% confidence bound at both cluster levels", and §VI reports 13 endpoints
passing at 2 levels. A referee will reach for multiplicity: 26 simultaneous
interval conditions at 95%.

**No correction is needed, and the paper should say why.** Requiring *all*
components to be significant is an intersection–union test. If the global null
"UNISFM is not better on at least one endpoint" holds, then at least one
component null is true, and rejecting the conjunction requires rejecting that
true component — an event of probability at most $\alpha$. So

$$\Pr\big[\text{gate passes}\ \big|\ H_0\big]\le\alpha=0.05$$

without any Bonferroni or BH adjustment. The conjunction is conservative, not
anti-conservative. This is worth one sentence in §V-g because it converts an
apparent weakness into a strength.

The distinction matters for how the result is *phrased*. "All 13 endpoints
favour UNISFM" as a single conjunctive claim is protected at $\alpha$. Reporting
the same 13 as separate discoveries would need FDR control. The abstract's "All
13 predeclared [...] endpoints favor UNISFM at both clean-slice and
patient-cluster confidence levels" is the conjunctive form, so it is fine —
but the manuscript never distinguishes the two readings.

Two smaller statistical notes:

**Patient-level bootstrap with $n=12$ clusters.** A percentile interval from 12
clusters is coarse: the 2.5% tail is determined by a handful of resample
configurations regardless of the 10,000 replicates, and percentile intervals
are known to under-cover at this cluster count. The manuscript's honesty in
reporting the patient level at all is commendable — Table V shows it is
genuinely wider, $[2.2472,2.7685]$ against $[2.4064,2.6912]$ — but BCa or a
cluster-$t$ interval would be more defensible at $n=12$, and reporting the
number of clusters next to every patient-level interval would help the reader
calibrate.

**Table IV's MAR interval is unlabelled.** It reports $[2.2472,2.7685]$, which
Table V identifies as the *patient* level. Choosing the wider of the two is the
conservative and correct decision; the caption should say that it did.

---

## B.9 Presentational points

- **Table X's low-dose row** reports 45.090307 while Table IV reports
  45.090344. These are the 526-slice and 524-slice sets respectively, which is
  consistent, but Table X does not say which set it uses and the two values are
  three lines apart in the reader's eye.
- **§IX-d's "at most 0.111 dB"** matches Table X's MAR row exactly
  ($-0.110807$). Verified.
- **The compiler-cost table is the paper's best rhetorical asset** and is
  underused. Quantifying the price of the sinogram contract — and finding it
  under 0.111 dB — is a much more persuasive answer to "why not just output an
  image?" than §IX-d's prose. It deserves a sentence in the abstract.
- **§X's honesty about the 172/600 adverse large-metal cases** is unusual and
  correct. Keep it.

## B.10 What would most improve the manuscript

1. **Write down all three gates** as explicit functions of $(a,d,m)$ (§B.4).
   Without them §IX-b's central claim cannot be checked by a reader.
2. **Reconcile Table IV's MAR PSNR and RMSE aggregation**, or label the
   difference (§B.5).
3. **Report $1-\mathrm{SSIM}$** alongside SSIM (§B.7). Costs nothing,
   materially strengthens the MAR result, and makes the three tasks comparable.
4. **Soften the continuity framing on the $m$ axis**, or sweep $m$ and show the
   interpolation is real (§B.2).
5. **State the intersection–union argument** in §V-g (§B.8). One sentence,
   pre-empts the most likely referee objection.
6. **Give $\eta$, $\lambda$ and $\rho(I-\eta M)$** for each compiler setting
   (§B.1), so the fixed depths are reproducible rather than declared.

Items 2, 3 and 5 are editorial and cost nothing. Item 1 is a display equation.
Items 4 and 6 are the only ones that need new experiments or measurements, and
item 6 needs only logging.
