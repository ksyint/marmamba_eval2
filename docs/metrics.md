# Metrics and protocol

What is computed, how, and which choices affect comparability with the
published tables.

## The four metrics

| Metric | Direction | Meaning |
| --- | --- | --- |
| PSNR | higher | pixel fidelity, dB, on the Y channel |
| SSIM | higher | structural similarity, on the Y channel |
| RMSE | lower | root mean squared error over all pixels, 0–255 scale |
| LPIPS | lower | perceptual distance through a VGG backbone |

PSNR, SSIM and the YCbCr conversion are the SwinIR implementations that the
upstream repository vendored, unchanged, so the numbers stay comparable.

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
python scripts/evaluate_syn.py -m marmamba --data-root ... --set eval.metric_source=tensor
```

**Never mix the two in one comparison.** A model scored with `tensor` will
look different from one scored with `png` for reasons that have nothing to do
with the model.

## Aggregation

Per-image records are written to `per_image.csv`; `summary.json` carries mean ±
std per metal-size group plus an `All` row.

Non-finite values are excluded rather than propagated. A prediction identical
to its target gives infinite PSNR, and a single such image would otherwise make
the whole group's mean infinite. The count of dropped values is reported
alongside, so the exclusion is visible.

Because per-image records are kept, a group can be re-cut without re-running
inference:

```bash
python scripts/rescore.py results/<run> --lpips     # add LPIPS to a finished run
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

## Reproducibility checklist

- [ ] `eval.test_mode` — `no_metal` for the headline table
- [ ] `eval.metric_source` — `png` for comparability
- [ ] `data.size` — 416, the resolution the checkpoints were trained at
- [ ] `seed` — 19 upstream; evaluation is deterministic given a checkpoint, but
      LPIPS and cuDNN algorithm selection are not bit-identical without
      `--set deterministic=true`
- [ ] the checkpoint path and its size, both recorded in `summary.json`
- [ ] whether LPIPS was on: a run with `--no-lpips` has no LPIPS column, not a
      zero
