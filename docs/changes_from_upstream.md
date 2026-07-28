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
