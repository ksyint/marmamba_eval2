# Usage

Every runner takes `--config`, CLI flags, and `--set key=value` dotlist
overrides, applied in that order.

## Quick reference

```bash
# health check -- run this first
python scripts/check_setup.py

# SynDeepLesion, the quantitative benchmark
python scripts/evaluate_syn.py -m marmamba --data-root /data/SynDeepLesion

# ... including the metal region
python scripts/evaluate_syn.py -m marmamba --data-root /data/SynDeepLesion --test-mode has_metal

# ... only large and tiny implants, no LPIPS, first 5 cases
python scripts/evaluate_syn.py -m marvit --data-root /data/SynDeepLesion \
    --groups Large Tiny --no-lpips --limit 5

# CLINIC-metal figures
python scripts/evaluate_clinic.py -m marmamba --data-root /data/clinic/test

# efficiency, all four backbones, no weights needed
python scripts/profile_models.py --no-weights

# comparison table from finished runs
python scripts/compare_models.py results/* --output results/comparison.md

# re-score images already on disk (e.g. to add LPIPS)
python scripts/rescore.py results/marmamba_no_metal_20260728-101500 --lpips
```

## Choosing a model

```bash
python scripts/evaluate_syn.py -m marmamba   ...   # needs mamba_ssm
python scripts/evaluate_syn.py -m marvit     ...
python scripts/evaluate_syn.py -m marformer  ...
python scripts/evaluate_syn.py -m marpvt     ...
```

Aliases work too: `mamba`, `vit`, `pvt`, `MAR-ViT`, `MARMamba` all resolve.

Weights are found in `checkpoints/` by name — see `checkpoints/README.md`.
Override with `--checkpoint-dir /mnt/weights` or `--checkpoint /path/to/file`.

## Configs

```bash
python scripts/evaluate_syn.py --config configs/model/marvit.yaml --data-root ...
python scripts/evaluate_syn.py --config configs/dataset/syn_deeplesion.yaml
python scripts/evaluate_syn.py --config quick_smoke --data-root ...   # 2 cases, 2 masks
```

Configs compose through `includes:`, so a custom one is short:

```yaml
# configs/my_experiment.yaml
includes:
  - model/marvit
  - dataset/syn_deeplesion

eval:
  metric_source: tensor
  lpips: false
```

Check what a command resolves to before spending GPU time on it:

```bash
python scripts/evaluate_syn.py -m marvit --data-root /data/x --dry-run
```

## Output

Each run writes a timestamped directory under `results/`:

```
results/marmamba_no_metal_20260728-101500/
├── summary.json      grouped mean ± std, latency, environment, resolved config
├── per_image.csv     one row per (case, metal mask) pair
├── report.md         the markdown table
├── eval.log
├── Large/{output,gt,mask}/*.png
├── Medium/...
├── Small/...
└── Tiny/...
```

The image layout matches upstream's, so existing inspection scripts keep
working. Turn image writing off with `--no-save-images` when you only want
numbers — note that `scripts/rescore.py` then has nothing to re-score.

## Common recipes

**Compare all available models on one dataset**

```bash
for m in marmamba marvit marformer marpvt; do
  python scripts/evaluate_syn.py -m "$m" --data-root /data/SynDeepLesion || true
done
python scripts/compare_models.py results/* --output results/comparison.md
```

The `|| true` matters: models whose weights you do not have will fail, and you
want the loop to continue.

**Score a method that is not in this repository**

Lay its predictions out as `<root>/<Group>/{output,gt}/<id>.png`, then:

```bash
python scripts/rescore.py /path/to/other_method --lpips
```

**Evaluate on a machine without a GPU**

Only the three non-Mamba backbones can run, and only slowly. Useful for
checking wiring on a small subset:

```bash
python scripts/evaluate_syn.py -m marformer --data-root /data/SynDeepLesion \
    --device cpu --limit 1 --no-lpips
```

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | success |
| 1 | `check_setup.py` found a missing requirement |
| 2 | bad config, missing checkpoint, or missing dataset — the message says which |
| 130 | interrupted |
