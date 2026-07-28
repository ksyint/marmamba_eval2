# Checkpoints

Drop the trained weights in this directory and the runners find them by name.
Nothing else has to be configured.

```
checkpoints/
├── MARMamba_ckpt      <- shipped with this repository
├── MARViT_ckpt        <- add your own
├── MARformer_ckpt
└── MARPVT_ckpt
```

## Accepted filenames

Each model is looked up under several conventional names, so you rarely need
to rename anything:

| Model | Names tried (any extension: none, `.pth`, `.pt`, `.ckpt`, `.pth.tar`, `.bin`) |
| --- | --- |
| MARMamba | `MARMamba_ckpt`, `marmamba.pth`, `MARMamba.pth`, `marmamba_ckpt` |
| MARViT | `MARViT_ckpt`, `marvit.pth`, `MARViT.pth`, `marvit_ckpt` |
| MARformer | `MARformer_ckpt`, `marformer.pth`, `MARformer.pth`, `marformer_ckpt` |
| MARPVT | `MARPVT_ckpt`, `marpvt.pth`, `MARPVT.pth`, `marpvt_ckpt` |

Failing that, any filename containing the model's key (`marvit`, `marpvt`, …)
is accepted. Check what was found:

```bash
python scripts/check_setup.py
```

## Somewhere else

```bash
python scripts/evaluate_syn.py -m marvit --checkpoint-dir /mnt/weights
python scripts/evaluate_syn.py -m marvit --checkpoint /mnt/weights/run7/best.pth
```

## What the loader handles for you

**The `module.` prefix.** The released weights were saved from a model wrapped
in `nn.DataParallel`, so every key is prefixed with `module.` — all 1,489 of
them in `MARMamba_ckpt`. Upstream works around this by wrapping the model in
`DataParallel` at test time too, which forces a CUDA context and makes CPU
loading impossible. Here the prefix is stripped instead, so the plain module
loads anywhere. Multi-GPU is still available with `--data-parallel`.

**Nested payloads.** Both a bare state dict and one wrapped under
`state_dict` / `model_state_dict` / `net` / `model` are accepted.

**Device and torch version.** `map_location` is always set, so a
GPU-trained checkpoint loads on CPU, and `weights_only=True` is used where
the installed torch supports it — the default changed in torch 2.6 and the
flag is the difference between loading and refusing to unpickle.

## If loading fails

A shape mismatch produces a message like:

```
MARViT: checkpoint checkpoints/MARViT_ckpt does not match the architecture.
  missing keys (312):    ['en1.0.attn.qkv.weight', ...]
  unexpected keys (298): ['stage1.blocks.0.attn.qkv.weight', ...]
```

That means the architecture hyper-parameters differ from the ones the
checkpoint was trained with — usually `dim`, `depth` or `num_heads`. Fix them
in `configs/model/<name>.yaml`; the defaults in
`mareval/models/registry.py` are the ones that match the released MARMamba
weights. `--no-strict` loads anyway, but a partially-initialised network
produces meaningless numbers, so treat it as a debugging aid only.

## A note on the three missing checkpoints

Only `MARMamba_ckpt` ships with the upstream repository. MARViT, MARformer and
MARPVT are the paper's ablation backbones and their weights were not released,
so their rows will be absent from any comparison until you train them or
obtain them from the authors. Efficiency numbers do not need weights:

```bash
python scripts/profile_models.py --no-weights
```

MACs, latency and peak memory depend only on the architecture, so all four can
be compared on efficiency today.
