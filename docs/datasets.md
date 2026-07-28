# Datasets

Neither dataset is redistributed here. Both are gated and must be obtained
from their original sources.

| | SynDeepLesion | CLINIC-metal |
| --- | --- | --- |
| Purpose | quantitative benchmark | qualitative comparison |
| Ground truth | yes (synthetic) | **no** (real clinical scans) |
| Metrics | PSNR, SSIM, RMSE, LPIPS | none — images only |
| Format | HDF5 | NIfTI |
| Used by | `scripts/evaluate_syn.py` | `scripts/evaluate_clinic.py` |

---

## SynDeepLesion

Synthetic metal artifacts applied to CT slices from NIH DeepLesion, released
with [Wang et al.'s SynDeepLesion](https://github.com/hongwang01/SynDeepLesion).
Each clean slice is paired with **ten** metal implants of different sizes, so
the test set is `num_cases x 10` images.

### Obtaining it

1. Request access to [DeepLesion](https://nihcc.app.box.com/v/DeepLesion) from
   the NIH Clinical Center and accept its terms.
2. Follow the SynDeepLesion repository's instructions to generate or download
   the synthesised test split, including `testmask.npy`.
3. Place the result anywhere; you pass the path with `--data-root`.

### Required layout

```
<root>/
├── test_640geo_dir.txt        one line per case: "000123_04_01/gt.h5"
├── test_640geo/
│   └── 000123_04_01/
│       ├── gt.h5              clean CT      — HDF5 key "image"
│       ├── 0.h5               metal mask 0  — HDF5 key "ma_CT"
│       ├── 1.h5
│       └── ... 9.h5
└── testmask.npy               (512, 512, 10) float metal masks
```

Verify before evaluating:

```bash
python tools/data/verify_data.py --dataset syn --root /data/SynDeepLesion --deep
```

`--deep` opens every HDF5 file and checks the dataset keys, which catches a
half-finished download that a name check alone would pass.

### Metal-size groups

The paper reports metrics per metal size. The grouping is by mask index:

| Group | Mask indices |
| --- | --- |
| Large | 1, 7, 6 |
| Medium | 2, 0 |
| Small | 9, 8, 4 |
| Tiny | 3, 5 |

Evaluate a subset with `--groups Large Tiny` or `--set data.mask_indices=[0,1]`.

### A note on the manifest

Upstream derives input paths by slicing the manifest line with `line[:-6]`,
which silently assumes every line ends in `/gt.h5`. This loader uses
`os.path.dirname` instead: identical under that convention, and a clear error
rather than a wrong path otherwise.

---

## CLINIC-metal

Real pelvic CT with metal implants, from
[CTPelvic1K](https://github.com/MIRACLE-Center/CTPelvic1K). There is no
artifact-free version of a real scan, so **no reference metric can be computed**
— this dataset produces figures, not numbers.

### Obtaining it

Follow the CTPelvic1K instructions and download the CLINIC-metal subset. Point
`--data-root` at the directory holding the test volumes.

### Required layout

```
<root>/
├── dataset7_CLINIC_metal_0000_data.nii.gz
├── dataset7_CLINIC_metal_0001_data.nii.gz
└── ...
```

Any `*.nii` / `*.nii.gz` files are picked up, recursively. Each must be
`H x W x num_slices` in Hounsfield units; every slice becomes one sample.

```bash
python tools/data/verify_data.py --dataset clinic --root /data/clinic/test
```

### Preprocessing

Reproduced exactly from upstream:

1. resize each slice to 416 x 416 (bilinear),
2. clamp at -1000 HU,
3. convert to linear attenuation: `mu = HU / 1000 * 0.192 + 0.192`,
4. threshold at 2500 HU for the metal mask,
5. zero the metal before the forward pass, paste the original pixels back
   afterwards.

Step 5 is why the network is never asked to hallucinate inside metal: only the
surrounding artifact is corrected.

One behavioural fix: upstream called `os.makedirs(data_path, exist_ok=True)` on
the **input** directory, so a mistyped path was silently created and the run
finished having processed nothing. Here a missing or empty directory is an
error.

---

## Disk and time

| | Size | Images | Runtime (RTX 3090, MARMamba) |
| --- | --- | --- | --- |
| SynDeepLesion test | ~10 GB | 200 cases x 10 | roughly 15–30 min including metrics |
| CLINIC-metal | ~2 GB | a few hundred slices | a few minutes |

LPIPS roughly doubles the scoring time; `--no-lpips` skips it.

Smoke-test the whole path on a handful of images first:

```bash
python scripts/evaluate_syn.py -m marmamba --data-root /data/SynDeepLesion \
    --limit 2 --no-lpips
```
