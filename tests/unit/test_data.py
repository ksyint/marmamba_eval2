"""Dataset loaders, mask grouping and integrity checks."""

from __future__ import annotations

import numpy as np
import pytest

from mareval.data.clinic_metal import ClinicMetalDataset, hu_to_mu, metal_threshold_mu
from mareval.data.syn_deeplesion import (
    GROUP_OF_INDEX,
    METAL_GROUPS,
    SynDeepLesionDataset,
)
from mareval.data.verify import verify_clinic_metal, verify_syn_deeplesion


def test_groups_partition_all_ten_masks():
    indices = [i for group in METAL_GROUPS.values() for i in group]
    assert sorted(indices) == list(range(10))
    assert len(indices) == len(set(indices)), "a mask index appears in two groups"


def test_group_sizes_match_the_paper():
    assert {k: len(v) for k, v in METAL_GROUPS.items()} == {
        "Large": 3, "Medium": 2, "Small": 3, "Tiny": 2
    }


def test_every_index_maps_to_a_group():
    assert set(GROUP_OF_INDEX) == set(range(10))


def test_dataset_pairs_every_case_with_every_mask(syn_root):
    dataset = SynDeepLesionDataset(syn_root, size=32)
    assert len(dataset) == 3 * 10
    assert dataset.summary()["num_cases"] == 3


def test_sample_shapes_and_ids(syn_root):
    sample = SynDeepLesionDataset(syn_root, size=32)[0]
    assert sample.input.shape == sample.gt.shape
    assert sample.mask.shape == (32, 32)
    assert sample.sample_id == f"{sample.case_id}_{sample.mask_index}"
    assert sample.group == GROUP_OF_INDEX[sample.mask_index]


def test_limit_truncates_cases_not_masks(syn_root):
    dataset = SynDeepLesionDataset(syn_root, limit=2, size=32)
    assert len(dataset) == 20
    assert len(dataset.case_ids) == 2


def test_group_filter_selects_the_right_indices(syn_root):
    dataset = SynDeepLesionDataset(syn_root, groups=["Large"], size=32)
    assert dataset.mask_indices == [1, 6, 7]
    assert {s.group for s in dataset} == {"Large"}


def test_mask_index_filter(syn_root):
    dataset = SynDeepLesionDataset(syn_root, mask_indices=[3, 0, 3], size=64)
    assert dataset.mask_indices == [0, 3]


def test_unknown_group_is_rejected(syn_root):
    with pytest.raises(ValueError, match="unknown metal group"):
        SynDeepLesionDataset(syn_root, groups=["Enormous"], size=64)


def test_out_of_range_mask_index_is_rejected(syn_root):
    with pytest.raises(ValueError, match=r"\[0, 9\]"):
        SynDeepLesionDataset(syn_root, mask_indices=[11], size=64)


def test_missing_layout_names_what_is_absent(tmp_path):
    with pytest.raises(FileNotFoundError, match="testmask.npy|test_640geo"):
        SynDeepLesionDataset(tmp_path, size=64)


def test_manifest_without_a_directory_component_is_rejected(syn_root, tmp_path):
    import shutil

    root = tmp_path / "broken"
    shutil.copytree(syn_root, root)
    (root / "test_640geo_dir.txt").write_text("gt.h5\n")
    with pytest.raises(ValueError, match="directory component"):
        SynDeepLesionDataset(root, size=64)


def test_mismatched_data_size_explains_itself(syn_root):
    """data.size only resizes the mask; a wrong value must not surface as an
    IndexError deep inside the scoring code."""
    dataset = SynDeepLesionDataset(syn_root, size=64)
    with pytest.raises(ValueError, match="data.size"):
        dataset[0]


def test_iteration_matches_indexing(syn_root):
    dataset = SynDeepLesionDataset(syn_root, limit=1, mask_indices=[0, 1], size=32)
    assert [s.sample_id for s in dataset] == [dataset[0].sample_id, dataset[1].sample_id]


def test_masks_are_resized_to_the_eval_resolution(syn_root):
    dataset = SynDeepLesionDataset(syn_root, size=128)
    assert dataset.mask_for(0).shape == (128, 128)


def test_resized_masks_keep_exact_ones_in_the_interior(syn_root):
    """The protocol excludes metal with ``output[mask == 1] = 0``.

    Bilinear resizing leaves fractional values at the boundary, so only fully
    enclosed metal pixels are excluded — the soft rim is scored like any other
    pixel. That is upstream behaviour and is preserved deliberately; this test
    pins it so a future switch to nearest-neighbour resizing cannot change the
    published numbers unnoticed.
    """
    dataset = SynDeepLesionDataset(syn_root, size=64)
    mask = dataset.mask_for(9)
    assert (mask == 1).any(), "the interior must survive the resize"
    assert ((mask > 0) & (mask < 1)).any(), "the boundary is fractional, not binary"


def test_hu_conversion_matches_the_upstream_formula():
    assert hu_to_mu(np.array(0.0)) == pytest.approx(0.192)
    assert hu_to_mu(np.array(1000.0)) == pytest.approx(0.384)
    assert metal_threshold_mu(2500.0) == pytest.approx(2500 / 1000 * 0.192 + 0.192)


def test_clinic_enumerates_every_slice(clinic_root):
    dataset = ClinicMetalDataset(clinic_root, size=64)
    assert dataset.summary()["num_volumes"] == 2
    assert len(dataset) == 6


def test_clinic_sample_masks_the_metal(clinic_root):
    sample = ClinicMetalDataset(clinic_root, size=64)[0]
    assert sample.mask.max() == 1.0, "the fixture plants a 3000 HU implant"
    assert sample.masked_input[sample.mask == 1].max() == 0.0
    assert sample.input.shape == (64, 64)


def test_clinic_limits(clinic_root):
    assert len(ClinicMetalDataset(clinic_root, size=64, limit_volumes=1)) == 3
    assert len(ClinicMetalDataset(clinic_root, size=64, limit_slices=1)) == 2


def test_clinic_missing_root_raises_instead_of_creating_it(tmp_path):
    """Upstream called makedirs() on the input path, so a typo ran on nothing."""
    target = tmp_path / "not_downloaded"
    with pytest.raises(FileNotFoundError):
        ClinicMetalDataset(target, size=64)
    assert not target.exists()


def test_clinic_empty_directory_is_an_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="no NIfTI volumes"):
        ClinicMetalDataset(tmp_path / "empty", size=64)


def test_verify_accepts_a_complete_tree(syn_root):
    report = verify_syn_deeplesion(syn_root, deep=True)
    assert report["ok"]
    assert report["expected_images"] == 30


def test_verify_finds_a_missing_file(syn_root, tmp_path):
    import shutil

    root = tmp_path / "incomplete"
    shutil.copytree(syn_root, root)
    victim = next((root / "test_640geo").iterdir()) / "3.h5"
    victim.unlink()
    report = verify_syn_deeplesion(root)
    assert not report["ok"]
    assert report["num_missing_files"] == 1
    assert str(victim) in report["missing_examples"]


def test_verify_detects_a_wrong_hdf5_key(syn_root, tmp_path):
    import shutil

    import h5py

    root = tmp_path / "badkey"
    shutil.copytree(syn_root, root)
    victim = next((root / "test_640geo").iterdir()) / "5.h5"
    victim.unlink()
    with h5py.File(victim, "w") as handle:
        handle.create_dataset("wrong_name", data=np.zeros((4, 4)))
    report = verify_syn_deeplesion(root, deep=True)
    assert not report["ok"]
    assert report["num_bad_keys"] == 1


def test_verify_clinic(clinic_root, tmp_path):
    assert verify_clinic_metal(clinic_root)["ok"]
    assert not verify_clinic_metal(tmp_path / "absent")["ok"]
