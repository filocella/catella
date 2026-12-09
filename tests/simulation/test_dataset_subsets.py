# test_dataset_subsets.py

import h5py
import numpy as np
import pytest
from catella.simulation.results import SimDataset

from tests._helpers.sim import make_dataset

NMOL = 6
KEEP = [True, False, True, True, False, True]


class TestSubsetsProperty:
    def test_starts_empty(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        assert set(dataset.subsets) == {"chr1"}
        assert len(dataset.subsets["chr1"]) == 0

    def test_test_subset_set(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        dataset.subsets["chr1"]["test_kept"] = KEEP
        got = dataset.subsets["chr1"]["test_kept"]
        assert got.dtype == bool
        np.testing.assert_array_equal(got, KEEP)

    def test_wrong_length_raises(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        with pytest.raises(ValueError, match=f"length {NMOL}"):
            dataset.subsets["chr1"]["test_kept"] = [True, False]

    def test_control_source_raises(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        with pytest.raises(ValueError, match="not present"):
            dataset.subsets["chr1"]["meth_kept"] = KEEP

    def test_regions_fixed(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        with pytest.raises(KeyError, match="not predefined"):
            dataset.subsets["chr2"] = {}

    def test_listed_in_repr(self, tmp_path):
        assert "subsets" in repr(make_dataset(tmp_path, nmol=NMOL))


class TestSaveLoad:
    def test_round_trip(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        dataset.subsets["chr1"]["test_kept"] = KEEP
        dataset.save()
        loaded = SimDataset.load(dataset._dataset_file)
        got = loaded.subsets["chr1"]["test_kept"]
        assert got.dtype == bool
        np.testing.assert_array_equal(got, KEEP)

    def test_stored_in_subsets_group(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        dataset.subsets["chr1"]["test_kept"] = KEEP
        dataset.save()
        with h5py.File(dataset._dataset_file, "r") as f:
            assert "test_kept" in f["subsets/chr1"]
            assert "test_kept" not in f["analysis/chr1"]

    def test_deleted_subset_stays_deleted(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        dataset.subsets["chr1"]["test_kept"] = KEEP
        dataset.save()
        del dataset.subsets["chr1"]["test_kept"]
        dataset.save()
        loaded = SimDataset.load(dataset._dataset_file)
        assert len(loaded.subsets["chr1"]) == 0

    def test_file_without_subsets_group_loads(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        dataset.save()
        with h5py.File(dataset._dataset_file, "a") as f:
            del f["subsets"]
        loaded = SimDataset.load(dataset._dataset_file)
        assert len(loaded.subsets["chr1"]) == 0

    def test_copied_from_experiment_subsets(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=NMOL)
        exp_subsets = {"chr1": {"test_kept": np.array(KEEP)}}
        for r in dataset.regions:
            dataset.subsets[r]["test_kept"] = exp_subsets[r]["test_kept"]
        np.testing.assert_array_equal(
            dataset.subsets["chr1"]["test_kept"], KEEP
        )
