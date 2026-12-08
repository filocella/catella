# test_masks_store.py

import gc
import weakref

import catella
import h5py
import numpy as np
import pytest
from catella.experiment.methdata import MethPrintExperiment

from tests._helpers.exp import make_meth_exp
from tests._helpers.io import make_test_rows, write_chromsize, write_tsv
from tests._helpers.sim import make_dataset

NMOL = {("chr1", "test"): 4, ("chr2", "test"): 3}
NMOL.update({("chr1", "unmeth"): 2, ("chr2", "unmeth"): 2})


def _rows(prefix, nmol, chrom, seed):
    return [
        (f"{prefix}{r[0]}", r[1], chrom, r[3], r[4], r[5])
        for r in make_test_rows(nmol, 20, seed=seed)
    ]


def _load(tmp_path):
    test_file = tmp_path / "test.tsv"
    unmeth_file = tmp_path / "unmeth.tsv"
    write_tsv(test_file, _rows("a", 4, "chr1", 0) + _rows("b", 3, "chr2", 1))
    write_tsv(
        unmeth_file, _rows("c", 2, "chr1", 2) + _rows("d", 2, "chr2", 3)
    )
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {"chr1": 20, "chr2": 20})
    return catella.load_raw(
        chromsize=chromsize, test_file=test_file, unmeth_file=unmeth_file
    )


def _saved(tmp_path):
    exp = _load(tmp_path)
    exp.masks["chr1"]["test_kept"] = [True, False, True, True]
    exp.masks["chr2"]["test_kept"] = np.array([0, 1, 1])
    path = tmp_path / "exp.h5"
    exp.save(path)
    exp.close()
    return path


class TestLazyNmol:
    def test_counts_without_loading_calls(self, tmp_path):
        exp = MethPrintExperiment.load(_saved(tmp_path))
        raw = exp._raw_data
        for (region, src), nmol in NMOL.items():
            assert raw.nmol(region, src) == nmol
        assert raw.nmol("chr1", "meth") is None
        assert len(raw._cache) == 0

    def test_uses_cached_region(self, tmp_path):
        exp = MethPrintExperiment.load(_saved(tmp_path))
        _ = exp.raw["chr1"]
        assert exp._raw_data.nmol("chr1", "test") == 4

    def test_unknown_region_raises(self, tmp_path):
        exp = MethPrintExperiment.load(_saved(tmp_path))
        with pytest.raises(KeyError):
            exp._raw_data.nmol("chr9", "test")


class TestMasksProperty:
    def test_load_raw_starts_empty(self, tmp_path):
        exp = _load(tmp_path)
        assert set(exp.masks) == {"chr1", "chr2"}
        assert all(len(exp.masks[r]) == 0 for r in exp.regions)
        exp.close()

    def test_set_validates_against_source(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="length 4"):
            exp.masks["chr1"]["test_x"] = [True, False]
        with pytest.raises(ValueError, match="not present"):
            exp.masks["chr1"]["meth_x"] = [True, False]
        exp.masks["chr1"]["unmeth_x"] = [True, False]
        exp.close()

    def test_listed_in_repr(self):
        assert "masks" in repr(make_meth_exp())

    def test_no_reference_cycle(self):
        gc.disable()
        try:
            exp = make_meth_exp()
            exp.masks["chr1"]["test_kept"] = [True, False, True]
            ref = weakref.ref(exp)
            del exp
            assert ref() is None
        finally:
            gc.enable()


class TestSaveLoad:
    def test_round_trip_keeps_bool_values(self, tmp_path):
        exp = MethPrintExperiment.load(_saved(tmp_path))
        got = exp.masks["chr1"]["test_kept"]
        assert got.dtype == bool
        np.testing.assert_array_equal(got, [True, False, True, True])
        np.testing.assert_array_equal(
            exp.masks["chr2"]["test_kept"], [False, True, True]
        )

    def test_masks_not_in_analysis(self, tmp_path):
        exp = MethPrintExperiment.load(_saved(tmp_path))
        assert "test_kept" not in exp.analysis["chr1"]
        with h5py.File(exp._exp_file, "r") as f:
            assert "test_kept" in f["masks/chr1"]

    def test_deleted_mask_stays_deleted(self, tmp_path):
        path = _saved(tmp_path)
        exp = MethPrintExperiment.load(path)
        del exp.masks["chr2"]["test_kept"]
        exp.save()
        assert "test_kept" not in MethPrintExperiment.load(path).masks["chr2"]

    def test_file_without_masks_group_loads(self, tmp_path):
        path = _saved(tmp_path)
        with h5py.File(path, "a") as f:
            del f["masks"]
        exp = MethPrintExperiment.load(path)
        assert all(len(exp.masks[r]) == 0 for r in exp.regions)

    def test_region_subset_save_keeps_other_masks(self, tmp_path):
        path = _saved(tmp_path)
        exp = MethPrintExperiment.load(path, regions=["chr1"])
        exp.masks["chr1"]["test_new"] = [False, False, True, True]
        exp.save()
        full = MethPrintExperiment.load(path)
        assert set(full.masks["chr1"]) == {"test_kept", "test_new"}
        np.testing.assert_array_equal(
            full.masks["chr2"]["test_kept"], [False, True, True]
        )

    def test_staged_group_from_interrupted_save(self, tmp_path):
        path = _saved(tmp_path)
        with h5py.File(path, "a") as f:
            f.move("masks", "masks.new")
        exp = MethPrintExperiment.load(path)
        assert "test_kept" in exp.masks["chr1"]
        exp.save()
        with h5py.File(path, "r") as f:
            assert "masks" in f
            assert "masks.new" not in f

    def test_simulation_save_has_no_masks_group(self, tmp_path):
        dataset = make_dataset(tmp_path)
        dataset.save()
        with h5py.File(dataset._dataset_file, "r") as f:
            assert "masks" not in f


class TestIsKeptFallback:
    def test_source_without_mask_keeps_all(self, tmp_path):
        exp = _load(tmp_path)
        exp.masks["chr1"]["test_kept"] = [True, False, True, True]
        got = exp.is_kept("chr1", which="unmeth")
        assert got.tolist() == [True, True]
        exp.close()

    def test_region_without_mask_raises(self, tmp_path):
        exp = _load(tmp_path)
        exp.masks["chr1"]["test_kept"] = [True, False, True, True]
        with pytest.raises(KeyError, match="mask 'kept' not found"):
            exp.is_kept("chr2")
        exp.close()

    def test_returned_flags_are_a_copy(self, tmp_path):
        exp = _load(tmp_path)
        exp.masks["chr1"]["test_kept"] = [True, False, True, True]
        got = exp.is_kept("chr1")
        got[0] = False
        assert exp.masks["chr1"]["test_kept"][0]
        exp.close()
