# test_save_filtered.py

import json
import warnings

import catella
import h5py
import numpy as np
import pandas as pd
import pytest
from catella.experiment.methdata import MethPrintData, MethPrintExperiment

from tests._helpers.io import make_test_rows, write_chromsize, write_tsv


def _source(**extra):
    data = pd.DataFrame(
        {
            "mol_index": [0, 0, 1, 2, 2, 3],
            "pos": [1, 2, 3, 4, 5, 6],
            "strand": ["+"] * 6,
            "mod_qual": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "mod_code": [0] * 6,
        }
    )
    raw = MethPrintData._create(
        region="chr1",
        nbp=10,
        test_mol_id=np.array(["a", "b", "c", "d"], dtype=object),
        test_data=data,
        **{f"test_{k}": v for k, v in extra.items()},
    )
    return raw.test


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


def _with_subsets(tmp_path):
    exp = _load(tmp_path)
    exp.subsets["chr1"]["test_kept"] = [True, False, True, True]
    exp.subsets["chr2"]["test_kept"] = [False, True, False]
    return exp


class TestTakeFields:
    def test_renumbers_and_keeps_rows(self):
        got = _source()._take_fields(np.array([True, False, True, False]))
        assert got["mol_id"].tolist() == ["a", "c"]
        assert got["data"]["mol_index"].tolist() == [0, 0, 1, 1]
        assert got["data"]["pos"].tolist() == [1, 2, 4, 5]
        assert got["data"].index.tolist() == [0, 1, 2, 3]

    def test_per_molecule_arrays(self):
        src = _source(
            mol_start=np.array([0, 1, 2, 3]),
            mol_end=np.array([5, 6, 7, 8]),
            mol_strand=np.array(["+", "-", "+", "-"]),
        )
        got = src._take_fields(np.array([False, True, False, True]))
        assert got["mol_start"].tolist() == [1, 3]
        assert got["mol_end"].tolist() == [6, 8]
        assert got["mol_strand"].tolist() == ["-", "-"]
        assert got["gaps"] is None
        assert got["gap_offset"] is None

    def test_gaps_follow_molecules(self):
        src = _source(
            mol_start=np.array([0, 0, 0, 0]),
            mol_end=np.array([10, 10, 10, 10]),
            gaps=np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
            gap_offset=np.array([0, 2, 2, 3, 4]),
        )
        got = src._take_fields(np.array([True, False, False, True]))
        assert got["gaps"].tolist() == [[1, 2], [3, 4], [7, 8]]
        assert got["gap_offset"].tolist() == [0, 2, 3]

    def test_all_kept_is_unchanged(self):
        src = _source()
        got = src._take_fields(np.ones(4, dtype=bool))
        pd.testing.assert_frame_equal(got["data"], src.data)
        assert got["mol_id"].tolist() == list(src.mol_id)

    def test_none_kept_is_empty(self):
        got = _source()._take_fields(np.zeros(4, dtype=bool))
        assert len(got["mol_id"]) == 0
        assert len(got["data"]) == 0


class TestSaveFiltered:
    def test_new_file_holds_kept_molecules(self, tmp_path):
        exp = _with_subsets(tmp_path)
        before = exp.to_dense("chr1", as_h5array=False).to_numpy()
        out = tmp_path / "f.h5"
        exp.save(out, subset="kept")
        got = MethPrintExperiment.load(out)
        assert got.raw["chr1"].test.nmol == 3
        assert list(got.raw["chr2"].test.mol_id) == ["bm1"]
        dense = got.to_dense("chr1", as_h5array=False).to_numpy()
        np.testing.assert_array_equal(dense, before[[0, 2, 3]])

    def test_source_without_subset_saved_whole(self, tmp_path):
        exp = _with_subsets(tmp_path)
        out = tmp_path / "f.h5"
        exp.save(out, subset="kept")
        got = MethPrintExperiment.load(out)
        pd.testing.assert_frame_equal(
            got.raw["chr1"].unmeth.data, exp.raw["chr1"].unmeth.data
        )

    def test_no_analysis_or_subsets_carried(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.analysis["chr1"]["x"] = pd.DataFrame({"a": [1]})
        out = tmp_path / "f.h5"
        exp.save(out, subset="kept")
        got = MethPrintExperiment.load(out)
        assert len(got.analysis["chr1"]) == 0
        assert len(got.global_analysis) == 0
        assert all(len(got.subsets[r]) == 0 for r in got.regions)

    def test_provenance_attrs(self, tmp_path):
        exp = _with_subsets(tmp_path)
        src = tmp_path / "src.h5"
        exp.save(src)
        out = tmp_path / "f.h5"
        exp.save(out, subset="kept")
        with h5py.File(out, "r") as f:
            assert f.attrs["filtered_from"] == str(src.resolve())
            assert f.attrs["filter_subset"] == "kept"
            counts = json.loads(f.attrs["filter_counts"])
        assert counts == {
            "chr1": {"test": [3, 4], "unmeth": [2, 2]},
            "chr2": {"test": [1, 3], "unmeth": [2, 2]},
        }

    def test_experiment_unchanged(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.save(tmp_path / "f.h5", subset="kept")
        assert exp.raw["chr1"].test.nmol == 4
        assert "test_kept" in exp.subsets["chr1"]
        assert exp._exp_file is None

    def test_region_without_subset_left_out(self, tmp_path):
        exp = _with_subsets(tmp_path)
        del exp.subsets["chr2"]["test_kept"]
        out = tmp_path / "f.h5"
        with pytest.warns(UserWarning, match=r"\['chr2'\] \(no subset"):
            exp.save(out, subset="kept")
        assert MethPrintExperiment.load(out).regions == ("chr1",)

    def test_region_with_no_test_kept_left_out(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.subsets["chr2"]["test_kept"] = [False, False, False]
        exp.subsets["chr2"]["unmeth_kept"] = [True, True]
        out = tmp_path / "f.h5"
        with pytest.warns(UserWarning, match="no test molecule kept"):
            exp.save(out, subset="kept")
        assert MethPrintExperiment.load(out).regions == ("chr1",)

    def test_empty_control_left_out(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.subsets["chr1"]["unmeth_kept"] = [False, False]
        out = tmp_path / "f.h5"
        with pytest.warns(UserWarning, match=r"\['chr1/unmeth'\]"):
            exp.save(out, subset="kept")
        got = MethPrintExperiment.load(out)
        assert got.raw["chr1"].unmeth is None
        assert got.raw["chr2"].unmeth is not None

    def test_int_subset_works(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr1"]["test_len"] = np.array([0, 3, 0, 1])
        exp.subsets["chr2"]["test_len"] = np.array([2, 2, 2])
        out = tmp_path / "f.h5"
        exp.save(out, subset="len")
        got = MethPrintExperiment.load(out)
        assert list(got.raw["chr1"].test.mol_id) == ["am1", "am3"]

    def test_loaded_regions_only(self, tmp_path):
        src = tmp_path / "src.h5"
        exp = _with_subsets(tmp_path)
        exp.save(src)
        sub = MethPrintExperiment.load(src, regions=["chr2"])
        out = tmp_path / "f.h5"
        sub.save(out, subset="kept")
        assert MethPrintExperiment.load(out).regions == ("chr2",)

    def test_overwrites_other_file(self, tmp_path):
        out = tmp_path / "f.h5"
        out.write_text("old")
        _with_subsets(tmp_path).save(out, subset="kept")
        assert MethPrintExperiment.load(out).regions == ("chr1", "chr2")


class TestSaveRegions:
    def test_regions_only_keeps_every_molecule(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.analysis["chr2"]["x"] = pd.DataFrame({"a": [1]})
        out = tmp_path / "f.h5"
        exp.save(out, regions="chr2")
        got = MethPrintExperiment.load(out)
        assert got.regions == ("chr2",)
        pd.testing.assert_frame_equal(
            got.raw["chr2"].test.data, exp.raw["chr2"].test.data
        )
        assert len(got.analysis["chr2"]) == 0
        assert len(got.subsets["chr2"]) == 0
        with h5py.File(out, "r") as f:
            assert f.attrs["filter_subset"] == ""
            counts = json.loads(f.attrs["filter_counts"])
        assert counts == {"chr2": {"test": [3, 3], "unmeth": [2, 2]}}

    def test_regions_with_subset(self, tmp_path):
        exp = _with_subsets(tmp_path)
        out = tmp_path / "f.h5"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exp.save(out, subset="kept", regions=["chr1"])
        got = MethPrintExperiment.load(out)
        assert got.regions == ("chr1",)
        assert got.raw["chr1"].test.nmol == 3

    def test_duplicate_regions_once(self, tmp_path):
        out = tmp_path / "f.h5"
        _with_subsets(tmp_path).save(out, regions=["chr1", "chr1"])
        assert MethPrintExperiment.load(out).regions == ("chr1",)

    def test_listed_region_without_subset_raises(self, tmp_path):
        exp = _with_subsets(tmp_path)
        del exp.subsets["chr2"]["test_kept"]
        before = sorted(p.name for p in tmp_path.iterdir())
        with pytest.raises(KeyError, match=r"\['chr2'\]"):
            exp.save(tmp_path / "f.h5", subset="kept", regions=["chr2"])
        assert sorted(p.name for p in tmp_path.iterdir()) == before

    def test_listed_empty_region_skipped(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.subsets["chr2"]["test_kept"] = [False] * 3
        out = tmp_path / "f.h5"
        with pytest.warns(UserWarning, match=r"\['chr2'\]; skipped"):
            exp.save(out, subset="kept", regions=["chr1", "chr2"])
        assert MethPrintExperiment.load(out).regions == ("chr1",)

    def test_left_out_control_counted(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.subsets["chr1"]["unmeth_kept"] = [False, False]
        out = tmp_path / "f.h5"
        with pytest.warns(UserWarning, match="controls not saved"):
            exp.save(out, subset="kept")
        with h5py.File(out, "r") as f:
            counts = json.loads(f.attrs["filter_counts"])
        assert counts["chr1"]["unmeth"] == [0, 2]

    @pytest.mark.parametrize("regions", [[], ["bogus"]])
    def test_bad_regions_raise(self, tmp_path, regions):
        exp = _with_subsets(tmp_path)
        with pytest.raises(ValueError):
            exp.save(tmp_path / "f.h5", regions=regions)
        assert not (tmp_path / "f.h5").exists()

    def test_regions_requires_exp_file(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.raises(ValueError, match="requires 'exp_file'"):
            exp.save(regions="chr1")

    def test_regions_same_file_raises(self, tmp_path):
        src = tmp_path / "src.h5"
        _with_subsets(tmp_path).save(src)
        exp = MethPrintExperiment.load(src)
        with pytest.raises(ValueError, match="raw data is read from"):
            exp.save(src, regions="chr1")
        assert MethPrintExperiment.load(src).regions == ("chr1", "chr2")

    def test_experiment_keeps_its_file(self, tmp_path):
        src = tmp_path / "src.h5"
        exp = _with_subsets(tmp_path)
        exp.save(src)
        exp.save(tmp_path / "f.h5", regions="chr1")
        assert exp._exp_file == str(src.resolve())


class TestSaveFilteredRaises:
    def _files(self, tmp_path):
        return sorted(p.name for p in tmp_path.iterdir())

    def test_missing_exp_file(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.raises(ValueError, match="requires 'exp_file'"):
            exp.save(subset="kept")

    def test_same_file(self, tmp_path):
        src = tmp_path / "src.h5"
        _with_subsets(tmp_path).save(src)
        exp = MethPrintExperiment.load(src)
        with pytest.raises(ValueError, match="raw data is read from"):
            exp.save(src, subset="kept")
        assert "test_kept" in MethPrintExperiment.load(src).subsets["chr1"]

    def test_staging_file_of_load_raw(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.raises(ValueError, match="raw data is read from"):
            exp.save(exp._raw_data._path, subset="kept")

    def test_unknown_subset_leaves_no_file(self, tmp_path):
        exp = _with_subsets(tmp_path)
        before = self._files(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="nothing to save"):
                exp.save(tmp_path / "f.h5", subset="bogus")
        assert self._files(tmp_path) == before

    def test_every_region_dropped_leaves_no_file(self, tmp_path):
        exp = _with_subsets(tmp_path)
        exp.subsets["chr1"]["test_kept"] = [False] * 4
        exp.subsets["chr2"]["test_kept"] = [False] * 3
        before = self._files(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(ValueError, match="nothing to save"):
                exp.save(tmp_path / "f.h5", subset="kept")
        assert self._files(tmp_path) == before

    def test_write_error_leaves_no_file(self, tmp_path, monkeypatch):
        exp = _with_subsets(tmp_path)
        before = self._files(tmp_path)

        def boom(self, keep):
            raise RuntimeError("boom")

        monkeypatch.setattr(
            type(exp.raw["chr1"].test), "_take_fields", boom
        )
        with pytest.raises(RuntimeError, match="boom"):
            exp.save(tmp_path / "f.h5", subset="kept")
        assert self._files(tmp_path) == before
