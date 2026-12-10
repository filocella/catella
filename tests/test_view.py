# test_view.py

import json
import re

import h5py
import numpy as np
import pandas as pd
import pytest
from catella import _view
from catella._analysis_io import _LazyArray
from catella.experiment.methdata import MethPrintExperiment
from catella.h5_array import H5Array
from catella.simulation.results import SimDataset

from tests._helpers.exp import make_meth_exp
from tests._helpers.sim import make_dataset, make_settings, make_tm_dataset


def _make_exp_file(tmp_path, nregion=1):
    names = [f"r{i}" for i in range(nregion)]
    raw = {
        r: make_meth_exp(nbp=20 + i, region=r)._raw_data[r]
        for i, r in enumerate(names)
    }
    exp = MethPrintExperiment._create(_raw_data=raw)
    for i, r in enumerate(names):
        exp.analysis[r]["same"] = pd.DataFrame(np.zeros((2, 4)))
        exp.analysis[r]["full"] = pd.DataFrame(np.zeros((3, 20 + i)))
        exp.analysis[r]["odd"] = pd.DataFrame(np.zeros((i + 1, 2)))
    exp.analysis["r0"]["partial"] = pd.DataFrame(np.zeros((1, 1)))
    exp.subsets["r0"]["test_kept"] = np.array([True, False, True])
    if nregion > 1:
        exp.subsets["r1"]["test_kept"] = np.array([True, True, True])
    exp.global_analysis["params"] = pd.DataFrame({"lnuc": [147]})
    path = tmp_path / "exp.h5"
    exp.save(path)
    return path


def _make_dataset_file(tmp_path, **kwargs):
    ds = make_dataset(tmp_path, **kwargs)
    return ds._dataset_file


class TestDetectKind:
    def test_experiment(self, tmp_path):
        path = _make_exp_file(tmp_path)
        assert _view.detect_kind(path) == "experiment"

    def test_dataset(self, tmp_path):
        path = _make_dataset_file(tmp_path)
        assert _view.detect_kind(path) == "dataset"

    def test_not_hdf5(self, tmp_path):
        path = tmp_path / "x.h5"
        path.write_text("hello")
        with pytest.raises(ValueError, match="cannot detect file kind"):
            _view.detect_kind(path)

    def test_unknown_layout(self, tmp_path):
        path = tmp_path / "x.h5"
        with h5py.File(path, "w") as f:
            f.create_group("other")
        with pytest.raises(ValueError, match="cannot detect file kind"):
            _view.detect_kind(path)


class TestDescribeExperiment:
    def test_listing_sections(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path)
        assert text.startswith(f"EXPERIMENT: {path}")
        for word in ("mtase", "wrap", "strand_source", "REGIONS"):
            assert word in text
        assert "REGION r0" in text
        assert "nmol (test)" in text
        assert "params" in text.split("GLOBAL ANALYSIS")[1]

    def test_region_detail_tables(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path)
        lines = text.splitlines()
        assert any(
            line.split()[:3] == ["same", "DataFrame", "2"] for line in lines
        )
        assert any(line.split() == ["test_kept", "2", "3"] for line in lines)
        assert "SETTINGS" not in text

    def test_sub_heading_spacing(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path)
        assert "REGION r0\n\n  ANALYSIS\n" in text
        assert "\n\n  SUBSETS\n" in text
        assert all(line == line.rstrip() for line in text.splitlines())

    def test_empty_section_prints_none(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=2)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path, regions=["r1"])
        assert "(none)" not in text
        path = _make_dataset_file(tmp_path)
        with SimDataset.load(path) as ds:
            text = _view.describe(ds, path)
        assert "(none)" in text.split("GLOBAL ANALYSIS")[1]

    def test_region_filter(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=3)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path, regions=["r1"])
        assert "REGION r1" in text
        assert "REGION r0" not in text
        assert "GLOBAL ANALYSIS" in text
        assert "METADATA" in text

    def test_unknown_region(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with (
            MethPrintExperiment.load(path) as exp,
            pytest.raises(ValueError, match="region 'x' not in file"),
        ):
            _view.describe(exp, path, regions=["x"])


def _section_lines(text, title):
    return text.split(f"\n{title}\n")[1].split("\n\n")[0].splitlines()


class TestFilterSection:
    @staticmethod
    def _write_attrs(path, counts):
        with h5py.File(path, "a") as f:
            f.attrs["filtered_from"] = ""
            f.attrs["filter_subset"] = ""
            f.attrs["filter_counts"] = json.dumps(counts)

    @pytest.fixture
    def multi_path(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=6)
        counts = {f"r{i}": {"test": [i, 10]} for i in range(6)}
        counts["r1"]["unmeth"] = [3, 4]
        self._write_attrs(path, counts)
        return path

    def test_unfiltered_has_no_section(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path)
        assert "FILTER" not in text

    def test_real_filtered_file(self, tmp_path):
        path = _make_exp_file(tmp_path)
        out = tmp_path / "filtered.h5"
        with MethPrintExperiment.load(path) as exp:
            exp.save(out, subset="kept")
        with MethPrintExperiment.load(out) as exp:
            text = _view.describe(exp, out)
        assert text.index("METADATA") < text.index("FILTER")
        assert text.index("FILTER") < text.index("REGIONS")
        assert "filtered_from" not in text.split("FILTER")[0]
        lines = text.splitlines()
        assert "  filter_subset  kept" in lines
        counts = _section_lines(text, "  COUNTS (kept/original)")
        assert [line.split() for line in counts] == [
            ["region", "test"],
            ["r0", "2/3"],
        ]

    def test_columns_rows_and_totals(self, multi_path):
        with MethPrintExperiment.load(multi_path) as exp:
            text = _view.describe(exp, multi_path)
        assert "  filtered_from  -" in text.splitlines()
        assert "  filter_subset  -" in text.splitlines()
        counts = [
            line.split()
            for line in _section_lines(text, "  COUNTS (kept/original)")
        ]
        assert counts[0] == ["region", "test", "unmeth"]
        assert counts[1] == ["r0", "0/10", "-"]
        assert counts[2] == ["r1", "1/10", "3/4"]
        assert ["r5", "5/10", "-"] not in counts
        assert counts[6] == ["(all)", "15/60", "3/4"]
        assert " ".join(counts[7]) == "... 1 more (pass --region to select)"

    def test_region_filter(self, multi_path):
        with MethPrintExperiment.load(multi_path) as exp:
            text = _view.describe(exp, multi_path, regions=["r2"])
        counts = [
            line.split()
            for line in _section_lines(text, "  COUNTS (kept/original)")
        ]
        assert counts == [["region", "test"], ["r2", "2/10"]]


class TestDescribeSummary:
    @pytest.fixture
    def text(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=6)
        with MethPrintExperiment.load(path) as exp:
            return _view.describe(exp, path)

    def test_no_per_region_groups(self, text):
        assert "REGION r0" not in text

    def test_regions_truncated(self, text):
        assert "... 1 more (pass --region to select)" in text
        assert "r5" not in text.split("REGIONS")[1].split("ANALYSIS")[0]

    def test_shape_rule(self, text):
        rows = {
            line.split()[0]: line.split()
            for line in text.split("\nANALYSIS")[1].splitlines()[1:]
            if line.strip()
        }
        assert rows["same"][2:6] == ["6/6", "2", "x", "4"]
        assert rows["full"][2:6] == ["6/6", "nmol", "x", "nbp"]
        assert rows["odd"][3] == "varies"
        assert rows["partial"][2] == "1/6"

    def test_subsets_summary(self, text):
        section = text.split("\nSUBSETS")[1].split("GLOBAL ANALYSIS")[0]
        assert section.split("\n")[2].split() == ["test_kept", "2/6", "5/6"]


class TestTruncateNames:
    def test_short(self):
        assert _view._truncate_names(["a", "b"]) == "a, b"

    def test_long(self):
        names = [f"r{i}" for i in range(8)]
        expected = "r0, r1, r2, r3, r4, ... 3 more"
        assert _view._truncate_names(names) == expected


class TestDescribeDataset:
    def test_listing_sections(self, tmp_path):
        path = _make_dataset_file(tmp_path)
        with SimDataset.load(path) as ds:
            text = _view.describe(ds, path)
        assert text.startswith(f"DATASET: {path}")
        for word in ("method", "nsim", "seed", "raw_dir", "has_edata"):
            assert word in text
        settings = text.split("SETTINGS")[1].split("REGIONS")[0]
        assert "lnuc" in settings
        assert "llink" in settings

    def test_none_settings_hidden(self, tmp_path):
        path = make_tm_dataset(tmp_path)._dataset_file
        with SimDataset.load(path) as ds:
            text = _view.describe(ds, path)
        settings = text.split("SETTINGS")[1].split("REGIONS")[0]
        assert "start_temp" not in settings
        assert "emax" in settings

    def test_per_region_llink(self, tmp_path):
        settings = make_settings(llink={"chr1": 20})
        path = _make_dataset_file(tmp_path, settings=settings)
        with SimDataset.load(path) as ds:
            text = _view.describe(ds, path)
        assert "per region" in text.split("SETTINGS")[1]
        regions = text.split("REGIONS")[1].splitlines()
        assert regions[1].split() == ["region", "nbp", "nmol", "llink"]
        assert regions[2].split() == ["chr1", "40", "6", "20"]


class TestPreview:
    def test_every_region(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=3)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "same")
        for r in ("r0", "r1", "r2"):
            assert f"analysis/{r}/same  (2 x 4; first 2 rows)" in text

    def test_missing_regions_noted(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=3)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "partial")
        assert "analysis/r0/partial" in text
        assert "analysis/r1/partial" not in text
        assert text.endswith("partial not in regions: r1, r2")

    def test_regions_capped(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=6)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "same")
        assert text.count("analysis/") == 5
        assert "... 1 more regions; pass --region" in text

    def test_region_filter(self, tmp_path):
        path = _make_exp_file(tmp_path, nregion=3)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "same", regions=["r2"])
        assert text.count("analysis/") == 1
        assert "analysis/r2/same" in text

    def test_global_transposed(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "params", use_global=True)
        assert text.startswith("global_analysis/params  (1 x 1; first 1 row)")
        lines = text.splitlines()
        assert any(line.split() == ["lnuc", "147"] for line in lines)

    def test_duplicate_key_global_picks_global(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            exp.global_analysis["same"] = pd.DataFrame({"g": [7]})
            text = _view.preview(exp, "same", use_global=True)
            local = _view.preview(exp, "same")
        assert text.startswith("global_analysis/same")
        assert local.startswith("analysis/r0/same")

    def test_head(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "full", head=2)
        assert "(3 x 20; first 2 rows)" in text
        labels = [line.split()[0] for line in text.splitlines()[3:] if line]
        assert labels[:2] == ["0", "1"]
        assert labels[2:] == ["[2"]

    def test_head_beyond_rows(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "same", head=50)
        assert "first 2 rows" in text

    def test_h5array_labels_without_full_read(self, tmp_path, monkeypatch):
        arr = H5Array.create(
            (4, 3), index=["a", "b", "c", "d"], columns=["x", "y", "z"]
        )
        arr.write_batch(0, 4, np.arange(12.0).reshape(4, 3))
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            exp.analysis["r0"]["arr"] = arr
            monkeypatch.setattr(H5Array, "to_numpy", _raise)
            text = _view.preview(exp, "arr", head=2)
        assert "(4 x 3, float64; first 2 rows)" in text
        lines = text.splitlines()
        assert lines[2].split() == ["x", "y", "z"]
        assert lines[3].split() == ["a", "0.0", "1.0", "2.0"]
        assert lines[4].split()[0] == "b"
        assert len(lines) == 5

    def test_wide_entry_fits_width(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            exp.analysis["r0"]["wide"] = pd.DataFrame(np.zeros((2, 500)))
            text = _view.preview(exp, "wide")
        assert "..." in text
        assert max(len(line) for line in text.splitlines()) <= 79

    @pytest.mark.parametrize(
        ("key", "kwargs", "msg"),
        [
            (
                "params",
                {},
                (
                    "key 'params' not in analysis; found in global_analysis; "
                    "pass --global"
                ),
            ),
            (
                "same",
                {"use_global": True},
                (
                    "key 'same' not in global_analysis; found in analysis of "
                    "regions r0, r1; drop --global"
                ),
            ),
            (
                "partial",
                {"regions": ["r1"]},
                "key 'partial' not in analysis of region r1",
            ),
            (
                "test_kept",
                {},
                "'test_kept' is a subset, not an analysis key",
            ),
            ("zz", {}, "key 'zz' not found"),
            ("same", {"head": 0}, "head must be positive, got 0"),
        ],
    )
    def test_errors(self, tmp_path, key, kwargs, msg):
        path = _make_exp_file(tmp_path, nregion=2)
        with (
            MethPrintExperiment.load(path) as exp,
            pytest.raises(ValueError, match=re.escape(msg)),
        ):
            _view.preview(exp, key, **kwargs)


def _raise(*args, **kwargs):
    raise AssertionError("full read")


def _make_ndarray_file(tmp_path):
    exp = make_meth_exp(region="r0")
    exp.analysis["r0"]["vec"] = np.arange(12.0)
    exp.analysis["r0"]["mat"] = np.arange(6, dtype=np.int32).reshape(3, 2)
    exp.analysis["r0"]["cube"] = np.arange(24.0).reshape(4, 3, 2)
    exp.analysis["r0"]["names"] = np.array(["ab", "üc", "d"])
    exp.global_analysis["gvec"] = np.array([True, False])
    path = tmp_path / "exp.h5"
    exp.save(path)
    return path


def _rows(text):
    return {
        line.split()[0]: line.split()
        for line in text.splitlines()
        if line.strip()
    }


class TestNdarrayView:
    def test_listing_without_read(self, tmp_path, monkeypatch):
        path = _make_ndarray_file(tmp_path)
        monkeypatch.setattr(_LazyArray, "read", _raise)
        with MethPrintExperiment.load(path) as exp:
            text = _view.describe(exp, path)
        rows = _rows(text)
        assert rows["vec"][1:] == ["ndarray", "12", "float64"]
        assert rows["mat"][1:] == ["ndarray", "3", "x", "2", "int32"]
        assert rows["cube"][1:] == [
            "ndarray", "4", "x", "3", "x", "2", "float64"
        ]
        assert rows["names"][1:] == ["ndarray", "3", "<U2"]
        assert rows["gvec"][1:] == ["ndarray", "2", "bool"]

    def test_listing_in_memory(self, tmp_path):
        path = _make_exp_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            exp.analysis["r0"]["new"] = np.zeros((2, 5), dtype=np.uint8)
            text = _view.describe(exp, path)
        rows = _rows(text)
        assert rows["new"][1:] == ["ndarray", "2", "x", "5", "uint8"]

    def test_summary_listing(self, tmp_path, monkeypatch):
        exp = MethPrintExperiment._create(
            _raw_data={
                r: make_meth_exp(region=r)._raw_data[r]
                for r in [f"r{i}" for i in range(6)]
            }
        )
        for r in exp.regions:
            exp.analysis[r]["vec"] = np.zeros(4)
        path = tmp_path / "exp.h5"
        exp.save(path)
        monkeypatch.setattr(_LazyArray, "read", _raise)
        with MethPrintExperiment.load(path) as loaded:
            text = _view.describe(loaded, path)
        rows = _rows(text.split("\nANALYSIS")[1])
        assert rows["vec"][1:] == ["ndarray", "6/6", "4", "float64"]

    def test_preview_1d_without_full_read(self, tmp_path, monkeypatch):
        path = _make_ndarray_file(tmp_path)
        monkeypatch.setattr(_LazyArray, "read", _raise)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "vec", head=3)
        assert text.startswith("analysis/r0/vec  (12, float64; first 3 rows)")
        lines = text.splitlines()
        assert lines[3].split() == ["0", "0.0"]
        assert lines[5].split() == ["2", "2.0"]
        assert len(lines) == 6

    def test_preview_2d(self, tmp_path):
        path = _make_ndarray_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "mat")
        assert "(3 x 2, int32; first 3 rows)" in text
        lines = text.splitlines()
        assert lines[2].split() == ["0", "1"]
        assert lines[3].split() == ["0", "0", "1"]
        assert lines[5].split() == ["2", "4", "5"]

    def test_preview_3d(self, tmp_path, monkeypatch):
        path = _make_ndarray_file(tmp_path)
        monkeypatch.setattr(_LazyArray, "read", _raise)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "cube", head=2)
        assert "(4 x 3 x 2, float64; first 2 rows)" in text
        body = text.split("\n\n", 1)[1]
        assert body.startswith("[[[ 0.  1.]")
        assert body.endswith("[10. 11.]]]")
        assert "12." not in body

    def test_preview_str(self, tmp_path):
        path = _make_ndarray_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "names")
        lines = text.splitlines()
        assert [line.split()[1] for line in lines[3:]] == ["ab", "üc", "d"]

    def test_preview_global(self, tmp_path):
        path = _make_ndarray_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            text = _view.preview(exp, "gvec", use_global=True)
        assert text.startswith("global_analysis/gvec  (2, bool; first 2")
        assert text.splitlines()[3].split() == ["0", "True"]

    def test_preview_keeps_entry_unread(self, tmp_path, monkeypatch):
        path = _make_ndarray_file(tmp_path)
        with MethPrintExperiment.load(path) as exp:
            monkeypatch.setattr(_LazyArray, "read", _raise)
            _view.preview(exp, "vec")
            monkeypatch.undo()
            np.testing.assert_array_equal(
                exp.analysis["r0"]["vec"], np.arange(12.0)
            )
