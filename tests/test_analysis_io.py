# test_analysis_io.py

import h5py
import numpy as np
import pandas as pd
import pytest
from catella._analysis_io import (
    _analysis_group,
    _check_file_type,
    _read_entries,
    _read_file_type,
    _save_analysis,
    _write_entries,
)
from catella.experiment.methdata import MethPrintExperiment
from catella.h5_array import H5Array
from catella.simulation.results import SimDataset

from tests._helpers.exp import make_meth_exp
from tests._helpers.sim import make_dataset


def _arr(tmp_path, values, **labels):
    arr = H5Array.create(values.shape, dir=tmp_path, **labels)
    arr.write_batch(0, values.shape[0], values)
    return arr


def _load(path):
    with h5py.File(path, "r") as f:
        g = _analysis_group(f, "analysis")
        analysis = {region: _read_entries(g[region], path) for region in g}
        glob = _read_entries(_analysis_group(f, "global_analysis"), path)
    return analysis, glob


A = np.arange(6.0).reshape(2, 3)
B = np.ones((2, 3))


class TestAnalysisGroup:
    def test_returns_group(self, tmp_path):
        with h5py.File(tmp_path / "f.h5", "w") as f:
            f.create_group("analysis")
            f.create_group("analysis.new")
            assert _analysis_group(f, "analysis").name == "/analysis"

    def test_falls_back_to_staged(self, tmp_path):
        with h5py.File(tmp_path / "f.h5", "w") as f:
            f.create_group("analysis.new")
            assert _analysis_group(f, "analysis").name == "/analysis.new"


def _tagged(tmp_path, value=None):
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        if value is not None:
            f.attrs["catella_type"] = value
    return path


class TestReadFileType:
    @pytest.mark.parametrize("value", ["MethPrintExperiment", "SimDataset"])
    def test_returns_tag(self, tmp_path, value):
        assert _read_file_type(_tagged(tmp_path, value)) == value

    def test_saved_experiment(self, tmp_path):
        path = tmp_path / "exp.h5"
        make_meth_exp().save(path)
        assert _read_file_type(path) == "MethPrintExperiment"

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _read_file_type(tmp_path / "missing.h5")

    def test_not_hdf5(self, tmp_path):
        path = tmp_path / "x.h5"
        path.write_text("hello")
        with pytest.raises(ValueError, match="not an HDF5 file"):
            _read_file_type(path)

    def test_no_tag(self, tmp_path):
        with pytest.raises(ValueError, match="not a catella file"):
            _read_file_type(_tagged(tmp_path))

    def test_unknown_tag(self, tmp_path):
        with pytest.raises(ValueError, match="unknown catella_type"):
            _read_file_type(_tagged(tmp_path, "Foo"))


class TestCheckFileType:
    def test_match(self, tmp_path):
        with h5py.File(_tagged(tmp_path, "SimDataset"), "r") as f:
            _check_file_type(f, "SimDataset")

    def test_mismatch(self, tmp_path):
        path = _tagged(tmp_path, "SimDataset")
        with (
            h5py.File(path, "r") as f,
            pytest.raises(
                ValueError,
                match="is a SimDataset file, not a MethPrintExperiment",
            ),
        ):
            _check_file_type(f, "MethPrintExperiment")

    def test_no_tag(self, tmp_path):
        with (
            h5py.File(_tagged(tmp_path), "r") as f,
            pytest.raises(ValueError, match="not a catella file"),
        ):
            _check_file_type(f, "SimDataset")

    def test_unknown_tag(self, tmp_path):
        with (
            h5py.File(_tagged(tmp_path, "Foo"), "r") as f,
            pytest.raises(ValueError, match="unknown catella_type"),
        ):
            _check_file_type(f, "SimDataset")


class TestSaveAnalysis:
    @pytest.fixture
    def path(self, tmp_path):
        path = tmp_path / "exp.h5"
        _save_analysis(
            path,
            {"c1": {"a": _arr(tmp_path, A), "b": _arr(tmp_path, B)}},
            {"df": pd.DataFrame({"v": [1.0, 2.0]})},
        )
        return path

    def test_new_file_round_trip(self, path):
        analysis, glob = _load(path)
        assert set(analysis["c1"]) == {"a", "b"}
        np.testing.assert_array_equal(analysis["c1"]["a"].to_numpy(), A)
        pd.testing.assert_frame_equal(
            glob["df"], pd.DataFrame({"v": [1.0, 2.0]})
        )

    def test_resave_does_not_copy_stored_arrays(self, tmp_path):
        path = tmp_path / "big.h5"
        rng = np.random.default_rng(0)
        big = rng.random((2000, 500))
        _save_analysis(path, {"c1": {"x": _arr(tmp_path, big)}}, {})
        size = path.stat().st_size
        analysis, glob = _load(path)
        _save_analysis(path, analysis, glob)
        assert path.stat().st_size < 1.5 * size
        analysis, _ = _load(path)
        np.testing.assert_array_equal(analysis["c1"]["x"].to_numpy(), big)

    def test_swapped_keys(self, path):
        analysis, glob = _load(path)
        c1 = analysis["c1"]
        analysis["c1"] = {"a": c1["b"], "b": c1["a"]}
        _save_analysis(path, analysis, glob)
        analysis, _ = _load(path)
        np.testing.assert_array_equal(analysis["c1"]["a"].to_numpy(), B)
        np.testing.assert_array_equal(analysis["c1"]["b"].to_numpy(), A)

    def test_same_entry_under_two_keys(self, path):
        analysis, glob = _load(path)
        analysis["c1"]["a2"] = analysis["c1"]["a"]
        _save_analysis(path, analysis, glob)
        analysis, _ = _load(path)
        np.testing.assert_array_equal(analysis["c1"]["a2"].to_numpy(), A)

    def test_dropped_entry_removed(self, path):
        analysis, glob = _load(path)
        del analysis["c1"]["b"]
        _save_analysis(path, analysis, glob)
        analysis, _ = _load(path)
        assert set(analysis["c1"]) == {"a"}

    def test_entry_moved_to_global(self, path):
        analysis, glob = _load(path)
        glob["g"] = analysis["c1"].pop("a")
        _save_analysis(path, analysis, glob)
        analysis, glob = _load(path)
        assert set(analysis["c1"]) == {"b"}
        np.testing.assert_array_equal(glob["g"].to_numpy(), A)

    def test_labels_kept_when_linked(self, tmp_path):
        path = tmp_path / "exp.h5"
        arr = _arr(tmp_path, A, index=["r0", "r1"], columns=[5, 6, 7])
        _save_analysis(path, {"c1": {"a": arr}}, {})
        analysis, glob = _load(path)
        analysis["c1"]["z"] = analysis["c1"].pop("a")
        _save_analysis(path, analysis, glob)
        analysis, _ = _load(path)
        assert set(analysis["c1"]) == {"z"}
        assert list(analysis["c1"]["z"].index) == ["r0", "r1"]
        assert list(analysis["c1"]["z"].columns) == [5, 6, 7]

    def test_held_reference_usable_after_save(self, path):
        analysis, glob = _load(path)
        ref = analysis["c1"]["a"]
        analysis["c1"] = {"renamed": ref}
        _save_analysis(path, analysis, glob)
        assert ref.dataset_path == "/analysis/c1/renamed"
        np.testing.assert_array_equal(ref.to_numpy(), A)

    def test_write_extra_called_with_open_file(self, path):
        def write_extra(f):
            f.attrs["extra"] = 1

        analysis, glob = _load(path)
        _save_analysis(path, analysis, glob, write_extra=write_extra)
        with h5py.File(path, "r") as f:
            assert f.attrs["extra"] == 1

    def test_failure_keeps_file_and_references(self, path):
        def write_extra(f):
            raise RuntimeError("boom")

        analysis, glob = _load(path)
        ref = analysis["c1"]["a"]
        analysis["c1"] = {"renamed": ref}
        with pytest.raises(RuntimeError, match="boom"):
            _save_analysis(path, analysis, glob, write_extra=write_extra)
        np.testing.assert_array_equal(ref.to_numpy(), A)
        loaded, _ = _load(path)
        assert set(loaded["c1"]) == {"a", "b"}

    def test_recovers_from_staged_only_file(self, path):
        with h5py.File(path, "a") as f:
            f.move("analysis", "analysis.new")
        analysis, glob = _load(path)
        _save_analysis(path, analysis, glob)
        with h5py.File(path, "r") as f:
            assert "analysis" in f
            assert "analysis.new" not in f
        analysis, _ = _load(path)
        np.testing.assert_array_equal(analysis["c1"]["a"].to_numpy(), A)

    def test_clears_stale_staged_group(self, path):
        with h5py.File(path, "a") as f:
            f.create_group("analysis.new/junk")
        analysis, glob = _load(path)
        _save_analysis(path, analysis, glob)
        with h5py.File(path, "r") as f:
            assert "analysis.new" not in f
        analysis, _ = _load(path)
        assert set(analysis["c1"]) == {"a", "b"}

    def test_keep_unlisted_carries_over_regions(self, tmp_path):
        path = tmp_path / "exp.h5"
        _save_analysis(
            path,
            {"c1": {"a": _arr(tmp_path, A)}, "c2": {"b": _arr(tmp_path, B)}},
            {},
        )
        _save_analysis(
            path,
            {"c1": {"df": pd.DataFrame({"v": [1.0]})}},
            {},
            keep_unlisted=True,
        )
        analysis, _ = _load(path)
        assert set(analysis) == {"c1", "c2"}
        assert set(analysis["c1"]) == {"df"}
        np.testing.assert_array_equal(analysis["c2"]["b"].to_numpy(), B)

    def test_unlisted_regions_dropped_by_default(self, tmp_path):
        path = tmp_path / "exp.h5"
        _save_analysis(
            path,
            {"c1": {"a": _arr(tmp_path, A)}, "c2": {"b": _arr(tmp_path, B)}},
            {},
        )
        _save_analysis(path, {"c1": {}}, {})
        analysis, _ = _load(path)
        assert set(analysis) == {"c1"}

    def test_file_open_elsewhere_raises(self, path):
        analysis, glob = _load(path)
        other = H5Array.load_from(path, "analysis/c1/b")
        with pytest.raises(OSError, match="open elsewhere"):
            _save_analysis(path, analysis, glob)
        other.close()
        np.testing.assert_array_equal(analysis["c1"]["a"].to_numpy(), A)


class TestEntries:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "d.h5"
        arr = H5Array.create((2, 3), dtype=np.float64, dir=tmp_path)
        arr.write_batch(0, 2, np.arange(6.0).reshape(2, 3))
        df = pd.DataFrame({"v": [1.0, 2.0]})
        with h5py.File(path, "w") as f:
            parent = f.create_group("analysis")
            _write_entries(parent.create_group("c1"), {"arr": arr, "df": df})
        with h5py.File(path, "r") as f:
            entries = _read_entries(f["analysis/c1"], path)
        assert set(entries) == {"arr", "df"}
        assert isinstance(entries["arr"], H5Array)
        np.testing.assert_array_equal(
            entries["arr"].to_numpy(), np.arange(6.0).reshape(2, 3)
        )
        pd.testing.assert_frame_equal(entries["df"], df)

    def test_round_trip_labeled_array_is_one_entry(self, tmp_path):
        path = tmp_path / "d.h5"
        arr = H5Array.create(
            (2, 3), dir=tmp_path, index=["a", "b"], columns=[10, 20, 30]
        )
        with h5py.File(path, "w") as f:
            _write_entries(f.create_group("c1"), {"arr": arr})
        with h5py.File(path, "r") as f:
            entries = _read_entries(f["c1"], path)
        assert set(entries) == {"arr"}
        assert list(entries["arr"].index) == ["a", "b"]
        assert list(entries["arr"].columns) == [10, 20, 30]


NDARRAYS = {
    "bool": np.array([True, False, True]),
    "int8": np.array([[-1, 2], [3, 4]], dtype=np.int8),
    "uint32": np.array([1, 2**31], dtype=np.uint32),
    "float": np.array([1.5, np.nan, -np.inf]),
    "float32_3d": np.arange(24, dtype=np.float32).reshape(2, 3, 4),
    "complex": np.array([1 + 2j, -3j]),
    "unicode": np.array(["a", "üñï", ""], dtype="<U5"),
    "unicode_2d": np.array([["x", "yy"], ["zzz", "é"]]),
    "bytes": np.array([b"a", b"bc", b""]),
    "empty": np.zeros(0),
    "empty_2d": np.zeros((0, 3), dtype=np.int64),
    "big_endian": np.array([1.0, 2.0], dtype=">f8"),
}


def _exp_with(entries, glob=None):
    exp = make_meth_exp()
    for key, arr in entries.items():
        exp.analysis["chr1"][key] = arr
    for key, arr in (glob or {}).items():
        exp.global_analysis[key] = arr
    return exp


def _assert_same_array(got, want):
    assert type(got) is np.ndarray
    assert got.dtype == want.dtype
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


class TestNdarrayEntries:
    @pytest.mark.parametrize("key", list(NDARRAYS))
    def test_region_round_trip(self, tmp_path, key):
        path = tmp_path / "exp.h5"
        _exp_with({key: NDARRAYS[key]}).save(path)
        loaded = MethPrintExperiment.load(path)
        _assert_same_array(loaded.analysis["chr1"][key], NDARRAYS[key])

    @pytest.mark.parametrize("key", list(NDARRAYS))
    def test_global_round_trip(self, tmp_path, key):
        path = tmp_path / "exp.h5"
        _exp_with({}, {key: NDARRAYS[key]}).save(path)
        loaded = MethPrintExperiment.load(path)
        _assert_same_array(loaded.global_analysis[key], NDARRAYS[key])

    def test_mixed_with_dataframe(self, tmp_path):
        path = tmp_path / "exp.h5"
        df = pd.DataFrame({"v": [1.0, 2.0]})
        exp = _exp_with({"arr": NDARRAYS["float"]})
        exp.analysis["chr1"]["df"] = df
        exp.save(path)
        loaded = MethPrintExperiment.load(path)
        assert set(loaded.analysis["chr1"]) == {"arr", "df"}
        assert "arr" in loaded.analysis["chr1"]
        _assert_same_array(loaded.analysis["chr1"]["arr"], NDARRAYS["float"])
        pd.testing.assert_frame_equal(loaded.analysis["chr1"]["df"], df)

    def test_resave_unread_does_not_copy(self, tmp_path):
        path = tmp_path / "exp.h5"
        big = np.random.default_rng(0).random((2000, 500))
        _exp_with({"big": big}).save(path)
        size = path.stat().st_size
        loaded = MethPrintExperiment.load(path)
        loaded.save()
        assert path.stat().st_size < 1.5 * size
        _assert_same_array(loaded.analysis["chr1"]["big"], big)
        _assert_same_array(
            MethPrintExperiment.load(path).analysis["chr1"]["big"], big
        )

    def test_resave_keeps_in_place_change(self, tmp_path):
        path = tmp_path / "exp.h5"
        _exp_with({"x": np.zeros(3)}).save(path)
        loaded = MethPrintExperiment.load(path)
        loaded.analysis["chr1"]["x"][1] = 7.0
        loaded.save()
        _assert_same_array(
            MethPrintExperiment.load(path).analysis["chr1"]["x"],
            np.array([0.0, 7.0, 0.0]),
        )

    def test_resave_after_key_rename(self, tmp_path):
        path = tmp_path / "exp.h5"
        _exp_with({"a": NDARRAYS["int8"], "b": NDARRAYS["unicode"]}).save(
            path
        )
        loaded = MethPrintExperiment.load(path)
        ana = loaded.analysis["chr1"]
        ana["c"] = ana.pop("a")
        loaded.save()
        reloaded = MethPrintExperiment.load(path)
        assert set(reloaded.analysis["chr1"]) == {"b", "c"}
        _assert_same_array(reloaded.analysis["chr1"]["c"], NDARRAYS["int8"])
        _assert_same_array(
            reloaded.analysis["chr1"]["b"], NDARRAYS["unicode"]
        )

    def test_save_unread_to_new_path(self, tmp_path):
        path = tmp_path / "exp.h5"
        other = tmp_path / "other.h5"
        _exp_with({"x": NDARRAYS["float32_3d"]}).save(path)
        loaded = MethPrintExperiment.load(path)
        loaded.save(other)
        _assert_same_array(
            MethPrintExperiment.load(other).analysis["chr1"]["x"],
            NDARRAYS["float32_3d"],
        )
        _assert_same_array(
            loaded.analysis["chr1"]["x"], NDARRAYS["float32_3d"]
        )

    def test_other_object_blocks_in_place_save(self, tmp_path):
        path = tmp_path / "exp.h5"
        _exp_with({"x": NDARRAYS["float"]}).save(path)
        first = MethPrintExperiment.load(path)
        second = MethPrintExperiment.load(path)
        with pytest.raises(OSError, match="open elsewhere"):
            first.save()
        _assert_same_array(second.analysis["chr1"]["x"], NDARRAYS["float"])
        first.save()
        _assert_same_array(
            MethPrintExperiment.load(path).analysis["chr1"]["x"],
            NDARRAYS["float"],
        )

    def test_dataset_round_trip(self, tmp_path):
        dataset = make_dataset(tmp_path, nmol=3, nbp=10)
        dataset.analysis["chr1"]["x"] = NDARRAYS["unicode_2d"]
        dataset.global_analysis["g"] = NDARRAYS["complex"]
        dataset.save()
        loaded = SimDataset.load(dataset._dataset_file)
        _assert_same_array(
            loaded.analysis["chr1"]["x"], NDARRAYS["unicode_2d"]
        )
        _assert_same_array(loaded.global_analysis["g"], NDARRAYS["complex"])
