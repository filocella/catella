# test_h5_utils.py

import os
import re
import shutil
import subprocess
import sys
from typing import ClassVar
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
from catella import h5_utils


class TestSaveLoadDf:
    def test_mixed_numeric_and_string_round_trip(self, tmp_path):
        df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0], "i": [4, 5, 6], "b": ["x", "y", "z"]}
        )
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        np.testing.assert_array_equal(loaded["a"].to_numpy(), df["a"])
        assert loaded["i"].dtype == df["i"].dtype
        assert loaded["i"].tolist() == [4, 5, 6]
        assert loaded["b"].tolist() == df["b"].tolist()
        assert list(loaded.columns) == ["a", "i", "b"]

    def test_all_string_round_trip(self, tmp_path):
        # No numeric columns at all -- save_df skips creating
        # 'num_values'; load_df must not assume it exists.
        df = pd.DataFrame({"b": ["x", "y", "z"]})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["b"].tolist() == df["b"].tolist()
        assert len(loaded) == 3

    def test_bool_column_round_trips_as_bool(self, tmp_path):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "keep": [True, False, True]})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["keep"].dtype == bool
        assert loaded["keep"].tolist() == [True, False, True]
        assert list(loaded.columns) == ["a", "keep"]

    def test_strings_stored_at_fixed_width(self, tmp_path):
        df = pd.DataFrame({"b": ["x", "yyy"]})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            assert f["df/str_b"].dtype == np.dtype("S3")

    def test_non_ascii_and_empty_strings_round_trip(self, tmp_path):
        df = pd.DataFrame({"b": ["naïve", "", "β"], "c": ["", "", ""]})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["b"].tolist() == ["naïve", "", "β"]
        assert loaded["c"].tolist() == ["", "", ""]

    def test_string_width_counts_utf8_bytes(self, tmp_path):
        df = pd.DataFrame({"b": ["a", "日本"]})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            assert f["df/str_b"].dtype == np.dtype("S6")
            loaded = h5_utils.load_df("df", f)
        assert loaded["b"].tolist() == ["a", "日本"]

    def test_object_column_with_ints_stored_as_text(self, tmp_path):
        df = pd.DataFrame({"b": pd.Series(["x", 5, "yz"], dtype=object)})
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            h5_utils.save_df("df", df, f)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["b"].tolist() == ["x", "5", "yz"]

    def test_old_vlen_float_layout_still_loads(self, tmp_path):
        dt = h5py.string_dtype(encoding="utf-8")
        path = tmp_path / "df.h5"
        with h5py.File(path, "w") as f:
            g = f.create_group("df")
            g.create_dataset("_column_order", data=["pos", "s"], dtype=dt)
            g.attrs["_column_index_dtype"] = "object"
            g.create_dataset("num_values", data=np.array([[1.0], [2.0]]))
            g.create_dataset("num_names", data=["pos"], dtype=dt)
            g.create_dataset("str_s", data=["+", "-"], dtype=dt)
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["pos"].tolist() == [1.0, 2.0]
        assert loaded["s"].tolist() == ["+", "-"]


def _load_str_column(tmp_path, data, **kwargs):
    with h5py.File(tmp_path / "s.h5", "w") as f:
        g = f.create_group("g")
        dt = h5py.string_dtype(encoding="utf-8")
        g.create_dataset("_column_order", data=["s"], dtype=dt)
        g.create_dataset("str_s", data=data, **kwargs)
        return h5_utils.load_df("g", f)


def _old_frame(values):
    df = pd.DataFrame()
    df["s"] = values
    df.columns = df.columns.astype(object)
    return df


class TestLoadDfStrings:
    @pytest.mark.parametrize(
        ("values", "dtype"),
        [
            (["+", "-", "+", "+", "-"], "S1"),
            (["é", "ab", "é", "", "ab"], "S8"),
            (["a", "bb", "a"], "S8"),
            (["abcdefghij", "é" * 5, "x", "abcdefghij"], "S12"),
            ([f"{i:05d}" for i in range(1000)], "S5"),
            (["a\x00b", "a", "a\x00b"], "S3"),
        ],
    )
    def test_fixed_width_matches_per_value_decode(
        self, tmp_path, values, dtype
    ):
        data = np.array([v.encode("utf-8") for v in values], dtype=dtype)
        loaded = _load_str_column(tmp_path, data)
        pd.testing.assert_frame_equal(loaded, _old_frame(values))

    def test_empty_column(self, tmp_path):
        loaded = _load_str_column(tmp_path, np.array([], dtype="S1"))
        pd.testing.assert_frame_equal(loaded, _old_frame([]))

    @pytest.mark.parametrize("dtype", ["S5", "S10"])
    def test_true_false_column_loads_as_bool(self, tmp_path, dtype):
        data = np.array([b"True", b"False", b"True"], dtype=dtype)
        loaded = _load_str_column(tmp_path, data)
        assert loaded["s"].dtype == bool
        assert loaded["s"].tolist() == [True, False, True]

    def test_mixed_true_and_text_stays_text(self, tmp_path):
        data = np.array([b"True", b"x", b"False"], dtype="S5")
        loaded = _load_str_column(tmp_path, data)
        pd.testing.assert_frame_equal(
            loaded, _old_frame(["True", "x", "False"])
        )

    def test_variable_length_strings(self, tmp_path):
        values = ["a", "é", "longer than eight bytes", "a"]
        loaded = _load_str_column(
            tmp_path, values, dtype=h5py.string_dtype(encoding="utf-8")
        )
        pd.testing.assert_frame_equal(loaded, _old_frame(values))

    @pytest.mark.parametrize("dtype", ["S2", "S10"])
    def test_invalid_utf8_raises(self, tmp_path, dtype):
        data = np.array([b"ok", b"\xff\xfe"], dtype=dtype)
        with pytest.raises(UnicodeDecodeError):
            _load_str_column(tmp_path, data)


class TestAppendableDF:
    SPEC: ClassVar[dict[str, str]] = {
        "i": "integer",
        "x": "numeric",
        "s": "S4",
    }

    def _write(self, path, chunks, spec=None, **kwargs):
        spec = self.SPEC if spec is None else spec
        with h5py.File(path, "w") as f:
            writer = h5_utils.AppendableDF(
                f, "df", columns=list(spec), dtypes=spec, **kwargs
            )
            for chunk in chunks:
                writer.append(chunk)
        return writer

    def test_integer_columns_round_trip_over_appends(self, tmp_path):
        path = tmp_path / "df.h5"
        writer = self._write(
            path,
            [
                pd.DataFrame({"i": [1, 2], "x": [0.5, 1.5], "s": ["a", "b"]}),
                pd.DataFrame({"i": [3], "x": [2.5], "s": ["c"]}),
            ],
        )
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert writer.nrows == 3
        assert list(loaded.columns) == ["i", "x", "s"]
        assert np.issubdtype(loaded["i"].dtype, np.integer)
        assert loaded["i"].tolist() == [1, 2, 3]
        assert loaded["x"].tolist() == [0.5, 1.5, 2.5]
        assert loaded["s"].tolist() == ["a", "b", "c"]

    def test_only_integer_columns(self, tmp_path):
        path = tmp_path / "df.h5"
        self._write(
            path,
            [pd.DataFrame({"i": [7, 8]})],
            spec={"i": "integer"},
        )
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["i"].tolist() == [7, 8]

    def test_zero_rows_still_loads(self, tmp_path):
        path = tmp_path / "df.h5"
        writer = self._write(path, [])
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert writer.nrows == 0
        assert len(loaded) == 0
        assert list(loaded.columns) == ["i", "x", "s"]

    def test_strings_stored_at_fixed_width(self, tmp_path):
        path = tmp_path / "df.h5"
        self._write(
            path,
            [
                pd.DataFrame({"i": [1], "x": [0.5], "s": ["a"]}),
                pd.DataFrame({"i": [2], "x": [0.5], "s": ["abcd"]}),
            ],
        )
        with h5py.File(path, "r") as f:
            assert f["df/str_s"].dtype == np.dtype("S4")
            loaded = h5_utils.load_df("df", f)
        assert loaded["s"].tolist() == ["a", "abcd"]

    def test_non_ascii_strings_round_trip_over_appends(self, tmp_path):
        path = tmp_path / "df.h5"
        self._write(
            path,
            [
                pd.DataFrame({"i": [1], "x": [0.5], "s": ["β"]}),
                pd.DataFrame({"i": [2, 3], "x": [1.5, 2.5], "s": ["ab", ""]}),
            ],
        )
        with h5py.File(path, "r") as f:
            loaded = h5_utils.load_df("df", f)
        assert loaded["s"].tolist() == ["β", "ab", ""]

    def test_default_compression_is_gzip(self, tmp_path):
        path = tmp_path / "df.h5"
        self._write(
            path, [pd.DataFrame({"i": [1], "x": [0.5], "s": ["a"]})]
        )
        with h5py.File(path, "r") as f:
            for key in ("int_i", "num_values", "str_s"):
                assert f[f"df/{key}"].compression == "gzip"

    def test_lzf_compression_round_trips(self, tmp_path):
        path = tmp_path / "df.h5"
        self._write(
            path,
            [
                pd.DataFrame({"i": [1, 2], "x": [0.5, 1.5], "s": ["a", "b"]}),
                pd.DataFrame({"i": [3], "x": [2.5], "s": ["cd"]}),
            ],
            compression="lzf",
        )
        with h5py.File(path, "r") as f:
            for key in ("int_i", "num_values", "str_s"):
                assert f[f"df/{key}"].compression == "lzf"
            loaded = h5_utils.load_df("df", f)
        assert loaded["i"].tolist() == [1, 2, 3]
        assert loaded["x"].tolist() == [0.5, 1.5, 2.5]
        assert loaded["s"].tolist() == ["a", "b", "cd"]

    def test_value_over_width_raises(self, tmp_path):
        with pytest.raises(ValueError, match="fixed width 4"):
            self._write(
                tmp_path / "df.h5",
                [pd.DataFrame({"i": [1], "x": [0.5], "s": ["abcde"]})],
            )

    @pytest.mark.parametrize("kind", ["string", "S0", "S", "float", "U4"])
    def test_unknown_kind_raises(self, tmp_path, kind):
        with h5py.File(tmp_path / "df.h5", "w") as f:
            with pytest.raises(ValueError, match="unknown kind"):
                h5_utils.AppendableDF(
                    f, "df", columns=["s"], dtypes={"s": kind}
                )
            assert "df" not in f

    def _source(self, f, name, chunks, spec=None):
        spec = self.SPEC if spec is None else spec
        writer = h5_utils.AppendableDF(
            f, name, columns=list(spec), dtypes=spec, compression="lzf"
        )
        for chunk in chunks:
            writer.append(chunk)
        return f[name]

    def test_append_group_matches_append_of_loaded_frame(self, tmp_path):
        chunks = [
            [pd.DataFrame({"i": [1, 2], "x": [0.5, 1.5], "s": ["β", "ab"]})],
            [],
            [
                pd.DataFrame({"i": [3], "x": [2.5], "s": [""]}),
                pd.DataFrame({"i": [4, 5], "x": [3.5, 4.5], "s": ["a", "β"]}),
            ],
        ]
        extra = pd.DataFrame({"i": [9], "x": [9.5], "s": ["z"]})
        with h5py.File(tmp_path / "df.h5", "w") as f:
            sources = [
                self._source(f, f"src{k}", c) for k, c in enumerate(chunks)
            ]
            spec = self.SPEC
            by_group = h5_utils.AppendableDF(
                f, "by_group", columns=list(spec), dtypes=spec
            )
            by_frame = h5_utils.AppendableDF(
                f, "by_frame", columns=list(spec), dtypes=spec
            )
            for src in sources:
                by_group.append_group(src)
                by_frame.append(h5_utils.load_df(src.name, f))
                by_group.append(extra)
                by_frame.append(extra)
            assert by_group.nrows == by_frame.nrows == 8
            pd.testing.assert_frame_equal(
                h5_utils.load_df("by_group", f),
                h5_utils.load_df("by_frame", f),
            )

    def test_append_group_narrower_strings(self, tmp_path):
        spec = {"i": "integer", "x": "numeric", "s": "S2"}
        with h5py.File(tmp_path / "df.h5", "w") as f:
            src = self._source(
                f,
                "src",
                [pd.DataFrame({"i": [1], "x": [0.5], "s": ["ab"]})],
                spec,
            )
            dst = h5_utils.AppendableDF(
                f, "dst", columns=list(self.SPEC), dtypes=self.SPEC
            )
            dst.append_group(src)
            loaded = h5_utils.load_df("dst", f)
        assert loaded["s"].tolist() == ["ab"]

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            ({"x": "numeric", "i": "integer", "s": "S4"}, "columns must"),
            ({"i": "numeric", "x": "integer", "s": "S4"}, "datasets must"),
            ({"i": "integer", "x": "numeric", "s": "S8"}, "fixed width 4"),
        ],
    )
    def test_append_group_mismatch_raises(self, tmp_path, spec, match):
        chunk = pd.DataFrame({"i": [1], "x": [0.5], "s": ["ab"]})
        with h5py.File(tmp_path / "df.h5", "w") as f:
            src = self._source(f, "src", [chunk], spec)
            dst = h5_utils.AppendableDF(
                f, "dst", columns=list(self.SPEC), dtypes=self.SPEC
            )
            with pytest.raises(ValueError, match=match):
                dst.append_group(src)
            assert dst.nrows == 0
            assert f["dst/int_i"].shape == (0,)

    def test_append_group_rejects_bool_columns(self, tmp_path):
        df = pd.DataFrame({"i": [1], "x": [0.5], "s": [True]})
        with h5py.File(tmp_path / "df.h5", "w") as f:
            h5_utils.save_df("src", df, f)
            dst = h5_utils.AppendableDF(
                f, "dst", columns=list(self.SPEC), dtypes=self.SPEC
            )
            with pytest.raises(ValueError, match="datasets must"):
                dst.append_group(f["src"])

    def test_append_value_over_width_writes_nothing(self, tmp_path):
        with h5py.File(tmp_path / "df.h5", "w") as f:
            dst = h5_utils.AppendableDF(
                f, "dst", columns=list(self.SPEC), dtypes=self.SPEC
            )
            with pytest.raises(ValueError, match="fixed width 4"):
                dst.append(
                    pd.DataFrame({"i": [1], "x": [0.5], "s": ["abcde"]})
                )
            assert f["dst/int_i"].shape == (0,)
            assert f["dst/num_values"].shape == (0, 1)


class TestFreshTmpDir:
    def test_registers_atexit_fallback_cleanup(self):
        # Guards against a leaked dir if the caller is interrupted
        # before registering its own cleanup (e.g. weakref.finalize).
        with patch("catella.h5_utils.atexit.register") as mock_register:
            path = h5_utils.fresh_tmp_dir()
        try:
            assert os.path.isdir(path)
            mock_register.assert_called_once_with(
                shutil.rmtree, path, ignore_errors=True
            )
        finally:
            shutil.rmtree(path, ignore_errors=True)

    def test_name_encodes_host_and_pid(self, tmp_path):
        path = h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        name = os.path.basename(path)
        assert os.path.dirname(path) == str(tmp_path)
        assert re.fullmatch(
            r"catella_\d{8}_\d{6}_[A-Za-z0-9-]+_\d+_[0-9a-f]{8}", name
        )
        assert f"_{h5_utils._host_tag()}_{os.getpid()}_" in name


def _dead_pid():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _make(base, host, pid):
    path = base / f"catella_20260101_000000_{host}_{pid}_0123abcd"
    path.mkdir()
    return path


class TestSweepStale:
    @pytest.fixture(autouse=True)
    def _fresh_swept(self, monkeypatch):
        monkeypatch.setattr(h5_utils, "_SWEPT", set())

    def test_removes_dead_pid_same_host(self, tmp_path):
        stale = _make(tmp_path, h5_utils._host_tag(), _dead_pid())
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert not stale.exists()

    def test_keeps_live_pid(self, tmp_path):
        live = _make(tmp_path, h5_utils._host_tag(), os.getppid())
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert live.exists()

    def test_keeps_other_host(self, tmp_path):
        other = _make(tmp_path, "some-other-host", _dead_pid())
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert other.exists()

    def test_keeps_legacy_and_unrelated_dirs(self, tmp_path):
        legacy = tmp_path / "catella_20260916_201042_a4f8f4ed"
        unrelated = tmp_path / "not_catella"
        legacy.mkdir()
        unrelated.mkdir()
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert legacy.exists()
        assert unrelated.exists()

    def test_sweeps_once_per_base(self, tmp_path):
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        stale = _make(tmp_path, h5_utils._host_tag(), _dead_pid())
        h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert stale.exists()

    def test_scandir_error_is_swallowed(self, tmp_path):
        with patch("catella.h5_utils.os.scandir", side_effect=OSError):
            path = h5_utils.fresh_tmp_dir(base_dir=tmp_path)
        assert os.path.isdir(path)
