# test_io.py

from pathlib import Path

import h5py
import numpy as np
import pytest
from catella._jagged import _pack_jagged
from catella.simulation._io import (
    SimFileMapper,
    _read_attrs,
    _read_mcmc_file,
    _read_metadata,
    _read_settings,
    _read_tm_file,
    _tm_sample_fields,
    _write_mcmc_data,
    _write_mcmc_params,
    _write_metadata,
    _write_settings,
    _write_tm_samples,
)
from catella_cpp import Dump

from tests._helpers.sim import make_settings


def _metadata_kwargs(tmp_path, **overrides):
    kwargs = {
        "raw_dir": tmp_path / "raw",
        "nsim": 2,
        "method": "mcmc",
        "regions": ["c1", "c2"],
        "nmol": {"c1": 3, "c2": 1},
        "nbp": {"c1": 40, "c2": 50},
        "settings": make_settings(),
    }
    kwargs.update(overrides)
    return kwargs


class TestReadAttrs:
    def test_reads_named_attrs(self, tmp_path):
        with h5py.File(tmp_path / "f.h5", "w") as f:
            g = f.create_group("g")
            g.attrs["a"] = 1
            g.attrs["b"] = 2.5
            g.attrs["c"] = 3
            assert _read_attrs(g, ["a", "b"]) == {"a": 1, "b": 2.5}

    def test_missing_attr_raises(self, tmp_path):
        with (
            h5py.File(tmp_path / "f.h5", "w") as f,
            pytest.raises(KeyError),
        ):
            _read_attrs(f.create_group("g"), ["a"])

    def test_old_nucbp_attr_is_read_as_lnuc(self, tmp_path):
        with h5py.File(tmp_path / "f.h5", "w") as f:
            g = f.create_group("g")
            g.attrs["nucbp"] = 147
            assert _read_attrs(g, ["lnuc"]) == {"lnuc": 147}


class TestReadMCMCFile:
    def _write(self, path, values):
        with h5py.File(path, "w") as f:
            _write_mcmc_params(
                f, lnuc=147, nbp=40, llink=20, elink=1.0, mu=-1.0, seed=9
            )
            _write_mcmc_data(f, values)

    def test_reads_params_and_observables(self, tmp_path):
        path = tmp_path / "run.h5"
        flat, offset = _pack_jagged([np.array([3]), np.array([1, 200])])
        self._write(
            path,
            {
                "time": np.array([0, 1]),
                "energy": np.array([-1.0, -2.0]),
                "temp": np.array([1.0, 0.5]),
                "position_flat": flat,
                "position_offset": offset,
            },
        )
        out = _read_mcmc_file(path)
        assert out["lnuc"] == 147
        assert out["seed"] == 9
        np.testing.assert_array_equal(out["time"], [0, 1])
        np.testing.assert_array_equal(out["temp"], [1.0, 0.5])
        assert len(out["position"]) == 2
        np.testing.assert_array_equal(out["position"][1], [1, 200])

    def test_missing_observable_is_nan(self, tmp_path):
        path = tmp_path / "run.h5"
        flat, offset = _pack_jagged([np.array([3])])
        self._write(
            path,
            {
                "time": np.array([0]),
                "position_flat": flat,
                "position_offset": offset,
            },
        )
        out = _read_mcmc_file(path)
        assert np.isnan(out["energy"])
        assert np.isnan(out["temp"])


class TestReadTMFile:
    def test_round_trip_and_sample_fields(self, tmp_path):
        path = tmp_path / "tm.h5"
        _write_tm_samples(
            path,
            lnuc=147,
            nbp=300,
            llink=10,
            elink=1.0,
            mu=-2.0,
            logz=12.5,
            positions=[np.array([0, 160]), np.array([5])],
            energies=[-3.0, -1.5],
            seeds=[11, 22],
        )
        arrays = _read_tm_file(path)
        assert arrays["params"]["llink"] == 10
        assert arrays["logz"] == pytest.approx(12.5)

        sample = _tm_sample_fields(arrays, 1)
        assert sample["lnuc"] == 147
        assert sample["mu"] == pytest.approx(-2.0)
        assert sample["seed"] == 22
        assert sample["energy"] == pytest.approx(-1.5)
        assert sample["logz"] == pytest.approx(12.5)
        np.testing.assert_array_equal(sample["position"], [5])


class TestSimFileMapper:
    def test_mcmc_file_layout(self, tmp_path):
        mapper = SimFileMapper(tmp_path, total_mols=250)
        path = mapper.params_to_mcmc_file("chr1", 123, 4)
        expected = (
            tmp_path / "chr1" / "mol_100-199" / "mol_123"
            / "chr1_mol_123_run_04.h5"
        )
        assert path == expected

    def test_tm_file_layout(self, tmp_path):
        mapper = SimFileMapper(tmp_path, total_mols=250)
        path = mapper.params_to_tm_file("chr1", 7)
        assert path == tmp_path / "chr1" / "mol_000-099" / "chr1_mol_007_tm.h5"

    def test_file_to_params_round_trip(self, tmp_path):
        mapper = SimFileMapper(tmp_path, total_mols=50)
        path = mapper.params_to_mcmc_file("chrX", 12, 3)
        assert mapper.file_to_params(path) == ("chrX", 12, 3)

    def test_file_to_params_bad_name_raises(self, tmp_path):
        mapper = SimFileMapper(tmp_path, total_mols=50)
        with pytest.raises(ValueError):
            mapper.file_to_params(tmp_path / "a" / "b" / "c" / "x.h5")


class TestSettings:
    def test_round_trip(self, tmp_path):
        settings = make_settings(llink={"c1": 10, "c2": 15})
        with h5py.File(tmp_path / "f.h5", "w") as f:
            _write_settings(f.create_group("s"), settings)
            assert _read_settings(f["s"]) == settings

    def test_old_nucbp_attr_is_read_as_lnuc(self, tmp_path):
        settings = make_settings()
        with h5py.File(tmp_path / "f.h5", "w") as f:
            g = f.create_group("s")
            _write_settings(g, settings)
            g.attrs["nucbp"] = g.attrs["lnuc"]
            del g.attrs["lnuc"]
            assert _read_settings(g) == settings

    def test_none_fields_skipped(self, tmp_path):
        settings = make_settings(start_temp=None)
        with h5py.File(tmp_path / "f.h5", "w") as f:
            g = f.create_group("s")
            _write_settings(g, settings)
            assert "start_temp" not in g.attrs
            assert _read_settings(g) == settings


class TestMetadata:
    def test_round_trip(self, tmp_path):
        edata = {"c1": np.ones((3, 40)), "c2": np.zeros((1, 50))}
        seed_table = {
            "c1": np.arange(6, dtype=np.uint32).reshape(3, 2),
            "c2": np.array([[7, 8]], dtype=np.uint32),
        }
        kwargs = _metadata_kwargs(
            tmp_path,
            edata=edata,
            out_type=Dump.OutputType.All,
            seed=42,
            seed_table=seed_table,
        )
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **kwargs)
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        assert meta["raw_dir"] == tmp_path / "raw"
        assert meta["nsim"] == 2
        assert meta["method"] == "mcmc"
        assert meta["regions"] == ["c1", "c2"]
        assert meta["nmol"] == {"c1": 3, "c2": 1}
        assert meta["nbp"] == {"c1": 40, "c2": 50}
        assert meta["settings"] == kwargs["settings"]
        np.testing.assert_array_equal(meta["edata"]["c1"], edata["c1"])
        assert meta["out_type"] == Dump.OutputType.All
        assert meta["seed"] == 42
        np.testing.assert_array_equal(meta["seed_table"]["c2"], [[7, 8]])

    def test_old_eseq_key_is_read_as_edata(self, tmp_path):
        edata = {"c1": np.ones((3, 40)), "c2": np.zeros((1, 50))}
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **_metadata_kwargs(tmp_path, edata=edata))
            f["metadata"].move("edata", "eseq")
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        np.testing.assert_array_equal(meta["edata"]["c1"], edata["c1"])

    def test_optional_fields_default_to_none(self, tmp_path):
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **_metadata_kwargs(tmp_path))
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        for name in ("edata", "out_type", "seed", "seed_table", "spanned"):
            assert meta[name] is None

    def test_spanned_round_trip(self, tmp_path):
        spanned = {
            "c1": (
                np.array([[0, 10], [20, 40], [5, 30]]),
                np.array([0, 2, 2, 3]),
            ),
            "c2": None,
        }
        kwargs = _metadata_kwargs(tmp_path, spanned=spanned)
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **kwargs)
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        intervals, offset = meta["spanned"]["c1"]
        np.testing.assert_array_equal(intervals, spanned["c1"][0])
        np.testing.assert_array_equal(offset, spanned["c1"][1])
        assert meta["spanned"]["c2"] is None

    def test_spanned_all_none_is_not_written(self, tmp_path):
        kwargs = _metadata_kwargs(tmp_path, spanned={"c1": None, "c2": None})
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **kwargs)
            assert "spanned" not in f["metadata"]
        with h5py.File(tmp_path / "d.h5", "r") as f:
            assert _read_metadata(f)["spanned"] is None

    def test_existing_metadata_only_updates_raw_dir_and_nsim(self, tmp_path):
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **_metadata_kwargs(tmp_path, nsim=0))
            _write_metadata(
                f,
                **_metadata_kwargs(
                    tmp_path,
                    raw_dir=tmp_path / "moved",
                    nsim=5,
                    method="tm",
                    seed=1,
                ),
            )
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        assert meta["raw_dir"] == tmp_path / "moved"
        assert meta["nsim"] == 5
        assert meta["method"] == "mcmc"
        assert meta["seed"] is None

    def test_legacy_raw_path_and_method(self, tmp_path):
        with h5py.File(tmp_path / "d.h5", "w") as f:
            _write_metadata(f, **_metadata_kwargs(tmp_path))
            gmeta = f["metadata"]
            del gmeta.attrs["raw_dir"]
            del gmeta.attrs["method"]
            gmeta.attrs["raw_path"] = str(tmp_path / "old")
        with h5py.File(tmp_path / "d.h5", "r") as f:
            meta = _read_metadata(f)
        assert meta["raw_dir"] == Path(tmp_path / "old")
        assert meta["method"] == "mcmc"
