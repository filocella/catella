# test_results.py

from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
from catella.h5_array import H5Array
from catella.simulation._io import (
    _write_mcmc_data,
    _write_mcmc_params,
    _write_tm_samples,
)
from catella.simulation.results import (
    SimDataset,
    SimMCMCData,
    SimTMData,
    _read_tm_sample,
)

from tests._helpers.sim import make_dataset, make_meth_prob, make_settings


def _make_dataset(tmp_path, nmol=2, nsim=1, **kwargs):
    return make_dataset(
        tmp_path, nsim=nsim, meth_prob=make_meth_prob(nmol, 50), **kwargs
    )


def _file_type(path):
    with h5py.File(path, "r") as f:
        return f.attrs.get("catella_type")


class TestFileTypeTag:
    def test_run_writes_tag(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        assert _file_type(dataset._dataset_file) == "SimDataset"

    def test_save_new_file_writes_tag(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        out = tmp_path / "copy.h5"
        dataset.save(out)
        assert _file_type(out) == "SimDataset"

    def test_resave_keeps_tag(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        loaded = SimDataset.load(dataset._dataset_file)
        loaded.save()
        assert _file_type(dataset._dataset_file) == "SimDataset"

    def test_load_rejects_untagged(self, tmp_path):
        path = _make_dataset(tmp_path)._dataset_file
        with h5py.File(path, "a") as f:
            del f.attrs["catella_type"]
        with pytest.raises(ValueError, match="not a catella file"):
            SimDataset.load(path)

    def test_load_rejects_experiment_tag(self, tmp_path):
        path = _make_dataset(tmp_path)._dataset_file
        with h5py.File(path, "a") as f:
            f.attrs["catella_type"] = "MethPrintExperiment"
        with pytest.raises(
            ValueError,
            match="is a MethPrintExperiment file, not a SimDataset",
        ):
            SimDataset.load(path)


class TestOutTypeSeedPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=2, seed=42)
        loaded = SimDataset.load(dataset._dataset_file)

        assert loaded.out_type == dataset.out_type
        assert loaded.seed == dataset.seed
        assert (loaded.seed_table["chr1"] == dataset.seed_table["chr1"]).all()

    def test_load_with_new_raw_dir(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=1)
        moved = tmp_path / "moved_raw"
        dataset._raw_dir.rename(moved)

        with pytest.raises(FileNotFoundError):
            SimDataset.load(dataset._dataset_file)
        loaded = SimDataset.load(dataset._dataset_file, new_raw_dir=moved)

        assert loaded._raw_dir == moved.resolve()
        expected_seed = dataset.seed_table["chr1"][1, 0]
        assert loaded.raw["chr1", 1, 0].seed == expected_seed

    def test_legacy_dataset_defaults_to_none(self, tmp_path):
        dataset = SimDataset.create(
            regions=["chr1"],
            nmol={"chr1": 1},
            nsim=1,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "legacy",
        )
        dataset.save()
        loaded = SimDataset.load(dataset._dataset_file)

        assert loaded.out_type is None
        assert loaded.seed is None
        assert loaded.seed_table is None


class TestNoData:
    def _create(self, tmp_path, **kwargs):
        return SimDataset.create(
            regions=["chr1"],
            nmol={"chr1": 3},
            nsim=1,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "ds",
            **kwargs,
        )

    def test_defaults_to_all_false(self, tmp_path):
        dataset = self._create(tmp_path)
        np.testing.assert_array_equal(dataset.no_data["chr1"], [False] * 3)

    def test_legacy_file_loads_as_all_false(self, tmp_path):
        dataset = self._create(tmp_path, no_data={"chr1": [0, 1, 0]})
        dataset.save()
        with h5py.File(dataset._dataset_file, "a") as f:
            del f["metadata"]["no_data"]
        loaded = SimDataset.load(dataset._dataset_file)
        np.testing.assert_array_equal(loaded.no_data["chr1"], [False] * 3)

    def test_wrong_length_raises(self, tmp_path):
        with pytest.raises(ValueError, match="must have 3 entries, got 2"):
            self._create(tmp_path, no_data={"chr1": [False, True]})


class TestSaveInPlace:
    @pytest.fixture
    def path(self, tmp_path):
        dataset = SimDataset.create(
            regions=["chr1"],
            nmol={"chr1": 1},
            nsim=1,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "ds",
        )
        arr = H5Array.create((2, 3), dir=tmp_path)
        arr.write_batch(0, 2, np.arange(6.0).reshape(2, 3))
        dataset._analysis["chr1"]["sig"] = arr
        dataset.save()
        return Path(dataset._dataset_file)

    def test_resave_keeps_entries_and_size(self, path):
        size = path.stat().st_size
        loaded = SimDataset.load(path)
        loaded.save()
        assert path.stat().st_size < 1.5 * size
        reloaded = SimDataset.load(path)
        np.testing.assert_array_equal(
            reloaded.analysis["chr1"]["sig"].to_numpy(),
            np.arange(6.0).reshape(2, 3),
        )

    def test_held_reference_usable_after_save(self, path):
        loaded = SimDataset.load(path)
        ref = loaded.analysis["chr1"]["sig"]
        loaded.save()
        np.testing.assert_array_equal(
            ref.to_numpy(), np.arange(6.0).reshape(2, 3)
        )

    def test_interrupted_save_keeps_previous_analysis(self, path):
        loaded = SimDataset.load(path)
        loaded._analysis["chr1"]["df"] = pd.DataFrame({"v": [1.0]})
        with (
            patch(
                "catella._analysis_io._link_or_write",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            loaded.save()
        reloaded = SimDataset.load(path)
        assert set(reloaded.analysis["chr1"]) == {"sig"}
        assert loaded.analysis["chr1"]["sig"].shape == (2, 3)

    def test_file_open_elsewhere_raises(self, path):
        loaded = SimDataset.load(path)
        other = SimDataset.load(path)
        with pytest.raises(OSError, match="open elsewhere"):
            loaded.save()
        other.analysis["chr1"]["sig"].close()


class TestExtractMissingMolecules:
    def test_fully_missing_molecule_is_none_with_agg_func(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=3, nsim=2)
        for run in range(dataset.nsim):
            dataset.mcmc_file("chr1", 1, run).unlink()

        def count_agg(region, mol, raw_data):
            return sum(len(x) for x in raw_data)

        time = dataset.raw["chr1", 0, 0].time[-1]
        results = dataset.extract(
            time=time, obs="position", agg_func=count_agg
        )

        assert results["chr1"][1] is None
        assert results["chr1"][0] is not None
        assert results["chr1"][2] is not None

    def test_no_missing_molecules_when_all_files_present(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=3, nsim=1)

        def count_agg(region, mol, raw_data):
            return sum(len(x) for x in raw_data)

        time = dataset.raw["chr1", 0, 0].time[-1]
        results = dataset.extract(
            time=time, obs="position", agg_func=count_agg
        )

        assert all(v is not None for v in results["chr1"])

    @pytest.mark.parametrize("nworker", [1, 2])
    def test_partially_missing_molecule_aggregates_present_runs(
        self, tmp_path, nworker
    ):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=3)
        dataset.mcmc_file("chr1", 0, 1).unlink()

        def nrun_agg(region, mol, raw_data):
            return len(raw_data)

        time = dataset.raw["chr1", 0, 0].time[-1]
        results = dataset.extract(
            time=time, obs="position", nworker=nworker, agg_func=nrun_agg
        )

        assert results["chr1"] == [2, 3]


class TestExtractParallel:
    def test_matches_serial_without_agg_func(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=3, nsim=2)
        time = dataset.raw["chr1", 0, 0].time[-1]
        serial = dataset.extract(time=time, obs="energy")
        parallel = dataset.extract(
            time=time, obs="energy", nworker=2, batch_size=2
        )
        np.testing.assert_array_equal(parallel["chr1"], serial["chr1"])

    def test_matches_serial_with_agg_func(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=3, nsim=2)
        time = dataset.raw["chr1", 0, 0].time[-1]

        def count_agg(region, mol, raw_data):
            return sum(len(x) for x in raw_data)

        serial = dataset.extract(time=time, obs="position", agg_func=count_agg)
        parallel = dataset.extract(
            time=time,
            obs="position",
            nworker=2,
            batch_size=2,
            agg_func=count_agg,
        )
        assert parallel["chr1"] == serial["chr1"]

    @pytest.mark.parametrize("nworker", [1, 2])
    def test_agg_func_error_propagates(self, tmp_path, nworker):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=1)
        time = dataset.raw["chr1", 0, 0].time[-1]

        def bad_agg(region, mol, raw_data):
            raise RuntimeError("agg failed")

        with pytest.raises(RuntimeError, match="agg failed"):
            dataset.extract(
                time=time, obs="energy", nworker=nworker, agg_func=bad_agg
            )


class TestFindIncompleteRuns:
    def test_missing_run_detected(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=1)
        dataset.mcmc_file("chr1", 1, 0).unlink()

        incomplete = dataset.find_incomplete_runs()
        assert incomplete["missing"] == [("chr1", 1, 0)]
        assert incomplete["corrupted"] == []
        assert incomplete["truncated"] == []

    def test_corrupted_run_detected(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=1)
        dataset.mcmc_file("chr1", 1, 0).write_bytes(b"not valid hdf5")

        incomplete = dataset.find_incomplete_runs()
        assert incomplete["corrupted"] == [("chr1", 1, 0)]
        assert incomplete["missing"] == []
        assert incomplete["truncated"] == []

    def test_truncated_run_detected(self, tmp_path):
        dataset = _make_dataset(
            tmp_path,
            nmol=1,
            nsim=1,
            settings=make_settings(nsweep=10, print_freq=1),
        )
        sim_file = dataset.mcmc_file("chr1", 0, 0)
        with h5py.File(sim_file, "a") as f:
            # Truncate the recorded trajectory below the expected length
            # (nsweep // print_freq + 1 = 11 frames). All frame-aligned
            # datasets must shrink together for the file to stay readable
            # (only shorter, not corrupted).
            g = f["data"]
            for name in ("time", "energy", "temp"):
                data = g[name][:3]
                del g[name]
                g.create_dataset(name, data=data)
            del g["position_offset"]
            g.create_dataset(
                "position_offset", data=np.zeros(4, dtype=np.uint64)
            )

        incomplete = dataset.find_incomplete_runs()
        assert incomplete["truncated"] == [("chr1", 0, 0)]
        assert incomplete["missing"] == []
        assert incomplete["corrupted"] == []

    def test_complete_run_not_reported(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=1, nsim=1)
        incomplete = dataset.find_incomplete_runs()
        assert incomplete == {"missing": [], "corrupted": [], "truncated": []}

    def test_nworker_parallel_matches_serial(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=4, nsim=2)
        for region, mol, run in [("chr1", 0, 0), ("chr1", 2, 1)]:
            dataset.mcmc_file(region, mol, run).unlink()

        serial = dataset.find_incomplete_runs(nworker=1)
        parallel = dataset.find_incomplete_runs(nworker=4)

        assert set(serial["missing"]) == set(parallel["missing"])
        assert set(serial["corrupted"]) == set(parallel["corrupted"])
        assert set(serial["truncated"]) == set(parallel["truncated"])


class TestSimTMData:
    def test_requires_internal_flag(self):
        with pytest.raises(TypeError):
            SimTMData(lnuc=1, nbp=1, llink=1, elink=1.0, mu=1.0, seed=1)


def _tm_fields(**overrides):
    values = {
        "lnuc": 147,
        "nbp": 40,
        "llink": 20,
        "elink": 1.0,
        "mu": -1.0,
        "seed": 3,
        "position": np.array([1, 5]),
        "energy": -1.0,
        "logz": 2.0,
    }
    values.update(overrides)
    return values


def _mcmc_fields(**overrides):
    values = {
        "lnuc": 147,
        "nbp": 40,
        "llink": 20,
        "elink": 1.0,
        "mu": -1.0,
        "seed": 3,
        "time": np.array([0, 1]),
        "energy": np.array([0.0, 1.0]),
        "position": (np.array([1]), np.array([2])),
        "temp": np.array([1.0, 0.5]),
    }
    values.update(overrides)
    return values


class TestInitFields:
    def test_fields_set_from_unprefixed_names(self):
        sample = SimTMData._create(**_tm_fields())
        assert sample.lnuc == 147
        assert sample.logz == pytest.approx(2.0)
        np.testing.assert_array_equal(sample.position, [1, 5])

    def test_missing_internal_flag_raises_with_message(self):
        with pytest.raises(TypeError, match="SimMCMCData.load"):
            SimMCMCData(**_mcmc_fields())


class TestCheckRunParams:
    @pytest.mark.parametrize("cls", [SimMCMCData, SimTMData])
    @pytest.mark.parametrize("name", ["lnuc", "nbp", "seed"])
    def test_non_positive_raises(self, cls, name):
        make = _mcmc_fields if cls is SimMCMCData else _tm_fields
        with pytest.raises(ValueError, match="must be positive"):
            cls._create(**make(**{name: 0}))

    @pytest.mark.parametrize("cls", [SimMCMCData, SimTMData])
    def test_zero_llink_accepted(self, cls):
        make = _mcmc_fields if cls is SimMCMCData else _tm_fields
        assert cls._create(**make(llink=0)).llink == 0

    def test_mcmc_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            SimMCMCData._create(**_mcmc_fields(temp=np.array([1.0])))


class TestPublicRepr:
    def test_mcmc_names_public_fields(self):
        text = repr(SimMCMCData._create(**_mcmc_fields()))
        assert text == (
            "SimMCMCData(lnuc, nbp, llink, elink, mu, seed, time, "
            "energy, position, temp)"
        )

    def test_tm_names_public_fields(self):
        text = repr(SimTMData._create(**_tm_fields()))
        assert text == (
            "SimTMData(lnuc, nbp, llink, elink, mu, seed, position, "
            "energy, logz)"
        )


class TestLlinkValidation:
    @pytest.mark.parametrize("cls", [SimMCMCData, SimTMData])
    def test_negative_llink_raises(self, cls):
        with pytest.raises(ValueError, match="llink must be non-negative"):
            cls._create(lnuc=1, nbp=1, llink=-1, seed=1)

    @pytest.mark.parametrize("cls", [SimMCMCData, SimTMData])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"lnuc": 0, "nbp": 1, "seed": 1},
            {"lnuc": 1, "nbp": 0, "seed": 1},
            {"lnuc": 1, "nbp": 1, "seed": 0},
        ],
    )
    def test_other_values_must_be_positive(self, cls, kwargs):
        with pytest.raises(ValueError, match="must be positive"):
            cls._create(llink=0, **kwargs)


class TestWriteTMSamples:
    def test_write_and_read_back(self, tmp_path):
        out_file = tmp_path / "mol.h5"
        positions = [np.array([5, 20]), np.array([], dtype=int), np.array([7])]
        _write_tm_samples(
            out_file,
            lnuc=2,
            nbp=50,
            llink=3,
            elink=1.0,
            mu=0.5,
            logz=9.87,
            positions=positions,
            energies=[0.0, 1.0, 2.0],
            seeds=[100, 101, 102],
        )
        for i, pos in enumerate(positions):
            sample = _read_tm_sample(out_file, i)
            np.testing.assert_array_equal(sample.position, pos)
            assert sample.energy == pytest.approx(float(i))
            assert sample.seed == 100 + i
            assert sample.logz == pytest.approx(9.87)
            assert sample.lnuc == 2
            assert sample.nbp == 50
            assert sample.llink == 3
            assert sample.elink == pytest.approx(1.0)
            assert sample.mu == pytest.approx(0.5)

    def test_zero_samples(self, tmp_path):
        out_file = tmp_path / "mol.h5"
        _write_tm_samples(
            out_file,
            lnuc=2,
            nbp=50,
            llink=3,
            elink=1.0,
            mu=0.5,
            logz=1.0,
            positions=[],
            energies=[],
            seeds=[],
        )
        with h5py.File(out_file, "r") as f:
            assert len(f["data"]["energy"]) == 0

    def test_rejects_mismatched_lengths(self, tmp_path):
        with pytest.raises(ValueError):
            _write_tm_samples(
                tmp_path / "mol.h5",
                lnuc=2,
                nbp=50,
                llink=3,
                elink=1.0,
                mu=0.5,
                logz=1.0,
                positions=[np.array([1])],
                energies=[0.0, 1.0],
                seeds=[1],
            )


def _mcmc_values():
    return {
        "time": np.array([0, 1, 2], dtype=np.int64),
        "energy": np.array([0.0, -1.5, -2.5]),
        "temp": np.array([1.0, 0.5, 0.1]),
        "position_flat": np.array([5, 20, 7], dtype=np.int32),
        "position_offset": np.array([0, 2, 2, 3], dtype=np.uint64),
    }


def _write_mcmc_file(path, values):
    with h5py.File(path, "w") as f:
        _write_mcmc_params(
            f, lnuc=147, nbp=500, llink=20, elink=1.5, mu=-1.0, seed=42
        )
        _write_mcmc_data(f, values)


class TestWriteMCMCParams:
    def test_attrs_values_and_dtypes(self, tmp_path):
        path = tmp_path / "run.h5"
        _write_mcmc_file(path, _mcmc_values())
        with h5py.File(path, "r") as f:
            attrs = f["params"].attrs
            expected = {
                "lnuc": (147, np.int32),
                "nbp": (500, np.int32),
                "llink": (20, np.int32),
                "elink": (1.5, np.float64),
                "mu": (-1.0, np.float64),
                "seed": (42, np.uint64),
            }
            for name, (value, dtype) in expected.items():
                assert attrs[name] == value
                assert attrs[name].dtype == dtype

    def test_large_seed_round_trips(self, tmp_path):
        path = tmp_path / "run.h5"
        with h5py.File(path, "w") as f:
            _write_mcmc_params(
                f, lnuc=1, nbp=1, llink=1, elink=0.0, mu=0.0, seed=2**63
            )
        with h5py.File(path, "r") as f:
            assert int(f["params"].attrs["seed"]) == 2**63


class TestWriteMCMCData:
    def test_datasets_keep_values_and_dtypes(self, tmp_path):
        path = tmp_path / "run.h5"
        values = _mcmc_values()
        _write_mcmc_file(path, values)
        with h5py.File(path, "r") as f:
            assert set(f["data"]) == set(values)
            for name, arr in values.items():
                assert f["data"][name].dtype == arr.dtype
                np.testing.assert_array_equal(f["data"][name][()], arr)

    @pytest.mark.parametrize(
        "n, chunk", [(10, 10), (1024, 1024), (2500, 1024)]
    )
    def test_gzip_chunks_capped(self, tmp_path, n, chunk):
        path = tmp_path / "run.h5"
        _write_mcmc_file(path, {"time": np.arange(n, dtype=np.int64)})
        with h5py.File(path, "r") as f:
            dset = f["data/time"]
            assert dset.chunks == (chunk,)
            assert dset.compression == "gzip"
            assert dset.compression_opts == 4

    def test_empty_array_not_chunked(self, tmp_path):
        path = tmp_path / "run.h5"
        _write_mcmc_file(
            path, {"position_flat": np.array([], dtype=np.int32)}
        )
        with h5py.File(path, "r") as f:
            dset = f["data/position_flat"]
            assert dset.shape == (0,)
            assert dset.dtype == np.int32
            assert dset.chunks is None
            assert dset.compression is None

    def test_load_round_trip(self, tmp_path):
        path = tmp_path / "run.h5"
        values = _mcmc_values()
        _write_mcmc_file(path, values)
        data = SimMCMCData.load(path)
        assert data.lnuc == 147
        assert data.nbp == 500
        assert data.llink == 20
        assert data.seed == 42
        np.testing.assert_array_equal(data.time, values["time"])
        np.testing.assert_array_equal(data.energy, values["energy"])
        np.testing.assert_array_equal(data.temp, values["temp"])
        for got, want in zip(data.position, [[5, 20], [], [7]]):
            np.testing.assert_array_equal(got, want)

    def test_extract_round_trip(self, tmp_path):
        path = tmp_path / "run.h5"
        _write_mcmc_file(path, _mcmc_values())
        np.testing.assert_array_equal(
            SimMCMCData.extract(path, 0, "position"), [5, 20]
        )
        assert SimMCMCData.extract(path, 2, "energy") == pytest.approx(-2.5)


class TestTMDataset:
    def test_create_with_zero_nsim(self, tmp_path):
        dataset = SimDataset.create(
            regions="chr1",
            nmol=2,
            nsim=0,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "tm_dataset",
            method="tm",
        )
        assert dataset.method == "tm"
        assert dataset.nsim == 0
        with pytest.raises(ValueError):
            dataset.raw["chr1", 0, 0]

    def test_mcmc_requires_positive_nsim(self, tmp_path):
        with pytest.raises(ValueError):
            SimDataset.create(
                regions="chr1",
                nmol=2,
                nsim=0,
                nbp={"chr1": 50},
                settings=make_settings(),
                out_dir=tmp_path / "bad_dataset",
                method="mcmc",
            )

    def test_invalid_method_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            SimDataset.create(
                regions="chr1",
                nmol=1,
                nsim=1,
                nbp={"chr1": 50},
                settings=make_settings(),
                out_dir=tmp_path / "bad_method",
                method="not_a_method",
            )

    def _generate_tm_samples(self, dataset, region, mol, positions):
        combined = dataset.tm_file(region, mol)
        combined.parent.mkdir(parents=True, exist_ok=True)
        _write_tm_samples(
            combined,
            lnuc=dataset.settings["lnuc"],
            nbp=dataset.nbp[region],
            llink=dataset.settings["llink"],
            elink=dataset.settings["elink"],
            mu=dataset.settings["mu"],
            logz=5.0,
            positions=[np.array(pos) for pos in positions],
            energies=[float(run) for run in range(len(positions))],
            seeds=[run + 1 for run in range(len(positions))],
        )

    def test_raw_access_after_generating_samples(self, tmp_path):
        dataset = SimDataset.create(
            regions="chr1",
            nmol=2,
            nsim=3,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "tm_dataset2",
            method="tm",
        )
        self._generate_tm_samples(
            dataset, "chr1", 0, [[2], [4], [6]]
        )

        sample = dataset.raw["chr1", 0, 1]
        assert isinstance(sample, SimTMData)
        assert sample.energy == pytest.approx(1.0)
        np.testing.assert_array_equal(sample.position, [4])

        with pytest.raises(ValueError):
            dataset.raw["chr1", 1, 0]  # molecule 1 has no combined file

    def test_classify_run_tm(self, tmp_path):
        dataset = SimDataset.create(
            regions="chr1",
            nmol=1,
            nsim=2,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "tm_dataset3",
            method="tm",
        )
        incomplete = dataset.find_incomplete_runs()
        assert set(incomplete["missing"]) == {("chr1", 0, 0), ("chr1", 0, 1)}

        # Only 1 of the 2 requested samples was actually generated.
        self._generate_tm_samples(dataset, "chr1", 0, [[1]])

        incomplete = dataset.find_incomplete_runs()
        assert ("chr1", 0, 0) not in incomplete["missing"]
        assert ("chr1", 0, 1) in incomplete["missing"]

    def test_corrupted_combined_file(self, tmp_path):
        dataset = SimDataset.create(
            regions="chr1",
            nmol=1,
            nsim=1,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "tm_dataset4",
            method="tm",
        )
        combined = dataset.tm_file("chr1", 0)
        combined.parent.mkdir(parents=True, exist_ok=True)
        combined.write_bytes(b"not valid hdf5")

        incomplete = dataset.find_incomplete_runs()
        assert incomplete["corrupted"] == [("chr1", 0, 0)]

    def test_method_and_nsim_persist_through_save_load(self, tmp_path):
        dataset = SimDataset.create(
            regions="chr1",
            nmol=1,
            nsim=0,
            nbp={"chr1": 50},
            settings=make_settings(),
            out_dir=tmp_path / "tm_dataset5",
            method="tm",
        )
        dataset.save()
        loaded = SimDataset.load(dataset._dataset_file)
        assert loaded.method == "tm"
        assert loaded.nsim == 0

        # Simulate generating samples once, after initial (empty) save.
        self._generate_tm_samples(dataset, "chr1", 0, [[1], [2]])
        dataset._nsim = 2
        dataset.save()
        reloaded = SimDataset.load(dataset._dataset_file)
        assert reloaded.nsim == 2
        assert reloaded.raw["chr1", 0, 0].energy == pytest.approx(0.0)

    def test_legacy_dataset_defaults_to_mcmc(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=1, nsim=1)
        dataset.save()
        with h5py.File(dataset._dataset_file, "a") as f:
            del f["metadata"].attrs["method"]
        loaded = SimDataset.load(dataset._dataset_file)
        assert loaded.method == "mcmc"
