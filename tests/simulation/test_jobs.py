# test_jobs.py

import numpy as np
import pytest
from catella.simulation._jobs import (
    MCMCJob,
    TMJob,
    _check_seed_source,
    _compute_edata,
    _edata_bytes,
    _iter_mcmc_jobs,
    _iter_selected,
    _iter_tm_jobs,
    _job_seed,
    _mcmc_rerun_targets,
    _resolve_master_seed,
    _run_seeds,
    _seed_table,
    _tm_rerun_targets,
)
from catella.simulation.results import SimDataset
from catella_cpp import Dump, NucPosMCMC
from scipy.special import logit

from tests._helpers.sim import make_settings


def _make_dataset(tmp_path, *, nmol=3, nsim=2, method="mcmc", seed=7):
    regions = ["chr1", "chr2"]
    nmol_map = {region: nmol for region in regions}
    return SimDataset.create(
        regions=regions,
        nmol=nmol_map,
        nsim=nsim,
        nbp={region: 30 for region in regions},
        settings=make_settings(),
        out_dir=tmp_path / "ds",
        method=method,
        seed=seed,
        seed_table=_seed_table(seed, regions, nmol_map, nsim),
    )


def _meth_prob(nmol=3, nbp=30):
    rng = np.random.default_rng(0)
    return {
        "chr1": rng.uniform(0.1, 0.9, (nmol, nbp)),
        "chr2": rng.uniform(0.1, 0.9, (nmol, nbp)),
    }


class TestJobSeed:
    def test_deterministic(self):
        assert _job_seed(5, 0, 1, 2) == _job_seed(5, 0, 1, 2)

    @pytest.mark.parametrize(
        "other", [(6, 0, 1, 2), (5, 1, 1, 2), (5, 0, 2, 2), (5, 0, 1, 3)]
    )
    def test_depends_on_each_input(self, other):
        assert _job_seed(5, 0, 1, 2) != _job_seed(*other)

    def test_returns_python_int(self):
        assert type(_job_seed(5, 0, 1, 2)) is int


class TestResolveMasterSeed:
    def test_given_seed_returned(self):
        assert _resolve_master_seed(123) == 123

    def test_none_draws_seed_in_range(self):
        seed = _resolve_master_seed(None)
        assert isinstance(seed, int)
        assert 0 <= seed < 2**63


class TestSeedTable:
    def test_shape_dtype_and_values(self):
        nmol = {"a": 2, "b": 3}
        table = _seed_table(9, ["a", "b"], nmol, 4)
        assert list(table) == ["a", "b"]
        for region_idx, region in enumerate(["a", "b"]):
            arr = table[region]
            assert arr.shape == (nmol[region], 4)
            assert arr.dtype == np.uint32
            for mol in range(nmol[region]):
                for run in range(4):
                    assert arr[mol, run] == _job_seed(9, region_idx, mol, run)

    def test_zero_runs(self):
        table = _seed_table(9, ["a"], {"a": 2}, 0)
        assert table["a"].shape == (2, 0)


class TestCheckSeedSource:
    def test_passes_with_seed_table(self, tmp_path):
        _check_seed_source(_make_dataset(tmp_path), None)

    def test_passes_with_new_seed(self, tmp_path):
        dataset = SimDataset.create(
            regions=["chr1"],
            nmol={"chr1": 1},
            nsim=1,
            nbp={"chr1": 30},
            settings=make_settings(),
            out_dir=tmp_path / "legacy",
        )
        _check_seed_source(dataset, 3)

    def test_raises_without_seed_table(self, tmp_path):
        dataset = SimDataset.create(
            regions=["chr1"],
            nmol={"chr1": 1},
            nsim=1,
            nbp={"chr1": 30},
            settings=make_settings(),
            out_dir=tmp_path / "legacy",
        )
        with pytest.raises(ValueError, match="seed"):
            _check_seed_source(dataset, None)


class TestRunSeeds:
    def test_stored_seeds(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        seeds = _run_seeds(dataset, "chr2", 1, [1, 0])
        table = dataset.seed_table["chr2"]
        assert seeds == (int(table[1, 1]), int(table[1, 0]))

    def test_new_master_seed(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        seeds = _run_seeds(dataset, "chr2", 1, [0, 1], seed=42)
        assert seeds == (_job_seed(42, 1, 1, 0), _job_seed(42, 1, 1, 1))


class TestEdataBytes:
    def test_round_trip(self):
        row = np.array([0.2, 0.5, 0.8])
        out = np.frombuffer(_edata_bytes(row), dtype=np.float64)
        np.testing.assert_allclose(out, logit(row))


class TestComputeEdata:
    def test_matches_model_per_molecule(self):
        settings = make_settings()
        meth_prob = _meth_prob(nmol=2)
        edata = _compute_edata(settings, meth_prob, ["chr2"])
        assert list(edata) == ["chr2"]
        assert edata["chr2"].shape == meth_prob["chr2"].shape
        model = NucPosMCMC(147, 30, 20, 1.0, -1.0, 0)
        model.setEnergy(logit(meth_prob["chr2"][1]), 5.0)
        np.testing.assert_allclose(edata["chr2"][1], model.getDataEnergy())


class TestIterSelected:
    def test_selections_per_region(self):
        out = list(
            _iter_selected(
                ["a", "b"],
                {"a": 4, "b": 3},
                {"a": slice(1, 3), "b": [2, 0]},
            )
        )
        assert out == [("a", 1), ("a", 2), ("b", 2), ("b", 0)]

    def test_single_index(self):
        out = list(_iter_selected(["a"], {"a": 4}, {"a": 3}))
        assert out == [("a", 3)]

    def test_yields_python_ints(self):
        out = list(_iter_selected(["a"], {"a": 2}, {"a": slice(None)}))
        assert all(type(mol) is int for _, mol in out)


class TestIterMCMCJobs:
    def test_job_fields(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        settings = make_settings(llink={"chr1": 10, "chr2": 15})
        meth_prob = _meth_prob()
        targets = [("chr1", 0, 1), ("chr2", 2, 0)]
        jobs = list(
            _iter_mcmc_jobs(
                dataset, settings, meth_prob, targets, Dump.OutputType.All
            )
        )
        assert [(j.region, j.mol, j.run) for j in jobs] == targets
        for job, (region, mol, run) in zip(jobs, targets, strict=True):
            assert isinstance(job, MCMCJob)
            assert job.seed == int(dataset.seed_table[region][mol, run])
            assert job.settings == settings.for_region(region)
            assert job.out_type == Dump.OutputType.All
            assert job.out_file == dataset.mcmc_file(region, mol, run)
            assert job.edata == _edata_bytes(meth_prob[region][mol, :])

    def test_new_master_seed(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        jobs = list(
            _iter_mcmc_jobs(
                dataset,
                make_settings(),
                _meth_prob(),
                [("chr2", 1, 1)],
                Dump.OutputType.Energy,
                seed=11,
            )
        )
        assert jobs[0].seed == _job_seed(11, 1, 1, 1)

    def test_lazy(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        gen = _iter_mcmc_jobs(
            dataset,
            make_settings(),
            _meth_prob(),
            iter([("chr1", 0, 0)]),
            Dump.OutputType.All,
        )
        assert next(gen).mol == 0
        with pytest.raises(StopIteration):
            next(gen)


class TestIterTMJobs:
    def test_job_fields(self, tmp_path):
        dataset = _make_dataset(tmp_path, nsim=3, method="tm")
        settings = make_settings()
        meth_prob = _meth_prob()
        jobs = list(
            _iter_tm_jobs(dataset, settings, meth_prob, [("chr2", 1)])
        )
        assert len(jobs) == 1
        job = jobs[0]
        assert isinstance(job, TMJob)
        assert (job.region, job.mol) == ("chr2", 1)
        expected = tuple(int(s) for s in dataset.seed_table["chr2"][1, :])
        assert job.seeds == expected
        assert job.out_file == dataset.tm_file("chr2", 1)
        assert job.settings == settings.for_region("chr2")
        assert job.edata == _edata_bytes(meth_prob["chr2"][1, :])

    def test_new_master_seed(self, tmp_path):
        dataset = _make_dataset(tmp_path, nsim=2, method="tm")
        jobs = list(
            _iter_tm_jobs(
                dataset, make_settings(), _meth_prob(), [("chr1", 2)], 5
            )
        )
        assert jobs[0].seeds == (_job_seed(5, 0, 2, 0), _job_seed(5, 0, 2, 1))


class TestMCMCRerunTargets:
    def test_only_returned_as_list(self, tmp_path):
        dataset = _make_dataset(tmp_path)
        only = (t for t in [("chr1", 0, 1)])
        assert _mcmc_rerun_targets(dataset, only) == [("chr1", 0, 1)]

    def test_none_uses_incomplete_runs(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=2)
        targets = _mcmc_rerun_targets(dataset, None)
        expected = {
            (region, mol, run)
            for region in ("chr1", "chr2")
            for mol in range(2)
            for run in range(2)
        }
        assert set(targets) == expected
        assert len(targets) == len(expected)


class TestTMRerunTargets:
    def test_only_pairs_returned(self, tmp_path):
        dataset = _make_dataset(tmp_path, method="tm")
        only = [("chr1", 0), ("chr2", 2)]
        assert _tm_rerun_targets(dataset, only) == only

    def test_triplet_raises(self, tmp_path):
        dataset = _make_dataset(tmp_path, method="tm")
        with pytest.raises(ValueError):
            _tm_rerun_targets(dataset, [("chr1", 0, 0)])

    def test_none_uses_distinct_sorted_molecules(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=2, nsim=3, method="tm")
        targets = _tm_rerun_targets(dataset, None)
        assert targets == [("chr1", 0), ("chr1", 1), ("chr2", 0), ("chr2", 1)]
