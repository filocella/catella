# sim.py

from types import SimpleNamespace

import numpy as np
from catella.simulation.config import SimSettings
from catella.simulation.engine import SimManager


def make_settings(**overrides):
    """Return small MCMC settings; keyword arguments override defaults."""
    defaults = {
        "lnuc": 147,
        "llink": 20,
        "elink": 1.0,
        "mu": -1.0,
        "start_temp": 1.0,
        "end_temp": 0.1,
        "cool_option": "linear",
        "nsweep": 5,
        "print_freq": 1,
        "emax": 5.0,
    }
    defaults.update(overrides)
    return SimSettings(**defaults)


def make_tm_settings(**overrides):
    """Return tiny TM settings; keyword arguments override defaults."""
    defaults = {
        "lnuc": 3,
        "llink": 2,
        "elink": 1.0,
        "mu": 0.5,
        "end_temp": 1.0,
        "emax": 5.0,
    }
    defaults.update(overrides)
    return SimSettings(**defaults)


def make_meth_prob(nmol=3, nbp=400, seed=0):
    """Return uniform random methylation probabilities."""
    return np.random.default_rng(seed).random((nmol, nbp))


def make_dataset(
    tmp_path,
    *,
    nmol=6,
    nbp=40,
    nsim=2,
    seed=1,
    meth_prob=None,
    settings=None,
    out_name="dataset",
    **run_kwargs,
):
    """Run a single-region MCMC simulation and return its dataset."""
    if meth_prob is None:
        meth_prob = make_meth_prob(nmol, nbp, seed)
    return SimManager(nworker=1, verbose=False).run(
        regions="chr1",
        nsim=nsim,
        settings=make_settings() if settings is None else settings,
        meth_prob=meth_prob,
        out_dir=tmp_path / out_name,
        seed=seed,
        **run_kwargs,
    )


def make_tm_dataset(
    tmp_path,
    *,
    nmol=3,
    nbp=20,
    nsim=0,
    seed=1,
    meth_prob=None,
    settings=None,
    out_name="tm_dataset",
    **run_kwargs,
):
    """Run a single-region TM calculation and return its dataset."""
    if meth_prob is None:
        meth_prob = make_meth_prob(nmol, nbp, seed)
    return SimManager(nworker=1, verbose=False).run(
        regions="chr1",
        nsim=nsim,
        method="tm",
        settings=make_tm_settings() if settings is None else settings,
        meth_prob=meth_prob,
        out_dir=tmp_path / out_name,
        seed=seed,
        **run_kwargs,
    )


def llink_exp(linker=10, nmol=50, nbp=200):
    """Return a stub experiment with nucleosomes spaced by `linker`."""
    energy = np.full((nmol, nbp), 5.0)
    energy[:, 0 : nbp - 4 : 5 + linker] = -20.0
    prob = 1.0 / (1.0 + np.exp(-energy))
    return SimpleNamespace(
        regions=("chr1",), analysis={"chr1": {"meth_prob": prob}}
    )


def llink_settings():
    """Return settings with an llink much larger than the stub spacing."""
    return SimSettings(
        lnuc=5, llink=99, elink=25.0, mu=0.0, end_temp=1.0, emax=100.0
    )
