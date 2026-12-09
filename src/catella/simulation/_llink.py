# _llink.py

import multiprocessing as mp
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from numbers import Integral

import numpy as np
import pandas as pd
from catella_cpp import NucPosTM
from scipy.special import logit

from catella._batches import _row_batches
from catella._warnings import _warn
from catella.simulation._inputs import (
    _check_fill_nan,
    _extent,
    _is_valid_llink,
    _prepare_block,
    _resolve_settings,
    _set_energy,
)

# Warn below this many molecules, as per-molecule estimates are noisy
_MIN_NMOL = 50

# Molecules per worker task; large enough that sending data is negligible
_CHUNK_NMOL = 200


def _resolve_llinks(llinks):
    """Validate candidate linker lengths and return them sorted and unique."""
    values = list(llinks)
    if not values:
        raise ValueError("llinks must not be empty")
    for value in values:
        if not _is_valid_llink(value):
            raise ValueError(
                f"llinks must be non-negative integers, got {value!r}"
            )
    return sorted({int(value) for value in values})


def _log_z(settings, llink, energy, nbp, extent=None):
    """
    Log partition function of one fiber at temperature 1, with
    nucleosomes kept in `extent` if given.
    """
    model = NucPosTM(
        settings.lnuc, nbp, llink, settings.elink, settings.mu, 1
    )
    _set_energy(model, energy, settings.emax, settings.lnuc, extent)
    model.solve(1.0)
    return model.getLogZ()


def _region_rows(
    arr, keep, max_nmol, rng, batch_size, lnuc, region, fill_nan
):
    """
    Rows of one region to use: kept, with data (a spanned base pair),
    and at most `max_nmol` of them, drawn at random.
    Partly-nan rows raise unless `fill_nan` is given.
    """
    usable = []
    for start, stop in _row_batches(0, arr.shape[0], batch_size):
        block = np.asarray(arr[start:stop, :], dtype=np.float64)
        _, no_data, _ = _prepare_block(block, lnuc, region, fill_nan)
        has_data = ~no_data
        if keep is not None:
            has_data &= keep[start:stop]
        usable.append(start + np.flatnonzero(has_data))
    rows = np.concatenate(usable) if usable else np.empty(0, dtype=np.int64)
    if max_nmol is not None and len(rows) > max_nmol:
        rows = np.sort(rng.choice(rows, size=max_nmol, replace=False))
    return rows


def _region_array(exp, region, prob_name):
    """Array of `prob_name` for one region, as an array or H5Array."""
    arr = exp.analysis[region][prob_name]
    if isinstance(arr, pd.DataFrame):
        arr = arr.to_numpy()
    return arr


def _chunk_evidence(settings, candidates, block, log_z0, extents=None):
    """
    Sum over the rows of `block` of log Z(data) - log Z(no data), one
    value per candidate. A row with an extent in `extents` keeps its
    nucleosomes in it; its prior log Z is that of a free fiber of the
    extent's length, cached per length and candidate.
    """
    nbp = block.shape[1]
    totals = np.zeros(len(candidates))
    cache = {}
    for r, row in enumerate(block):
        energy = logit(row).tolist()
        extent = None if extents is None else extents[r]
        for i, ll in enumerate(candidates):
            lz = _log_z(settings, ll, energy, nbp, extent)
            if extent is None:
                totals[i] += lz - log_z0[i]
                continue
            length = extent[1] - extent[0]
            if (length, ll) not in cache:
                # No nucleosome fits an extent shorter than lnuc
                cache[length, ll] = (
                    0.0
                    if length < settings.lnuc
                    else _log_z(settings, ll, [0.0] * length, length)
                )
            totals[i] += lz - cache[length, ll]
    return totals


def _chunk_jobs(
    exp, settings, candidates, prob_name, selected, fill_nan, occupy_read_ends
):
    """
    Yield `(region, block, log_z0, extents)` for each chunk of selected
    rows; `extents` is None if `occupy_read_ends`.
    """
    for region, rows in selected.items():
        arr = _region_array(exp, region, prob_name)
        nbp = arr.shape[1]
        zero = [0.0] * nbp
        log_z0 = [_log_z(settings, ll, zero, nbp) for ll in candidates]
        for start in range(0, len(rows), _CHUNK_NMOL):
            chunk = rows[start : start + _CHUNK_NMOL]
            block = np.asarray(arr[chunk, :], dtype=np.float64)
            block, _, spanned = _prepare_block(
                block, settings.lnuc, region, fill_nan
            )
            extents = None
            if not occupy_read_ends:
                extents = [_extent(spanned, r) for r in range(len(block))]
            yield region, block, log_z0, extents


def _run_chunks(jobs, settings, candidates, nworker):
    """Yield `(region, totals)` for each job, in submission order."""
    if nworker == 1:
        for region, *args in jobs:
            yield region, _chunk_evidence(settings, candidates, *args)
        return
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nworker, mp_context=ctx) as pool:
        pending = deque()
        for region, *args in jobs:
            future = pool.submit(
                _chunk_evidence, settings, candidates, *args
            )
            pending.append((region, future))
            if len(pending) >= 2 * nworker:
                done_region, done = pending.popleft()
                yield done_region, done.result()
        while pending:
            done_region, done = pending.popleft()
            yield done_region, done.result()


def _llink_evidence(
    exp,
    settings,
    *,
    llinks=range(0, 65, 5),
    prob_name="meth_prob",
    regions=None,
    max_nmol=None,
    seed=None,
    batch_size=20000,
    subset=None,
    nworker=1,
    fill_nan=None,
    occupy_read_ends=True,
):
    """
    Marginal likelihood of each candidate `llink`, per region.

    The evidence of a region is the sum over its molecules of
    log Z(data, llink) - log Z(no data, llink), at temperature 1. The
    second term is the normalization of the prior, which depends on
    `llink` and must not be dropped.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment; `prob_name` must be in `exp.analysis[region]`.
    settings : str or Path or SimSettings
        Provides `lnuc`, `elink`, `mu` and `emax`. `llink` is ignored.
    llinks : iterable of int, default range(0, 65, 5)
        Candidate linker lengths (bp).
    prob_name : str, default "meth_prob"
        The key to read from `exp.analysis[region]`.
    regions : str or iterable of str, optional
        Region(s) to include; all of `exp.regions` if None.
    max_nmol : int, optional
        If given, use a random sample of at most this many molecules per
        region.
    seed : int, optional
        Seed for the random sample of `max_nmol`.
    batch_size : int, default 20000
        Number of molecules read (and held in memory) per batch.
    subset : str, optional
        If given, excludes molecules dropped by
        `filter_dropout(subset=subset)` on the "test" source. Checked
        on every region before any work; a region whose subset keeps
        no molecule is skipped with a warning.
    nworker : int, default 1
        Number of parallel processes to spawn. The result does not
        depend on it.
    fill_nan : {"mean"}, float, or None, default None
        How to treat molecules that are nan at some but not all
        nucleosome start positions; see `SimManager.run`.
    occupy_read_ends : bool, default True
        See `SimManager.run`; if False, each molecule's nucleosomes stay
        in its extent, in both log Z terms.

    Returns
    -------
    pandas.DataFrame
        Columns `region`, `llink`, `evidence` and `nmol` (the number of
        molecules used), one row per region and candidate.

    Raises
    ------
    ValueError
        If `llinks` is empty or holds a value that is not a non-negative
        integer, if `max_nmol` is not positive, if `nworker` is not a
        positive integer, if a region has no usable molecules, if
        `fill_nan` is invalid, or if `fill_nan` is None and a molecule is
        nan at some but not all start positions.
    TypeError
        If `settings` is neither a path nor a SimSettings object.
    KeyError
        If `prob_name` or the subset named `subset` is missing.
    """
    settings = _resolve_settings(settings)
    candidates = _resolve_llinks(llinks)
    _check_fill_nan(fill_nan)
    if max_nmol is not None and max_nmol <= 0:
        raise ValueError(f"max_nmol must be positive, got {max_nmol}")
    if (
        not isinstance(nworker, Integral)
        or isinstance(nworker, bool)
        or nworker < 1
    ):
        raise ValueError(
            f"nworker must be a positive integer, got {nworker!r}"
        )
    if regions is None:
        regions = exp.regions
    elif isinstance(regions, str):
        regions = (regions,)
    if subset is not None:
        regions = exp._subset_regions(regions, subset)

    rng = np.random.default_rng(seed)
    selected = {}
    for region in regions:
        arr = _region_array(exp, region, prob_name)
        keep = None
        if subset is not None:
            keep = exp.is_kept(region, subset=subset)
        rows = _region_rows(
            arr,
            keep,
            max_nmol,
            rng,
            batch_size,
            settings.lnuc,
            region,
            fill_nan,
        )
        if len(rows) == 0:
            raise ValueError(f"region {region} has no usable molecules")
        selected[region] = rows

    jobs = _chunk_jobs(
        exp,
        settings,
        candidates,
        prob_name,
        selected,
        fill_nan,
        occupy_read_ends,
    )
    totals = {region: np.zeros(len(candidates)) for region in selected}
    for region, part in _run_chunks(jobs, settings, candidates, nworker):
        totals[region] += part
    records = [
        {
            "region": region,
            "llink": ll,
            "evidence": float(totals[region][i]),
            "nmol": len(rows),
        }
        for region, rows in selected.items()
        for i, ll in enumerate(candidates)
    ]
    return pd.DataFrame(records)


def _estimate_llink(exp, settings, *, llink_evid_name=None, **kwargs):
    """
    Maximize `_llink_evidence` per region; see `api.estimate_llink`.
    """
    settings = _resolve_settings(settings)
    if settings.end_temp != 1:
        _warn(
            "settings.end_temp is ignored; llink evidence uses temperature 1"
        )
    table = _llink_evidence(exp, settings, **kwargs)
    largest = table["llink"].max()
    best = {}
    for region, sub in table.groupby("region", sort=False):
        pick = int(sub.loc[sub["evidence"].idxmax(), "llink"])
        best[region] = pick
        if llink_evid_name is not None:
            exp.analysis[region][llink_evid_name] = sub[
                ["llink", "evidence", "nmol"]
            ].reset_index(drop=True)
        if pick == largest and sub["llink"].nunique() > 1:
            _warn(
                f"region {region}: best llink {pick} is the largest "
                "candidate; extend llinks"
            )
        nmol = int(sub["nmol"].iloc[0])
        if nmol < _MIN_NMOL:
            _warn(
                f"region {region}: llink estimated from {nmol} molecules; "
                "the estimate may be unreliable"
            )
    return best
