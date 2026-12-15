# _qc.py

import numpy as np

from catella.experiment._calibration import _fold_contexts
from catella.experiment._contexts import (
    CONTEXT_NAMES,
    _channel_site_masks,
    _strand_assay_masks,
    _strand_site_masks,
)
from catella.experiment._controls import _streamed_call_count
from catella.experiment._filter import (
    _dropout_fracs,
    _source_coverage,
    _source_mol_strand,
)

_QC_SOURCES = ("test", "meth", "unmeth")
# qc column suffix and strand label of each strand fraction
_STRAND_KEYS = (
    ("plus", "+"),
    ("minus", "-"),
    ("both", "b"),
    ("unmapped", "."),
)


def _check_percentiles(percentiles):
    """
    Validate dropout percentiles.

    Parameters
    ----------
    percentiles : float or iterable of float
        Percentiles in [0, 100].

    Returns
    -------
    tuple of float

    Raises
    ------
    ValueError
        If `percentiles` is empty or has a value outside [0, 100].
    """
    qs = tuple(float(q) for q in np.atleast_1d(percentiles))
    if not qs:
        raise ValueError("percentiles must not be empty")
    bad = [q for q in qs if not 0.0 <= q <= 100.0]
    if bad:
        raise ValueError(f"percentiles must be in [0, 100], got {bad}")
    return qs


def _ratio(num, den):
    """`num / den`, or NaN if `den` is 0."""
    return float(num / den) if den else float("nan")


def _source_stats(
    exp, region, src, site_masks, percentiles, subset, span="full"
):
    """
    Molecule, strand, dropout and read-length statistics of one source.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment.
    region : str
        Region identifier.
    src : {"test", "meth", "unmeth"}
        Source to summarize.
    site_masks : dict of str to (np.ndarray, np.ndarray)
        From `_channel_site_masks` (`_contexts.py`).
    percentiles : tuple of float
        Dropout percentiles to report.
    subset : str or None
        Dropout subset; dropped molecules are left out.
    span : {"full", "calls", "read"}, default "full"
        As in `filter_mols`.

    Returns
    -------
    dict
        `nmol` (kept molecules), `strand` (`frac_plus`/`frac_minus`/
        `frac_both`/`frac_unmapped` over kept molecules),
        `frac_dropped`, `dropout` (percentiles
        per channel name, plus "all" pooled; NaN molecules left out),
        and `frac_read` (see `_frac_read`).
    """
    raw = exp.raw[region]
    source = raw.sources[src]
    nmol_all = source.nmol
    keep = exp.is_kept(region, which=src, subset=subset)
    strand = _source_mol_strand(source)
    kept = strand[keep]

    strand_fracs = {
        f"frac_{key}": _ratio((kept == s).sum(), len(kept))
        for key, s in _STRAND_KEYS
    }

    cov = _source_coverage(raw, region, src, site_masks, "drop", span)
    names = list(site_masks)
    frac, pooled = _dropout_fracs(cov, names)
    sel = keep & (strand != ".")

    def pct(x):
        x = x[sel]
        x = x[~np.isnan(x)]
        if not len(x):
            return [float("nan")] * len(percentiles)
        return [float(v) for v in np.percentile(x, percentiles)]

    dropout = {name: pct(frac[i]) for i, name in enumerate(names)}
    dropout["all"] = pct(pooled)
    return {
        "nmol": int(keep.sum()),
        "strand": strand_fracs,
        "frac_dropped": _ratio((~keep).sum(), nmol_all),
        "dropout": dropout,
        "frac_read": _frac_read(source, keep, raw.nbp),
    }


def _frac_read(source, keep, nbp):
    """
    Mean share of the region read by the kept molecules: read extent
    minus internal gaps, over `nbp`. None without read extents.
    """
    if source.mol_start is None or source.mol_end is None:
        return None
    start, end = source.mol_start, source.mol_end
    length = (end - start).astype(np.float64)
    if source.gaps is not None and source.gap_offset is not None:
        gaps, offset = source.gaps, source.gap_offset
        mol = np.repeat(np.arange(len(start)), np.diff(offset))
        a = np.maximum(gaps[:, 0], start[mol])
        b = np.minimum(gaps[:, 1], end[mol])
        length -= np.bincount(
            mol, weights=np.maximum(b - a, 0), minlength=len(start)
        )
    return _ratio(length[keep].sum(), keep.sum() * nbp)


def _channel_rates(
    exp, region, codes, sources, subset, batch_size, span="full"
):
    """
    Pooled methylation rate per channel and source.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment.
    region : str
        Region identifier.
    codes : tuple of int
        Channel codes, as from `_resolve_channels`.
    sources : list of str
        Sources present for `region`.
    subset : str or None
        Dropout subset; dropped molecules are left out.
    batch_size : int
        Molecules per streamed batch.
    span : {"full", "calls", "read"}, default "full"
        Forwarded to `_streamed_call_count`.

    Returns
    -------
    dict of str to dict of str to float
        Maps each source to `{channel name: rate}`.
    """
    ctx = _fold_contexts(exp, region, codes)
    assay = _strand_assay_masks(exp, region, ctx)
    rates = {}
    for src in sources:
        k, n = _streamed_call_count(
            exp, region, src, ctx, assay, batch_size, subset, span=span
        )
        rates[src] = {
            CONTEXT_NAMES[c]: _ratio(k[ctx == c].sum(), n[ctx == c].sum())
            for c in codes
        }
    return rates


def _rate_cols(rates, name):
    """`meth_frac_<src>` and `accessible_frac` of one channel."""
    cols = {
        f"meth_frac_{src}": rates[src][name]
        for src in ("test", "unmeth", "meth")
        if src in rates
    }
    if "meth" in rates and "unmeth" in rates:
        unmeth = rates["unmeth"][name]
        cols["accessible_frac"] = _ratio(
            rates["test"][name] - unmeth, rates["meth"][name] - unmeth
        )
    return cols


def _site_cols(site_masks, parts):
    """Site counts of the channels in `parts`."""
    return {
        "nsite": sum(
            int((site_masks[p][0] | site_masks[p][1]).sum()) for p in parts
        ),
        "nsite_plus": sum(int(site_masks[p][0].sum()) for p in parts),
        "nsite_minus": sum(int(site_masks[p][1].sum()) for p in parts),
    }


def _region_qc_rows(
    exp, region, codes, percentiles, subset, batch_size, span="full"
):
    """
    QC table rows of one region.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment.
    region : str
        Region identifier.
    codes : tuple of int
        Channel codes, as from `_resolve_channels`.
    percentiles : tuple of float
        Dropout percentiles to report.
    subset : str or None
        Dropout subset; dropped molecules are left out.
    batch_size : int
        Molecules per streamed batch.
    span : {"full", "calls", "read"}, default "full"
        As in `filter_mols`, for dropout and rates.

    Returns
    -------
    list of dict
        One row per channel, plus an "all" row if more than one
        channel. Columns are described in `MethPrintExperiment.qc`;
        columns of a missing control source are left out.

    Raises
    ------
    ValueError
        If `region` has no reference sequence or no test data.
    """
    raw = exp.raw[region]
    if raw.refseq is None:
        raise ValueError(
            f"no refseq available for region '{region}'; "
            "required to determine methylatable positions"
        )
    if raw.test is None:
        raise ValueError(f"no 'test' data available for region '{region}'")
    sources = [s for s in _QC_SOURCES if s in raw.sources]

    ctx = _fold_contexts(exp, region, codes)
    site_masks = _channel_site_masks(
        _strand_site_masks(exp, region, len(ctx)), ctx, codes
    )
    stats = {
        s: _source_stats(
            exp, region, s, site_masks, percentiles, subset, span
        )
        for s in sources
    }
    rates = _channel_rates(
        exp, region, codes, sources, subset, batch_size, span
    )

    names = list(site_masks)
    if len(names) > 1:
        names.append("all")
    rows = []
    for name in names:
        parts = list(site_masks) if name == "all" else [name]
        row = {"region": region, "channel": name}
        row.update(_site_cols(site_masks, parts))
        for s in sources:
            row[f"nmol_{s}"] = stats[s]["nmol"]
        for s in sources:
            for key, val in stats[s]["strand"].items():
                row[f"{key}_{s}"] = val
        for s in sources:
            row[f"frac_dropped_{s}"] = stats[s]["frac_dropped"]
        for s in sources:
            if stats[s]["frac_read"] is not None:
                row[f"frac_read_{s}"] = stats[s]["frac_read"]
        for s in sources:
            vals = stats[s]["dropout"][name]
            for q, val in zip(percentiles, vals, strict=True):
                row[f"dropout_{s}_p{q:g}"] = val
        if name != "all":
            row.update(_rate_cols(rates, name))
        rows.append(row)
    return rows
