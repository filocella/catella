# _filter.py

import numpy as np
import pandas as pd

from catella._batches import _row_batches
from catella._warnings import _warn
from catella.containers import _SOURCE_NAMES
from catella.h5_array import H5Array


def _check_which(which):
    """
    Return `which` if it is a source name.

    Raises
    ------
    ValueError
        If `which` is not in `_SOURCE_NAMES`.
    """
    if which not in _SOURCE_NAMES:
        raise ValueError(
            f"which must be one of {list(_SOURCE_NAMES)}, got {which!r}"
        )
    return which


class _Pct(float):
    """A percentile bound in [0, 100], from a "q%" string."""


def _parse_bound(v):
    """`v` as a float in [0, 1], a `_Pct`, or None if invalid."""
    if isinstance(v, str):
        s = v.strip()
        try:
            q = float(s[:-1]) if s.endswith("%") else np.nan
        except ValueError:
            return None
        return _Pct(q) if 0.0 <= q <= 100.0 else None
    is_num = isinstance(v, (int, float, np.number))
    if isinstance(v, bool) or not is_num or not 0.0 <= v <= 1.0:
        return None
    return float(v)


def _check_range(name, pair):
    """
    Validate a `(lo, hi)` range of a per-molecule QC metric.

    Parameters
    ----------
    name : str
        Argument name, for error messages.
    pair : tuple of (float, str or None, float, str or None)
        Bounds in [0, 1], or "q%" for the q-th percentile (q in
        [0, 100]); None leaves that side unbounded.

    Returns
    -------
    (float, float)
        The bounds, with None as -inf (lo) or inf (hi) and "q%" as a
        `_Pct`, resolved per group by `_filter_rows`.

    Raises
    ------
    ValueError
        If `pair` is not a pair, a bound is neither None, a number in
        [0, 1] nor "q%" with q in [0, 100], or `lo` is greater than
        `hi` (checked if both are numbers or both percentiles).
    """
    try:
        lo, hi = pair
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a (lo, hi) pair, got {pair!r}"
        ) from None
    bounds = []
    for v, inf in ((lo, -np.inf), (hi, np.inf)):
        if v is None:
            bounds.append(inf)
            continue
        bound = _parse_bound(v)
        if bound is None:
            raise ValueError(
                f'{name} bounds must be None, in [0, 1] or "q%" with q '
                f"in [0, 100], got {pair!r}"
            )
        bounds.append(bound)
    same_kind = isinstance(bounds[0], _Pct) == isinstance(bounds[1], _Pct)
    if same_kind and bounds[0] > bounds[1]:
        raise ValueError(f"{name} must have lo <= hi, got {pair!r}")
    return bounds[0], bounds[1]


def _source_nmol(exp, region, which):
    """Number of `which` molecules of `region`, or None if it has none."""
    try:
        return len(exp.is_kept(region, which=which, subset=None))
    except KeyError:
        return None


def _check_source_rows(exp, region, data_name, matrix, which):
    """
    Check that `matrix` has one row per `which` molecule of `region`.

    Raises
    ------
    ValueError
        If the row count differs; names the sources whose molecule
        count matches, if any.
    """
    nrow = matrix.shape[0]
    nmol = _source_nmol(exp, region, which)
    if nrow == nmol:
        return
    msg = (
        f"'{data_name}' of region '{region}' has {nrow} rows, but "
        f"'{which}' has {nmol or 0} molecules; subset needs one row per "
        f"'{which}' molecule"
    )
    match = [
        s
        for s in _SOURCE_NAMES
        if s != which and _source_nmol(exp, region, s) == nrow
    ]
    if match:
        msg += "; pass " + " or ".join(f"which='{s}'" for s in match)
    raise ValueError(msg)


def _strand_of_mol(df, nmol):
    """
    One strand label per molecule, from the strands of its rows.

    Parameters
    ----------
    df : pd.DataFrame
        Raw long-format table with `mol_index`/`strand` columns.
    nmol : int
        Total molecule count; a `mol_index` absent from `df` (no rows
        at all) defaults to '.'.

    Returns
    -------
    np.ndarray of str
        Length `nmol`: '+' or '-' if the molecule's rows are on that
        strand only, 'b' if on both, '.' if on neither (as
        `_mol_strand_label` at ingest).
    """
    idx = df["mol_index"].to_numpy().astype(np.int64)
    row_strand = df["strand"].to_numpy().astype(str)
    plus = np.zeros(nmol, dtype=bool)
    minus = np.zeros(nmol, dtype=bool)
    plus[idx[row_strand == "+"]] = True
    minus[idx[row_strand == "-"]] = True
    strand = np.full(nmol, ".", dtype="<U1")
    strand[plus] = "+"
    strand[minus] = "-"
    strand[plus & minus] = "b"
    return strand


def _source_mol_strand(source):
    """
    Strand label of each molecule of one source.

    Parameters
    ----------
    source : SourceData
        One source of a region.

    Returns
    -------
    np.ndarray of str
        Length `source.nmol`, each one of '+', '-', 'b' (both
        strands), '.': the labels stored at ingest, or, for data
        without them, labels derived from the rows (see
        `_strand_of_mol`).
    """
    if source.mol_strand is not None:
        return np.asarray(source.mol_strand, dtype="<U1")
    return _strand_of_mol(source.data, source.nmol)


def _resolve_sources(raw, which):
    """
    Source name(s) to evaluate for dropout, on one region.

    Parameters
    ----------
    raw : MethPrintData
        Raw data block for one region.
    which : {"test", "meth", "unmeth"} or None
        Single source, or None for every source present.

    Returns
    -------
    list of str
    """
    if which is not None:
        return [which]
    return [src for src in ("test", "meth", "unmeth") if src in raw.sources]


def _covered_rows(pos, row_strand, plus_mask, minus_mask, unmapped_strand):
    """
    Whether each raw row falls on a site of its molecule's strand.

    Parameters
    ----------
    pos : np.ndarray
        int64, position of each row.
    row_strand : np.ndarray of str
        Strand label of each row's molecule, one of '+', '-', 'b'
        (both strands: sites of either strand), '.'.
    plus_mask, minus_mask : np.ndarray
        bool, sites on the '+' and '-' strand.
    unmapped_strand : {"union", "drop", "+", "-"}
        Sites used for unmapped ('.') rows; "drop" covers none.

    Returns
    -------
    np.ndarray
        bool, one per row.
    """
    in_plus = plus_mask[pos]
    in_minus = minus_mask[pos]
    covered = np.zeros(len(pos), dtype=bool)
    is_plus = row_strand == "+"
    is_minus = row_strand == "-"
    is_dot = row_strand == "."
    is_both = row_strand == "b"
    covered[is_plus] = in_plus[is_plus]
    covered[is_minus] = in_minus[is_minus]
    covered[is_both] = (in_plus | in_minus)[is_both]
    if unmapped_strand == "union":
        covered[is_dot] = (in_plus | in_minus)[is_dot]
    elif unmapped_strand == "+":
        covered[is_dot] = in_plus[is_dot]
    elif unmapped_strand == "-":
        covered[is_dot] = in_minus[is_dot]
    return covered


def _site_coverage(
    df,
    nmol,
    site_masks,
    unmapped_strand,
    span="full",
    extent=None,
    gaps=None,
    mol_strand=None,
    with_scores=False,
):
    """
    Per-molecule covered/total site counts, per site set.

    Each molecule is measured over `[lo, hi)`: the whole region
    (`span="full"`), its first to last call on a site of any set
    (`"calls"`), or its read extent (`"read"`). Sites inside its
    internal gaps are not counted, unless they have a call, as in
    `_read_sites`.

    Parameters
    ----------
    df : pd.DataFrame
        Raw long-format table with `mol_index`/`pos`/`strand` columns.
    nmol : int
        Number of molecules in this source.
    site_masks : dict of str to (np.ndarray, np.ndarray)
        Maps a name (an mtase or a channel) to its
        `(plus_mask, minus_mask)` site masks.
    unmapped_strand : {"union", "drop", "+", "-"}
        How to evaluate unmapped ('.') strand molecules.
    span : {"full", "calls", "read"}, default "full"
        Stretch of each molecule over which sites are counted.
    extent : (np.ndarray, np.ndarray), optional
        int64 half-open `(start, end)` per molecule; required if
        `span` is "read".
    gaps : (np.ndarray, np.ndarray), optional
        `(gaps, offset)` of the molecules' internal gaps (see
        `_interval_mask`), non-overlapping within a molecule.
    mol_strand : np.ndarray of str, optional
        Strand label per molecule (see `_source_mol_strand`); if None,
        derived from the rows (see `_strand_of_mol`). 'b' molecules
        use the sites of both strands.
    with_scores : bool, default False
        Whether to also sum `mod_qual` over the counted rows; needs a
        `mod_qual` column in `df`.

    Returns
    -------
    dict of str to tuple of np.ndarray
        Maps each name to `(covered, n_total)`, each length `nmol`:
        `covered` counts rows on that set's sites within the span (on
        each molecule's own strand); `n_total` is that set's site
        count for the molecule's strand within the span, without gap
        sites lacking a call. With `with_scores`, a third array
        `score_sum` (float64) sums `mod_qual` over the rows counted
        in `covered`.
    """
    strand = (
        _strand_of_mol(df, nmol)
        if mol_strand is None
        else np.asarray(mol_strand, dtype="<U1")
    )
    pos = df["pos"].to_numpy().astype(np.int64)
    mol_index = df["mol_index"].to_numpy().astype(np.int64)
    row_strand = strand[mol_index]
    if with_scores:
        qual = df["mod_qual"].to_numpy(dtype=np.float64)

    L = len(next(iter(site_masks.values()))[0]) if site_masks else 0
    lo, hi = _span_bounds(pos, mol_index, nmol, L, site_masks, span, extent)
    in_span = (pos >= lo[mol_index]) & (pos < hi[mol_index])
    in_gap = _rows_in_gaps(pos, mol_index, gaps, L)

    result = {}
    for name, (plus_mask, minus_mask) in site_masks.items():
        rows = in_span & _covered_rows(
            pos, row_strand, plus_mask, minus_mask, unmapped_strand
        )
        covered = np.bincount(mol_index[rows], minlength=nmol)

        if unmapped_strand == "+":
            dot_mask = plus_mask
        elif unmapped_strand == "-":
            dot_mask = minus_mask
        else:
            dot_mask = plus_mask | minus_mask
        both_mask = plus_mask | minus_mask
        cum = np.stack(
            [
                np.concatenate([[0], np.cumsum(m)])
                for m in (plus_mask, minus_mask, dot_mask, both_mask)
            ]
        )
        which = np.select(
            [strand == "+", strand == "-", strand == "b"], [0, 1, 3], 2
        )
        total = cum[which, hi] - cum[which, lo]
        if gaps is not None:
            total -= _gap_sites(cum, which, lo, hi, gaps)
            total += np.bincount(mol_index[rows & in_gap], minlength=nmol)

        if with_scores:
            score_sum = np.bincount(
                mol_index[rows], weights=qual[rows], minlength=nmol
            )
            result[name] = (covered, total, score_sum)
        else:
            result[name] = (covered, total)
    return result


def _source_coverage(
    raw, region, src, site_masks, unmapped_strand, span, with_scores=False
):
    """
    `_site_coverage` of one source, with its stored extents and gaps.

    Parameters
    ----------
    raw : MethPrintData
        Raw data block of `region`.
    region : str
        Region identifier, for error messages.
    src : {"test", "meth", "unmeth"}
        Source to evaluate.
    site_masks, unmapped_strand, span, with_scores
        As in `_site_coverage`.

    Returns
    -------
    dict of str to (np.ndarray, np.ndarray)
        As `_site_coverage`.

    Raises
    ------
    ValueError
        If `src` is missing for `region`, or `span` is "read" and `src`
        has no stored read extents.
    """
    source = raw.sources.get(src)
    if source is None:
        raise ValueError(f"no '{src}' data available for region '{region}'")
    extent = None
    if span == "read":
        if source.mol_start is None or source.mol_end is None:
            raise ValueError(
                f"span='read' requires read extents, but '{src}' on "
                f"region '{region}' has none; reload the raw data with "
                "load_raw and wrap=False"
            )
        extent = (source.mol_start, source.mol_end)
    gaps = None
    if source.gaps is not None and source.gap_offset is not None:
        gaps = (source.gaps, source.gap_offset)
    return _site_coverage(
        source.data,
        source.nmol,
        site_masks,
        unmapped_strand,
        span=span,
        extent=extent,
        mol_strand=_source_mol_strand(source),
        gaps=gaps,
        with_scores=with_scores,
    )


def _span_bounds(pos, mol_index, nmol, L, site_masks, span, extent):
    """
    Per-molecule half-open bounds `[lo, hi)` of `span` (see
    `_site_coverage`); `(0, 0)` for a molecule with nothing in it.
    """
    if span == "full":
        return np.zeros(nmol, dtype=np.int64), np.full(nmol, L, np.int64)
    if span == "read":
        start, end = extent
        return start.astype(np.int64), end.astype(np.int64)
    on_site = np.zeros(len(pos), dtype=bool)
    for plus_mask, minus_mask in site_masks.values():
        on_site |= (plus_mask | minus_mask)[pos]
    lo = np.full(nmol, L, dtype=np.int64)
    hi = np.zeros(nmol, dtype=np.int64)
    np.minimum.at(lo, mol_index[on_site], pos[on_site])
    np.maximum.at(hi, mol_index[on_site], pos[on_site] + 1)
    empty = lo >= hi
    lo[empty] = 0
    hi[empty] = 0
    return lo, hi


def _rows_in_gaps(pos, mol_index, gaps, L):
    """Whether each row lies inside an internal gap of its molecule."""
    if gaps is None or len(gaps[0]) == 0:
        return np.zeros(len(pos), dtype=bool)
    flat, offset = gaps
    gmol = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    gkey = gmol * (L + 1) + flat[:, 0]
    order = np.argsort(gkey, kind="stable")
    gkey, gmol, gend = gkey[order], gmol[order], flat[order, 1]
    j = np.searchsorted(gkey, mol_index * (L + 1) + pos, side="right") - 1
    valid = j >= 0
    j = np.maximum(j, 0)
    return valid & (gmol[j] == mol_index) & (pos < gend[j])


def _gap_sites(cum, which, lo, hi, gaps):
    """
    Per-molecule number of sites inside its gaps and within `[lo, hi)`,
    from cumulative site counts `cum` (rows: '+', '-', '.', 'b') picked by
    `which`.
    """
    flat, offset = gaps
    nmol = len(lo)
    gmol = np.repeat(np.arange(nmol), np.diff(offset))
    a = np.maximum(flat[:, 0], lo[gmol])
    b = np.minimum(flat[:, 1], hi[gmol])
    b = np.maximum(a, b)
    counts = cum[which[gmol], b] - cum[which[gmol], a]
    return np.bincount(gmol, weights=counts, minlength=nmol).astype(np.int64)


def _dropout_fracs(cov, names):
    """
    Per-site-set and pooled dropout fractions from coverage counts.

    Parameters
    ----------
    cov : dict of str to (np.ndarray, np.ndarray)
        Output of `_site_coverage`.
    names : sequence of str
        Site sets to evaluate, in the order to stack `frac`.

    Returns
    -------
    frac : np.ndarray, shape (len(names), n_mol)
        Dropout fraction per site set; NaN without sites to measure.
    pooled : np.ndarray, shape (n_mol,)
        Dropout fraction with site counts pooled across sets (as in
        `filter_mols(method="aggregate")`); NaN without sites in any
        set.
    """
    covered = np.stack([cov[name][0] for name in names])
    n_total = np.stack([cov[name][1] for name in names])
    frac = np.where(
        n_total > 0, 1.0 - covered / np.maximum(n_total, 1), np.nan
    )

    covered_sum = covered.sum(axis=0)
    n_total_sum = n_total.sum(axis=0)
    pooled = np.where(
        n_total_sum > 0,
        1.0 - covered_sum / np.maximum(n_total_sum, 1),
        np.nan,
    )
    return frac, pooled


def _mean_scores(cov, names, missing):
    """
    Per-site-set and pooled mean `mod_qual` from coverage counts.

    Parameters
    ----------
    cov : dict of str to (np.ndarray, np.ndarray, np.ndarray)
        Output of `_site_coverage(..., with_scores=True)`.
    names : sequence of str
        Site sets to evaluate, in the order to stack `score`.
    missing : {"skip", "zero"}
        "skip" divides by the number of called sites; "zero" by the
        number of sites, so sites without a call count as 0.

    Returns
    -------
    score : np.ndarray, shape (len(names), n_mol)
        Mean score per site set; NaN if the denominator is 0.
    pooled : np.ndarray, shape (n_mol,)
        Mean score with sums pooled across sets; NaN if the pooled
        denominator is 0.
    """
    i_den = 0 if missing == "skip" else 1
    den = np.stack([cov[name][i_den] for name in names])
    num = np.stack([cov[name][2] for name in names])
    score = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    den_sum = den.sum(axis=0)
    pooled = np.where(
        den_sum > 0, num.sum(axis=0) / np.maximum(den_sum, 1), np.nan
    )
    return score, pooled


def _range_keep(vals, pooled, lo, hi, method):
    """
    Whether each molecule's QC metric lies in `[lo, hi]`.

    Parameters
    ----------
    vals : np.ndarray, shape (n_channel, n_mol)
        Metric per channel; NaN without data to measure.
    pooled : np.ndarray, shape (n_mol,)
        Metric pooled across channels; NaN without data.
    lo, hi : float or np.ndarray
        Inclusive bounds: floats, or arrays of shape (n_channel, 1)
        (one bound per channel, "separate" only).
    method : {"separate", "aggregate"}
        "separate": every non-NaN channel must lie in range, and at
        least one channel must be non-NaN. "aggregate": `pooled`
        must lie in range.

    Returns
    -------
    np.ndarray
        bool, one per molecule.
    """
    if method == "aggregate":
        return (pooled >= lo) & (pooled <= hi)
    valid = ~np.isnan(vals)
    in_range = (vals >= lo) & (vals <= hi)
    return valid.any(axis=0) & (in_range | ~valid).all(axis=0)


# Scales the MAD to the standard deviation of a normal distribution
_MAD_SCALE = 1.4826


def _mad_range(vals, nmad, label):
    """
    Robust `(lo, hi)` range of a per-molecule QC metric.

    The range is `median +/- nmad * mad`, with `mad` the median absolute
    deviation from the median scaled by 1.4826 (so it equals the
    standard deviation for normal data), clipped to [0, 1].

    Parameters
    ----------
    vals : np.ndarray
        Metric per molecule; NaN values are left out.
    nmad : float
        Half-width of the range, in scaled MADs.
    label : str
        Name of the group, for warning messages.

    Returns
    -------
    median, mad, lo, hi : float
        The median, scaled MAD and range bounds. Without finite values,
        `median` and `mad` are NaN and the range is `(-inf, inf)`, so
        every molecule is kept.

    Warns
    -----
    UserWarning
        If `vals` has no finite value, or if the MAD is 0 (the range
        collapses to the median).
    """
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        _warn(f"no values to compute a MAD range for {label}; keeping all")
        return np.nan, np.nan, -np.inf, np.inf
    med = float(np.median(vals))
    mad = _MAD_SCALE * float(np.median(np.abs(vals - med)))
    if mad == 0:
        _warn(
            f"MAD is 0 for {label}; range collapses to the median {med:g}"
        )
    return med, mad, max(0.0, med - nmad * mad), min(1.0, med + nmad * mad)


def _check_nmad(nmad):
    """
    Validate the half-width of a MAD range.

    Raises
    ------
    ValueError
        If `nmad` is not a positive finite number.
    """
    is_num = isinstance(nmad, (int, float, np.number))
    if isinstance(nmad, bool) or not is_num or not 0 < nmad < np.inf:
        raise ValueError(
            f"nmad must be a positive finite number, got {nmad!r}"
        )


def _range_rule(bounds):
    """
    `bounds` (from `_check_range`, or "mad") as text, e.g. ",95%".
    """
    if isinstance(bounds, str):
        return bounds
    return ",".join(
        f"{v:g}%" if isinstance(v, _Pct)
        else "" if np.isinf(v) else f"{v:g}"
        for v in bounds
    )


def _pct_cut(vals, q):
    """
    Smallest value of `vals` with at least `q` % of `vals` at or below it.

    Parameters
    ----------
    vals : np.ndarray
        Finite values; at least one.
    q : float
        Percentile, in [0, 100].

    Returns
    -------
    float
        The cutoff, one of `vals` (the "inverted_cdf" percentile).
    """
    return float(np.percentile(vals, q, method="inverted_cdf"))


def _filter_rows(vals, pooled, names, method, bounds, nmad, label):
    """
    Bounds of a QC metric, shaped for `_range_keep`, and their summary.

    Parameters
    ----------
    vals : np.ndarray, shape (n_channel, n_mol)
        Metric per channel; NaN without data to measure.
    pooled : np.ndarray, shape (n_mol,)
        Metric pooled across channels; NaN without data.
    names : sequence of str
        Channel of each row of `vals`.
    method : {"separate", "aggregate"}
        "separate": one range per channel, from that channel's values.
        "aggregate": one range from `pooled`.
    bounds : (float, float) or "mad"
        Bounds as from `_check_range` (a `_Pct` side becomes the
        `_pct_cut` of each group), or "mad" for `_mad_range`.
    nmad : float
        Half-width of a "mad" range, in scaled MADs.
    label : str
        Name of the (region, source) group, for warning messages.

    Returns
    -------
    rows : list of tuple
        `(channel, median, mad, nmad, lo, hi, n, kept)` per channel;
        under "aggregate", a single row for channel "all" if there is
        more than one channel, else for the channel (as in `mol_qc`).
        `median`, `mad` and `nmad` are NaN unless `bounds` is "mad";
        `n` counts the finite values and `kept` those in `[lo, hi]`
        (per metric and channel, unlike the overall `filter_counts` of
        `save(subset=...)`).
    lo, hi : float or np.ndarray
        Bounds for `_range_keep`: floats under "aggregate", arrays of
        shape (n_channel, 1) under "separate".

    Warns
    -----
    UserWarning
        If a group has no value for a percentile (that side is left
        unbounded), or if its range is empty (lo > hi).
    """
    if method == "aggregate":
        groups = [("all" if len(names) > 1 else names[0], pooled)]
    else:
        groups = list(zip(names, vals))
    rows = []
    for name, v in groups:
        v = v[np.isfinite(v)]
        if bounds == "mad":
            med, mad, lo, hi = _mad_range(v, nmad, f"{label}/{name}")
            nm = float(nmad)
        else:
            med = mad = nm = np.nan
            if not v.size and any(isinstance(b, _Pct) for b in bounds):
                _warn(
                    f"no values to compute a percentile for {label}/{name};"
                    " leaving it unbounded"
                )
            cuts = []
            for b, inf in zip(bounds, (-np.inf, np.inf)):
                if not isinstance(b, _Pct):
                    cuts.append(float(b))
                else:
                    cuts.append(_pct_cut(v, b) if v.size else inf)
            lo, hi = cuts
            if lo > hi:
                _warn(f"range is empty for {label}/{name}; dropping all")
        kept = int(np.count_nonzero((v >= lo) & (v <= hi)))
        rows.append((name, med, mad, nm, lo, hi, int(v.size), kept))
    if method == "aggregate":
        return rows, rows[0][4], rows[0][5]
    cuts = np.array([row[4:6] for row in rows], dtype=float)
    return rows, cuts[:, :1], cuts[:, 1:]


def _nan_dropped_rows(data, keep, batch_size=20000):
    """
    Set rows for `keep=False` molecules entirely to NaN.

    Parameters
    ----------
    data : pd.DataFrame, np.ndarray, or H5Array
        Dense data, one row per molecule.
    keep : array-like of bool
        Aligned with `data`'s rows.
    batch_size : int, default 20000
        Rows processed per batch when `data` is an `H5Array`
        (rewritten on disk in place, batch by batch).

    Returns
    -------
    pd.DataFrame, np.ndarray, or H5Array
        `data` with dropped rows set to NaN. `H5Array` is rewritten
        on disk in place; `pd.DataFrame`/`np.ndarray` is copied (a
        `to_numpy()` result may be a read-only view).
    """
    keep = np.asarray(keep, dtype=bool)
    if isinstance(data, pd.DataFrame):
        data = data.copy()
        data.loc[~keep, :] = np.nan
        return data
    if isinstance(data, H5Array):
        for start, stop in _row_batches(0, data.shape[0], batch_size):
            batch = data[start:stop, :]
            batch[~keep[start:stop], :] = np.nan
            data.write_batch(start, stop, batch)
        return data
    data = np.array(data, copy=True)
    data[~keep, :] = np.nan
    return data
