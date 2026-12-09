# _calibration.py

import numpy as np
import pandas as pd
from scipy.special import xlogy

from catella._warnings import _warn
from catella.experiment._contexts import (
    _ALL_CHANNELS,
    CONTEXT_NAMES,
    NONE,
    _merge_contexts,
    _reference_contexts,
    _strand_assay_masks,
)
from catella.experiment._controls import (
    _control_profiles,
    _leak_interpolated_rate,
    _streamed_call_count,
)
from catella.experiment._em import (
    _PI_RANGE,
    _calibrate_from_data,
    _calibrate_from_profiles,
    _streamed_window_count,
)
from catella.experiment._reads import _check_mapped_strands

# Warn (not raise) if more than this fraction of wrap-mirrored position
# pairs disagree on context when folding ctx in model_prob.
_WRAP_CTX_DISAGREE_WARN_FRAC = 0.02

# Call-fraction check in model_prob: channels whose controls both have
# at least _EXPLICIT_MIN_CALL_FRAC are taken as explicit-mode, and warn
# when the test fraction lies more than _CALL_FRAC_WARN_GAP outside the
# range spanned by the two controls.
_CALL_SOURCES = ("test", "meth", "unmeth")
_EXPLICIT_MIN_CALL_FRAC = 0.5
_CALL_FRAC_WARN_GAP = 0.05


def _per_base_log_odds(q, theta_prot, theta_acc, informative, eta=1.0):
    """
    Per-position, per-read log-odds of "protected" versus "accessible".

    Computes lambda_x = q*log(theta_P/theta_A) +
    (1-q)*log[(1-theta_P)/(1-theta_A)], the expected log-odds of the
    call when `q` is taken as the mean of a binary call. For `q` of 0
    or 1, this is the log-likelihood ratio of that call.

    Parameters
    ----------
    q : np.ndarray
        float64, (n_mol, L), methylation-calling confidence score in
        [0, 1] (`mod_qual`); nan where no call was emitted.
    theta_prot : np.ndarray
        float64, length L.
    theta_acc : np.ndarray
        float64, length L.
    informative : np.ndarray
        bool, length L.
    eta : float or np.ndarray, default 1.0
        Multiplicative correction for inflated log-likelihood ratios
        from correlated nearby sites (e.g. palindromic CpG/GpC); 1.0
        leaves the log-odds unscaled. Either a scalar applied
        everywhere, or length-L, broadcasting a per-position (e.g.
        per-channel) correction.

    Returns
    -------
    np.ndarray
        float64, (n_mol, L), zero outside `informative` positions and
        wherever `q` is nan (no call emitted).

    Notes
    -----
    `theta_prot`/`theta_acc` are nan outside assayable contexts; the log
    ratios below are computed with warnings suppressed there, since
    `informative` always zeroes those positions regardless.
    """
    p = 1.0 - q
    with np.errstate(invalid="ignore"):
        log_odds = eta * (
            xlogy(q, theta_prot)
            - xlogy(q, theta_acc)
            + xlogy(p, 1.0 - theta_prot)
            - xlogy(p, 1.0 - theta_acc)
        )
    log_odds = np.where(np.isnan(log_odds), 0.0, log_odds)
    return np.where(informative, log_odds, 0.0)


def _window_sum_log_odds(log_odds, lnuc, fill_edge=0.0):
    """
    Left-aligned rolling sum of `log_odds` over a window of `lnuc`
    positions: position i summarizes `[i, i + lnuc)`. The trailing
    `lnuc - 1` positions, which have no full window, are filled with
    `fill_edge`.

    Parameters
    ----------
    log_odds : np.ndarray
        float64, (n_mol, L).
    lnuc : int
        Window size.
    fill_edge : float, default 0.0
        Value used for the trailing positions.

    Returns
    -------
    np.ndarray
        float64, (n_mol, L).
    """
    n_mol, L = log_odds.shape
    out = np.full((n_mol, L), fill_edge)
    n_win = L - lnuc + 1
    if n_win <= 0:
        return out
    cum = np.concatenate(
        [np.zeros((n_mol, 1)), np.cumsum(log_odds, axis=1)], axis=1
    )
    out[:, :n_win] = cum[:, lnuc:] - cum[:, :-lnuc]
    return out


def _call_frac_info(call_stats, channels):
    """
    Fraction of read sites carrying a call, per source and channel.

    Parameters
    ----------
    call_stats : dict of str to dict
        Source name -> per-channel `[n_called, n_read]` counts, as
        accumulated by `_accumulate_call_frac`.
    channels : iterable of int
        Channel codes to report.

    Returns
    -------
    dict of str to float
        `f"call_frac_{source}_{CONTEXT_NAMES[c]}"` -> fraction, for
        every source and channel with read sites.
    """
    return {
        f"call_frac_{source}_{CONTEXT_NAMES[c]}": float(st[c][0] / st[c][1])
        for source, st in call_stats.items()
        for c in channels
        if c in st and st[c][1] > 0
    }


def _warn_call_frac_mismatch(region, info, channels):
    """
    Warn when the test call fraction of a channel lies outside the
    range spanned by the controls, for channels whose controls look
    explicit-mode.

    The probability of emitting a call may depend on the methylation
    state, so the controls can differ, and a test sample, which mixes
    both states, is expected to lie between them. A test fraction
    outside this range (beyond `_CALL_FRAC_WARN_GAP`) means that calls
    are missed at a different rate than in the controls.

    In implicit mode, a base without a call is canonical, so the call
    fraction tracks the methylation level and is low in the
    unmethylated control; such channels are skipped.

    Parameters
    ----------
    region : str
        Region identifier, for the message.
    info : dict
        Holds `call_frac_{test,meth,unmeth}_{channel}` entries (see
        `_call_frac_info`).
    channels : iterable of int
        Channel codes to check.
    """
    for c in channels:
        name = CONTEXT_NAMES[c]
        vals = [info.get(f"call_frac_{s}_{name}") for s in _CALL_SOURCES]
        if any(v is None for v in vals):
            continue
        test, meth, unmeth = vals
        lo, hi = min(meth, unmeth), max(meth, unmeth)
        if lo < _EXPLICIT_MIN_CALL_FRAC:
            continue
        if lo - _CALL_FRAC_WARN_GAP <= test <= hi + _CALL_FRAC_WARN_GAP:
            continue
        bias = "protection" if test < lo else "accessibility"
        _warn(
            f"channel {name} on region '{region}': the fraction of read "
            f"sites with a call is {test:.2f} in the test sample, outside "
            f"the range {lo:.2f}-{hi:.2f} of the meth/unmeth controls; "
            "missing calls are treated as unmethylated, so the test "
            f"sample may be biased toward {bias}"
        )


def _frac_informative_by_context(ctx, informative, channels=None):
    """
    Fraction of `informative` positions within each context's own sites.

    Parameters
    ----------
    ctx : np.ndarray
        int8, length L, context code per position.
    informative : np.ndarray
        bool, length L.
    channels : iterable of int, optional
        Context channels to report. Defaults to all of `_ALL_CHANNELS`.

    Returns
    -------
    dict of str to float
        `f"frac_informative_{CONTEXT_NAMES[c]}"` -> fraction, for every
        channel in `channels` present in `ctx`.
    """
    if channels is None:
        channels = _ALL_CHANNELS
    return {
        f"frac_informative_{CONTEXT_NAMES[c]}": float(
            informative[ctx == c].mean()
        )
        for c in channels
        if (ctx == c).any()
    }


def _fold_contexts(exp, region, channels=None):
    """
    Context code per position of `region`, folded to `nbp` if `exp.wrap`.

    Merged channels in `channels` are applied before folding, and
    wrap-mirrored positions that disagree on context are set to NONE.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    channels : iterable of int, optional
        Selected channel codes, as from `_resolve_channels`; see
        `_merge_contexts`. None (default) merges nothing.

    Returns
    -------
    np.ndarray
        int8, length L.

    Raises
    ------
    ValueError
        If `region` has no reference sequence.

    Warns
    -----
    UserWarning
        If more than `_WRAP_CTX_DISAGREE_WARN_FRAC` of the mirrored
        position pairs disagree.
    """
    raw = exp.raw[region]
    if raw.refseq is None:
        raise ValueError(
            f"no reference sequence for region '{region}'; "
            "model_prob needs 'fasta_file' at load_raw"
        )
    full_ctx = _merge_contexts(_reference_contexts(raw.refseq), channels)
    if not exp.wrap:
        return full_ctx
    nbp = raw.nbp
    length = len(raw.refseq)
    lower = full_ctx[:nbp]
    upper = full_ctx[length - nbp :][::-1]
    agree = lower == upper
    frac_disagree = 1.0 - agree.mean()
    if frac_disagree > _WRAP_CTX_DISAGREE_WARN_FRAC:
        _warn(
            f"refseq for region '{region}' disagrees on "
            f"context at {(~agree).sum()}/{nbp} "
            f"({frac_disagree:.1%}) wrap-mirrored position "
            "pairs (folded to NONE there); this may "
            "indicate the wrong chromsize length or a "
            "non-symmetric reference, rather than a small "
            "loop/junction region"
        )
    return np.where(agree, lower, NONE).astype(lower.dtype)


def _warn_boundary_fit(region, stratum, em_diag):
    """
    Warn if a controls fit of tau ended at a boundary.

    Parameters
    ----------
    region : str
        Region identifier.
    stratum : str or None
        Strand, or None if pooled.
    em_diag : dict
        From `_calibrate_from_profiles`.
    """
    where = region if stratum is None else f"{region} (strand {stratum!r})"
    hint = "consider a fixed rho_leak"
    at_max = em_diag["tau"] >= em_diag["tau_max"] - 1e-6
    names = [CONTEXT_NAMES[c] for c, m in zip(em_diag["codes"], at_max) if m]
    if names:
        _warn(
            f"{where}: tau reached its upper bound for {names}, so the "
            f"protected and accessible states are not separable and "
            f"their sites are uninformative; {hint}"
        )
    lo, hi = _PI_RANGE
    if not lo <= em_diag["frac_protected"] <= hi:
        _warn(
            f"{where}: fitted protected fraction "
            f"{em_diag['frac_protected']:.3f} is degenerate, e.g., the "
            f"test sample is methylated less efficiently than the "
            f"controls; {hint}"
        )


def _controls_calibration(
    exp,
    region,
    ctx,
    assay,
    strata,
    *,
    nu,
    rho_leak,
    lbin,
    max_iters,
    tol,
    min_rel_contrast,
    batch_size,
    subset,
    channels,
    span,
    q_thres=None,
):
    """
    Calibrate each stratum from the meth/unmeth controls.

    The controls give the rate profiles `F` and `D`. If `rho_leak` is
    None, tau is then fitted per channel by expectation-maximization on
    the test sample, binned with `lbin`; otherwise tau is `rho_leak`.
    kappa is 1 in both cases.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    ctx : np.ndarray
        int8, length L, context code per position.
    assay : dict of str to np.ndarray
        From `_strand_assay_masks`.
    strata : tuple
        `("+", "-")` to calibrate each strand, or `(None,)` to pool.
    nu, rho_leak, lbin, max_iters, tol, min_rel_contrast, batch_size,
    subset, channels, span, q_thres
        As in `_region_calibration`.

    Returns
    -------
    dict
        Stratum -> `(theta_prot, theta_acc, informative, calib_info)`.

    Raises
    ------
    ValueError
        If tau is fitted and the test sample has too few bins with
        informative read sites.

    Warns
    -----
    UserWarning
        If a fit of tau ends at a boundary (see `_warn_boundary_fit`).
    """
    by_strand = strata != (None,)
    call_stats = {"meth": {}, "unmeth": {}}
    counts = {}
    for src in ("meth", "unmeth"):
        c = _streamed_call_count(
            exp,
            region,
            src,
            ctx,
            assay,
            batch_size,
            subset,
            by_strand=by_strand,
            span=span,
            call_stats=call_stats[src],
            q_thres=q_thres,
            channels=channels,
        )
        counts[src] = c if by_strand else {None: c}

    profiles = {
        s: _control_profiles(
            *counts["meth"][s],
            *counts["unmeth"][s],
            ctx,
            nu=nu,
            channels=channels,
        )
        for s in strata
    }
    if rho_leak is None:
        try:
            windows = _streamed_window_count(
                exp,
                region,
                ctx,
                assay,
                lbin,
                batch_size,
                subset,
                by_strand=by_strand,
                channels=channels,
                span=span,
                profiles={
                    s: (fpr, acc - fpr, inf)
                    for s, (fpr, acc, inf, _) in profiles.items()
                },
                q_thres=q_thres,
            )
        except ValueError as err:
            raise ValueError(
                f"{err}; pass a float rho_leak to skip fitting tau"
            ) from err
        if not by_strand:
            windows = {None: windows}

    results = {}
    for s in strata:
        fpr, acc, informative, prior = profiles[s]
        em_diag = {}
        if rho_leak is None:
            K, N, SF, SD, codes = windows[s]
            theta_prot, theta_acc, informative, em_diag = (
                _calibrate_from_profiles(
                    K,
                    N,
                    SF,
                    SD,
                    codes,
                    ctx,
                    fpr,
                    acc,
                    informative,
                    max_iters=max_iters,
                    tol=tol,
                    min_rel_contrast=min_rel_contrast,
                )
            )
            _warn_boundary_fit(region, s, em_diag)
        else:
            theta_prot = _leak_interpolated_rate(acc, fpr, rho_leak=rho_leak)
            theta_acc = acc
        calib_info = {
            "has_controls": True,
            **_frac_informative_by_context(
                ctx, informative, channels=channels
            ),
            **_call_frac_info(call_stats, channels),
            **em_diag,
            **prior,
        }
        results[s] = (theta_prot, theta_acc, informative, calib_info)
    return results


def _em_calibration(
    exp,
    region,
    ctx,
    assay,
    strata,
    *,
    lbin,
    max_iters,
    tol,
    min_rel_contrast,
    batch_size,
    subset,
    channels,
    span,
    q_thres=None,
):
    """
    Calibrate each stratum by expectation-maximization on the test data.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    ctx : np.ndarray
        int8, length L, context code per position.
    assay : dict of str to np.ndarray
        From `_strand_assay_masks`.
    strata : tuple
        `("+", "-")` to calibrate each strand, or `(None,)` to pool.
    lbin, max_iters, tol, min_rel_contrast,
    batch_size, subset, channels, span, q_thres
        As in `_region_calibration`.

    Returns
    -------
    dict
        Stratum -> `(theta_prot, theta_acc, informative, calib_info)`.
    """
    by_strand = strata != (None,)
    counts = _streamed_window_count(
        exp,
        region,
        ctx,
        assay,
        lbin,
        batch_size,
        subset,
        by_strand=by_strand,
        channels=channels,
        span=span,
        q_thres=q_thres,
    )
    if not by_strand:
        counts = {None: counts}

    results = {}
    for s in strata:
        K, N, _, _, codes = counts[s]
        theta_prot, theta_acc, informative, em_diag = _calibrate_from_data(
            K,
            N,
            ctx,
            codes,
            max_iters=max_iters,
            tol=tol,
            min_rel_contrast=min_rel_contrast,
        )
        calib_info = {
            "has_controls": False,
            **_frac_informative_by_context(
                ctx, informative, channels=channels
            ),
            **em_diag,
        }
        results[s] = (theta_prot, theta_acc, informative, calib_info)
    return results


def _region_calibration(
    exp,
    region,
    *,
    nu,
    rho_leak,
    lbin,
    max_iters,
    tol,
    batch_size,
    subset,
    min_rel_contrast=0.2,
    norm_by_strand=False,
    channels=None,
    span="full",
    q_thres=None,
):
    """
    Classify `region`'s reference into contexts and calibrate
    theta_prot/theta_acc/informative, from meth/unmeth controls when
    available or by expectation-maximization on the test sample
    otherwise.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    nu, rho_leak, lbin, max_iters, tol
        As in `model_prob`.
    min_rel_contrast : float, default 0.2
        As in `model_prob`.
    batch_size : int
        Number of molecules processed per batch.
    subset : str or None
        Forwarded to the streamed counting helpers.
    norm_by_strand : bool, default False
        Whether to calibrate separately per strand. If True, the
        source(s) feeding calibration (meth/unmeth controls when
        available, otherwise the test data) are split by strand
        before counting, and `theta_prot`/`theta_acc`/`informative`
        are returned as `{"+": ..., "-": ...}` dicts instead of plain
        arrays.
    channels : iterable of int, optional
        Context channels actually assayed, from `_active_channels`.
        Defaults to all of `_ALL_CHANNELS`.
    span : {"full", "calls", "read"}, default "full"
        Forwarded to the streamed counting helpers.
    q_thres : float, optional
        Forwarded to the streamed counting helpers.

    Returns
    -------
    ctx : np.ndarray
        int8, length L, context code per position.
    assay : dict of str to np.ndarray
        From `_strand_assay_masks`.
    theta_prot, theta_acc : np.ndarray or dict of str to np.ndarray
        float64, length L, or (if `norm_by_strand`) a `{"+": ...,
        "-": ...}` dict of such arrays.
    informative : np.ndarray or dict of str to np.ndarray
        bool, length L, or (if `norm_by_strand`) a `{"+": ...,
        "-": ...}` dict of such arrays.
    has_controls : bool
        Whether meth/unmeth controls were used.
    calib_info : dict or dict of str to dict
        Calibration diagnostics -- `{"has_controls": has_controls,
        **frac_informative_by_context}` (see
        `_frac_informative_by_context`), merged with the `em_diag`
        dict from `_calibrate_from_data` (no-controls path) or
        `_calibrate_from_profiles` (controls path with tau fitted),
        plus the call fractions on the controls path. If
        `norm_by_strand`, a `{"+": ..., "-": ...}` dict of such dicts.

    Raises
    ------
    ValueError
        If `region` has no reference sequence, if an
        expectation-maximization fit cannot find enough bins with
        context-eligible read sites, or if `norm_by_strand` is True
        but molecules with unmapped strands ('.') exist.

    Warns
    -----
    UserWarning
        If `exp.wrap` is True and many wrap-mirrored position pairs
        disagree on context, or if a controls fit of tau ends at a
        boundary.
    """
    if channels is None:
        channels = _ALL_CHANNELS
    raw = exp.raw[region]
    ctx = _fold_contexts(exp, region, channels)
    assay = _strand_assay_masks(exp, region, ctx)
    has_controls = raw.meth is not None and raw.unmeth is not None
    if norm_by_strand:
        _check_mapped_strands(raw, has_controls)

    strata = ("+", "-") if norm_by_strand else (None,)
    common = {
        "lbin": lbin,
        "max_iters": max_iters,
        "tol": tol,
        "min_rel_contrast": min_rel_contrast,
        "batch_size": batch_size,
        "subset": subset,
        "channels": channels,
        "span": span,
        "q_thres": q_thres,
    }
    if has_controls:
        results = _controls_calibration(
            exp,
            region,
            ctx,
            assay,
            strata,
            nu=nu,
            rho_leak=rho_leak,
            **common,
        )
    else:
        results = _em_calibration(exp, region, ctx, assay, strata, **common)

    fields = [dict(zip(strata, f)) for f in zip(*results.values())]
    if not norm_by_strand:
        fields = [f[None] for f in fields]
    theta_prot, theta_acc, informative, calib_info = fields
    return (
        ctx,
        assay,
        theta_prot,
        theta_acc,
        informative,
        has_controls,
        calib_info,
    )


def _calib_rows(region, info, norm_by_strand):
    """
    Flatten `_region_calibration`'s `calib_info` into table rows.

    Parameters
    ----------
    region : str
        Region identifier.
    info : dict
        `calib_info` from `_region_calibration`; per-strand dicts if
        `norm_by_strand`.
    norm_by_strand : bool
        Whether `info` is keyed by strand.

    Returns
    -------
    list of dict
        One row per stratum, with `region`, `has_controls`, the
        `frac_informative_*`/`call_frac_*` entries, `strand` (only if
        `norm_by_strand`), and, for an expectation-maximization fit,
        `iters`, `log_likelihood`, `frac_protected`, and per context
        `theta_prot_*`/`theta_acc_*` (no-controls path) or `tau_*`,
        `kappa_*` and `rho_*` (= tau / kappa, controls path), plus
        `bic_margin_*` and `rel_contrast_*` (channel selection), and, on
        the controls path, per context `mean_rate_meth_*` and
        `mean_rate_unmeth_*`, plus `nu_meth_*` and `nu_unmeth_*` if nu
        was fitted.
    """
    strata = info.items() if norm_by_strand else [(None, info)]
    rows = []
    for strand, sub in strata:
        row = {"region": region, "has_controls": sub["has_controls"]}
        row.update(
            {
                k: v
                for k, v in sub.items()
                if k.startswith(("frac_informative_", "call_frac_"))
            }
        )
        if strand is not None:
            row["strand"] = strand
        if "n_iter" in sub:
            row["iters"] = sub["n_iter"]
            row["log_likelihood"] = sub["log_likelihood"]
            row["frac_protected"] = sub["frac_protected"]
            keys = ("theta_prot", "theta_acc", "bic_margin", "rel_contrast")
            fitted = {k: sub[k] for k in keys if k in sub}
            if "tau" in sub:
                fitted.update(
                    tau=sub["tau"],
                    kappa=sub["kappa"],
                    rho=sub["tau"] / sub["kappa"],
                )
            for key, vals in fitted.items():
                row.update(
                    {
                        f"{key}_{CONTEXT_NAMES[c]}": v
                        for c, v in zip(sub["codes"], vals)
                    }
                )
        for key in (
            "nu_meth",
            "mean_rate_meth",
            "nu_unmeth",
            "mean_rate_unmeth",
        ):
            row.update(
                {
                    f"{key}_{CONTEXT_NAMES[c]}": v
                    for c, v in sub.get(key, {}).items()
                }
            )
        rows.append(row)
    return rows


def _theta_frame(ctx, theta_prot, theta_acc, informative, norm_by_strand):
    """
    Per-position calibration as a table.

    Parameters
    ----------
    ctx : np.ndarray
        int8, length L, context code per position.
    theta_prot, theta_acc, informative : np.ndarray or dict
        From `_region_calibration`; per-strand dicts if `norm_by_strand`.
    norm_by_strand : bool
        Whether the inputs are keyed by strand.

    Returns
    -------
    pd.DataFrame
        One row per position: `pos` (the column index of the
        probability matrix), `channel` (context name, "none" without an
        assayable context), and `theta_prot`, `theta_acc`,
        `informative`, each suffixed with `_pos`/`_neg` per strand if
        `norm_by_strand`. Rates are nan at positions without an
        assayable context.
    """
    names = np.array([CONTEXT_NAMES[c] for c in range(len(CONTEXT_NAMES))])
    cols = {"pos": np.arange(len(ctx)), "channel": names[ctx]}
    if not norm_by_strand:
        cols.update(
            theta_prot=theta_prot,
            theta_acc=theta_acc,
            informative=informative,
        )
        return pd.DataFrame(cols)
    for s, suffix in (("+", "pos"), ("-", "neg")):
        cols[f"theta_prot_{suffix}"] = theta_prot[s]
        cols[f"theta_acc_{suffix}"] = theta_acc[s]
        cols[f"informative_{suffix}"] = informative[s]
    return pd.DataFrame(cols)
