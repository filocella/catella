# _contexts.py

import numpy as np

from catella.experiment._ingest import _methylatable_positions

NONE, A, GCH, HCG, GCG, GC, CG = 0, 1, 2, 3, 4, 5, 6
CONTEXT_NAMES = {
    NONE: "none",
    A: "A",
    GCH: "GCH",
    HCG: "HCG",
    GCG: "GCG",
    GC: "GC",
    CG: "CG",
}

# The four assayable context channels, and the reverse of
# CONTEXT_NAMES restricted to them, for parsing user eta overrides.
_ALL_CHANNELS = (A, GCH, HCG, GCG)

# Opt-in merged channels, each pooling the channels of one C mtase.
_MERGED_CHANNELS = {GC: (GCH, GCG), CG: (HCG, GCG)}
_ALL_CODES = _ALL_CHANNELS + tuple(_MERGED_CHANNELS)
_CHANNEL_NAME_TO_CODE = {CONTEXT_NAMES[c]: c for c in _ALL_CODES}

# Context channel(s) each mtase label actually methylates. "CG"/"GC"
# both include GCG, since that position matches both rules (see
# _reference_contexts).
_MTASE_CHANNELS = {"A": (A,), "CG": (HCG, GCG), "GC": (GCH, GCG)}


def _active_channels(exp):
    """
    Channels actually assayed by `exp.mtase`.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object.

    Returns
    -------
    tuple of int
        Subset of `_ALL_CHANNELS`, in `_ALL_CHANNELS` order. All of
        `_ALL_CHANNELS` if `exp.mtase` is unset (None).
    """
    if exp.mtase is None:
        return _ALL_CHANNELS
    active = {c for label in exp.mtase for c in _MTASE_CHANNELS[label]}
    return tuple(c for c in _ALL_CHANNELS if c in active)


def _resolve_channels(exp, channels):
    """
    Channels to use as evidence: all assayed ones, or a named subset.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object.
    channels : str, iterable of str, or None
        Channel name(s) among "A", "GCH", "HCG", "GCG", "GC" and "CG".
        "GC" merges GCH and GCG into one channel, and "CG" merges HCG
        and GCG; each needs `exp.mtase` to hold its own label but not
        the other one. If None, all channels assayed by `exp.mtase`
        are used, unmerged.

    Returns
    -------
    tuple of int
        Selected channel codes, in `_ALL_CODES` order.

    Raises
    ------
    ValueError
        If `channels` is empty, holds an unrecognized name, names a
        channel that `exp.mtase` does not assay, names a merged channel
        without its mtase label alone among "GC" and "CG" in
        `exp.mtase`, or combines a merged channel with one of its
        parts.
    """
    active = _active_channels(exp)
    if channels is None:
        return active
    names = [channels] if isinstance(channels, str) else list(channels)
    if not names:
        raise ValueError("channels must not be empty")
    unknown = [n for n in names if n not in _CHANNEL_NAME_TO_CODE]
    if unknown:
        raise ValueError(
            f"channels must be among {sorted(_CHANNEL_NAME_TO_CODE)}, "
            f"got {unknown}"
        )
    codes = {_CHANNEL_NAME_TO_CODE[n] for n in names}
    missing = [CONTEXT_NAMES[c] for c in _ALL_CHANNELS
               if c in codes and c not in active]
    if missing:
        raise ValueError(
            f"channels must be assayed by mtase {list(exp.mtase)}, "
            f"got {missing}"
        )
    mtase = set(exp.mtase) if exp.mtase is not None else None
    for code, parts in _MERGED_CHANNELS.items():
        if code not in codes:
            continue
        name = CONTEXT_NAMES[code]
        other = "CG" if name == "GC" else "GC"
        if mtase is None or name not in mtase or other in mtase:
            got = None if mtase is None else list(exp.mtase)
            raise ValueError(
                f"channel {name!r} requires mtase {name!r} without "
                f"{other!r}, got mtase {got}"
            )
        clash = [CONTEXT_NAMES[c] for c in parts if c in codes]
        if clash:
            raise ValueError(
                f"channel {name!r} cannot be combined with its parts, "
                f"got {clash}"
            )
    return tuple(c for c in _ALL_CODES if c in codes)


def _reference_contexts(seq):
    """
    Classify every reference position into a footprinting context.

    Strand logic:
      m6A     : A on forward, or T on forward (= A on reverse)
      fwd CpG : C with G at i+1        rev CpG : G with C at i-1
      fwd GpC : C with G at i-1        rev GpC : G with C at i+1
    A position matching both CpG and GpC rules is GCG.

    Parameters
    ----------
    seq : str or bytes
        The reference nucleotide sequence.

    Returns
    -------
    np.ndarray
        int8, length `len(seq)`, one of NONE/A/GCH/HCG/GCG per
        position.
    """
    s = np.frombuffer(
        seq.upper().encode() if isinstance(seq, str) else seq.upper(),
        dtype="S1",
    )
    L = len(s)
    ctx = np.zeros(L, dtype=np.int8)

    prev = np.concatenate([[b"N"], s[:-1]])
    nxt = np.concatenate([s[1:], [b"N"]])

    ctx[(s == b"A") | (s == b"T")] = A

    fwd_C = s == b"C"
    rev_C = s == b"G"
    is_cg = (fwd_C & (nxt == b"G")) | (rev_C & (prev == b"C"))
    is_gc = (fwd_C & (prev == b"G")) | (rev_C & (nxt == b"C"))

    ctx[is_gc & ~is_cg] = GCH
    ctx[is_cg & ~is_gc] = HCG
    ctx[is_cg & is_gc] = GCG
    return ctx


def _merge_contexts(ctx, channels):
    """
    Relabel the parts of each selected merged channel as that channel.

    Parameters
    ----------
    ctx : np.ndarray
        int8, context code per position.
    channels : iterable of int or None
        Selected channel codes, as from `_resolve_channels`. None
        merges nothing.

    Returns
    -------
    np.ndarray
        int8, same length as `ctx`; `ctx` itself if nothing is merged,
        otherwise a relabeled copy.
    """
    if channels is None:
        return ctx
    merged = [c for c in channels if c in _MERGED_CHANNELS]
    if not merged:
        return ctx
    out = ctx.copy()
    for code in merged:
        out[np.isin(ctx, _MERGED_CHANNELS[code])] = code
    return out


def _strand_assay_masks(exp, region, ctx):
    """
    Positions a molecule can read, per strand label.

    A position is readable on a strand if it has a context in `ctx` and
    is methylatable on that strand by one of `exp.mtase` (all mtase
    labels if unset), following the row filter of `load_raw`.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    ctx : np.ndarray
        int8, length L, context code per position (folded if
        `exp.wrap`).

    Returns
    -------
    dict of str to np.ndarray
        "+", "-", "b" and "." -> bool, length L. "b" (calls on both
        strands) is the union of "+" and "-". "." (unmapped strand) is
        all False, since the sites of a molecule of unknown strand
        cannot be told; such a molecule reads only its called sites.
    """
    full = _strand_site_masks(exp, region, len(ctx))
    both = full["+"] | full["-"]
    if exp.ignore_strand:
        full = {"+": both, "-": both}
    ok = ctx != NONE
    masks = {s: m & ok for s, m in full.items()}
    masks["b"] = both & ok
    masks["."] = np.zeros(len(ctx), dtype=bool)
    return masks


def _strand_site_masks(exp, region, L):
    """
    Positions methylatable on each strand by the experiment's mtase.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment object containing raw data and analysis maps.
    region : str
        Region identifier.
    L : int
        Number of stored positions (`nbp`, halved if `exp.wrap`).

    Returns
    -------
    dict of str to np.ndarray
        "+" and "-" -> bool, length L: methylatable by one of
        `exp.mtase` (all mtase labels if unset). If `exp.wrap`, a
        folded position is a site if either half has one there.
    """
    seq = exp.raw[region].refseq
    labels = exp.mtase if exp.mtase is not None else tuple(_MTASE_CHANNELS)
    full = {}
    for s in ("+", "-"):
        m = np.zeros(len(seq), dtype=bool)
        for label in labels:
            m |= _methylatable_positions(seq, label, s)
        full[s] = m
    if exp.wrap:
        length = len(seq)
        return {s: m[:L] | m[length - L :][::-1] for s, m in full.items()}
    return {s: m[:L] for s, m in full.items()}


def _channel_site_masks(strand_sites, ctx, codes):
    """
    Per-strand site masks for each context channel.

    Parameters
    ----------
    strand_sites : dict of str to np.ndarray
        "+" and "-" -> bool, length L, as from `_strand_site_masks`.
    ctx : np.ndarray
        int8, length L, context code per position, with the channels of
        `codes` merged (see `_merge_contexts`).
    codes : iterable of int
        Channel codes, as from `_resolve_channels`.

    Returns
    -------
    dict of str to (np.ndarray, np.ndarray)
        Maps each channel name to `(plus_mask, minus_mask)`, bool,
        length L.
    """
    return {
        CONTEXT_NAMES[c]: (
            strand_sites["+"] & (ctx == c),
            strand_sites["-"] & (ctx == c),
        )
        for c in codes
    }
