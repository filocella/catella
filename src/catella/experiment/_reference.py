# _reference.py

import functools
import os
import tempfile

import numpy as np
import pandas as pd
import pyfaidx

# Recognized methyltransferase labels: 'A' (any-context adenine,
# e.g., EcoGII), 'CG' (CpG, e.g., M.SssI), 'GC' (GpC, e.g., M.CviPI).
_VALID_MTASE = {"A", "CG", "GC"}


def _normalize_mtase(mtase):
    """
    Validate and normalize the `mtase` argument.

    Parameters
    ----------
    mtase : str, sequence of str, or None
        One or more methyltransferase labels.

    Returns
    -------
    tuple of str or None
        Deduplicated labels in the order given, or None if `mtase`
        is None.

    Raises
    ------
    ValueError
        If a label is not one of `_VALID_MTASE`, or a label repeats.
    """
    if mtase is None:
        return None
    values = (mtase,) if isinstance(mtase, str) else tuple(mtase)
    unknown = sorted(set(values) - _VALID_MTASE)
    if unknown:
        raise ValueError(
            f"unknown mtase value(s) {unknown}; must be one or more "
            f"of {sorted(_VALID_MTASE)}"
        )
    if len(set(values)) != len(values):
        raise ValueError("duplicate mtase values given")
    return values


def _methylatable_positions(refseq, mtase_label, strand):
    """
    Boolean mask of positions in `refseq` methylatable by
    `mtase_label`, for a molecule on the given `strand`.

    Parameters
    ----------
    refseq : str
        Reference nucleotide sequence.
    mtase_label : {"A", "CG", "GC"}
        Methyltransferase context.
    strand : {"+", "-"}
        Strand of the molecule. Callers resolve unmapped ('.')
        strand separately (there is no single correct answer here).

    Returns
    -------
    np.ndarray of bool
        Length `len(refseq)`.
    """
    arr = np.frombuffer(refseq.upper().encode(), dtype="S1")
    mask = np.zeros(len(arr), dtype=bool)
    if mtase_label == "A":
        base = b"A" if strand == "+" else b"T"
        mask |= arr == base
        return mask
    b1, b2 = mtase_label[0].encode(), mtase_label[1].encode()
    dinuc = (arr[:-1] == b1) & (arr[1:] == b2)
    # + strand: the C sits at offset 0 of a 'CG' match, offset 1 of a
    # 'GC' match (and the opposite offset on - strand).
    c_at_start = (mtase_label == "CG") == (strand == "+")
    if c_at_start:
        mask[:-1] |= dinuc
    else:
        mask[1:] |= dinuc
    return mask


# Modkit mod codes (letter and ChEBI) of the mark each mtase deposits
_MTASE_MOD_CODES = {
    "A": ("a", "28871"),
    "CG": ("m", "27551"),
    "GC": ("m", "27551"),
}
# Mod codes of 5hmC, accepted for C labels with `count_5hmc`
_5HMC_CODES = ("h", "76792")


def _region_labels(mtase, refseq, count_5hmc=False):
    """
    Accepted mod codes and methylatable positions of each label.

    Parameters
    ----------
    mtase : tuple of str
        Normalized methyltransferase labels.
    refseq : str or None
        Reference sequence of the region; None skips the base check.
    count_5hmc : bool, default False
        If True, 'CG' and 'GC' also accept the 5hmC codes.

    Returns
    -------
    list of (tuple of str, (np.ndarray, np.ndarray) or None)
        Per label, its mod codes and its methylatable positions on '+'
        and '-' (None without `refseq`).
    """
    labels = []
    for label in mtase:
        masks = None
        if refseq is not None:
            masks = (
                _methylatable_positions(refseq, label, "+"),
                _methylatable_positions(refseq, label, "-"),
            )
        codes = _MTASE_MOD_CODES[label]
        if count_5hmc and label != "A":
            codes = codes + _5HMC_CODES
        labels.append((codes, masks))
    return labels


def _site_consistent(masks, upos, strand):
    """Bool mask of rows methylatable at their position and strand."""
    plus, minus = masks
    # Unmapped strand ('.') is not validated -- kept.
    return np.where(
        strand == "+", plus[upos], np.where(strand == "-", minus[upos], True)
    )


def _make_labels_for(mtase, refseq_by_region, count_5hmc):
    """
    Cached region name -> labels (see `_region_labels`), or None
    without `mtase`.
    """
    if mtase is None:
        return None
    refseqs = refseq_by_region or {}

    @functools.cache
    def labels_for(region):
        return _region_labels(mtase, refseqs.get(region), count_5hmc)

    return labels_for


def _ensure_fasta_index(fasta_file):
    """
    Build the `.fai` index of a FASTA file if it is missing or stale.

    The index is written under a unique temporary name in the same
    directory and then moved into place, so processes reading the
    same FASTA file concurrently never see a partially written index.
    A fresh index is never replaced, since Windows refuses to open a
    file while another process replaces it.

    Parameters
    ----------
    fasta_file : str or pathlib.Path
        FASTA file; its index is `<fasta_file>.fai`.

    Raises
    ------
    PermissionError
        If a stale index cannot be replaced and no fresh index exists.
    """
    fasta_file = os.path.abspath(fasta_file)
    fai = fasta_file + ".fai"
    if _fresh_index(fasta_file, fai):
        return
    fd, tmp = tempfile.mkstemp(
        prefix=os.path.basename(fai) + ".",
        suffix=".tmp",
        dir=os.path.dirname(fai),
    )
    os.close(fd)
    os.remove(tmp)
    try:
        pyfaidx.Faidx(fasta_file, indexname=tmp).close()
        _install_index(fasta_file, tmp, fai)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _install_index(fasta_file, tmp, fai):
    """
    Move a newly built index into place unless a fresh one exists.

    Parameters
    ----------
    fasta_file : str
        FASTA file the index belongs to.
    tmp : str
        The newly built index.
    fai : str
        The index path.

    Raises
    ------
    PermissionError
        If a stale index cannot be replaced and no fresh index exists.
    """
    if not os.path.exists(fai):
        try:
            # Unlike os.replace, os.rename never overwrites on Windows
            os.rename(tmp, fai)
        except FileExistsError:
            pass  # Another process installed its index first
        return
    if _fresh_index(fasta_file, fai):
        return
    try:
        os.replace(tmp, fai)
    except PermissionError:
        if not _fresh_index(fasta_file, fai):
            raise


def _fresh_index(fasta_file, fai):
    """Return True if `fai` exists and is not older than `fasta_file`."""
    return os.path.exists(fai) and (
        os.path.getmtime(fai) >= os.path.getmtime(fasta_file)
    )


def _parse_fasta(fasta_file, wanted_chroms):
    """
    Read reference sequences for a set of chromosomes from a FASTA file.

    Parameters
    ----------
    fasta_file : str or pathlib.Path
        Multi-FASTA file, one record per chromosome.
    wanted_chroms : set of str
        Record ids to read. Records not in this set are not loaded
        into memory.

    Returns
    -------
    dict of str to str
        Chromosome id -> sequence, for every id in `wanted_chroms`
        found in the file. Ids in `wanted_chroms` absent from the
        file are simply not present in the returned dict.
    """
    sequences = {}
    _ensure_fasta_index(fasta_file)
    fasta = pyfaidx.Fasta(str(fasta_file), as_raw=True, build_index=True)
    try:
        for chrom in wanted_chroms:
            if chrom in fasta:
                sequences[chrom] = str(fasta[chrom][:])
    finally:
        fasta.close()
    return sequences


def _load_region_refseqs(fasta_file, regions, chrom_sizes):
    """
    Reference sequence of each region, sliced from its chromosome.

    Parameters
    ----------
    fasta_file : str or pathlib.Path or None
        Multi-FASTA file; None returns an empty dict.
    regions : list of Region
        Regions given as intervals.
    chrom_sizes : dict of str to int
        Chromosome -> length (bp), checked against the FASTA.

    Returns
    -------
    dict of str to str
        Region name -> sequence, for regions whose chromosome is in
        the file.

    Raises
    ------
    ValueError
        If a chromosome's sequence length does not match
        `chrom_sizes`.
    """
    if fasta_file is None:
        return {}
    _ensure_fasta_index(fasta_file)
    fasta = pyfaidx.Fasta(str(fasta_file), as_raw=True, build_index=True)
    sequences = {}
    try:
        for r in regions:
            if r.chrom not in fasta:
                continue
            length = len(fasta[r.chrom])
            if length != chrom_sizes[r.chrom]:
                raise ValueError(
                    f"reference sequence length for chromosome "
                    f"{r.chrom!r} ({length}) does not match its "
                    f"chromsize length ({chrom_sizes[r.chrom]})"
                )
            sequences[r.name] = str(fasta[r.chrom][r.start : r.end])
    finally:
        fasta.close()
    return sequences


def _read_chromsize(chromsize, wrap, chroms):
    """
    Read and validate a chromosome-size table.

    Parameters
    ----------
    chromsize : str or pathlib.Path
        Tab-separated file of chromosome names and lengths (bp), with
        or without a `chrom`/`length` header row.
    wrap : bool
        If True, the storage lengths are halved (positions are folded
        around the fiber center).
    chroms : list of str or None
        Chromosomes to keep; None keeps all of them.

    Returns
    -------
    full_sizes : dict of str to int
        Chromosome -> full length (bp).
    sizes : dict of str to int
        Chromosome -> storage length (bp), halved if `wrap`.

    Raises
    ------
    ValueError
        If a column is missing, chromosome names are not unique, or
        `chroms` has a chromosome not in the table.
    """
    size_cols = ["chrom", "length"]
    with open(chromsize, "r") as reader:
        first_line = reader.readline().strip()
    # Read names as text so numeric names (e.g., "1") match the data
    if first_line == "\t".join(size_cols):
        df_size = pd.read_csv(chromsize, sep="\t", dtype={"chrom": str})
    else:
        df_size = pd.read_csv(
            chromsize,
            sep="\t",
            names=size_cols,
            header=None,
            dtype={"chrom": str},
        )
    if "chrom" not in df_size.columns:
        raise ValueError(
            "column 'chrom' containing the chromosome identifier is missing"
        )
    if "length" not in df_size.columns:
        raise ValueError(
            "column 'length' containing the chromosome length is missing"
        )
    if not df_size["chrom"].is_unique:
        raise ValueError("chromosomes must be unique in chromsize file")

    full_sizes = dict(zip(df_size["chrom"], df_size["length"].astype(int)))
    if wrap:
        sizes = dict(
            zip(df_size["chrom"], (df_size["length"] / 2).astype(int))
        )
    else:
        sizes = full_sizes

    if chroms is not None:
        unknown = set(chroms) - set(df_size["chrom"])
        if unknown:
            raise ValueError(
                f"chromosomes not found in chromsize: {sorted(unknown)}"
            )
        full_sizes = {c: v for c, v in full_sizes.items() if c in chroms}
        sizes = {c: v for c, v in sizes.items() if c in chroms}
    return full_sizes, sizes


def _load_refseqs(fasta_file, full_sizes):
    """
    Reference sequence per chromosome of `full_sizes`, checked against
    its length.

    Parameters
    ----------
    fasta_file : str or pathlib.Path or None
        Multi-FASTA file; None returns an empty dict.
    full_sizes : dict of str to int
        Chromosome -> full length (bp).

    Returns
    -------
    dict of str to str
        Chromosome -> sequence, for the chromosomes found in the file.

    Raises
    ------
    ValueError
        If a sequence length does not match `full_sizes`.
    """
    if fasta_file is None:
        return {}
    refseq_by_chrom = _parse_fasta(fasta_file, set(full_sizes))
    for chrom, seq in refseq_by_chrom.items():
        if len(seq) != full_sizes[chrom]:
            raise ValueError(
                f"reference sequence length for chromosome "
                f"{chrom!r} ({len(seq)}) does not match its "
                f"chromsize length ({full_sizes[chrom]})"
            )
    return refseq_by_chrom
