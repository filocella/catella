# _rawfile.py

import itertools
import math
import os
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pyarrow_csv

# Column names as they appear in raw Modkit output, and their internal
# canonical equivalents (positionally parallel).
_MODKIT_COLNAMES = [
    "read_id",
    "ref_position",
    "chrom",
    "ref_strand",
    "mod_qual",
    "mod_code",
    "alignment_start",
    "alignment_end",
    "flag",
    "forward_read_position",
]
_CANONICAL_NAMES = [
    "mol_id",
    "upos",
    "chrom",
    "strand",
    "mod_qual",
    "mod_code",
    "align_start",
    "align_end",
    "flag",
    "read_pos",
]
# Canonical columns a file may lack; the read extent then falls back
# to the first and last row of each molecule.
_OPTIONAL_NAMES = ("align_start", "align_end")
# Columns `colidx` can map (6 required, or 8 with the alignment
# columns); later ones are read only from a Modkit header.
_COLIDX_NAMES = _CANONICAL_NAMES[:8]
# SAM flags of secondary and supplementary alignments
_NON_PRIMARY_FLAGS = 256 | 2048
_CANONICAL_PA_TYPES = {
    "mol_id": pa.string(),
    "upos": pa.int64(),
    "chrom": pa.string(),
    "strand": pa.string(),
    "mod_qual": pa.float64(),
    "mod_code": pa.string(),
    "align_start": pa.int64(),
    "align_end": pa.int64(),
    "flag": pa.int64(),
    "read_pos": pa.int64(),
}

# Largest byte range of a raw data file parsed at once; bounds memory,
# since pyarrow reads ahead the whole input it is given.
_MAX_CHUNK_BYTES = 256 * 1024 * 1024

# Smallest part of a raw data file worth a worker process of its own.
_MIN_PART_BYTES = 64 * 1024 * 1024

# Compressed bytes of BGZF blocks decompressed at once by one thread.
_BGZF_RUN_BYTES = 1024 * 1024

# File extension -> pyarrow compression codec, for _decompress_once.
_COMPRESSION_EXTS = {
    ".gz": "gzip",
    ".bz2": "bz2",
    ".xz": "lzma",
    ".zst": "zstd",
}


def _bgzf_block_size(buf, pos):
    """
    Size (bytes) of the BGZF block whose header starts at `buf[pos]`;
    0 if it is not a BGZF block header, or None if `buf` ends first.
    """
    if len(buf) - pos < 12:
        return None
    if buf[pos : pos + 3] != b"\x1f\x8b\x08" or not buf[pos + 3] & 4:
        return 0
    xlen = int.from_bytes(buf[pos + 10 : pos + 12], "little")
    end = pos + 12 + xlen
    if len(buf) < end:
        return None
    i = pos + 12
    while i + 4 <= end:
        slen = int.from_bytes(buf[i + 2 : i + 4], "little")
        if buf[i : i + 2] == b"BC" and slen == 2 and i + 6 <= end:
            bsize = int.from_bytes(buf[i + 4 : i + 6], "little") + 1
            return bsize if bsize >= 20 + xlen else 0
        i += 4 + slen
    return 0


def _bgzf_blocks(data_file):
    """
    Index the blocks of a BGZF (bgzip) file in one sequential pass.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The gzip file.

    Returns
    -------
    (np.ndarray, np.ndarray, np.ndarray) or None
        Per block, in file order: its offset and size in the file and
        its decompressed size (int64). None if the file is not a
        sequence of complete BGZF blocks.
    """
    offsets, sizes, isizes = [], [], []
    base, pos, data = 0, 0, b""
    with open(data_file, "rb") as fh:
        while True:
            more = fh.read(16 * 1024 * 1024)
            data = data[pos:] + more
            base += pos
            pos = 0
            while True:
                bsize = _bgzf_block_size(data, pos)
                if bsize == 0:
                    return None
                if bsize is None or len(data) - pos < bsize:
                    break
                offsets.append(base + pos)
                sizes.append(bsize)
                trailer = data[pos + bsize - 4 : pos + bsize]
                isizes.append(int.from_bytes(trailer, "little"))
                pos += bsize
            if not more:
                break
    if pos < len(data) or not offsets:
        return None
    return tuple(
        np.array(a, dtype=np.int64) for a in (offsets, sizes, isizes)
    )


def _decompress_bgzf(data_file, scratch_path, blocks, nworker):
    """
    Decompress a BGZF file into `scratch_path` with `nworker` threads,
    each writing runs of blocks at their decompressed offsets.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The BGZF file.
    scratch_path : str
        Existing file to write the decompressed data to.
    blocks : (np.ndarray, np.ndarray, np.ndarray)
        As returned by `_bgzf_blocks`.
    nworker : int
        Number of threads.

    Raises
    ------
    zlib.error
        If a block is corrupt (e.g., its CRC does not match).
    OSError
        If reading or writing fails.
    """
    offsets, sizes, isizes = blocks
    out_offsets = np.concatenate([[0], np.cumsum(isizes)])
    run_id = offsets // _BGZF_RUN_BYTES
    bounds = np.flatnonzero(np.diff(run_id, prepend=-1)).tolist()
    bounds.append(len(offsets))

    def run(a, b):
        start = int(offsets[a])
        with open(data_file, "rb") as fh:
            fh.seek(start)
            data = fh.read(int(offsets[b - 1] + sizes[b - 1]) - start)
        rel = (offsets[a:b] - start).tolist()
        # A gzip member each, so zlib checks its CRC and size
        out = b"".join(
            zlib.decompress(data[r : r + s], 31)
            for r, s in zip(rel, sizes[a:b].tolist())
        )
        with open(scratch_path, "r+b") as fh:
            fh.seek(int(out_offsets[a]))
            fh.write(out)

    with open(scratch_path, "r+b") as fh:
        fh.truncate(int(out_offsets[-1]))
    pool = ThreadPoolExecutor(max_workers=nworker)
    try:
        for _ in pool.map(run, bounds[:-1], bounds[1:]):
            pass
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _decompress_once(data_file, tmp_dir, nworker=1):
    """
    Inflate a compressed raw data file once to a local scratch copy, so
    later streamed passes over it do not each re-decompress it.

    A BGZF (bgzip) file, such as modkit writes, is decompressed in
    parallel with `nworker` threads; if that fails (e.g., a corrupt
    block), it is decompressed again in one thread, which raises as
    for any other file.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The raw data file to be parsed. Only recognized compressed
        extensions (see `_COMPRESSION_EXTS`) trigger decompression;
        any other extension is left alone.
    tmp_dir : str or pathlib.Path
        Directory to create the scratch copy in.
    nworker : int, default 1
        Number of threads decompressing a BGZF file.

    Returns
    -------
    str or None
        Path of the scratch copy, to be read from (in place of
        `data_file`) and removed once done with it. None if
        `data_file` was not a recognized compressed extension, so no
        copy was made and `data_file` should be read directly.
    """
    codec = _COMPRESSION_EXTS.get(Path(data_file).suffix)
    if codec is None:
        return None

    fd, scratch_path = tempfile.mkstemp(suffix=".tsv", dir=tmp_dir)
    os.close(fd)
    if codec == "gzip" and nworker > 1:
        try:
            blocks = _bgzf_blocks(data_file)
            if blocks is not None:
                _decompress_bgzf(data_file, scratch_path, blocks, nworker)
                return scratch_path
        except (zlib.error, OSError):
            pass  # Decompressed again below, raising as before
    with (
        pa.input_stream(str(data_file), compression=codec) as src,
        open(scratch_path, "wb") as dst,
    ):
        while True:
            chunk = src.read(64 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
    return scratch_path


def _header_columns(data_file, sep):
    """Column names in the header row of `data_file`, as pandas reads them."""
    return list(pd.read_csv(data_file, sep=sep, nrows=0).columns)


def _read_ranges(data_file, sep, mol_col, has_header, nchunk):
    """
    Split the body of a raw data file into byte ranges at read starts.

    Each range after the first starts at the first row of a read, so a
    read whose rows are contiguous in the file falls in one range.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The uncompressed raw data file.
    sep : str
        Field delimiter used in the file.
    mol_col : int
        Index of the column holding the read ID.
    has_header : bool
        Whether the first line is a header row, left out of the ranges.
    nchunk : int
        Number of ranges aimed for; fewer are returned if the file has
        too few reads or lines.

    Returns
    -------
    list of (int, int)
        Half-open `[start, end)` byte offsets in file order, covering
        the body without gaps; empty if the body is empty.
    """
    size = os.path.getsize(data_file)
    delim = sep.encode()

    def read_id(line):
        fields = line.rstrip(b"\r\n").split(delim)
        return fields[mol_col] if mol_col < len(fields) else b""

    with open(data_file, "rb") as fh:
        if has_header:
            fh.readline()
        cuts = [fh.tell()]
        body = size - cuts[0]
        for i in range(1, nchunk):
            target = cuts[0] + body * i // nchunk
            if target <= cuts[-1]:
                continue
            # Land on a line start, then skip past the read found there
            fh.seek(target - 1)
            fh.readline()
            line = fh.readline()
            if not line:
                break
            current = read_id(line)
            while True:
                pos = fh.tell()
                line = fh.readline()
                if not line or read_id(line) != current:
                    break
            if pos >= size:
                break
            cuts.append(pos)
    cuts.append(size)
    return [(a, b) for a, b in itertools.pairwise(cuts) if a < b]


def _file_parts(data_file, sep, colidx, name_for, nworker=1):
    """
    Split the body of a raw data file into parts, one per worker, of
    byte ranges of at most about `_MAX_CHUNK_BYTES`, cut at read starts
    (see `_read_ranges`).

    Parameters
    ----------
    data_file : str or pathlib.Path
        The uncompressed raw data file.
    sep : str
        Field delimiter used in the file.
    colidx : list of int or None
        As in `_resolve_modkit_schema`; None means the file has a
        header row.
    name_for : dict of str to str
        As returned by `_resolve_modkit_schema`.
    nworker : int, default 1
        Maximum number of parts; a part has at least about
        `_MIN_PART_BYTES`, so smaller files have fewer parts.

    Returns
    -------
    list of list of (int, int)
        The byte ranges of each part, in file order; concatenated, as
        returned by `_read_ranges`.
    """
    if colidx is None:
        mol_col = _header_columns(data_file, sep).index(name_for["mol_id"])
    else:
        mol_col = colidx[0]
    size = os.path.getsize(data_file)
    nparts = max(1, min(nworker, size // _MIN_PART_BYTES))
    nchunk = max(1, math.ceil(size / _MAX_CHUNK_BYTES))
    nchunk = math.ceil(nchunk / nparts) * nparts
    ranges = _read_ranges(data_file, sep, mol_col, colidx is None, nchunk)
    bounds = np.linspace(0, len(ranges), nparts + 1).round().astype(int)
    return [
        ranges[a:b] for a, b in itertools.pairwise(bounds.tolist()) if a < b
    ]


def _resolve_modkit_schema(data_file, sep, colidx):
    """
    Determine how to stream-read a raw Modkit-style file with pyarrow.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The raw data file to be parsed.
    sep : str
        Field delimiter used in the file.
    colidx : list of int or None
        Explicit column indices, positionally parallel to
        `_CANONICAL_NAMES` (i.e. `colidx[0]` is the file column index
        holding `read_id`/`mol_id`, `colidx[1]` holds `ref_position`/
        `upos`, etc). Six entries map the required columns; eight also
        map `alignment_start`/`alignment_end`. If None, the file is
        assumed to have a header row with Modkit's own column names.

    Returns
    -------
    header_names : list of str or None
        Value for `pyarrow.csv.ReadOptions.column_names`. None means
        the file has its own header row for pyarrow to consume.
    name_for : dict of str to str
        Canonical field name -> the column name pyarrow will parse it
        as. Optional columns absent from the file are left out; `flag`
        and `read_pos` are only mapped from a header. If the header has
        `ref_mod_strand` (the strand of the modified base on the
        reference), `strand` is mapped to it instead of `ref_strand`.

    Raises
    ------
    ValueError
        If `colidx` has neither 6 nor 8 entries.
    """
    if colidx is None:
        raw_by_modkit = {
            str(c).lstrip("#").strip(): c
            for c in _header_columns(data_file, sep)
        }
        name_for = {
            canon: raw_by_modkit[modkit]
            for modkit, canon in zip(_MODKIT_COLNAMES, _CANONICAL_NAMES)
            if modkit in raw_by_modkit
        }
        if "ref_mod_strand" in raw_by_modkit:
            name_for["strand"] = raw_by_modkit["ref_mod_strand"]
        return None, name_for

    n_required = len(_COLIDX_NAMES) - len(_OPTIONAL_NAMES)
    if len(colidx) not in (n_required, len(_COLIDX_NAMES)):
        raise ValueError(
            f"colidx must have {n_required} or {len(_COLIDX_NAMES)} "
            f"entries, got {len(colidx)}"
        )
    with open(data_file, "r") as fh:
        first_line = fh.readline()
    ncols = len(first_line.rstrip("\n").split(sep))
    header_names = [f"_col{i}" for i in range(ncols)]
    for canon, idx in zip(_COLIDX_NAMES, colidx):
        header_names[idx] = canon
    name_for = {canon: canon for canon in _COLIDX_NAMES[: len(colidx)]}
    return header_names, name_for


def _iter_csv_chunks(
    data_file,
    header_names,
    name_for,
    sep,
    needed_canonical,
    chunk_size,
    block_size,
    ranges=None,
):
    """
    Stream a raw data file in row-chunks with canonical column names.

    Parameters
    ----------
    data_file : str or pathlib.Path
        The raw data file to be parsed.
    header_names : list of str or None
        As returned by `_resolve_modkit_schema`.
    name_for : dict of str to str
        As returned by `_resolve_modkit_schema`.
    sep : str
        Field delimiter used in the file.
    needed_canonical : list of str
        Which canonical columns to read (a subset of
        `_CANONICAL_NAMES`); others are skipped at parse time.
    chunk_size : int
        Approximate minimum number of rows accumulated before a chunk
        is yielded (the last chunk may be smaller).
    block_size : int
        Byte size of the underlying pyarrow read buffer per batch.
    ranges : list of (int, int), optional
        Byte ranges of the file body to read, in order (see
        `_read_ranges`), each parsed separately so that memory is
        bounded by the largest range; rows are yielded as one stream.
        None reads the whole file at once.

    Yields
    ------
    pd.DataFrame
        Successive row-chunks with columns renamed to their canonical
        names.
    """
    include = [name_for[c] for c in needed_canonical]
    types = {name_for[c]: _CANONICAL_PA_TYPES[c] for c in needed_canonical}
    parse_opts = pyarrow_csv.ParseOptions(delimiter=sep)
    convert_opts = pyarrow_csv.ConvertOptions(
        include_columns=include, column_types=types
    )
    rename = {name_for[c]: c for c in needed_canonical}

    def open_reader(source, column_names):
        read_opts = pyarrow_csv.ReadOptions(
            block_size=block_size,
            column_names=column_names,
            autogenerate_column_names=False,
        )
        return pyarrow_csv.open_csv(
            source,
            read_options=read_opts,
            parse_options=parse_opts,
            convert_options=convert_opts,
        )

    def batches():
        if ranges is None:
            yield from open_reader(str(data_file), header_names)
            return
        names = header_names or _header_columns(data_file, sep)
        with pa.OSFile(str(data_file)) as fh:
            for start, end in ranges:
                data = fh.read_at(end - start, start)
                yield from open_reader(pa.BufferReader(data), names)

    buf, buf_rows = [], 0
    for batch in batches():
        buf.append(batch)
        buf_rows += batch.num_rows
        if buf_rows >= chunk_size:
            yield pa.Table.from_batches(buf).to_pandas().rename(columns=rename)
            buf, buf_rows = [], 0
    if buf:
        yield pa.Table.from_batches(buf).to_pandas().rename(columns=rename)


def _is_primary(df):
    """Bool mask of rows from primary alignments, per the `flag` column."""
    return (df["flag"].to_numpy() & _NON_PRIMARY_FLAGS) == 0
