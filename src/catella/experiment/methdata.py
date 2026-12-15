# methdata.py

import json
import os
import shutil
import tempfile
import weakref
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from collections.abc import Mapping as ABCMapping
from dataclasses import dataclass, field, fields
from functools import partial
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any, Self

import h5py
import numpy as np
import pandas as pd

from catella import h5_utils
from catella._analysis_io import (
    _FILE_TYPE_ATTR,
    _analysis_group,
    _check_file_type,
    _read_entries,
    _read_subsets,
    _save_analysis,
)
from catella._batches import _row_batches
from catella._dataclasses import _add_frozen_properties, _init_frozen_fields
from catella._regions import (
    Region,
    _check_region_ends,
    _check_region_lengths,
    _check_region_names,
    _parse_regions,
    _region_list,
)
from catella._warnings import _warn
from catella.containers import (
    _SOURCE_NAMES,
    AnalysisMap,
    FixedKeyMap,
    SubsetMap,
)
from catella.experiment._calibration import _fold_contexts
from catella.experiment._contexts import (
    _channel_site_masks,
    _resolve_channels,
    _strand_site_masks,
)
from catella.experiment._filter import (
    _check_nmad,
    _check_range,
    _dropout_fracs,
    _filter_rows,
    _mean_scores,
    _nan_dropped_rows,
    _range_keep,
    _range_rule,
    _resolve_sources,
    _source_coverage,
)
from catella.experiment._ingest import (
    _PER_MOL_KEYS,
    _STR_PER_MOL_KEYS,
    _combined_strand_source,
    _ingest_into,
    _ingest_sources,
    _keep_regions,
    _merge_staging,
    _read_coords,
    _read_pool,
    _write_coords,
)
from catella.experiment._qc import _check_percentiles, _region_qc_rows
from catella.experiment._reads import _check_span
from catella.experiment._reference import (
    _load_refseqs,
    _load_region_refseqs,
    _normalize_mtase,
    _read_chromsize,
)
from catella.h5_array import H5Array

# Estimated peak memory of to_dense(as_h5array=False) per molecule and
# base pair: the pivot needs ~9x the 8-byte result (measured on 1000 and
# 4000 molecules of 5.6 kb)
_DENSE_BYTES_PER_CELL = 72

# to_dense(as_h5array=False) warns above this estimated peak memory
_DENSE_WARN_BYTES = 10**9


# The catella_type tag of experiment files
_FILE_TYPE = "MethPrintExperiment"


def _names_repr(obj):
    # List public slots and properties by name, not by value
    cls = obj.__class__
    names = [attr for attr in cls.__slots__ if not attr.startswith("_")]
    names += [
        attr
        for attr, value in cls.__dict__.items()
        if isinstance(value, property) and not attr.startswith("_")
    ]
    return f"{cls.__name__}({', '.join(names)})"


@_add_frozen_properties
@dataclass(frozen=True, slots=True, init=False, eq=False)
class SourceData:
    """
    Raw molecules and calls of one data source (test, unmeth or meth).

    .. note::
       Built by `MethPrintData`; not meant to be created directly.
    """

    _frozen_mol_id: np.ndarray = field(
        metadata={"doc": "np.ndarray: Read id of each molecule."}
    )

    _frozen_data: pd.DataFrame = field(
        metadata={
            "doc": "pd.DataFrame: Calls, with columns `mol_index`, `pos`, "
            "`strand`, `mod_qual` and `mod_code`."
        }
    )

    _frozen_mol_start: np.ndarray | None = field(
        metadata={
            "doc": "np.ndarray: Start (bp) of each molecule's read "
            "extent, or None if not recorded."
        }
    )

    _frozen_mol_end: np.ndarray | None = field(
        metadata={
            "doc": "np.ndarray: End (bp, exclusive) of each molecule's "
            "read extent, or None if not recorded."
        }
    )

    _frozen_gaps: np.ndarray | None = field(
        metadata={
            "doc": "np.ndarray: Internal gaps, shape (n_gap, 2), grouped "
            "by molecule, or None if not recorded."
        }
    )

    _frozen_gap_offset: np.ndarray | None = field(
        metadata={
            "doc": "np.ndarray: Length nmol + 1; the gaps of molecule i "
            "are `gaps[gap_offset[i]:gap_offset[i + 1]]`, or None."
        }
    )

    _frozen_mol_strand: np.ndarray | None = field(
        metadata={
            "doc": "np.ndarray: Strand label of each molecule: the "
            "strand its calls are on ('+' or '-'), 'b' if they are on "
            "both strands, or '.' if on neither; None if not recorded."
        }
    )

    def __init__(self, **kwargs: Any):
        _init_frozen_fields(
            self, kwargs, "SourceData is built by MethPrintData"
        )

    def __repr__(self):
        return _names_repr(self)

    @property
    def nmol(self) -> int:
        """Number of molecules."""
        return len(self._frozen_mol_id)

    @classmethod
    def _create(cls, name="source", **kwargs) -> Self:
        """
        Build and check one source.

        Raises
        ------
        ValueError
            If the per-molecule arrays do not match the number of
            molecules, or `gaps`/`gap_offset` do not fit together.
        """
        obj = cls(**kwargs, _internal=True)
        nmol = obj.nmol
        for key in ("mol_start", "mol_end", "mol_strand"):
            arr = getattr(obj, f"_frozen_{key}")
            if arr is not None and len(arr) != nmol:
                raise ValueError(
                    f"{name} {key} has length {len(arr)}, expected {nmol}"
                )
        gaps, offset = obj._frozen_gaps, obj._frozen_gap_offset
        if (gaps is None) != (offset is None):
            raise ValueError(
                f"{name} gaps and gap_offset must both be given or both "
                "be None"
            )
        if offset is not None and (
            len(offset) != nmol + 1 or offset[-1] != len(gaps)
        ):
            raise ValueError(
                f"{name} gap_offset must have length {nmol + 1} and end at "
                f"{len(gaps)}"
            )
        return obj

    def _take_fields(self, keep):
        """
        Fields of this source restricted to the molecules in `keep`.

        Parameters
        ----------
        keep : np.ndarray
            Bool, one entry per molecule.

        Returns
        -------
        dict
            `mol_id`, `data` and the per-molecule keys, as taken by
            `SourceData._create`. Kept molecules stay in order and are
            renumbered 0..nkept-1 in `data["mol_index"]`; fields that
            are None stay None.
        """
        keep = np.asarray(keep, dtype=bool)
        new_index = np.cumsum(keep) - 1
        data = self._frozen_data
        mol_index = data["mol_index"].to_numpy()
        rows = keep[mol_index]
        data = data.loc[rows].reset_index(drop=True)
        data["mol_index"] = new_index[mol_index[rows]].astype(
            mol_index.dtype
        )
        out = {"mol_id": self._frozen_mol_id[keep], "data": data}
        for key in ("mol_start", "mol_end", "mol_strand"):
            arr = getattr(self, f"_frozen_{key}")
            out[key] = None if arr is None else arr[keep]
        gaps, offset = self._frozen_gaps, self._frozen_gap_offset
        if offset is None:
            out["gaps"] = out["gap_offset"] = None
            return out
        counts = np.diff(offset)
        out["gaps"] = gaps[np.repeat(keep, counts)]
        out["gap_offset"] = np.concatenate(
            ([0], np.cumsum(counts[keep]))
        ).astype(offset.dtype)
        return out


@_add_frozen_properties
@dataclass(frozen=True, slots=True, init=False, eq=False)
class MethPrintData:
    """
    Container for MethPrint experimental data for a single region.

    This class stores methylation signal data for test samples and optional
    control samples (unmethylated and fully methylated). Data are stored
    as Pandas DataFrames and retrieved via read-only properties that
    provide defensive copies. An optional reference nucleotide sequence
    for the region may also be stored, via `refseq`.

    .. note::
       This class is intended for internal use within a
       :class:`MethPrintExperiment`. Use the experiment's loading
       mechanisms rather than instantiating this class directly.
    """

    region: str
    """The region identifier for this data block."""

    nbp: int
    """The total number of base pairs in the chromatin fiber."""

    _frozen_refseq: str | None = field(
        metadata={
            "doc": "str: The reference nucleotide sequence for this "
            "region, or None if not provided."
        }
    )

    _frozen_coords: Region | None = field(
        metadata={
            "doc": "Region: Genomic coordinates of this region, or None "
            "if not stored."
        }
    )

    _frozen_test: SourceData = field(
        metadata={"doc": "SourceData: The test (chromatin) molecules."}
    )

    _frozen_unmeth: SourceData | None = field(
        metadata={
            "doc": "SourceData: The unmethylated control molecules, or "
            "None if not given."
        }
    )

    _frozen_meth: SourceData | None = field(
        metadata={
            "doc": "SourceData: The methylated control molecules, or "
            "None if not given."
        }
    )

    def __init__(self, **kwargs: Any):
        _init_frozen_fields(
            self, kwargs, "use MethPrintData._load() to instantiate this class"
        )

    @property
    def sources(self) -> Mapping[str, SourceData]:
        """
        The sources present, by name, in the order test, unmeth, meth.

        Returns
        -------
        Mapping of str to SourceData
            Read-only; a control that was not given is absent.
        """
        return MappingProxyType(
            {
                name: getattr(self, f"_frozen_{name}")
                for name in _SOURCE_NAMES
                if getattr(self, f"_frozen_{name}") is not None
            }
        )

    def _save(self, group):
        dt = h5py.string_dtype(encoding="utf-8")  # For storing strings
        gregion = group.create_group(self.region)
        gmeta = gregion.create_group("metadata")
        gmeta.attrs["chrom"] = self.region
        gmeta.attrs["nbp"] = self.nbp
        _write_coords(gmeta, self._frozen_coords)
        if self._frozen_refseq is not None:
            gmeta.create_dataset("refseq", data=self._frozen_refseq, dtype=dt)
        gdata = gregion.create_group("data")

        for name, src in self.sources.items():
            gdata.create_dataset(
                name + "_mol_id", data=src._frozen_mol_id, dtype=dt
            )
            h5_utils.save_df(name + "_data", src._frozen_data, gdata)
            for key in _PER_MOL_KEYS:
                arr = getattr(src, f"_frozen_{key}")
                if arr is None:
                    continue
                if key in _STR_PER_MOL_KEYS:
                    arr = np.asarray(arr).astype("S1")
                gdata.create_dataset(f"{name}_{key}", data=arr)

    @classmethod
    def _load(cls, group, region) -> Self:
        if region not in group:
            raise ValueError(f"cannot find data for the region {region}")
        gregion = group[region]
        gmeta = gregion["metadata"]
        region = gmeta.attrs["chrom"]
        nbp = int(gmeta.attrs["nbp"])
        refseq = gmeta["refseq"].asstr()[()] if "refseq" in gmeta else None
        coords = _read_coords(gmeta, region)

        gdata = gregion["data"]
        kwargs = {}
        for name in _SOURCE_NAMES:
            if f"{name}_mol_id" not in gdata or f"{name}_data" not in gdata:
                continue
            kwargs[f"{name}_mol_id"] = gdata[f"{name}_mol_id"].asstr()[()]
            kwargs[f"{name}_data"] = h5_utils.load_df(f"{name}_data", gdata)
            for key in _PER_MOL_KEYS:
                if f"{name}_{key}" not in gdata:
                    continue
                arr = gdata[f"{name}_{key}"][()]
                kwargs[f"{name}_{key}"] = arr.astype(
                    "U1" if key in _STR_PER_MOL_KEYS else np.int64
                )
        return cls._create(
            region=region, nbp=nbp, refseq=refseq, coords=coords, **kwargs
        )

    @classmethod
    def _create(cls, **kwargs) -> Self:
        """
        Build from flat keyword arguments.

        Besides `region`, `nbp`, `refseq` and `coords`, each source is
        given as `{source}_mol_id`, `{source}_data` and, optionally,
        `{source}_mol_start`, `{source}_mol_end`, `{source}_gaps`,
        `{source}_gap_offset` and `{source}_mol_strand`; a source
        without `mol_id` and `data` is absent.
        """
        if kwargs.get("nbp") <= 0:
            raise ValueError("nbp must be positive")
        for name in _SOURCE_NAMES:
            fields_ = {
                key: kwargs.pop(f"{name}_{key}", None)
                for key in ("mol_id", "data", *_PER_MOL_KEYS)
            }
            if fields_["mol_id"] is None or fields_["data"] is None:
                continue
            kwargs[name] = SourceData._create(name=name, **fields_)
        return cls(**kwargs, _internal=True)

    def __repr__(self):
        return _names_repr(self)


class LazyRawDataMap(ABCMapping):
    """
    Load per-region MethPrintData from an HDF5 file on demand.

    Region data is read from disk the first time it is accessed and
    kept in a small least-recently-used cache. Accessing a different
    region once the cache is full evicts the least-recently-used
    entry, bounding how many regions' raw data can be resident in
    memory at once, while repeated access to the same region avoids
    re-reading it from disk.
    """

    def __init__(self, path, regions, *, max_cached=1):
        self._path = str(path)
        self._regions = tuple(regions)
        self._max_cached = max_cached
        self._cache = OrderedDict()

    def __getitem__(self, region):
        if region not in self._regions:
            raise KeyError(region)
        if region in self._cache:
            self._cache.move_to_end(region)
            return self._cache[region]
        with h5py.File(self._path, "r") as h5stream:
            data = MethPrintData._load(h5stream["raw_data"], region)
        self._cache[region] = data
        if len(self._cache) > self._max_cached:
            self._cache.popitem(last=False)
        return data

    def __iter__(self):
        return iter(self._regions)

    def __len__(self):
        return len(self._regions)

    def nmol(self, region, source):
        """
        Number of molecules of one source, without loading its calls.

        Parameters
        ----------
        region : str
            The region.
        source : {"test", "unmeth", "meth"}
            The source.

        Returns
        -------
        int or None
            The number of molecules, or None if `region` has no
            `source`.

        Raises
        ------
        KeyError
            If `region` is not in this map.
        """
        if region not in self._regions:
            raise KeyError(region)
        if region in self._cache:
            src = self._cache[region].sources.get(source)
            return None if src is None else src.nmol
        with h5py.File(self._path, "r") as h5stream:
            gdata = h5stream["raw_data"][region]["data"]
            key = f"{source}_mol_id"
            return int(gdata[key].shape[0]) if key in gdata else None

    def coords(self):
        """
        Coordinates and length of each region, read from the region
        metadata only (no raw call table is loaded).

        Returns
        -------
        list of (str, Region or None, int)
            `(region, coords, nbp)` per region, in region order.
        """
        with h5py.File(self._path, "r") as h5stream:
            graw = h5stream["raw_data"]
            out = []
            for region in self._regions:
                gmeta = graw[region]["metadata"]
                out.append(
                    (
                        region,
                        _read_coords(gmeta, region),
                        int(gmeta.attrs["nbp"]),
                    )
                )
        return out


def _source_nmol(raw_data, region, source):
    """
    Number of molecules of `source` in `region`, or None if absent.

    Module-level, so a `SubsetMap` holds no reference back to its
    experiment.
    """
    if isinstance(raw_data, LazyRawDataMap):
        return raw_data.nmol(region, source)
    src = raw_data[region].sources.get(source)
    return None if src is None else src.nmol


def _coords_table(rows):
    """
    The `region_coords` table from `(region, coords, nbp)` rows.

    Parameters
    ----------
    rows : iterable of (str, Region or None, int)
        Per region, its coordinates (None if not stored) and length.

    Returns
    -------
    pd.DataFrame
        See `MethPrintExperiment.region_coords`.
    """
    records = []
    for region, coords, nbp in rows:
        records.append(
            {
                "region": region,
                "ref_chrom": None if coords is None else coords.chrom,
                "ref_start": None if coords is None else coords.start,
                "ref_end": None if coords is None else coords.end,
                "ref_strand": None if coords is None else coords.strand,
                "nbp": nbp,
            }
        )
    table = pd.DataFrame(
        records,
        columns=[
            "region", "ref_chrom", "ref_start", "ref_end", "ref_strand",
            "nbp",
        ],
    )
    table = table.astype(
        {
            "ref_chrom": "string",
            "ref_start": "Int64",
            "ref_end": "Int64",
            "ref_strand": "string",
            "nbp": "int64",
        }
    )
    return table.set_index("region")


# Valid values for the filter_mols()/mol_qc() string arguments.
_VALID_UNMAPPED_STRAND = {"union", "drop", "+", "-"}
_VALID_FILTER_METHOD = {"separate", "aggregate"}
_VALID_QC_METRIC = {"dropout", "mean_score"}
_VALID_MISSING = {"skip", "zero"}
# Columns of the per-subset filter_mols summary in analysis
_FILTER_COLUMNS = [
    "metric", "channel", "rule", "median", "mad", "nmad", "lo", "hi", "n",
    "kept",
]


@dataclass(slots=True, init=False, weakref_slot=True)
class MethPrintExperiment:
    """
    Manager for MethPrint experimental data and analysis results.

    This class provides tools to load raw methylation signals from sequencing
    files, manage control datasets (unmethylated and methylated, which are
    optional), and store the results of normalization and downstream analyses.

    .. note::
       Direct instantiation is disabled. Use :meth:`load_raw` to process new
       sequencing data or :meth:`load` to open an existing HDF5 dataset.
    """

    _raw_data: Mapping[str, MethPrintData]
    _analysis: Mapping[str, AnalysisMap]
    _subsets: Mapping[str, SubsetMap]
    _global_analysis: AnalysisMap
    _finalizer: Any | None
    _tmp_dir: str | None
    _exp_file: str | None
    _mtase: tuple[str, ...] | None
    _wrap: bool
    _strand_source: str
    _region_coords: pd.DataFrame | None

    def __init__(self, **kwargs: Any):
        if not kwargs.pop("_internal", False):
            raise TypeError(
                "use MethPrintExperiment.load() or .load_raw() "
                "to instantiate this class"
            )

        # Bulk assignment of fields
        for f in fields(self):
            val = kwargs.get(f.name)
            if val is not None:
                setattr(self, f.name, val)

        # Create the dicts for analysis
        self._analysis = {region: AnalysisMap() for region in self._raw_data}
        self._subsets = {
            region: SubsetMap(partial(_source_nmol, self._raw_data, region))
            for region in self._raw_data
        }
        self._global_analysis = AnalysisMap()

        self._finalizer = kwargs.get("_finalizer")

        # Scratch directory shared by this experiment's own staging
        # file and any later smooth()/meth_prob() calls that don't
        # specify their own tmp_dir (set by load_raw() when it
        # generates one, or lazily by resolve_tmp_dir()).
        self._tmp_dir = kwargs.get("_tmp_dir")

        # File this experiment was loaded from, or last saved to (None
        # if never saved); used as save()'s default destination.
        self._exp_file = kwargs.get("_exp_file")

        # Methyltransferase(s) used, or None; set at load_raw() time.
        self._mtase = kwargs.get("_mtase")

        # Whether raw positions were folded around the fiber center;
        # set at load_raw() time.
        self._wrap = kwargs.get("_wrap", False)

        # Input column the row strand was read from; set at load_raw()
        self._strand_source = kwargs.get("_strand_source", "ref_strand")

        # Table of region coordinates, built on first use
        self._region_coords = None

    @staticmethod
    def _cleanup_tmp_dir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)

    def resolve_tmp_dir(self):
        """
        Return this experiment's scratch directory for temporary HDF5
        files, creating and caching one under the system default
        temporary directory the first time it's needed. The directory
        is removed once the experiment is closed or garbage-collected;
        see `close`.

        Returns
        -------
        str
            Path to the resolved scratch directory.
        """
        if self._tmp_dir is None:
            self._tmp_dir = h5_utils.fresh_tmp_dir()
            self._finalizer = weakref.finalize(
                self, MethPrintExperiment._cleanup_tmp_dir, self._tmp_dir
            )
        return self._tmp_dir

    def close(self):
        """
        Delete this experiment's scratch directory (all temporary HDF5
        files created for it, e.g. by `load_raw`, `smooth`, or
        `meth_prob`), if one was created. No-op for experiments with no
        scratch directory (e.g. from `.load()` with no later
        `smooth`/`meth_prob` calls).
        """
        if self._finalizer is not None:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    @classmethod
    def load_raw(
        cls,
        *,
        chromsize: str | Path,
        test_file: str | Path,
        unmeth_file: str | Path | None = None,
        meth_file: str | Path | None = None,
        fasta_file: str | Path | None = None,
        mtase: str | list[str] | None = None,
        regions: str | Path | Iterable | None = None,
        wrap: bool = False,
        colidx: list | None = None,
        max_nmol: int | None = None,
        balance_strand: bool = False,
        seed: int | None = None,
        chunk_size: int = 250000,
        tmp_dir: str | Path | None = None,
        max_cached_regions: int = 1,
        nworker: int = 1,
        min_gap: int | None = 20,
        gaps_bed: str | Path | Iterable | None = None,
        min_overlap: int = 0,
        count_5hmc: bool = False,
    ) -> Self:
        """
        Create an experiment by processing raw sequencing data files.

        Reads region sizes and experimental data (typically modkit
        output), drops canonical calls (`mod_code` of '-') and
        molecules left without a call, re-orients
        data if requested, and splits signals by region into a
        staging HDF5 file that the returned experiment lazily loads
        (see `load`). If more than one of `test_file`/`unmeth_file`/
        `meth_file` is given, each is read independently and merged
        afterward.

        Parameters
        ----------
        chromsize : str or pathlib.Path
            Tab-separated file of chromosome names and lengths (bp).
            Unless `regions` gives intervals, each chromosome is
            analyzed as one region.
        test_file : str or pathlib.Path
            Raw experimental (test) data file.
        unmeth_file : str or pathlib.Path, optional
            Unmethylated control data file.
        meth_file : str or pathlib.Path, optional
            Fully methylated control data file.
        fasta_file : str or pathlib.Path, optional
            Multi-FASTA file of reference sequences (record id
            matching `chromsize`); each region's sequence is stored on
            `MethPrintData.refseq`.
        mtase : str or list of str, optional
            Methyltransferase(s) used to generate the test data: 'A'
            (any-context adenine, e.g., EcoGII), 'CG' (CpG, e.g.,
            M.SssI), 'GC' (GpC, e.g., M.CviPI). One label, a list of
            labels, or None (default) if unspecified. If given, a call
            is kept only if some label accepts both its position (with
            `fasta_file`) and its `mod_code`: 'a' or '28871' (6mA) for
            'A', 'm' or '27551' (5mC) for 'CG' and 'GC'. Kept 5mC and
            5hmC calls at one read and position are summed into one
            (`mod_qual` at most 1); no other mod codes may share a
            read and position.
        regions : str, pathlib.Path, or iterable, optional
            Regions to analyze: None (default) for every chromosome in
            `chromsize`; chromosome name(s), each a whole region; a
            BED file; or `(chrom, start, end[, name[, strand]])`
            tuples. Intervals are 0-based and half-open, named
            `chrom_start_end` by default (BED column 4 otherwise);
            positions are relative to `start` (see `region_coords`).
        wrap : bool, default False
            If True, calculates positions relative to the fiber center
            (useful for circular or symmetrical fibers). No read
            extents are recorded (see Notes).
        colidx : list of int, optional
            Explicit column indices if the input file has no header
            matching Modkit's column names, in canonical field order:
            `read_id`, `ref_position`, `region`, the call strand,
            `mod_qual`, `mod_code`, and optionally `alignment_start`,
            `alignment_end` (6 or 8 entries). With a header, the call
            strand is `ref_mod_strand` if present, else `ref_strand`.
        max_nmol : int or None
            Maximum number of molecules to extract for each region.
        balance_strand : bool, default False
            If True, keep an equal number of '+' and '-' strand
            molecules per region: at most `max_nmol`; fewer if
            either strand has fewer than `max_nmol // 2` molecules
            (warns). Molecules with unmapped strand ('.') are dropped.
            Requires `max_nmol` of at least 2, and no molecule with
            calls on both strands.
        seed : int or None
            Random number generator seed for downsampling when
            `max_nmol` is given; independent per data file when more
            than one is given.
        chunk_size : int, default 250000
            Approximate number of rows read (and held in memory) per
            streamed chunk. Larger values raise peak memory without
            speeding up ingest.
        tmp_dir : str or Path, optional
            Directory for the scratch staging file backing the
            returned experiment's raw data (removed once the
            experiment is closed or garbage-collected; see `close`).
            A fresh `catella_<timestamp>_<hex>` subfolder is created
            under it (or under the system default temporary directory)
            and reused by later `smooth`/`meth_prob` calls.
        max_cached_regions : int, default 1
            Maximum number of regions' raw data kept in memory at
            once by the returned experiment (forwarded to `load`).
        nworker : int, default 1
            Number of processes reading each raw data file; files are
            read one after another, each split into up to `nworker`
            parts of at least 64 MB. Assumes each read's rows are
            contiguous (as in modkit output; otherwise the file is
            read in one process). Peak memory grows by about 1 GB per
            process. A bgzipped (BGZF) file, as modkit writes, is also
            decompressed with `nworker` threads. Never changes the
            resulting data.
        min_gap : int or None, default 20
            Minimum net deletion (bp) inside a read recorded as an
            internal gap, a stretch the read did not measure (see
            Notes). None records no gaps.
        gaps_bed : str, pathlib.Path, or list of them, optional
            BED12 file(s) from `bedtools bamtobed -bed12 -splitD`
            (filter out non-primary alignments first, e.g.,
            `samtools view -F 2304`). For the reads listed, gaps are
            taken from the alignment blocks instead of being inferred.
        min_overlap : int, default 0
            Minimum overlap (bp) of a molecule's read extent with a
            region (internal gaps not subtracted); molecules
            overlapping less are dropped before `max_nmol` sampling.
        count_5hmc : bool, default False
            If True, 'CG' and 'GC' of `mtase` also keep 5hmC calls ('h'
            or '76792'); 5mC and 5hmC calls at one position are summed
            into the probability of a modified C, of `mod_code` 'mh'.
            For models that call
            both (e.g., 5mC_5hmC), where 5hmC takes part of the 5mC
            signal.

        Returns
        -------
        MethPrintExperiment
            A newly initialized experiment object containing the processed
            data.

        Raises
        ------
        ValueError
            If region names are not unique, if control datasets
            contain regions not found in the test dataset, if
            `regions` contains a region not found in `chromsize`,
            if a sequence in `fasta_file` does not match its
            region's length in `chromsize`, if `mtase`
            contains an unknown or duplicate label, or if
            `balance_strand` is True and `max_nmol` is None or less
            than 2, if `colidx` has neither 6 nor 8 entries, if
            `min_gap` is neither None nor a positive integer, if
            `gaps_bed` is given with `wrap` True or `min_gap` None, if
            a region is longer than 1 Mb, if a region name is not
            safe as a file name, if `regions` gives intervals with
            `wrap` True, or if an interval's chromosome is not in
            `chromsize` or its end is past the chromosome's end, or
            if no interval region has molecules in every given file, or
            if `min_overlap` is negative, not an integer, or positive
            with `wrap` True, or if `mtase` is given and a file has
            calls but none with a `mod_code` of `mtase`, or if a file
            has molecules but none with a kept call, or if a read
            has two calls of the same `mod_code` at one position, or
            calls of mod codes other than 5mC and 5hmC at one
            position, or if `balance_strand` is True and a molecule
            has calls on both strands, or if `nworker` is not a
            positive integer.
        TypeError
            If `regions` has an unsupported type or mixes names and
            tuples.

        Warns
        -----
        UserWarning
            If a region is longer than 100 kb. If `balance_strand` is
            True and a region has fewer
            than `max_nmol // 2` molecules on either strand, or if
            rows have a `ref_position` outside the region or come
            from secondary or supplementary alignments (per Modkit's
            `flag` column, present with `--allow-non-primary`); those
            rows are dropped. Also if some molecules' rows are not
            ordered along the reference; those get no internal gaps.
            Also if interval regions are dropped for lacking molecules
            in some given file. Also if calls at positions of `mtase`
            are dropped for their `mod_code` (e.g., 5mC calls at read
            mismatches over a reference A with `mtase` 'A'). Also if
            molecules are dropped for having no kept call (only
            canonical calls, or none accepted by `mtase`); these are
            dropped before `max_nmol` sampling. Also if `nworker` is
            above 1 and a file's rows of one read are not contiguous;
            that file is then streamed in one process.

        Notes
        -----
        Unless `wrap` is True, each molecule's read extent is stored as
        `mol_start`/`mol_end` of its source (e.g.
        `exp.raw[region].test.mol_start`), from the
        `alignment_start`/`alignment_end` columns, or else from its
        first and last row.

        Internal gaps (deletions, which leave no rows) are stored as
        `gaps`/`gap_offset` of each source. They are inferred from the
        `forward_read_position` column: a net deletion of at least
        `min_gap` between consecutive rows marks the stretch between
        them as a gap.
        """
        if (
            isinstance(nworker, bool)
            or not isinstance(nworker, Integral)
            or nworker < 1
        ):
            raise ValueError(
                f"nworker must be a positive integer, got {nworker!r}"
            )
        if min_gap is not None and (
            isinstance(min_gap, bool)
            or not isinstance(min_gap, Integral)
            or min_gap < 1
        ):
            raise ValueError(
                f"min_gap must be None or a positive integer, got {min_gap!r}"
            )
        if isinstance(gaps_bed, (str, Path)):
            gaps_bed = [gaps_bed]
        elif gaps_bed is not None:
            gaps_bed = list(gaps_bed)
        if gaps_bed and (wrap or min_gap is None):
            raise ValueError(
                "gaps_bed requires wrap=False and min_gap not None"
            )
        if (
            isinstance(min_overlap, bool)
            or not isinstance(min_overlap, Integral)
            or min_overlap < 0
        ):
            raise ValueError(
                "min_overlap must be a non-negative integer, got "
                f"{min_overlap!r}"
            )
        if min_overlap and wrap:
            raise ValueError("min_overlap requires wrap=False")
        if balance_strand:
            if max_nmol is None:
                raise ValueError("balance_strand requires max_nmol")
            if max_nmol < 2:
                raise ValueError(
                    "max_nmol must be at least 2 when balance_strand is "
                    f"True, got {max_nmol}"
                )
        mtase = _normalize_mtase(mtase)
        kind, parsed = _parse_regions(regions)
        if kind == "regions":
            if wrap:
                raise ValueError(
                    "regions given as intervals require wrap=False"
                )
            chrom_sizes, _ = _read_chromsize(chromsize, False, None)
            sizes = {r.name: r.end - r.start for r in parsed}
            _check_region_lengths(sizes)
            _check_region_ends(parsed, chrom_sizes)
            coords = {r.name: r for r in parsed}
            refseq_by_region = _load_region_refseqs(
                fasta_file, parsed, chrom_sizes
            )
        else:
            chrom_sizes, sizes = _read_chromsize(chromsize, wrap, parsed)
            _check_region_lengths(sizes)
            _check_region_names(list(sizes))
            coords = {
                r: Region(r, 0, chrom_sizes[r], r, ".") for r in sizes
            }
            refseq_by_region = _load_refseqs(fasta_file, chrom_sizes)

        tmp_dir = h5_utils.fresh_tmp_dir(base_dir=tmp_dir)
        fd, tmp_file = tempfile.mkstemp(suffix=".h5", dir=tmp_dir)
        os.close(fd)

        files = [("test", test_file)]
        if unmeth_file is not None:
            files.append(("unmeth", unmeth_file))
        if meth_file is not None:
            files.append(("meth", meth_file))
        ingest_kwargs = {
            "sep": "\t",
            "colidx": colidx,
            "chunk_size": chunk_size,
            "block_size": 64 * 1024 * 1024,
            "sizes": sizes,
            "coords": coords,
            "chrom_sizes": chrom_sizes,
            "wrap": wrap,
            "refseq_by_region": refseq_by_region,
            "mtase": mtase,
            "max_nmol": max_nmol,
            "balance_strand": balance_strand,
            "tmp_dir": tmp_dir,
            "min_gap": min_gap,
            "gaps_bed": gaps_bed,
            "min_overlap": min_overlap,
            "count_5hmc": count_5hmc,
        }

        try:
            with (
                _read_pool(nworker, ingest_kwargs) as pool,
                h5py.File(tmp_file, "w") as h5stream,
            ):
                ingest_kwargs["nworker"] = nworker
                ingest_kwargs["pool"] = pool
                graw = h5stream.create_group("raw_data")
                h5stream.create_group("analysis")
                h5stream.create_group("global_analysis")
                h5stream.create_group("subsets")
                h5stream.attrs[_FILE_TYPE_ATTR] = _FILE_TYPE
                if mtase is not None:
                    h5stream.attrs["mtase"] = ",".join(mtase)
                h5stream.attrs["wrap"] = bool(wrap)

                if len(files) == 1:
                    rng = (
                        None
                        if max_nmol is None
                        else np.random.default_rng(seed)
                    )
                    found = _ingest_into(
                        graw, *files[0], rng=rng, **ingest_kwargs
                    )
                    if kind == "regions":
                        _keep_regions([found], sizes)
                else:
                    ingested = _ingest_sources(
                        files, seed=seed, **ingest_kwargs
                    )
                    keep = None
                    if kind == "regions":
                        found = [r for _, r, _ in ingested]
                        keep = _keep_regions(found, sizes)
                    _merge_staging(graw, ingested, keep)
                h5stream.attrs["strand_source"] = _combined_strand_source(
                    graw
                )
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        exp = cls.load(tmp_file, max_cached_regions=max_cached_regions)
        # tmp_file is an internal staging file, not a real save target
        exp._exp_file = None
        exp._tmp_dir = tmp_dir
        exp._finalizer = weakref.finalize(
            exp, MethPrintExperiment._cleanup_tmp_dir, tmp_dir
        )
        return exp

    def save(
        self,
        exp_file: str | Path | None = None,
        *,
        subset: str | None = None,
        regions: str | list | None = None,
    ):
        """
        Save the experiment data, analysis and subsets to an HDF5 file.

        Saving to an existing file updates it in place. Analysis arrays
        already stored in the file (H5Array entries, and NumPy entries
        not accessed since loading) are relinked rather than copied, so
        re-saving needs no extra disk space for them, and loaded arrays
        held elsewhere stay usable afterwards. A NumPy entry that was
        accessed is written again in full.

        Parameters
        ----------
        exp_file : str or pathlib.Path, optional
            The output file path. Raw data is skipped only if this is
            the file the experiment is already backed by. If None,
            saves to the file this experiment was loaded from or last
            saved to. Required with `subset` or `regions`.
        subset : str, optional
            If given, write a new file with only the raw data of the
            molecules this subset keeps (see Notes).
        regions : str or list of str, optional
            If given, write a new file with only the raw data of these
            regions (see Notes). With `subset`, each must have the subset.

        Raises
        ------
        ValueError
            If `exp_file` is None and this experiment has no file to
            default to (e.g. fresh from `load_raw()` and never saved).
            With `subset` or `regions`: if `exp_file` is None or the file
            the raw data is read from, `regions` is empty or holds an
            unknown region, or `subset` keeps no test molecule.
        KeyError
            If `subset` and `regions` are given and a region of `regions`
            has no subset`subset`.
        OSError
            If the file is open elsewhere (e.g. by another loaded
            experiment) or cannot be written to disk.

        Warns
        -----
        UserWarning
            With `subset`: if regions or controls are left out.

        Notes
        -----
        An interrupted save keeps the previous analysis. A hard kill or
        power loss mid-save can corrupt the file; save to a new path to
        be safe.

        With `subset` or `regions`, the new file holds raw data only:
        analysis, global analysis and subsets are not carried over (to
        keep them for some regions only, `load(regions=...)` and save
        that). With `subset`, kept molecules are renumbered in order;
        regions without the subset (unless listed in `regions`) or with
        no kept test molecule are left out, as are controls with no
        kept molecule. The root attributes `filtered_from`,
        `filter_subset` and `filter_counts` record the filtering. This
        experiment is not changed.
        """
        if subset is not None or regions is not None:
            self._save_filtered(exp_file, subset, regions)
            return
        if exp_file is None:
            exp_file = self._exp_file
            if exp_file is None:
                raise ValueError(
                    "no exp_file given and this experiment has not "
                    "been saved before; pass 'exp_file' explicitly"
                )

        dest_path = Path(exp_file)
        same_file = (
            self._exp_file is not None
            and dest_path.exists()
            and Path(self._exp_file).exists()
            and os.path.samefile(self._exp_file, dest_path)
        )

        def write_raw(h5stream):
            h5stream.attrs[_FILE_TYPE_ATTR] = _FILE_TYPE
            # Other destinations always get a fresh copy of raw data
            if same_file and "raw_data" in h5stream:
                return
            if "raw_data" in h5stream:
                del h5stream["raw_data"]
            graw = h5stream.create_group("raw_data")
            for rdata in self._raw_data.values():
                rdata._save(graw)
            if self._mtase is not None:
                h5stream.attrs["mtase"] = ",".join(self._mtase)
            h5stream.attrs["wrap"] = self._wrap
            h5stream.attrs["strand_source"] = self._strand_source

        _save_analysis(
            dest_path,
            self._analysis,
            self._global_analysis,
            write_extra=write_raw,
            keep_unlisted=same_file,
            subsets=self._subsets,
        )
        self._exp_file = str(dest_path.resolve())

    def _resolve_subset(self, subset, regions=None):
        """
        Molecules to save per region and source for `save(subset=...)`.

        Parameters
        ----------
        subset : str
            The subset name.
        regions : str or list of str, optional
            The regions to save; each must have the subset (see
            `_subset_regions`). None uses every region, leaving out those
            without the subset.

        Returns
        -------
        dict
            Region -> source -> bool array (True if kept), for the
            regions and sources to save.

        Raises
        ------
        ValueError
            If `regions` is empty or holds an unknown region, or no
            region would be saved.
        KeyError
            If `regions` holds a region without the subset.

        Warns
        -----
        UserWarning
            If regions or controls are left out.
        """
        if regions is None:
            regions = self.regions
        else:
            regions = self._subset_regions(
                self._resolve_region_list(regions), subset
            )
        resolved, no_subset, no_test, no_ctrl = {}, [], [], []
        for region in regions:
            stored = self._subsets[region]
            if not any(f"{s}_{subset}" in stored for s in _SOURCE_NAMES):
                no_subset.append(region)
                continue
            by_src = {}
            for src in _SOURCE_NAMES:
                if _source_nmol(self._raw_data, region, src) is None:
                    continue
                keep = self.is_kept(region, which=src, subset=subset)
                if not keep.any() and src != "test":
                    no_ctrl.append(f"{region}/{src}")
                    continue
                by_src[src] = keep
            if not by_src["test"].any():
                no_test.append(region)
                continue
            resolved[region] = by_src
        if not resolved:
            raise ValueError(
                f"subset '{subset}' keeps no test molecule in any region; "
                "nothing to save"
            )
        left_out = []
        if no_subset:
            left_out.append(f"{no_subset} (no subset '{subset}')")
        if no_test:
            left_out.append(f"{no_test} (no test molecule kept)")
        if left_out:
            _warn(f"regions not saved: {'; '.join(left_out)}")
        if no_ctrl:
            _warn(
                f"controls not saved (no molecule kept by '{subset}'): "
                f"{no_ctrl}"
            )
        return resolved

    def _save_filtered(self, exp_file, subset, regions):
        """
        Write a new file with the raw data of `regions` and the
        molecules `subset` keeps; see `save`.
        """
        if exp_file is None:
            raise ValueError(
                "save with 'subset' or 'regions' requires 'exp_file'; it "
                "always writes a new file"
            )
        dest_path = Path(exp_file)
        backing = (self._exp_file, getattr(self._raw_data, "_path", None))
        if dest_path.exists() and any(
            p is not None
            and Path(p).exists()
            and os.path.samefile(p, dest_path)
            for p in backing
        ):
            raise ValueError(
                f"cannot save with 'subset' or 'regions' to {exp_file}, "
                "the file the raw data is read from; pass another "
                "'exp_file'"
            )
        nmols = {
            region: {
                src: _source_nmol(self._raw_data, region, src)
                for src in _SOURCE_NAMES
            }
            for region in self.regions
        }
        if subset is None:
            resolved = {
                region: {
                    src: np.ones(n, dtype=bool)
                    for src, n in nmols[region].items()
                    if n is not None
                }
                for region in self._resolve_region_list(regions)
            }
        else:
            resolved = self._resolve_subset(subset, regions)
        counts = {
            region: {
                src: [int(by_src[src].sum()) if src in by_src else 0, n]
                for src, n in nmols[region].items()
                if n is not None
            }
            for region, by_src in resolved.items()
        }

        fd, tmp_file = tempfile.mkstemp(
            suffix=".h5", prefix=".filtered-", dir=dest_path.parent
        )
        os.close(fd)
        try:
            with h5py.File(tmp_file, "w") as h5stream:
                graw = h5stream.create_group("raw_data")
                for region, by_src in resolved.items():
                    raw = self.raw[region]
                    kwargs = {
                        "region": raw.region,
                        "nbp": raw.nbp,
                        "refseq": raw._frozen_refseq,
                        "coords": raw._frozen_coords,
                    }
                    for src, keep in by_src.items():
                        fields_ = raw.sources[src]._take_fields(keep)
                        for key, value in fields_.items():
                            kwargs[f"{src}_{key}"] = value
                    MethPrintData._create(**kwargs)._save(graw)
                for name in ("analysis", "global_analysis", "subsets"):
                    h5stream.create_group(name)
                h5stream.attrs[_FILE_TYPE_ATTR] = _FILE_TYPE
                if self._mtase is not None:
                    h5stream.attrs["mtase"] = ",".join(self._mtase)
                h5stream.attrs["wrap"] = self._wrap
                h5stream.attrs["strand_source"] = self._strand_source
                h5stream.attrs["filtered_from"] = self._exp_file or ""
                h5stream.attrs["filter_subset"] = subset or ""
                h5stream.attrs["filter_counts"] = json.dumps(counts)
            os.replace(tmp_file, dest_path)
        except BaseException:
            Path(tmp_file).unlink(missing_ok=True)
            raise

    @classmethod
    def load(
        cls,
        exp_file: str | Path,
        regions: list[str] | None = None,
        max_cached_regions: int = 1,
    ) -> Self:
        """
        Load an experiment from a persistent HDF5 file.

        Raw per-region data is loaded lazily: `MethPrintData` for a
        region is only read from disk when accessed via `raw`, and
        is cached for at most `max_cached_regions` regions at a time
        (least-recently-used eviction), so not all regions need to
        be resident in memory simultaneously.

        Parameters
        ----------
        exp_file : str or pathlib.Path
            HDF5 file containing the experiment.
        regions : list of str, optional
            Restrict the loaded experiment to these regions. If
            None (default), all regions in the file are exposed.
        max_cached_regions : int, default 1
            Maximum number of regions' raw data kept in memory at
            once. Accessing more distinct regions than this evicts
            the least-recently-used one.

        Returns
        -------
        MethPrintExperiment
            The loaded experiment object with all data, analysis maps
            and subsets.

        Raises
        ------
        ValueError
            If the file is not tagged as a MethPrintExperiment file (its
            `catella_type` attr), or `regions` contains a region not
            found in the file.
        """
        with h5py.File(exp_file, "r") as h5stream:
            _check_file_type(h5stream, _FILE_TYPE)
            # Set up lazy, memory-bounded access to the raw data
            available_regions = list(h5stream["raw_data"].keys())
            if regions is not None:
                unknown = set(regions) - set(available_regions)
                if unknown:
                    raise ValueError(
                        f"regions not found in {exp_file}: "
                        f"{sorted(unknown)}"
                    )
                selected = list(regions)
            else:
                selected = available_regions
            raw_data = LazyRawDataMap(
                exp_file, selected, max_cached=max_cached_regions
            )
            mtase = (
                tuple(h5stream.attrs["mtase"].split(","))
                if "mtase" in h5stream.attrs
                else None
            )
            wrap = bool(h5stream.attrs.get("wrap", False))
            strand_source = str(
                h5stream.attrs.get("strand_source", "ref_strand")
            )
            obj = cls._create(
                _raw_data=raw_data,
                _exp_file=str(Path(exp_file).resolve()),
                _mtase=mtase,
                _wrap=wrap,
                _strand_source=strand_source,
            )

            # Load any analysis data
            gana = _analysis_group(h5stream, "analysis")
            for region in gana:
                if region not in selected:
                    continue
                entries = _read_entries(gana[region], exp_file)
                for name, entry in entries.items():
                    obj._analysis[region]._load(name, entry)
            gglobal = _analysis_group(h5stream, "global_analysis")
            entries = _read_entries(gglobal, exp_file)
            for name, entry in entries.items():
                obj._global_analysis._load(name, entry)
            for region, data in _read_subsets(h5stream, selected).items():
                for name, arr in data.items():
                    obj._subsets[region]._load(name, arr)
            return obj

    @classmethod
    def _create(cls, **kwargs) -> Self:
        return cls(**kwargs, _internal=True)

    @property
    def regions(self) -> tuple[str, ...]:
        """
        Get the identifiers of all regions in the experiment.

        Returns
        -------
        tuple of str
            A sorted tuple of region names.
        """
        return tuple(self._raw_data.keys())

    @property
    def region_coords(self) -> pd.DataFrame:
        """
        Genomic coordinates of every region.

        Returns
        -------
        pd.DataFrame
            Indexed by region, with columns `ref_chrom`, `ref_start`,
            `ref_end`, `ref_strand` and `nbp`. Position `pos` of a
            region is at `ref_start + pos` on `ref_chrom`.
        """
        if self._region_coords is None:
            rows = (
                self._raw_data.coords()
                if isinstance(self._raw_data, LazyRawDataMap)
                else [
                    (region, data.coords, data.nbp)
                    for region, data in self._raw_data.items()
                ]
            )
            self._region_coords = _coords_table(rows)
        return self._region_coords.copy()

    @property
    def mtase(self) -> tuple[str, ...] | None:
        """
        Get the methyltransferase(s) used for this experiment.

        Returns
        -------
        tuple of str or None
            One or more of 'A', 'CG', 'GC', or None if unspecified.
        """
        return self._mtase

    @property
    def wrap(self) -> bool:
        """
        Get whether raw positions were folded around the fiber center.

        Returns
        -------
        bool
            True if `load_raw` was called with `wrap=True`.
        """
        return self._wrap

    @property
    def strand_source(self) -> str:
        """
        Get the input column the row `strand` was read from.

        Returns
        -------
        str
            "ref_mod_strand" (strand of the modified base on the
            reference), "ref_strand" (read alignment strand; also for
            files saved before this was recorded), "colidx" (column
            picked by index), or "mixed" if the input files differ.
        """
        return self._strand_source

    @property
    def raw(self) -> Mapping[str, MethPrintData]:
        """
        Provide read-only access to the raw experimental data.

        Returns
        -------
        MappingProxyType
            A frozen mapping where keys are region names and values
            are :class:`MethPrintData` objects.
        """
        return MappingProxyType(self._raw_data)

    # Allow iterating over the raw data by region
    def __iter__(self):
        return iter(self._raw_data)

    def __len__(self):
        return len(self._raw_data)

    @property
    def analysis(self) -> Mapping[str, AnalysisMap]:
        """
        Access the analysis results for each region.

        Each entry is a pandas DataFrame, an H5Array or a NumPy array
        (bool, numeric or str dtype, at least 1-D). A saved NumPy array
        is read from file only when first accessed, so large arrays do
        not slow loading.

        Returns
        -------
        FixedKeyMap
            A mapping of region names to :class:`AnalysisMap` objects.
            The region keys are fixed, but each region's entries
            remain mutable.
        """
        return FixedKeyMap(self._analysis)

    @property
    def subsets(self) -> Mapping[str, SubsetMap]:
        """
        Access the per-molecule keep flags of each region.

        Each region's `SubsetMap` holds bool arrays keyed by
        `f"{source}_{name}"` (e.g. "test_kept"), one entry per molecule
        of that source; True keeps the molecule. `filter_mols`
        stores its flags here, and any other flags can be set directly,
        e.g. `exp.subsets["chr1"]["test_long"] = lengths > 500`. Pass
        `subset=name` to downstream methods to apply them.

        Returns
        -------
        FixedKeyMap
            A mapping where region keys are fixed, but each region's
            subsets remain mutable.
        """
        return FixedKeyMap(self._subsets)

    @property
    def global_analysis(self) -> AnalysisMap:
        """
        Access analysis results aggregated across the entire experiment.

        Entries are of the same types as in `analysis`.

        Returns
        -------
        AnalysisMap
            A mutable map containing global analysis results.
        """
        return self._global_analysis

    def to_dense(
        self,
        region,
        which="test",
        *,
        mols=None,
        as_h5array=True,
        dtype=np.float64,
        batch_size=20000,
        subset=None,
    ):
        """
        Convert a raw long-format methylation table to a dense
        representation.

        Parameters
        ----------
        region : str
            Region identifier.
        which : {"test", "meth", "unmeth"}, default "test"
            Which raw table to convert.
        mols : int or sequence of int, optional
            Molecule index/indices (values of `mol_index`) to include.
            If None (default), every molecule is included.
        as_h5array : bool, default True
            Whether to stream the result to a disk-backed `H5Array`
            (True) or materialize it as an in-memory `pd.DataFrame`
            (False). Independent of `mols` -- e.g. `mols=[3, 7]` with
            `as_h5array=True` (the default) returns a 2-row `H5Array`.
        dtype : data-type, default np.float64
            Numeric dtype of the returned dense data. Must be a
            floating dtype, since missing (mol_index, pos) combinations
            are represented as NaN.
        batch_size : int, default 20000
            Number of molecules processed (and held in memory) per
            batch. Only used when `as_h5array` is True.
        subset : str, optional
            If given, molecules dropped by the subset of this name (see
            `is_kept`) are returned as all-NaN rows.

        Returns
        -------
        H5Array or pd.DataFrame
            `H5Array` if `as_h5array` is True; otherwise a
            `pd.DataFrame`, indexed by the selected `mol_index` values.

        Raises
        ------
        ValueError
            If no data of the requested kind exists for `region`, if
            `dtype` is not a floating dtype, or if `subset` keeps no test
            molecule of `region`.
        KeyError
            If `subset` is given but not found for `region`.

        Warns
        -----
        UserWarning
            If `as_h5array` is False and building the DataFrame is
            estimated to need more than 1 GB of memory (about 72 bytes
            per molecule and base pair, as the pivot needs ~9x the
            result).

        Notes
        -----
        Scratch files backing a resulting `H5Array` are written to this
        experiment's scratch directory (see `resolve_tmp_dir`), shared
        with any other scratch files from the same experiment (e.g.
        from `load_raw`, `smooth`, or `meth_prob`).
        """
        if not np.issubdtype(np.dtype(dtype), np.floating):
            raise ValueError(
                "'dtype' must be a floating dtype to "
                f"represent missing values as NaN, got "
                f"{dtype}"
            )

        raw = self.raw[region]
        source = raw.sources.get(which)
        if source is None:
            raise ValueError(
                f"no '{which}' data available for region '{region}'"
            )
        df, mol_id = source.data, source.mol_id
        nbp = raw.nbp
        all_pos = pd.Index(range(nbp))

        keep = None
        if subset is not None:
            self._subset_regions((region,), subset, which=which)
            keep = self.is_kept(region, which=which, subset=subset)

        mol_ids = (
            np.arange(len(mol_id)) if mols is None else np.atleast_1d(mols)
        )
        if mols is not None:
            df = df[df["mol_index"].isin(mol_ids)]

        if not as_h5array:
            nbytes = len(mol_ids) * nbp * _DENSE_BYTES_PER_CELL
            if nbytes > _DENSE_WARN_BYTES:
                _warn(
                    f"materializing {len(mol_ids)} molecules as a "
                    f"pd.DataFrame ({len(mol_ids)}x{nbp}) needs about "
                    f"{nbytes / 1e9:.1f} GB of memory; pass "
                    "as_h5array=True to stream to disk instead"
                )
            piv = df.pivot(
                index="mol_index", columns="pos", values="mod_qual"
            ).reindex(index=mol_ids, columns=all_pos)
            piv = piv.astype(dtype)
            if keep is not None:
                piv = _nan_dropped_rows(piv, keep[mol_ids])
            return piv

        df = df.sort_values("mol_index", kind="stable")
        mol_index = df["mol_index"].to_numpy()
        nmol_out = len(mol_ids)
        out = H5Array.create(
            (nmol_out, nbp),
            dtype=dtype,
            index=(mol_ids if mols is not None else None),
            dir=self.resolve_tmp_dir(),
        )
        for start, stop in _row_batches(0, nmol_out, batch_size):
            chunk_ids = mol_ids[start:stop]
            if mols is None:
                # mol_ids == arange(nmol_out): contiguous, sorted --
                # take the fast searchsorted range slice.
                lo, hi = np.searchsorted(mol_index, [start, stop])
                batch_df = df.iloc[lo:hi]
            else:
                # chunk_ids may be an arbitrary (unsorted,
                # non-contiguous) subset -- select by membership.
                batch_df = df[df["mol_index"].isin(chunk_ids)]
            piv = batch_df.pivot(
                index="mol_index", columns="pos", values="mod_qual"
            ).reindex(index=chunk_ids, columns=all_pos)
            arr = piv.to_numpy()
            if keep is not None:
                arr = _nan_dropped_rows(arr, keep[chunk_ids])
            out.write_batch(start, stop, arr)
        return out

    def _resolve_dropout_channels(self, channels):
        """
        Validate and resolve the channels to evaluate dropout on.

        Parameters
        ----------
        channels : str, list of str, or None
            Channel names, as in `qc`. None uses one channel per
            `self.mtase` label (A, GC, CG), or every assayed channel
            unmerged if both "GC" and "CG" are present, so GCG sites
            are counted once.

        Returns
        -------
        tuple of int
            Channel codes, as from `_resolve_channels`.

        Raises
        ------
        ValueError
            If `self.mtase` is unset, or `channels` is invalid.
        """
        if self._mtase is None:
            raise ValueError(
                "this experiment has no 'mtase' set (specify it via "
                "load_raw()); required to determine methylatable "
                "positions"
            )
        if channels is None and not {"GC", "CG"} <= set(self._mtase):
            channels = list(self._mtase)
        return _resolve_channels(self, channels)

    def _resolve_region_list(self, regions):
        """
        Validate and resolve a `regions` argument.

        Parameters
        ----------
        regions : str, list of str, or None
            Regions of `self.regions` to use. None resolves to all of
            `self.regions`.

        Returns
        -------
        Tuple[str, ...]
            The regions in the given order, without duplicates.

        Raises
        ------
        ValueError
            If `regions` is empty or contains a region not in
            `self.regions`.
        """
        if regions is None:
            return self.regions
        regions = list(dict.fromkeys(_region_list(regions)))
        unknown = set(regions) - set(self.regions)
        if unknown:
            raise ValueError(
                "'regions' contains region(s) not in this "
                f"experiment's regions {list(self.regions)}: "
                f"{sorted(unknown)}"
            )
        return tuple(regions)

    def _channel_masks(self, region, codes):
        """
        Per-strand site masks of each channel, on stored positions.

        Parameters
        ----------
        region : str
            Region with a `refseq`.
        codes : tuple of int
            Channel codes, as from `_resolve_dropout_channels`.

        Returns
        -------
        dict of str to (np.ndarray, np.ndarray)
            As `_channel_site_masks`, with the same sites and contexts
            (folded if `self.wrap`) as `model_prob`.
        """
        ctx = _fold_contexts(self, region, codes)
        sites = _strand_site_masks(self, region, len(ctx))
        return _channel_site_masks(sites, ctx, codes)

    def _iter_coverage(
        self,
        regions,
        codes,
        which,
        unmapped_strand,
        span,
        *,
        with_scores=False,
        warn_empty=False,
    ):
        """
        Site coverage of each source of each region.

        Parameters
        ----------
        regions : iterable of str
            Regions to evaluate.
        codes : tuple of int
            Channel codes, as from `_resolve_dropout_channels`.
        which : {"test", "meth", "unmeth"} or None
            Source to evaluate; None for every source present.
        unmapped_strand, span, with_scores
            As in `_site_coverage`.
        warn_empty : bool, default False
            Whether to warn about a region without sites of any
            channel (all its molecules then get dropped).

        Yields
        ------
        (str, str, dict, list of str)
            `(region, source, cov, names)`: `cov` as from
            `_site_coverage`, `names` the channel names.

        Raises
        ------
        ValueError
            If a region has no refseq, or as in `_source_coverage`.
        """
        for region in regions:
            raw = self.raw[region]
            if raw.refseq is None:
                raise ValueError(
                    f"no refseq available for region '{region}'; "
                    "required to determine methylatable positions"
                )
            masks = self._channel_masks(region, codes)
            names = list(masks)
            if warn_empty and not any(
                p.any() or m.any() for p, m in masks.values()
            ):
                _warn(
                    f"region '{region}' has no sites of channel(s) "
                    f"{names}; all molecules dropped"
                )
            for src in _resolve_sources(raw, which):
                cov = _source_coverage(
                    raw,
                    region,
                    src,
                    masks,
                    unmapped_strand,
                    span,
                    with_scores=with_scores,
                )
                yield region, src, cov, names

    def filter_mols(
        self,
        *,
        which: str | None = None,
        channels: str | list | None = None,
        regions: str | list | None = None,
        dropout: tuple | None = None,
        mean_score: tuple | str | None = None,
        nmad: float = 2.0,
        missing: str = "skip",
        unmapped_strand: str = "union",
        method: str = "separate",
        subset: str = "kept",
        span: str = "full",
        drop_others: bool = False,
    ) -> None:
        """
        Flag molecules by per-molecule QC metrics.

        Computes, per molecule, the metrics of `mol_qc` that have a
        range given (dropout and/or mean score) on the methylatable
        positions (per channel, on that molecule's own strand, within
        `span`, outside internal gaps). A molecule is kept if it lies
        in every given range, and the kept molecules are stored as a
        subset in `subsets`. Raw data is
        never modified -- pass `subset` to `to_dense`/
        `MethPrintAnalysis.smooth`/`.meth_prob` to apply it downstream,
        or to `save(exp_file, subset=subset)` to write a file without the
        dropped molecules.
        A molecule with calls on both strands is measured on the sites
        of both strands.

        Parameters
        ----------
        which : {"test", "meth", "unmeth"} or None, default None
            Source(s) to evaluate. None evaluates every source present
            for each region.
        channels : str, list of str, or None, default None
            Channels to evaluate, as in `qc`: among "A", "GCH", "HCG",
            "GCG", "GC" (GCH and GCG merged) and "CG" (HCG and GCG
            merged). None uses one channel per `self.mtase` label, or
            every assayed channel unmerged if both "GC" and "CG" are
            present, so GCG sites are counted once.
        regions : str or list of str, optional
            Regions of `self.regions` to evaluate. None (default)
            evaluates every region.
        dropout : pair of float, str or None, optional
            Allowed `(lo, hi)` no-signal fraction (as in `mol_qc` with
            `metric="dropout"`) to be kept, inclusive; None leaves that
            side unbounded. A bound "q%" is the q-th percentile per
            region, source and channel, over all molecules (the
            smallest value with q% at or below it; ties are kept). If
            None (default), no dropout filter.
        mean_score : pair of float, str or None, or "mad", optional
            Allowed `(lo, hi)` mean `mod_qual` (as in `mol_qc` with
            `metric="mean_score"`) to be kept, inclusive; None leaves
            that side unbounded; "q%" as for `dropout`. "mad" uses
            median +/- `nmad` MADs (scaled by 1.4826) per region, source
            and channel, clipped to [0, 1]; it uses all molecules, also
            those `dropout` drops. If None (default), no score filter.
            A fixed number applies to every source; call once per
            source (`which`) for source-specific ranges. Filtering in vivo test
            molecules on their score biases the sample toward typical
            chromatin.
        nmad : float, default 2.0
            Half-width of the "mad" range, in scaled MADs.
        missing : {"skip", "zero"}, default "skip"
            As in `mol_qc`; used only if `mean_score` is given.
        unmapped_strand : {"union", "drop", "+", "-"}, default "union"
            How to evaluate unmapped ('.') strand molecules: union of
            '+'/'-' position sets, always dropout, or treat as that
            strand. See `mol_qc` for strand-merged data.
        method : {"separate", "aggregate"}, default "separate"
            How multiple channels combine into `keep`, for each metric.
            "separate": must lie in range per channel. "aggregate":
            counts (and score sums) pooled across channels first.
            Irrelevant for a single channel. With "mad", "separate"
            sets one range per channel, "aggregate" one on the pooled
            score.
        subset : str, default "kept"
            Name of the subset, stored in `subsets[region]` as
            `f"{source}_{subset}"`: a bool array, one entry per molecule,
            True if kept. A channel without positions (or, for a score
            under `missing="skip"`, calls) to measure is skipped; a
            molecule without any is dropped. The ranges applied are
            stored in `analysis[region][f"{source}_{subset}_filter"]`.
        span : {"full", "calls", "read"}, default "full"
            As in `MethPrintAnalysis.model_prob`; pass the same value.
        drop_others : bool, default False
            If True, regions not in `regions` get a subset that drops
            every molecule, for the sources selected by `which` that
            they have, replacing any subset of the same name. Steps run
            with `subset` then skip those regions. Needs `regions`.

        Raises
        ------
        TypeError
            If `subset` is not a str (e.g. None).
        ValueError
            If `subset` is empty, `mtase` is unset on this experiment,
            `channels` is invalid (see `qc`), `regions` contains a
            region not in `self.regions`, neither `dropout` nor
            `mean_score`
            is given, either is not a pair of None, numbers in [0, 1]
            or "q%" (q in [0, 100]) with lo <= hi (or, for
            `mean_score`, "mad"),
            `nmad` is not a positive finite number,
            `missing`/`unmapped_strand`/`method`/`span` is invalid, a
            requested
            source is missing for some region, `refseq` is missing, or
            `span` is "read" without read extents.

        Warns
        -----
        UserWarning
            If a region has no positions of any channel, if
            `drop_others` is True without `regions` (no effect), if a
            group has no value for "mad" or "q%" (that side is left
            unbounded) or a MAD of 0, or if a range is empty.
        """
        if not isinstance(subset, str):
            raise TypeError(f"subset must be a str, got {subset!r}")
        if not subset:
            raise ValueError("subset must not be empty")
        if drop_others and regions is None:
            _warn("drop_others has no effect without regions")
        codes = self._resolve_dropout_channels(channels)
        regions = self._resolve_region_list(regions)
        if dropout is None and mean_score is None:
            raise ValueError(
                "at least one of dropout or mean_score must be given"
            )
        if isinstance(mean_score, str):
            if mean_score != "mad":
                raise ValueError(
                    'mean_score must be a (lo, hi) pair or "mad", got '
                    f"{mean_score!r}"
                )
            _check_nmad(nmad)
        ranges = {}
        if dropout is not None:
            ranges["dropout"] = _check_range("dropout", dropout)
        if mean_score is not None:
            ranges["mean_score"] = (
                "mad"
                if isinstance(mean_score, str)
                else _check_range("mean_score", mean_score)
            )
        if missing not in _VALID_MISSING:
            raise ValueError(
                f"missing must be one of {sorted(_VALID_MISSING)}, got "
                f"{missing!r}"
            )
        if unmapped_strand not in _VALID_UNMAPPED_STRAND:
            raise ValueError(
                "'unmapped_strand' must be one of "
                f"{sorted(_VALID_UNMAPPED_STRAND)}, got "
                f"{unmapped_strand!r}"
            )
        if method not in _VALID_FILTER_METHOD:
            raise ValueError(
                "'method' must be one of "
                f"{sorted(_VALID_FILTER_METHOD)}, got "
                f"{method!r}"
            )
        _check_span(span)

        covs = self._iter_coverage(
            regions,
            codes,
            which,
            unmapped_strand,
            span,
            with_scores="mean_score" in ranges,
            warn_empty=True,
        )
        for region, src, cov, names in covs:
            keep = None
            rows = []
            for name, bounds in ranges.items():
                if name == "dropout":
                    vals, pooled = _dropout_fracs(cov, names)
                else:
                    vals, pooled = _mean_scores(cov, names, missing)
                metric_rows, lo, hi = _filter_rows(
                    vals, pooled, names, method, bounds, nmad,
                    f"{region}/{src}",
                )
                rule = _range_rule(bounds)
                rows += [(name, row[0], rule, *row[1:])
                         for row in metric_rows]
                ok = _range_keep(vals, pooled, lo, hi, method)
                keep = ok if keep is None else keep & ok

            self._subsets[region][f"{src}_{subset}"] = keep
            self._analysis[region][f"{src}_{subset}_filter"] = pd.DataFrame(
                rows, columns=_FILTER_COLUMNS
            )

        if drop_others:
            others = [r for r in self.regions if r not in regions]
            for region in others:
                for src in (_SOURCE_NAMES if which is None else (which,)):
                    nmol = _source_nmol(self._raw_data, region, src)
                    if nmol is not None:
                        self._subsets[region][f"{src}_{subset}"] = np.zeros(
                            nmol, dtype=bool
                        )
                        self._analysis[region].pop(
                            f"{src}_{subset}_filter", None
                        )

    def is_kept(
        self,
        region: str,
        *,
        which: str = "test",
        subset: str | None = "kept",
    ) -> np.ndarray:
        """
        Return whether each molecule is kept by a subset.

        Reads `subsets[region][f"{which}_{subset}"]`. If that source has
        no such subset but another source of `region` has one (e.g. the
        controls after `filter_mols(which="test")`), every molecule
        of `which` is kept.

        Parameters
        ----------
        region : str
            The region.
        which : {"test", "meth", "unmeth"}, default "test"
            The source of the molecules.
        subset : str or None, default "kept"
            The name of the subset, as passed to `filter_mols`. If
            None, every molecule is kept.

        Returns
        -------
        np.ndarray
            bool, one entry per molecule of `which`; True if kept.

        Raises
        ------
        KeyError
            If no source of `region` has a subset named `subset`.
        """
        subsets = self._subsets[region]
        key = f"{which}_{subset}"
        if subset is not None and key in subsets:
            return subsets[key].copy()
        if subset is not None and not any(
            f"{src}_{subset}" in subsets for src in _SOURCE_NAMES
        ):
            raise KeyError(
                f"subset '{subset}' not found for region '{region}'; run "
                "filter_mols() first, or pass subset=None"
            )
        nmol = _source_nmol(self._raw_data, region, which)
        if nmol is None:
            raise KeyError(f"no '{which}' data for region '{region}'")
        return np.ones(nmol, dtype=bool)

    def _subset_regions(
        self, regions, subset, *, skip_empty=True, which="test"
    ):
        """
        Check `subset` on `regions` before any work; drop empty regions.

        Parameters
        ----------
        regions : iterable of str
            The regions a call will process.
        subset : str or None
            The subset name; None returns `regions` unchanged.
        skip_empty : bool, default True
            Leave out regions whose `which` molecules are all dropped
            by `subset`, with one warning.
        which : {"test", "meth", "unmeth"}, default "test"
            The source judged for emptiness. A region without it is
            kept, for the caller to report.

        Returns
        -------
        tuple of str
            The regions to process, in order.

        Raises
        ------
        KeyError
            If some region has no subset named `subset` for any source.
        ValueError
            If `skip_empty` and every region would be left out.

        Warns
        -----
        UserWarning
            If regions are left out for having no kept molecule.
        """
        regions = tuple(regions)
        if subset is None:
            return regions
        missing = [
            r
            for r in regions
            if not any(
                f"{s}_{subset}" in self._subsets[r] for s in _SOURCE_NAMES
            )
        ]
        if missing:
            raise KeyError(
                f"subset '{subset}' not found for regions {missing}; run "
                "filter_mols() on them, or pass subset=None"
            )
        if not skip_empty:
            return regions
        empty = [
            r
            for r in regions
            if _source_nmol(self._raw_data, r, which) is not None
            and not self.is_kept(r, which=which, subset=subset).any()
        ]
        if empty and len(empty) == len(regions):
            raise ValueError(
                f"no '{which}' molecules kept by '{subset}' in any of "
                f"regions {empty}"
            )
        if empty:
            _warn(
                f"no '{which}' molecules kept by '{subset}' in regions "
                f"{empty}; skipped"
            )
        return tuple(r for r in regions if r not in empty)

    def mol_qc(
        self,
        *,
        metric: str = "dropout",
        missing: str = "skip",
        which: str | None = None,
        channels: str | list | None = None,
        regions: str | list | None = None,
        unmapped_strand: str = "union",
        span: str = "full",
        subset: str | None = None,
    ) -> dict:
        """
        Return a per-molecule QC metric.

        Both metrics use the channel's sites on the molecule's own
        strand, within `span` and outside internal gaps. A molecule
        with calls on both strands is measured on the sites of both
        strands.

        Parameters
        ----------
        metric : {"dropout", "mean_score"}, default "dropout"
            "dropout": share of sites without a call. "mean_score":
            mean `mod_qual` of the molecule, as set by `missing`.
        missing : {"skip", "zero"}, default "skip"
            Sites without a call under `metric="mean_score"`: "skip"
            averages over called sites only (e.g., in vivo); "zero"
            counts them as 0, averaging over all sites (e.g., in
            vitro). Ignored for "dropout". Under "zero", unmapped ('.')
            molecules with `unmapped_strand="union"` count the sites
            of both strands, so their score is biased low.
        which : {"test", "meth", "unmeth"} or None, default None
            Source(s) to evaluate. None evaluates every source
            present for each region.
        channels : str, list of str, or None, default None
            Channels to evaluate, as in `filter_mols`.
        regions : str or list of str, optional
            Regions of `self.regions` to evaluate. None (default)
            evaluates every region. Restricting this avoids the
            cost (time and memory) of computing coverage for
            regions not needed by the caller, e.g. a single
            region about to be plotted.
        unmapped_strand : {"union", "drop", "+", "-"}, default
            "union"
            How to evaluate unmapped ('.') strand molecules. "union"
            suits strand-merged data whose calls keep their own
            positions (e.g., PacBio m6A on A and T); if both strands
            were collapsed onto one position (e.g., CpG calls combined
            onto the '+' C), use "+".
        span : {"full", "calls", "read"}, default "full"
            As in `filter_mols`.
        subset : str, optional
            If given, only the molecules this subset keeps (see `subsets`)
            are returned. A region whose subset keeps no test molecule
            is skipped with a warning.

        Returns
        -------
        dict of (str, str, str) to np.ndarray
            Maps `(region, source, channel)` to that group's
            per-molecule metric array (NaN without sites, or without
            calls under `missing="skip"`, to measure). Includes a
            `channel="all"` entry per (region, source) pooling the
            counts of all channels, if more than one channel is
            evaluated.

        Raises
        ------
        ValueError
            As in `filter_mols`, if `metric` or `missing` is invalid,
            or if `subset` keeps no test molecule in any region.
        KeyError
            If `subset` is given but not found for some region; checked
            before any work.
        """
        codes = self._resolve_dropout_channels(channels)
        regions = self._resolve_region_list(regions)
        if unmapped_strand not in _VALID_UNMAPPED_STRAND:
            raise ValueError(
                "'unmapped_strand' must be one of "
                f"{sorted(_VALID_UNMAPPED_STRAND)}, got "
                f"{unmapped_strand!r}"
            )
        if metric not in _VALID_QC_METRIC:
            raise ValueError(
                f"metric must be one of {sorted(_VALID_QC_METRIC)}, got "
                f"{metric!r}"
            )
        if missing not in _VALID_MISSING:
            raise ValueError(
                f"missing must be one of {sorted(_VALID_MISSING)}, got "
                f"{missing!r}"
            )
        _check_span(span)
        regions = self._subset_regions(
            regions, subset, which=which or "test"
        )

        scores = metric == "mean_score"
        result = {}
        covs = self._iter_coverage(
            regions, codes, which, unmapped_strand, span, with_scores=scores
        )
        for region, src, cov, names in covs:
            if scores:
                vals, pooled = _mean_scores(cov, names, missing)
            else:
                vals, pooled = _dropout_fracs(cov, names)
            if subset is not None:
                keep = self.is_kept(region, which=src, subset=subset)
                vals, pooled = vals[:, keep], pooled[keep]

            for i, name in enumerate(names):
                result[(region, src, name)] = vals[i]
            if len(names) > 1:
                result[(region, src, "all")] = pooled

        return result

    def qc(
        self,
        *,
        channels: str | list | None = None,
        regions: str | list | None = None,
        percentiles: float | list = (50,),
        subset: str | None = None,
        batch_size: int = 20000,
        overwrite: bool = False,
        span: str = "full",
    ) -> pd.DataFrame:
        """
        Summarize data quality per region and channel.

        Model-free: computed from the raw data only. The table is
        returned and stored in `global_analysis["qc"]`.

        Parameters
        ----------
        channels : str, list of str, or None, default None
            Channels to summarize, as in `model_prob`: among "A",
            "GCH", "HCG", "GCG", "GC" (GCH and GCG merged) and "CG"
            (HCG and GCG merged). None uses every assayed channel,
            unmerged.
        regions : str or list of str, optional
            Regions of `self.regions`. None (default) uses all.
        percentiles : float or list of float, default (50,)
            Dropout percentiles to report, each in [0, 100].
        subset : str, optional
            Subset from `filter_mols(subset=...)`. Dropped
            molecules are left out of every column except
            `frac_dropped_<src>`.
        batch_size : int, default 20000
            Molecules per batch when counting calls.
        overwrite : bool, default False
            Whether to replace an existing `global_analysis["qc"]`.
        span : {"full", "calls", "read"}, default "full"
            As in `filter_mols`, for the dropout and rate columns.

        Returns
        -------
        pd.DataFrame
            One row per (region, channel), plus a `channel="all"` row
            per region pooling the channels if there is more than one.
            `<src>` is one of test, meth, unmeth. Columns:

            - `nsite`: positions that are a site of the channel on
              either strand. `nsite_plus`, `nsite_minus`: sites per
              strand. With `wrap`, the folded strands can share
              positions, so `nsite` can be less than their sum.
            - `nmol_<src>`: kept molecules.
            - `frac_plus_<src>`, `frac_minus_<src>`, `frac_both_<src>`,
              `frac_unmapped_<src>`: strand balance of kept molecules
              (`both`: calls on both strands).
            - `frac_dropped_<src>`: share of molecules removed by
              `subset` (0 without a subset).
            - `frac_read_<src>`: mean share of the region read by kept
              molecules (read extent minus gaps). Not included without
              read extents (e.g. `wrap`).
            - `dropout_<src>_p<q>`: percentile `q` of the per-molecule
              dropout fraction, i.e. the share of the channel's sites
              on the molecule's strand (within `span`, outside gaps)
              with no call.
            - `meth_frac_<src>`: share of the channel's calls that are
              methylated. `meth_frac_unmeth` is the false positive
              rate, and 1 - `meth_frac_meth` the false negative rate.
            - `accessible_frac`: (`meth_frac_test` -
              `meth_frac_unmeth`) / (`meth_frac_meth` -
              `meth_frac_unmeth`), the test accessibility relative to
              the controls.

        Notes
        -----
        Only test data is required. Columns of a missing control are
        left out, and `accessible_frac` needs both controls. The
        `meth_frac_<src>` and `accessible_frac` columns are not
        included in the "all" row.

        Rates pool all calls, so molecules with more calls weigh more.
        They use the same counts as `model_prob` with the same `span`.
        `accessible_frac`
        assumes the methylated control is fully accessible; it is not
        clipped, so values outside [0, 1] flag a control problem, and
        it is noisy when `meth_frac_meth` - `meth_frac_unmeth` is
        small.

        Dropout is computed on the channel's sites, as in
        `filter_mols` with the same `channels`. Molecules of
        unmapped ('.') strand are left out of the dropout columns,
        since their sites are not defined; if a source has no strand
        information at all, its dropout columns are NaN. Molecules
        with calls on both strands use the sites of both strands.

        Raises
        ------
        ValueError
            If `channels` or `regions` is invalid, `percentiles` is
            empty or outside [0, 100], `global_analysis["qc"]`
            exists and `overwrite` is False, a region has no
            `refseq` or no test data, `span` is invalid, or `span` is
            "read" without read extents.
        KeyError
            If `subset` is not found for some region; checked before any
            work. A region whose subset keeps no molecule is not skipped:
            it reports `nmol_test` 0.
        """
        if "qc" in self._global_analysis and not overwrite:
            raise ValueError(
                "global_analysis already has 'qc'; set overwrite=True "
                "to replace it"
            )
        codes = _resolve_channels(self, channels)
        regions = self._resolve_region_list(regions)
        qs = _check_percentiles(percentiles)
        _check_span(span)
        regions = self._subset_regions(regions, subset, skip_empty=False)
        rows = []
        for region in regions:
            rows += _region_qc_rows(
                self, region, codes, qs, subset, batch_size, span
            )
        table = pd.DataFrame(rows)
        self._global_analysis["qc"] = table
        return table

    def __repr__(self):
        return _names_repr(self)
