# _analysis_io.py

import os
import weakref
from pathlib import Path

import h5py
import numpy as np

from catella import h5_utils
from catella.h5_array import _LABEL_SUFFIXES, H5Array, _is_label

_GROUPS = ("analysis", "global_analysis")
_SUBSETS = "subsets"
_STAGED = ".new"
_NDARRAY = "ndarray"
_FILE_TYPE_ATTR = "catella_type"
_FILE_TYPES = ("MethPrintExperiment", "SimDataset")


class _LazyArray:
    """
    A saved NumPy analysis entry, read only when first needed.

    Holds the file open for reading, like a loaded H5Array, so another
    object cannot rewrite the file in place while the entry is unread.

    Parameters
    ----------
    path : str or pathlib.Path
        The HDF5 file holding the entry.
    dataset_path : str
        Path of the dataset within the file.
    """

    def __init__(self, path, dataset_path):
        self._open(path, dataset_path)

    def _open(self, path, dataset_path):
        file = h5py.File(str(path), "r")
        self._file = file
        self._dataset = file[dataset_path]
        self.path = str(path)
        self.shape = self._dataset.shape
        self.dtype = np.dtype(self._dataset.attrs["dtype"])
        self._finalizer = weakref.finalize(self, file.close)

    @property
    def dataset_path(self):
        """str: Path of the dataset within the file."""
        return self._dataset.name

    def read(self):
        """Return the whole array and close the file."""
        out = self._read(slice(None))
        self._finalizer()
        return out

    def head(self, n):
        """Return the first `n` entries along the first axis."""
        return self._read(slice(0, n))

    def _read(self, rows):
        ds = self._dataset
        data = ds.asstr()[rows] if self.dtype.kind == "U" else ds[rows]
        return np.asarray(data).astype(self.dtype, copy=False)

    def save_to(self, group, name):
        """Copy the dataset, with its attributes, into `group`."""
        group.copy(self._dataset, name)

    def _release(self):
        self._finalizer()

    def _reopen(self, path, dataset_path):
        self._open(path, dataset_path)


def _raw_items(entries):
    """Return the items of `entries` without reading unread arrays."""
    raw = getattr(entries, "_raw_items", None)
    return raw() if raw is not None else entries.items()


def _file_type(h5stream):
    """Return the `catella_type` tag of the open file `h5stream`."""
    path = h5stream.filename
    if _FILE_TYPE_ATTR not in h5stream.attrs:
        raise ValueError(
            f"{path} is not a catella file; no {_FILE_TYPE_ATTR} attr"
        )
    value = h5stream.attrs[_FILE_TYPE_ATTR]
    if value not in _FILE_TYPES:
        raise ValueError(
            f"unknown {_FILE_TYPE_ATTR} in {path}, got {value!r}"
        )
    return value


def _check_file_type(h5stream, expected):
    """
    Check that the open file `h5stream` is tagged as `expected`.

    Parameters
    ----------
    h5stream : h5py.File
        The open file.
    expected : str
        The expected tag, "MethPrintExperiment" or "SimDataset".

    Raises
    ------
    ValueError
        If the file has no `catella_type` attr, an unknown tag, or a tag
        other than `expected`.
    """
    actual = _file_type(h5stream)
    if actual != expected:
        raise ValueError(
            f"{h5stream.filename} is a {actual} file, not a {expected} "
            "file"
        )


def _read_file_type(path):
    """
    Return the `catella_type` tag of the HDF5 file at `path`.

    Parameters
    ----------
    path : str or pathlib.Path
        The HDF5 file.

    Returns
    -------
    str
        "MethPrintExperiment" or "SimDataset".

    Raises
    ------
    FileNotFoundError
        If `path` does not exist.
    ValueError
        If `path` is not an HDF5 file, has no `catella_type` attr, or has
        an unknown tag.
    """
    try:
        h5stream = h5py.File(str(path), "r")
    except FileNotFoundError:
        raise
    except OSError as err:
        raise ValueError(
            f"cannot read catella file type of {path}; not an HDF5 file"
        ) from err
    with h5stream:
        return _file_type(h5stream)


def _analysis_group(h5stream, name):
    """
    Return the analysis group `name`, falling back to its staged copy.

    A save interrupted between deleting `name` and renaming its staged
    copy leaves only `<name>.new`, which holds the complete new state.

    Parameters
    ----------
    h5stream : h5py.File
        The open file.
    name : str
        The group name, e.g. "analysis".

    Returns
    -------
    h5py.Group
        The group, or its staged copy if the group is missing.
    """
    if name in h5stream:
        return h5stream[name]
    return h5stream[name + _STAGED]


def _save_analysis(
    path,
    analysis,
    global_analysis,
    *,
    write_extra=None,
    keep_unlisted=False,
    subsets=None,
):
    """
    Write the analysis groups to `path` in place.

    Permanent H5Array entries and unread NumPy entries already stored
    in `path` are hard-linked into the new groups instead of copied, so
    no stored data is duplicated. All groups are first built as
    `<group>.new` and then swapped in, so an interrupted save leaves the
    old groups intact.
    The released entries are reopened afterwards, so references to
    them stay valid.

    Parameters
    ----------
    path : str or pathlib.Path
        The HDF5 file to write to, created if missing.
    analysis : mapping of str to mapping of str to entry
        Per-region entries (H5Array, DataFrame or ndarray), written to
        `analysis/<region>/<name>`.
    global_analysis : mapping of str to entry
        Entries written to `global_analysis/<name>`.
    write_extra : callable, optional
        Called with the open `h5py.File` before the analysis groups are
        written, e.g. to write raw data or metadata.
    keep_unlisted : bool, default False
        Carry over region groups of the existing `analysis` (and
        `subsets`) group that are not keys of `analysis` (`subsets`),
        e.g. regions not loaded.
    subsets : mapping of str to mapping of str to np.ndarray, optional
        Per-region bool arrays, written to `subsets/<region>/<name>`. If
        None, the `subsets` group is left untouched.

    Raises
    ------
    OSError
        If `path` is open elsewhere (e.g. by another loaded experiment
        or dataset), or cannot be written to.
    """
    linked = _stored_in(path, analysis, global_analysis)
    sources = {key: src for key, (_, src) in linked.items()}
    staged = {}
    swapped = set()
    groups = _GROUPS if subsets is None else (*_GROUPS, _SUBSETS)
    for arr, _ in linked.values():
        arr._release()
    try:
        with _open_for_write(path) as f:
            if write_extra is not None:
                write_extra(f)
            for name in groups:
                _recover(f, name, sources)
            gnew = f.create_group("analysis" + _STAGED)
            for region, data in analysis.items():
                _link_or_write(
                    f, gnew.create_group(region), data, sources, staged
                )
            if keep_unlisted and "analysis" in f:
                for region, gold in f["analysis"].items():
                    if region not in analysis:
                        gnew[region] = gold
            gnew = f.create_group("global_analysis" + _STAGED)
            _link_or_write(f, gnew, global_analysis, sources, staged)
            if subsets is not None:
                _stage_subsets(f, subsets, keep_unlisted)
            f.flush()
            for name in groups:
                if name in f:
                    del f[name]
                f.move(name + _STAGED, name)
                swapped.add(name)
    finally:
        _reopen_all(path, linked, sources, staged, swapped)


def _stage_subsets(f, subsets, keep_unlisted):
    """Write `subsets` to a staged `subsets` group of the open file `f`."""
    gnew = f.create_group(_SUBSETS + _STAGED)
    for region, data in subsets.items():
        gregion = gnew.create_group(region)
        for name, arr in data.items():
            gregion.create_dataset(name, data=np.asarray(arr, dtype=bool))
    if keep_unlisted and _SUBSETS in f:
        for region, gold in f[_SUBSETS].items():
            if region not in subsets:
                gnew[region] = gold


def _read_subsets(h5stream, regions):
    """
    Read the subsets of `regions` written by `_save_analysis`.

    Parameters
    ----------
    h5stream : h5py.File
        The open file.
    regions : iterable of str
        The regions to read.

    Returns
    -------
    dict of str to dict of str to np.ndarray
        Region -> name -> bool array. A file or region without subsets
        gives no entry.
    """
    name = _SUBSETS if _SUBSETS in h5stream else _SUBSETS + _STAGED
    if name not in h5stream:
        return {}
    group = h5stream[name]
    return {
        region: {key: group[region][key][()] for key in group[region]}
        for region in regions
        if region in group
    }


def _stored_in(path, analysis, global_analysis):
    """Return `{id: (entry, dataset_path)}` of arrays stored in `path`."""
    if not Path(path).exists():
        return {}
    linked = {}
    for data in [*analysis.values(), global_analysis]:
        for _, entry in _raw_items(data):
            if (
                _is_stored(entry)
                and id(entry) not in linked
                and os.path.samefile(entry.path, path)
            ):
                linked[id(entry)] = (entry, entry.dataset_path)
    return linked


def _is_stored(entry):
    """Return True if `entry` is an array kept in a permanent file."""
    if isinstance(entry, H5Array):
        return not entry._owns_file
    return isinstance(entry, _LazyArray)


def _open_for_write(path):
    """Open `path` for appending, with a clear error if open elsewhere."""
    try:
        return h5py.File(str(path), "a")
    except OSError as err:
        if "already open" not in str(err):
            raise
        msg = (
            f"cannot save to {path}; it is open elsewhere (e.g. by "
            "another loaded experiment or dataset); close it first"
        )
        raise OSError(msg) from err


def _recover(f, name, sources):
    """Promote or clear a staged group left by an interrupted save."""
    staged_name = name + _STAGED
    if staged_name not in f:
        return
    if name in f:
        del f[staged_name]
        return
    f.move(staged_name, name)
    old, new = f"/{staged_name}/", f"/{name}/"
    for key, src in sources.items():
        if src.startswith(old):
            sources[key] = new + src[len(old) :]


def _link_or_write(f, group, entries, sources, staged):
    """Hard-link stored arrays into `group`; write the other entries."""
    for name, entry in _raw_items(entries):
        src = sources.get(id(entry))
        if src is None:
            _write_entries(group, {name: entry})
            continue
        group[name] = f[src]
        for suffix in _LABEL_SUFFIXES:
            if src + suffix in f:
                group[name + suffix] = f[src + suffix]
        staged.setdefault(id(entry), f"{group.name}/{name}")


def _reopen_all(path, linked, sources, staged, swapped):
    """Reopen released arrays at wherever their data now lives."""
    if not linked:
        return
    with h5py.File(str(path), "r") as f:
        targets = {}
        for key in linked:
            candidates = [sources[key]]
            if key in staged:
                top, rest = staged[key][1:].split("/", 1)
                final = f"/{top.removesuffix(_STAGED)}/{rest}"
                if top.removesuffix(_STAGED) in swapped:
                    candidates.insert(0, final)
                candidates.append(staged[key])
            targets[key] = next(p for p in candidates if p in f)
    for key, (arr, _) in linked.items():
        arr._reopen(arr.path, targets[key])


def _write_entries(group, entries):
    """
    Write analysis entries (H5Array, DataFrame or ndarray) into `group`.

    An ndarray is written as a dataset marked with the attribute
    `kind="ndarray"` and its dtype, so it reads back with the same
    dtype.

    Parameters
    ----------
    group : h5py.Group
        The group to write to.
    entries : mapping of str to entry
        The entries, by name.
    """
    for name, entry in _raw_items(entries):
        if isinstance(entry, (H5Array, _LazyArray)):
            entry.save_to(group, name)
        elif isinstance(entry, np.ndarray):
            _write_ndarray(group, name, entry)
        else:
            h5_utils.save_df(name, entry, group)


def _write_ndarray(group, name, arr):
    """Write `arr` as the dataset `name` of `group`, with its dtype."""
    if arr.dtype.kind == "U":
        ds = group.create_dataset(
            name, data=arr.astype(object), dtype=h5py.string_dtype()
        )
    elif arr.size > 0:
        ds = group.create_dataset(
            name, data=arr, compression="gzip", shuffle=True
        )
    else:
        ds = group.create_dataset(name, data=arr)
    ds.attrs["kind"] = _NDARRAY
    ds.attrs["dtype"] = arr.dtype.str


def _read_entries(group, h5_path):
    """
    Read analysis entries written by `_write_entries`.

    Datasets marked `kind="ndarray"` become a `_LazyArray`, read when
    first accessed through `AnalysisMap`; other datasets are opened
    lazily as H5Array; groups are read as DataFrames. A "chrom" column
    or index level, written before the analysis unit was renamed, is
    read as "region".

    Parameters
    ----------
    group : h5py.Group
        The group to read from.
    h5_path : str or Path
        The file holding `group`, used to open each H5Array.

    Returns
    -------
    dict of str to H5Array, _LazyArray or pd.DataFrame
        The entries, by name.
    """
    prefix = group.name.strip("/")
    entries = {}
    for name in group:
        if _is_label(group, name):
            continue
        obj = group[name]
        if isinstance(obj, h5py.Dataset):
            dataset_path = f"{prefix}/{name}"
            if obj.attrs.get("kind") == _NDARRAY:
                entries[name] = _LazyArray(h5_path, dataset_path)
            else:
                entries[name] = H5Array.load_from(h5_path, dataset_path)
        else:
            entries[name] = _legacy_region_names(
                h5_utils.load_df(name, group)
            )
    return entries


def _legacy_region_names(df):
    """Rename a "chrom" column or index level of `df` to "region"."""
    if "chrom" in df.columns and "region" not in df.columns:
        df = df.rename(columns={"chrom": "region"})
    if "chrom" in df.index.names:
        df.index = df.index.set_names(
            ["region" if n == "chrom" else n for n in df.index.names]
        )
    return df
