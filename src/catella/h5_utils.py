# h5_utils.py

import atexit
import os
import re
import shutil
import socket
import tempfile
import uuid
from datetime import UTC, datetime

import h5py
import numpy as np
import pandas as pd

_NAME_RE = re.compile(
    r"^catella_\d{8}_\d{6}_(?P<host>[A-Za-z0-9-]+)_(?P<pid>\d+)_[0-9a-f]{8}$"
)
_SWEPT = set()


def _host_tag():
    return re.sub(r"[^A-Za-z0-9-]", "-", socket.gethostname())[:32]


def _pid_alive_win(pid):
    # os.kill on Windows terminates the process, so query it instead
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [
        wintypes.DWORD,
        wintypes.BOOL,
        wintypes.DWORD,
    ]
    kernel32.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    query_limited_info, access_denied, still_active = 0x1000, 5, 259
    handle = kernel32.OpenProcess(query_limited_info, False, pid)
    if not handle:
        return ctypes.get_last_error() == access_denied
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return True
        return code.value == still_active
    finally:
        kernel32.CloseHandle(handle)


def _pid_alive(pid):
    if pid <= 0:
        return True
    if os.name == "nt":
        return _pid_alive_win(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sweep_stale(base):
    # Remove scratch dirs left behind by dead processes on this host
    key = os.path.realpath(base)
    if key in _SWEPT:
        return
    _SWEPT.add(key)
    host, me = _host_tag(), os.getpid()
    try:
        with os.scandir(base) as it:
            for entry in it:
                m = _NAME_RE.match(entry.name)
                if m is None or m["host"] != host:
                    continue
                pid = int(m["pid"])
                if pid == me or _pid_alive(pid):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
    except OSError:
        pass


def fresh_tmp_dir(base_dir=None):
    """
    Create a fresh scratch directory for temporary HDF5 files.

    Registers an atexit fallback that removes the directory, in case
    the caller is interrupted before setting up its own cleanup. Also
    removes stale scratch directories left by dead processes.

    Parameters
    ----------
    base_dir : str or pathlib.Path, optional
        Parent directory in which to create the scratch directory. If
        None, the system default temporary directory is used.

    Returns
    -------
    str
        Path to the newly created scratch directory, named
        `catella_<timestamp>_<host>_<pid>_<hex>`, where `<host>` and
        `<pid>` identify the owning process.
    """
    base = str(base_dir) if base_dir is not None else tempfile.gettempdir()
    _sweep_stale(base)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    name = f"catella_{stamp}_{_host_tag()}_{os.getpid()}_{suffix}"
    path = os.path.join(base, name)
    os.makedirs(path)
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def _encode_strings(values):
    # UTF-8 bytes, with the S<n> dtype sized to the longest value
    values = values.astype(str)
    try:
        return values.to_numpy(dtype=object).astype("S")
    except UnicodeEncodeError:
        return np.array(values.str.encode("utf-8").tolist(), dtype="S")


def _decode_str_column(values):
    # Python str per value, or bool if all are "True"/"False" (files
    # saved before bool columns were stored as bools)
    if not len(values):
        return []
    if values.dtype.kind == "S" and values.dtype.itemsize <= 8:
        # Short fixed-width values: decode each distinct value once
        keys = values.astype("S8").view(np.uint64)
        codes, uniques = pd.factorize(keys)
        words = uniques.astype(np.uint64).view("S8")
        distinct = np.array([w.decode("utf-8") for w in words], dtype=object)
    else:
        codes = None
        distinct = np.array(
            [s.decode("utf-8") if isinstance(s, bytes) else s for s in values],
            dtype=object,
        )
    if len(distinct) and set(distinct) <= {"True", "False"}:
        distinct = distinct == "True"
    return distinct if codes is None else distinct[codes]


# Helper functions for loading and saving data frames in h5 files
def save_df(name, df, group):
    g = group.create_group(name)
    dt = h5py.string_dtype(encoding="utf-8")  # For storing strings
    # Store the master order of all columns
    order = df.columns.astype(str).tolist()
    g.create_dataset("_column_order", data=order, dtype=dt)
    g.attrs["_column_index_dtype"] = str(df.columns.dtype)

    # Split integer, other numeric, bool and string data
    int_cols = [
        c
        for c in df.columns
        if isinstance(df[c].dtype, np.dtype)
        and np.issubdtype(df[c].dtype, np.integer)
    ]
    num_df = df.select_dtypes(include=[np.number]).drop(columns=int_cols)
    bool_df = df.select_dtypes(include="bool")
    str_df = df.select_dtypes(exclude=[np.number, "bool"])

    for col in int_cols:
        g.create_dataset(
            f"int_{col}", data=df[col].to_numpy(), compression="gzip"
        )
    for col in bool_df.columns:
        g.create_dataset(
            f"bool_{col}", data=bool_df[col].to_numpy(), compression="gzip"
        )

    # Save numeric block
    if not num_df.empty:
        g.create_dataset(
            "num_values", data=num_df.to_numpy(), compression="gzip"
        )
        g.create_dataset(
            "num_names",
            dtype=dt,
            compression="gzip",
            data=num_df.columns.astype(str).tolist(),
        )

    # Save string columns individually
    if not str_df.empty:
        for col in str_df.columns:
            g.create_dataset(
                f"str_{col}",
                data=_encode_strings(str_df[col]),
                compression="gzip",
            )


def _extend(ds, values):
    # Append rows to a dataset resizable along axis 0
    old = ds.shape[0]
    ds.resize(old + len(values), axis=0)
    ds[old:] = values


class AppendableDF:
    """
    Incrementally write a DataFrame to an HDF5 group without holding
    the full table in memory. Read back by the unmodified `load_df`.

    The column schema (order, and the kind of each column) is fixed up
    front and does not change across `append` calls.
    """

    def __init__(self, group, name, *, columns, dtypes, compression="gzip"):
        """
        Parameters
        ----------
        group : h5py.Group
            Parent group; a new sub-group `name` is created within it.
        name : str
            Name of the sub-group to create.
        columns : list of str
            Full, fixed column order.
        dtypes : dict of str to str
            Per-column kind: "integer" for a per-column int64 dataset,
            "numeric" for the float64 numeric block, or "S<n>" (e.g.,
            "S8") for a per-column string dataset of at most `n` bytes.
        compression : str, default "gzip"
            HDF5 compression filter of the column datasets, e.g. "lzf"
            (faster, but readable by h5py only).

        Raises
        ------
        ValueError
            If a column kind is not recognized.
        """
        self._columns = list(columns)
        self._int_cols = [c for c in self._columns if dtypes[c] == "integer"]
        self._num_cols = [c for c in self._columns if dtypes[c] == "numeric"]
        self._str_width = {}
        for col in self._columns:
            kind = dtypes[col]
            if kind in ("integer", "numeric"):
                continue
            m = re.fullmatch(r"S([1-9][0-9]*)", str(kind))
            if m is None:
                raise ValueError(
                    f"unknown kind for column {col!r}, got {kind!r}"
                )
            self._str_width[col] = int(m[1])

        dt = h5py.string_dtype(encoding="utf-8")
        self._group = group.create_group(name)

        self._group.create_dataset(
            "_column_order", data=[str(c) for c in self._columns], dtype=dt
        )
        self._group.attrs["_column_index_dtype"] = "object"

        self._int_ds = {}
        for col in self._int_cols:
            self._int_ds[col] = self._group.create_dataset(
                f"int_{col}",
                shape=(0,),
                maxshape=(None,),
                dtype=np.int64,
                compression=compression,
            )
        self._num_ds = None
        if self._num_cols:
            self._num_ds = self._group.create_dataset(
                "num_values",
                shape=(0, len(self._num_cols)),
                maxshape=(None, len(self._num_cols)),
                dtype=np.float64,
                compression=compression,
            )
            self._group.create_dataset(
                "num_names", dtype=dt, data=[str(c) for c in self._num_cols]
            )
        self._str_ds = {}
        for col, width in self._str_width.items():
            self._str_ds[col] = self._group.create_dataset(
                f"str_{col}",
                shape=(0,),
                maxshape=(None,),
                dtype=f"S{width}",
                compression=compression,
            )
        self._nrows = 0

    def append(self, df_chunk):
        """
        Append rows from a DataFrame chunk.

        Parameters
        ----------
        df_chunk : pd.DataFrame
            Rows to append; must contain all columns passed to the
            constructor. Extra columns are ignored.

        Raises
        ------
        ValueError
            If a string value is longer than its column's fixed width.
        """
        n = len(df_chunk)
        if n == 0:
            return
        encoded = {}
        for col, width in self._str_width.items():
            encoded[col] = _encode_strings(df_chunk[col])
            if encoded[col].dtype.itemsize > width:
                raise ValueError(
                    f"column {col!r} value exceeds fixed width {width}, "
                    f"got length {encoded[col].dtype.itemsize}"
                )
        for col in self._int_cols:
            _extend(self._int_ds[col], df_chunk[col].to_numpy(dtype=np.int64))
        if self._num_cols:
            block = df_chunk[self._num_cols].to_numpy(dtype=np.float64)
            _extend(self._num_ds, block)
        for col, values in encoded.items():
            _extend(self._str_ds[col], values)
        self._nrows += n

    def append_group(self, group):
        """
        Append all rows of a group written by another `AppendableDF`
        with the same columns, copying its stored arrays as they are.

        Parameters
        ----------
        group : h5py.Group
            The group written by the other `AppendableDF`.

        Raises
        ------
        ValueError
            If the columns of `group` or their kinds differ, or if a
            string column of `group` is wider than its fixed width
            here.
        """
        order = [
            c.decode("utf-8") if isinstance(c, bytes) else c
            for c in group["_column_order"][:]
        ]
        if order != [str(c) for c in self._columns]:
            raise ValueError(
                f"group columns must be {self._columns}, got {order}"
            )
        names = {"_column_order"}
        names |= {f"int_{c}" for c in self._int_cols}
        names |= {f"str_{c}" for c in self._str_width}
        if self._num_cols:
            names |= {"num_values", "num_names"}
        if set(group) != names:
            raise ValueError(
                f"group datasets must be {sorted(names)}, "
                f"got {sorted(group)}"
            )
        if self._num_cols:
            num_names = [
                c.decode("utf-8") if isinstance(c, bytes) else c
                for c in group["num_names"][:]
            ]
            if num_names != [str(c) for c in self._num_cols]:
                raise ValueError(
                    f"group numeric columns must be {self._num_cols}, "
                    f"got {num_names}"
                )
        for col, width in self._str_width.items():
            got = group[f"str_{col}"].dtype.itemsize
            if got > width:
                raise ValueError(
                    f"column {col!r} of the group exceeds fixed width "
                    f"{width}, got width {got}"
                )
        data = {name: group[name][:] for name in names - {"_column_order"}}
        n = len(next(v for k, v in data.items() if k != "num_names"))
        if n == 0:
            return
        for col in self._int_cols:
            _extend(self._int_ds[col], data[f"int_{col}"])
        if self._num_cols:
            _extend(self._num_ds, data["num_values"])
        for col in self._str_width:
            _extend(self._str_ds[col], data[f"str_{col}"])
        self._nrows += n

    @property
    def nrows(self) -> int:
        """int: Number of rows appended so far."""
        return self._nrows

    def close(self):
        """No-op; reserved for symmetry with other streaming writers."""


def load_df(name, group):
    if name in group:
        g = group[name]
        orig_dtype = g.attrs.get("_column_index_dtype", "object")

        # Load the numeric data, if any (absent for all-string frames)
        df = pd.DataFrame()
        if "num_values" in g:
            data = g["num_values"][:]
            cols = [
                c.decode("utf-8") if isinstance(c, bytes) else c
                for c in g["num_names"][:]
            ]
            df = pd.DataFrame(data, columns=cols)

        # Load the integer, bool and string data
        for k in g:
            if k.startswith("int_"):
                df[k[len("int_") :]] = g[k][:]
            elif k.startswith("bool_"):
                df[k[len("bool_") :]] = g[k][:].astype(bool)
            elif k.startswith("str_"):
                df[k[len("str_") :]] = _decode_str_column(g[k][:])

        # Reorder to the original state
        order = [
            c.decode() if isinstance(c, bytes) else c
            for c in g["_column_order"][:]
        ]
        df = df[order]

        # Convert column names to their original type
        try:
            df.columns = df.columns.astype(orig_dtype)
        except (ValueError, TypeError):
            pass
        return df
    return None
