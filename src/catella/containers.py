# containers.py

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import pandas as pd

from catella._analysis_io import _LazyArray
from catella.h5_array import _LABEL_SUFFIXES, H5Array


class AnalysisMap(MutableMapping):
    """
    Analysis results of one region, or of all regions, keyed by name.

    Each value is a pandas DataFrame, an H5Array or a NumPy array. Keys
    and values are checked when set. Saved with the owning experiment
    or dataset and restored when it is loaded.

    Parameters
    ----------
    data : dict of str to object, optional
        Initial entries.
    **kwargs
        More initial entries, by name.

    Notes
    -----
    A key must be a str without "/" (which would nest HDF5 groups) and
    must not end in "__index" or "__columns" (reserved for H5Array
    labels).

    A NumPy array must have at least 1 dimension and a bool, integer,
    float, complex or str (unicode or bytes) dtype; use a DataFrame for
    ragged or mixed data. It is stored as given, not copied, so later
    in-place changes to it are kept and saved. A saved NumPy array is
    read from file only when first accessed, so loading stays fast
    however large it is; once read, it is rewritten in full on the
    next save. Keep huge read-only matrices as H5Array instead.
    """

    def __init__(self, data: dict[str, Any] | None = None, **kwargs):
        self._data: dict[str, pd.DataFrame] = {}
        # Use the update method so the type check runs during initialization
        if data is not None:
            self.update(data)
        if kwargs:
            self.update(kwargs)

    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        if isinstance(value, _LazyArray):
            value = value.read()
            self._data[key] = value
        return value

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __setitem__(self, key: str, value: Any) -> None:
        _check_analysis_key(key)
        _check_analysis_value(key, value)
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        # Clean repr showing keys only (since DataFrames are huge)
        return f"{self.__class__.__name__}(keys={list(self._data.keys())})"

    def _load(self, key: str, value: Any) -> None:
        # Trusted entry read from file: no check, no data read
        self._data[key] = value

    def _raw(self, key: str) -> Any:
        return self._data[key]

    def _raw_items(self):
        return self._data.items()


def _check_analysis_key(key):
    """
    Check that `key` can name an analysis entry in an HDF5 file.

    Raises
    ------
    TypeError
        If `key` is not a str.
    ValueError
        If `key` contains "/" or ends in a label suffix of H5Array.
    """
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    if "/" in key:
        raise ValueError(f"key '{key}' must not contain '/'")
    if key.endswith(_LABEL_SUFFIXES):
        raise ValueError(
            f"key '{key}' must not end in '__index' or '__columns'; these "
            "are reserved for H5Array labels"
        )


_ARRAY_KINDS = "biufcUS"


def _check_analysis_value(key, value):
    """
    Check that `value` can be stored as the analysis entry `key`.

    Raises
    ------
    TypeError
        If `value` is not a DataFrame, H5Array or ndarray, is a masked
        array, or is an ndarray of a dtype other than bool, numeric or
        str.
    ValueError
        If `value` is a 0-d ndarray.
    """
    if isinstance(value, (pd.DataFrame, H5Array)):
        return
    if not isinstance(value, np.ndarray):
        raise TypeError(
            f"value for key '{key}' must be a DataFrame, H5Array or "
            f"ndarray, got {type(value).__name__}"
        )
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError("masked arrays are not supported")
    if value.dtype.kind not in _ARRAY_KINDS:
        raise TypeError(
            f"ndarray dtype {value.dtype} is not supported; use a "
            "DataFrame for ragged or mixed data"
        )
    if value.ndim == 0:
        raise ValueError("ndarray must have at least 1 dimension, got 0")


# Data sources of an experiment, in their canonical order
_SOURCE_NAMES = ("test", "unmeth", "meth")


class SubsetMap(MutableMapping):
    """
    Per-molecule keep flags of one region, keyed by `f"{source}_{name}"`.

    Each value is a 1-D bool array with one entry per molecule of
    `source` (one of "test", "unmeth", "meth"); True keeps the
    molecule. Values are checked when set and returned as read-only
    views.

    Parameters
    ----------
    nmol_of : callable
        Maps a source name to its number of molecules, or None if the
        region has no such source. Called only when a subset is set.

    Notes
    -----
    A value may be bool, or numeric: non-zero is True; 0 and NaN are
    False.
    """

    def __init__(self, nmol_of: Callable[[str], int | None]):
        self._nmol_of = nmol_of
        self._data: dict[str, np.ndarray] = {}

    def __getitem__(self, key: str) -> np.ndarray:
        view = self._data[key].view()
        view.flags.writeable = False
        return view

    def __setitem__(self, key: str, value: Any) -> None:
        src = _subset_source(key)
        nmol = self._nmol_of(src)
        if nmol is None:
            raise ValueError(
                f"source '{src}' of subset '{key}' is not present in this "
                "region"
            )
        self._data[key] = _to_keep(value, nmol, key)

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(keys={list(self._data)})"

    def _load(self, key: str, value: np.ndarray) -> None:
        # Trusted values read from file: no check, no raw data load
        self._data[key] = np.asarray(value, dtype=bool)


def _subset_source(key):
    """
    Return the source of a subset key `f"{source}_{name}"`.

    Raises
    ------
    ValueError
        If `key` is not a str of that form, with `source` among
        `_SOURCE_NAMES` and a non-empty `name`.
    """
    src, sep, name = key.partition("_") if isinstance(key, str) else ("",) * 3
    if src not in _SOURCE_NAMES or not sep or not name:
        raise ValueError(
            "subset key must be '<source>_<name>' with source in "
            f"{list(_SOURCE_NAMES)}, got {key!r}"
        )
    return src


def _to_keep(value, nmol, key):
    """
    Return `value` as a new bool array of keep flags.

    Raises
    ------
    TypeError
        If `value` is neither bool nor real numeric.
    ValueError
        If `value` is not 1-D of length `nmol`.
    """
    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(
            f"subset '{key}' must be bool or numeric, got dtype {arr.dtype}"
        )
    if arr.ndim != 1 or len(arr) != nmol:
        raise ValueError(
            f"subset '{key}' must be 1-D of length {nmol}, got shape "
            f"{arr.shape}"
        )
    if arr.dtype.kind == "b":
        return arr.copy()
    keep = arr != 0
    if arr.dtype.kind == "f":
        keep &= ~np.isnan(arr)
    return keep


class FixedKeyMap(MutableMapping):
    def __init__(self, data: dict[str, Any]):
        # Internal storage
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        if key not in self._data:
            raise KeyError(
                f"key '{key}' is not predefined; new keys are not allowed"
            )
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        raise TypeError("deletion is disabled for FixedKeyMap")

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self._data!r})"


class DataclassPublicProxy(Mapping):
    def __init__(self, obj):
        self._obj = obj
        # Identify public fields once during initialization
        self._keys = [
            f.name for f in fields(obj) if not f.name.startswith("_")
        ]

    def __getitem__(self, key):
        if key in self._keys:
            return getattr(self._obj, key)
        raise KeyError(key)

    def __iter__(self):
        yield from self._keys

    def __len__(self):
        return len(self._keys)

    def __repr__(self) -> str:
        if not is_dataclass(self._obj):
            return super().__repr__()
        # Get field-value pairs dynamically
        items = [
            f"{f.name}={getattr(self._obj, f.name)!r}"
            for f in fields(self._obj)
        ]
        return (
            f"{self.__class__.__name__}"
            + f"({self._obj.__class__.__name__}({', '.join(items)}))"
        )
