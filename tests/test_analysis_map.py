# test_analysis_map.py

import numpy as np
import pandas as pd
import pytest
from catella.containers import AnalysisMap


@pytest.fixture
def df():
    return pd.DataFrame({"a": [1, 2]})


@pytest.mark.parametrize("key", ["x", "x_index", "index", "x__other"])
def test_valid_key_accepted(df, key):
    m = AnalysisMap()
    m[key] = df
    assert m[key] is df


@pytest.mark.parametrize("key", ["a/b", "/x", "x/"])
def test_key_with_slash_rejected(df, key):
    m = AnalysisMap()
    with pytest.raises(ValueError, match="must not contain '/'"):
        m[key] = df
    assert key not in m


@pytest.mark.parametrize("key", ["x__index", "x__columns", "__index"])
def test_label_suffix_key_rejected(df, key):
    m = AnalysisMap()
    with pytest.raises(ValueError, match="reserved for H5Array labels"):
        m[key] = df
    assert key not in m


@pytest.mark.parametrize("key", [1, None, ("a",)])
def test_non_str_key_rejected(df, key):
    m = AnalysisMap()
    with pytest.raises(TypeError, match="key must be a str"):
        m[key] = df


def test_init_checks_keys(df):
    with pytest.raises(ValueError, match="reserved"):
        AnalysisMap({"x__index": df})
    with pytest.raises(ValueError, match="must not contain"):
        AnalysisMap(**{"a/b": df})


@pytest.mark.parametrize(
    "arr",
    [
        np.array([True, False]),
        np.array([1, 2], dtype=np.int8),
        np.array([1, 2], dtype=np.uint32),
        np.array([1.5, np.nan]),
        np.array([1 + 2j]),
        np.array(["a", "ü"]),
        np.array([b"a", b"bc"]),
        np.zeros((2, 3, 4)),
        np.zeros(0),
    ],
)
def test_ndarray_accepted(arr):
    m = AnalysisMap()
    m["x"] = arr
    assert m["x"] is arr


def test_ndarray_not_copied():
    arr = np.zeros(3)
    m = AnalysisMap({"x": arr})
    arr[0] = 5
    assert m["x"][0] == 5


def test_zero_dim_rejected():
    m = AnalysisMap()
    with pytest.raises(ValueError, match="at least 1 dimension, got 0"):
        m["x"] = np.array(1.0)
    assert "x" not in m


@pytest.mark.parametrize(
    "arr",
    [
        np.array([1, "a"], dtype=object),
        np.array(["2020-01-01"], dtype="datetime64[D]"),
        np.zeros(2, dtype=[("a", "f8")]),
    ],
)
def test_unsupported_dtype_rejected(arr):
    m = AnalysisMap()
    with pytest.raises(TypeError, match="is not supported; use a DataFrame"):
        m["x"] = arr


def test_masked_array_rejected():
    m = AnalysisMap()
    with pytest.raises(TypeError, match="masked arrays are not supported"):
        m["x"] = np.ma.masked_array([1.0, 2.0], mask=[True, False])


@pytest.mark.parametrize("value", [[1, 2], 3.0, "a", pd.Series([1])])
def test_other_type_rejected(value):
    m = AnalysisMap()
    with pytest.raises(TypeError, match="DataFrame, H5Array or ndarray"):
        m["x"] = value
