# test_analysis_map.py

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
