# test_subset_map.py

import numpy as np
import pytest
from catella.containers import SubsetMap

NMOL = {"test": 4, "unmeth": 2}


def _map(calls=None):
    def nmol_of(src):
        if calls is not None:
            calls.append(src)
        return NMOL.get(src)

    return SubsetMap(nmol_of)


class TestKeys:
    @pytest.mark.parametrize(
        "key", ["test_kept", "unmeth_kept", "test_len_500"]
    )
    def test_valid_key(self, key):
        m = _map()
        src = key.split("_")[0]
        m[key] = np.ones(NMOL[src], dtype=bool)
        assert key in m

    @pytest.mark.parametrize(
        "key", ["kept", "test_", "_kept", "other_kept", "testkept"]
    )
    def test_malformed_key_raises(self, key):
        m = _map()
        with pytest.raises(ValueError, match="must be '<source>_<name>'"):
            m[key] = np.ones(4, dtype=bool)

    def test_absent_source_raises(self):
        m = _map()
        with pytest.raises(ValueError, match="'meth' .* not present"):
            m["meth_kept"] = np.ones(3, dtype=bool)


class TestValues:
    def test_bool_stored_as_copy(self):
        m = _map()
        arr = np.array([True, False, True, False])
        m["test_kept"] = arr
        arr[0] = False
        np.testing.assert_array_equal(
            m["test_kept"], [True, False, True, False]
        )
        assert m["test_kept"].dtype == bool

    def test_int_nonzero_is_kept(self):
        m = _map()
        m["test_kept"] = np.array([0, 1, 2, -1])
        np.testing.assert_array_equal(
            m["test_kept"], [False, True, True, True]
        )

    def test_float_nan_is_dropped(self):
        m = _map()
        m["test_kept"] = np.array([0.0, 0.5, np.nan, 1.0])
        np.testing.assert_array_equal(
            m["test_kept"], [False, True, False, True]
        )

    def test_list_accepted(self):
        m = _map()
        m["unmeth_kept"] = [True, False]
        np.testing.assert_array_equal(m["unmeth_kept"], [True, False])

    @pytest.mark.parametrize(
        "value", [np.array(["a", "b", "c", "d"]), np.array([1j, 0, 0, 0])]
    )
    def test_non_numeric_raises(self, value):
        m = _map()
        with pytest.raises(TypeError, match="must be bool or numeric"):
            m["test_kept"] = value

    @pytest.mark.parametrize(
        "value",
        [np.ones(3, dtype=bool), np.ones((4, 1), dtype=bool), True],
    )
    def test_wrong_shape_raises(self, value):
        m = _map()
        with pytest.raises(ValueError, match="1-D of length 4"):
            m["test_kept"] = value

    def test_read_only_view(self):
        m = _map()
        m["test_kept"] = np.ones(4, dtype=bool)
        with pytest.raises(ValueError, match="read-only"):
            m["test_kept"][0] = False
        assert m["test_kept"].all()


class TestMapping:
    def test_iter_len_del(self):
        m = _map()
        m["test_a"] = np.ones(4, dtype=bool)
        m["unmeth_b"] = np.ones(2, dtype=bool)
        assert list(m) == ["test_a", "unmeth_b"]
        assert len(m) == 2
        del m["test_a"]
        assert list(m) == ["unmeth_b"]

    def test_missing_key_raises(self):
        with pytest.raises(KeyError):
            _map()["test_kept"]

    def test_repr_lists_keys(self):
        m = _map()
        m["test_kept"] = np.ones(4, dtype=bool)
        assert repr(m) == "SubsetMap(keys=['test_kept'])"

    def test_nmol_of_called_only_on_set(self):
        calls = []
        m = _map(calls)
        assert calls == []
        m["test_kept"] = np.ones(4, dtype=bool)
        _ = m["test_kept"]
        assert calls == ["test"]

    def test_load_skips_checks(self):
        calls = []
        m = _map(calls)
        m._load("test_kept", np.array([1, 0, 1, 1], dtype=np.uint8))
        assert calls == []
        assert m["test_kept"].dtype == bool
        np.testing.assert_array_equal(
            m["test_kept"], [True, False, True, True]
        )
