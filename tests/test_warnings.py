# test_warnings.py

import warnings

import catella
import numpy as np
import pytest
from catella import utils
from catella._warnings import _deferred_warnings, _warn
from catella.simulation.engine import SimManager

from tests._helpers.sim import llink_exp, llink_settings


class TestWarn:
    def test_default_category_is_user_warning(self):
        with pytest.warns(UserWarning, match="hello") as rec:
            _warn("hello")
        assert rec[0].category is UserWarning

    def test_custom_category(self):
        with pytest.warns(RuntimeWarning, match="hello"):
            _warn("hello", RuntimeWarning)

    def test_attributed_to_caller(self):
        with pytest.warns(UserWarning) as rec:
            _warn("hello")
        assert rec[0].filename == __file__


class TestDeferredWarnings:
    def test_collected_not_issued(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with _deferred_warnings() as pending:
                _warn("first")
                _warn("second", RuntimeWarning)
        assert pending == [("first", UserWarning), ("second", RuntimeWarning)]

    def test_issued_after_exit(self):
        with _deferred_warnings():
            pass
        with pytest.warns(UserWarning, match="hello") as rec:
            _warn("hello")
        assert rec[0].filename == __file__


class TestAttribution:
    def test_api_estimate_llink(self):
        with pytest.warns(UserWarning, match="largest candidate") as rec:
            catella.estimate_llink(
                llink_exp(), llink_settings(), llinks=[0, 5]
            )
        assert rec[0].filename == __file__

    def test_sim_manager_estimate_llink(self):
        with pytest.warns(UserWarning, match="largest candidate") as rec:
            SimManager().estimate_llink(
                llink_exp(), llink_settings(), llinks=[0, 5]
            )
        assert rec[0].filename == __file__

    def test_compute_linkage(self, monkeypatch):
        monkeypatch.setattr(utils, "_CLUSTER_WARN_ROWS", 3)
        matrix = np.random.default_rng(0).random((5, 4))
        with pytest.warns(UserWarning, match="clustering 5 rows") as rec:
            utils.compute_linkage(matrix)
        assert rec[0].filename == __file__
