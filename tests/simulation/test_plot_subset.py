# test_plot_subset.py

from types import SimpleNamespace

import catella
import numpy as np
import pandas as pd
import pytest
from catella._plotting import _leaf_order
from catella.simulation.analysis import SimAnalysis
from catella.simulation.plot import SimPlot, _dataset_keeps
from scipy.cluster.hierarchy import linkage

from tests._helpers.sim import make_dataset

NMOL = 6
NBP = 40
KEEP = [True, False, True, True, False, True]


def _dataset(tmp_path):
    dataset = make_dataset(tmp_path, nmol=NMOL, nbp=NBP)
    rng = np.random.default_rng(0)
    dataset.analysis["chr1"]["occup"] = pd.DataFrame(rng.random((NMOL, NBP)))
    dataset.subsets["chr1"]["test_kept"] = KEEP
    return dataset


def _link(seed=0):
    return linkage(np.random.default_rng(seed).random((NMOL, 3)), "ward")


def _heatmap(fig):
    return np.asarray(fig.axes[0].images[0].get_array())


def _panel(dataset, **kwargs):
    args = {
        "name": None,
        "mols": None,
        "run": 0,
        "time": None,
        "max_rows": None,
        "downsample_how": "stride",
        "plot_mean": True,
        "plot_edata": False,
        "link_mat": None,
    }
    args.update(kwargs)
    return SimPlot()._config_panel(dataset, "chr1", **args)


class TestDatasetKeeps:
    def _stub(self, subsets):
        return SimpleNamespace(subsets=subsets)

    def test_no_subset_keeps_all_regions(self):
        got = _dataset_keeps(self._stub({}), ["a", "b"], None)
        assert got == {"a": None, "b": None}

    def test_missing_subset_lists_regions(self):
        stub = self._stub({"a": {"test_kept": np.array([True])}, "b": {}})
        with pytest.raises(KeyError, match=r"\['b'\]"):
            _dataset_keeps(stub, ["a", "b"], "kept")

    def test_empty_region_skipped(self):
        stub = self._stub(
            {
                "a": {"test_kept": np.array([True, False])},
                "b": {"test_kept": np.array([False, False])},
            }
        )
        with pytest.warns(UserWarning, match=r"\['b'\]; skipped"):
            got = _dataset_keeps(stub, ["a", "b"], "kept")
        assert list(got) == ["a"]

    def test_all_empty_raises(self):
        stub = self._stub({"a": {"test_kept": np.array([False])}})
        with pytest.raises(ValueError, match="any of regions"):
            _dataset_keeps(stub, ["a"], "kept")


class TestPlotOccup:
    def test_rows_removed_in_leaf_order(self, tmp_path):
        dataset = _dataset(tmp_path)
        link = _link()
        _, order = _leaf_order(link, NMOL)
        fig = catella.plot_occup(
            dataset, regions="chr1", link_mat=link, subset="kept", show=False
        )
        ids = [int(i) for i in order if KEEP[i]]
        full = dataset.analysis["chr1"]["occup"].to_numpy()
        np.testing.assert_array_equal(_heatmap(fig), full[ids])

    def test_rows_removed_without_linkage(self, tmp_path):
        dataset = _dataset(tmp_path)
        fig = catella.plot_occup(
            dataset, regions="chr1", subset="kept", show=False
        )
        full = dataset.analysis["chr1"]["occup"].to_numpy()
        np.testing.assert_array_equal(_heatmap(fig), full[np.array(KEEP)])

    def test_mols_and_subset_intersected(self, tmp_path):
        dataset = _dataset(tmp_path)
        fig = catella.plot_occup(
            dataset, regions="chr1", mols=[1, 2, 5], subset="kept", show=False
        )
        full = dataset.analysis["chr1"]["occup"].to_numpy()
        np.testing.assert_array_equal(_heatmap(fig), full[[2, 5]])

    def test_mols_all_dropped_raises(self, tmp_path):
        dataset = _dataset(tmp_path)
        with pytest.raises(ValueError, match="no molecules left"):
            catella.plot_occup(
                dataset, regions="chr1", mols=[1, 4], subset="kept", show=False
            )

    def test_missing_subset_raises(self, tmp_path):
        dataset = _dataset(tmp_path)
        with pytest.raises(KeyError, match="'other' not found"):
            catella.plot_occup(
                dataset, regions="chr1", subset="other", show=False
            )

    def test_dendro_with_subset_and_link_raises(self, tmp_path):
        dataset = _dataset(tmp_path)
        with pytest.raises(ValueError, match="dendro=False"):
            catella.plot_occup(
                dataset,
                regions="chr1",
                link_mat=_link(),
                subset="kept",
                dendro=True,
                show=False,
            )

    def test_no_dendrogram_by_default_with_subset(self, tmp_path):
        dataset = _dataset(tmp_path)
        kept = catella.plot_occup(
            dataset, regions="chr1", link_mat=_link(), subset="kept",
            show=False,
        )
        full = catella.plot_occup(
            dataset, regions="chr1", link_mat=_link(), show=False
        )
        assert len(kept.axes) < len(full.axes)


def _spy_config(monkeypatch):
    seen = {}
    original = SimAnalysis.extract_config

    def spy(self, dataset, **kwargs):
        seen["mols"] = list(kwargs["mols"])
        return original(self, dataset, **kwargs)

    monkeypatch.setattr(SimAnalysis, "extract_config", spy)
    return seen


class TestPlotConfig:
    def test_reads_kept_molecules(self, tmp_path, monkeypatch):
        dataset = _dataset(tmp_path)
        seen = _spy_config(monkeypatch)
        got = _panel(dataset, keep=np.array(KEEP), subset="kept")
        assert seen["mols"] == [0, 2, 3, 5]
        assert got["matrix"].shape[0] == 4
        calls = np.where(got["matrix"] < 0, np.nan, got["matrix"])
        np.testing.assert_allclose(got["mean"], np.nanmean(calls, axis=0))

    def test_kept_molecules_in_leaf_order(self, tmp_path, monkeypatch):
        dataset = _dataset(tmp_path)
        link = _link(seed=1)
        _, order = _leaf_order(link, NMOL)
        seen = _spy_config(monkeypatch)
        _panel(dataset, link_mat=link, keep=np.array(KEEP), subset="kept")
        assert seen["mols"] == [int(i) for i in order if KEEP[i]]

    def test_stride_after_subset(self, tmp_path, monkeypatch):
        dataset = _dataset(tmp_path)
        seen = _spy_config(monkeypatch)
        _panel(dataset, max_rows=2, keep=np.array(KEEP), subset="kept")
        assert seen["mols"] == [0, 3]

    def test_api_with_stored_linkage_and_subset(self, tmp_path):
        dataset = _dataset(tmp_path)
        dataset.analysis["chr1"]["occup_linkage"] = pd.DataFrame(_link())
        fig = catella.plot_config(
            dataset,
            regions="chr1",
            link_mat="occup_linkage",
            subset="kept",
            show=False,
        )
        assert _heatmap(fig).shape[0] == sum(KEEP)
