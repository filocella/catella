# test_plot_subset.py

import catella
import numpy as np
import pandas as pd
import pytest
from catella._plotting import _leaf_order, _resolve_dendro
from catella.experiment.plot import MethPlot
from scipy.cluster.hierarchy import linkage

from tests._helpers.io import write_chromsize, write_fasta, write_tsv

NBP = 20


def _rows(prefix, nmol, chrom, seed):
    rng = np.random.default_rng(seed)
    return [
        (f"{prefix}{m}", p, chrom, "+", round(float(rng.random()), 3), "a")
        for m in range(nmol)
        for p in range(0, NBP, 2)
    ]


def _load(tmp_path):
    test_file = tmp_path / "test.tsv"
    meth_file = tmp_path / "meth.tsv"
    write_tsv(test_file, _rows("a", 4, "chr1", 0) + _rows("b", 4, "chr2", 1))
    write_tsv(meth_file, _rows("c", 2, "chr1", 2) + _rows("d", 2, "chr2", 4))
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {"chr1": NBP, "chr2": NBP})
    fasta = tmp_path / "ref.fa"
    write_fasta(fasta, {"chr1": "A" * NBP, "chr2": "A" * NBP})
    exp = catella.load_raw(
        chromsize=chromsize,
        test_file=test_file,
        meth_file=meth_file,
        fasta_file=fasta,
    )
    rng = np.random.default_rng(3)
    for r in exp.regions:
        exp.analysis[r]["meth_prob"] = pd.DataFrame(
            rng.uniform(0.1, 0.9, (4, NBP))
        )
        exp.subsets[r]["test_kept"] = [True, False, True, True]
    return exp


def _sources(exp, **kwargs):
    args = {
        "exp": exp,
        "regions": "chr1",
        "data_name": None,
        "which": None,
        "mols": None,
        "subset": "kept",
        "link_mat": None,
    }
    args.update(kwargs)
    return MethPlot()._meth_sources(None, **args)


def _link(n, seed=0):
    return linkage(np.random.default_rng(seed).random((n, 3)), "ward")


class TestDataName:
    def test_rows_removed_in_leaf_order(self, tmp_path):
        exp = _load(tmp_path)
        link = _link(4)
        _, order = _leaf_order(link, 4)
        (src,) = _sources(exp, data_name="meth_prob", link_mat=link)
        keep = [True, False, True, True]
        ids = [int(i) for i in order if keep[i]]
        full = exp.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_array_equal(src["data"], full[ids])

    def test_rows_removed_without_linkage(self, tmp_path):
        exp = _load(tmp_path)
        (src,) = _sources(exp, data_name="meth_prob")
        full = exp.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_array_equal(src["data"], full[[0, 2, 3]])

    def test_meth_prob_uses_test_subset(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr1"]["meth_kept"] = [False, False]
        (src,) = _sources(exp, data_name="meth_prob")
        assert src["data"].shape[0] == 3

    def test_row_count_mismatch_raises(self, tmp_path):
        exp = _load(tmp_path)
        exp.analysis["chr1"]["short"] = pd.DataFrame(np.zeros((3, NBP)))
        with pytest.raises(ValueError, match="one row per 'test' molecule"):
            _sources(exp, data_name="short")


def _with_control_array(exp):
    for r in exp.regions:
        exp.analysis[r]["meth_smoothed"] = pd.DataFrame(
            np.arange(2 * NBP, dtype=float).reshape(2, NBP)
        )
        exp.subsets[r]["meth_kept"] = [False, True]
    return exp


class TestWhich:
    def test_control_subset_used(self, tmp_path):
        exp = _with_control_array(_load(tmp_path))
        (src,) = _sources(exp, data_name="meth_smoothed", which="meth")
        full = exp.analysis["chr1"]["meth_smoothed"].to_numpy()
        np.testing.assert_array_equal(src["data"], full[[1]])

    def test_test_is_default(self, tmp_path):
        exp = _load(tmp_path)
        (src,) = _sources(exp, data_name="meth_prob", which="test")
        assert src["data"].shape[0] == 3

    def test_control_array_without_which_suggests_source(self, tmp_path):
        exp = _with_control_array(_load(tmp_path))
        with pytest.raises(ValueError, match="pass which='meth'"):
            _sources(exp, data_name="meth_smoothed")

    def test_test_array_with_control_which_suggests_test(self, tmp_path):
        exp = _with_control_array(_load(tmp_path))
        with pytest.raises(ValueError, match="pass which='test'"):
            _sources(exp, data_name="meth_prob", which="meth")

    def test_no_subset_ignores_row_count(self, tmp_path):
        exp = _with_control_array(_load(tmp_path))
        (src,) = _sources(
            exp, data_name="meth_smoothed", which="meth", subset=None
        )
        assert src["data"].shape[0] == 2

    def test_invalid_which_raises(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="which must be one of"):
            _sources(exp, data_name="meth_prob", which="ctrl")

    def test_mols_with_data_name_raises(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="'mols' cannot be combined"):
            _sources(exp, data_name="meth_prob", mols=[0])

    def test_raw_test_without_data_name(self, tmp_path):
        exp = _load(tmp_path)
        (src,) = _sources(exp)
        assert src["raw"] and src["data"].shape[0] == 3
        src["data"].close()

    def test_with_data_raises(self):
        with pytest.raises(ValueError, match="cannot be combined"):
            MethPlot().plot_meth_prob(
                np.zeros((2, NBP)), which="meth", show=False
            )

    def test_plot_meth_energy_uses_which(self, tmp_path, monkeypatch):
        exp = _with_control_array(_load(tmp_path))
        for r in exp.regions:
            exp.analysis[r]["meth_smoothed"] = pd.DataFrame(
                np.full((2, NBP), 0.5)
            )
        seen = {}

        def capture(self, sources, **kwargs):
            seen["rows"] = [s["data"].shape[0] for s in sources]

        monkeypatch.setattr(MethPlot, "_plot_panels", capture)
        catella.plot_meth(
            value="energy",
            exp=exp,
            regions=exp.regions,
            data_name="meth_smoothed",
            which="meth",
            subset="kept",
            show=False,
        )
        assert seen["rows"] == [1, 1]

    def test_plot_meth_prob_uses_which(self, tmp_path):
        exp = _with_control_array(_load(tmp_path))
        fig = catella.plot_meth(
            exp=exp,
            regions="chr1",
            data_name="meth_smoothed",
            which="meth",
            subset="kept",
            show=False,
        )
        assert fig is not None


class TestRaw:
    def test_control_subset_used(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr1"]["meth_kept"] = [False, True]
        (src,) = _sources(exp, which="meth")
        assert src["data"].shape[0] == 1
        src["data"].close()

    def test_control_shown_when_test_all_dropped(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr1"]["test_kept"] = [False] * 4
        exp.subsets["chr1"]["meth_kept"] = [True, True]
        (src,) = _sources(exp, which="meth")
        assert src["data"].shape[0] == 2
        src["data"].close()

    def test_control_all_dropped_skipped(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr1"]["meth_kept"] = [False, False]
        with pytest.raises(ValueError, match="no 'meth' molecules kept"):
            _sources(exp, which="meth")

    def test_region_without_control_reports_missing_data(self, tmp_path):
        exp = _load(tmp_path)
        exp.subsets["chr2"]["meth_kept"] = [False, False]
        out = tmp_path / "filtered.h5"
        with pytest.warns(UserWarning):
            exp.save(out, subset="kept")
        filtered = catella.MethPrintExperiment.load(out)
        filtered.subsets["chr2"]["test_kept"] = [True, True, True]
        with pytest.raises(ValueError, match="no 'meth' data available"):
            _sources(filtered, regions="chr2", which="meth")

    def test_test_rows_removed_in_leaf_order(self, tmp_path):
        exp = _load(tmp_path)
        link = _link(4, seed=1)
        _, order = _leaf_order(link, 4)
        full = exp.to_dense("chr1", as_h5array=False).to_numpy()
        (src,) = _sources(exp, which="test", link_mat=link)
        ids = [int(i) for i in order if [True, False, True, True][i]]
        np.testing.assert_array_equal(np.asarray(src["data"]), full[ids])
        src["data"].close()

    def test_mols_all_dropped_raises(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="no molecules left"):
            _sources(exp, which="test", mols=[1])


class TestDendro:
    def test_none_off_with_subset(self):
        assert _resolve_dendro(None, "kept", "link") is False
        assert _resolve_dendro(None, None, "link") is True

    def test_true_with_subset_and_link_raises(self):
        with pytest.raises(ValueError, match="dendro=False"):
            _resolve_dendro(True, "kept", "link")

    def test_true_with_subset_without_link_ok(self):
        assert _resolve_dendro(True, "kept", None) is True


class TestPlotMeth:
    def test_stored_linkage_and_subset_without_dendro(self, tmp_path):
        exp = _load(tmp_path)
        catella.sort_by_linkage(exp=exp, data_name="meth_prob")
        fig = catella.plot_meth(
            exp=exp,
            regions=exp.regions,
            data_name="meth_prob",
            coords=True,
            link_mat="meth_prob_linkage",
            subset="kept",
            show=False,
        )
        assert fig is not None

    def test_energy_with_subset(self, tmp_path, monkeypatch):
        exp = _load(tmp_path)
        seen = {}

        def capture(self, sources, **kwargs):
            seen["rows"] = [s["data"].shape[0] for s in sources]

        monkeypatch.setattr(MethPlot, "_plot_panels", capture)
        catella.plot_meth(
            value="energy",
            exp=exp,
            regions=exp.regions,
            data_name="meth_prob",
            subset="kept",
            show=False,
        )
        assert seen["rows"] == [3, 3]

    def test_energy_requires_data_name(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="'data_name'"):
            catella.plot_meth(
                value="energy", exp=exp, regions="chr1", which="test",
                show=False,
            )

    def test_energy_rejects_mols(self, tmp_path):
        exp = _load(tmp_path)
        with pytest.raises(ValueError, match="does not support mols"):
            catella.plot_meth(
                value="energy", exp=exp, regions="chr1", mols=[0],
                show=False,
            )
