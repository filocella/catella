# test_plot.py

import matplotlib

matplotlib.use("Agg")

import warnings
from pathlib import Path

import catella
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch
from catella import utils
from catella.experiment._filter import _mad_range
from catella.experiment.methdata import MethPrintData, MethPrintExperiment
from catella.experiment.plot import MethPlot
from catella.experiment.preprocessing import MethPrintAnalysis
from catella.h5_array import H5Array
from scipy.special import logit

from tests._helpers.io import write_chromsize, write_fasta, write_tsv


def _h5array(values):
    arr = H5Array.create(values.shape, dtype=values.dtype)
    arr.write_batch(0, values.shape[0], values)
    return arr


@pytest.fixture
def methplot():
    return MethPlot()


@pytest.mark.parametrize("kind", ["h5array", "dataframe", "ndarray"])
def test_plot_meth_prob_smoke_across_input_types(methplot, tmp_path, kind):
    values = np.random.default_rng(0).random((5, 4))
    if kind == "h5array":
        data = _h5array(values)
    elif kind == "dataframe":
        data = pd.DataFrame(values)
    else:
        data = values

    out_file = tmp_path / "plot.png"
    methplot.plot_meth_prob(data, out_file=out_file, show=False)
    assert out_file.exists()


def _raw_test_exp(nbp=5, nmol=30, seed=3):
    rng = np.random.default_rng(seed)
    rows = [
        (m, p, float(rng.random()))
        for m in range(nmol)
        for p in rng.choice(nbp, size=3, replace=False)
    ]
    df = pd.DataFrame(rows, columns=["mol_index", "pos", "mod_qual"])
    df["strand"] = "+"
    df["mod_code"] = 0
    mol_id = np.array([f"mol{m}" for m in range(nmol)], dtype=object)

    raw = MethPrintData._create(
        region="chr1",
        nbp=nbp,
        test_mol_id=mol_id,
        test_data=df,
        meth_mol_id=None,
        meth_data=None,
        unmeth_mol_id=None,
        unmeth_data=None,
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


def test_plot_meth_prob_end_to_end_with_to_dense(tmp_path):
    exp = _raw_test_exp()
    dense = exp.to_dense("chr1")
    out_file = tmp_path / "methmap.png"
    MethPlot().plot_meth_prob(dense, out_file=out_file, show=False)
    assert out_file.exists()


def test_plot_meth_prob_with_raw(tmp_path):
    exp = _raw_test_exp()
    out_file = tmp_path / "methmap_raw.png"
    MethPlot().plot_meth_prob(
        exp=exp,
        regions="chr1",
        which="test",
        out_file=out_file,
        show=False,
    )
    assert out_file.exists()


def test_plot_meth_prob_raises_without_data_or_exp(methplot):
    with pytest.raises(ValueError):
        methplot.plot_meth_prob(show=False)


def test_plot_meth_prob_raises_when_data_and_exp_combined(methplot):
    exp = _raw_test_exp()
    values = np.random.default_rng(1).random((5, 4))
    with pytest.raises(ValueError):
        methplot.plot_meth_prob(
            values, exp=exp, regions="chr1", which="test", show=False
        )


def test_plot_meth_prob_subset_forwarded(tmp_path):
    nbp, nmol = 5, 6
    exp = _raw_test_exp(nbp=nbp, nmol=nmol)
    keep = np.ones(nmol, dtype=bool)
    keep[0] = False
    exp.subsets["chr1"]["test_qc"] = keep

    out_file = tmp_path / "methmap_subset.png"
    MethPlot().plot_meth_prob(
        exp=exp,
        regions="chr1",
        which="test",
        subset="qc",
        out_file=out_file,
        show=False,
    )
    assert out_file.exists()


def test_plot_meth_prob_max_rows_downsamples(methplot, monkeypatch):
    monkeypatch.setattr("catella._plotting._RENDER_WARN_BYTES", 1000)
    values = np.random.default_rng(2).random((20, 3))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        methplot.plot_meth_prob(values, max_rows=4, show=False)
    assert not any(issubclass(w.category, UserWarning) for w in caught)


def test_plot_meth_prob_raw_closes_scratch_file(tmp_path, monkeypatch):
    exp = _raw_test_exp()
    orig_to_dense = MethPrintExperiment.to_dense
    paths = []

    def spy_to_dense(self, *args, **kwargs):
        arr = orig_to_dense(self, *args, **kwargs)
        paths.append(arr.path)
        return arr

    monkeypatch.setattr(MethPrintExperiment, "to_dense", spy_to_dense)

    out_file = tmp_path / "methmap_scratch.png"
    MethPlot().plot_meth_prob(
        exp=exp,
        regions="chr1",
        which="test",
        out_file=out_file,
        show=False,
    )
    assert out_file.exists()
    assert len(paths) == 1
    assert not Path(paths[0]).exists()


@pytest.mark.parametrize("kind", ["h5array", "dataframe", "ndarray"])
def test_plot_meth_prob_with_link_mat_draws_dendrogram(
    methplot, tmp_path, kind
):
    values = np.random.default_rng(4).random((8, 3))
    order, link_mat = utils.compute_linkage(values)
    sorted_values = values[order]
    if kind == "h5array":
        data = _h5array(sorted_values)
    elif kind == "dataframe":
        data = pd.DataFrame(sorted_values)
    else:
        data = sorted_values

    out_file = tmp_path / "dendro.png"
    methplot.plot_meth_prob(
        data, link_mat=link_mat, out_file=out_file, show=False
    )
    assert out_file.exists()


def test_plot_meth_prob_end_to_end_with_sort_by_linkage(tmp_path):
    # size > nbp/2 guarantees any two molecules' covered positions
    # overlap (pigeonhole), avoiding the zero-overlap nan-distance
    # edge case for this smoke test.
    nbp, nmol = 10, 10
    rng = np.random.default_rng(5)
    rows = [
        (m, p, "+", float(rng.random()), 0)
        for m in range(nmol)
        for p in rng.choice(nbp, size=7, replace=False)
    ]
    df = pd.DataFrame(
        rows, columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"]
    )
    mol_id = np.array([f"mol{m}" for m in range(nmol)], dtype=object)

    raw = MethPrintData._create(
        region="chr1",
        nbp=nbp,
        test_mol_id=mol_id,
        test_data=df,
        meth_mol_id=None,
        meth_data=None,
        unmeth_mol_id=None,
        unmeth_data=None,
    )
    exp = MethPrintExperiment._create(_raw_data={"chr1": raw})

    ana = MethPrintAnalysis()
    link_mats = ana.sort_by_linkage(exp, which="test", batch_size=4)

    out_file = tmp_path / "sorted_methmap.png"
    MethPlot().plot_meth_prob(
        exp=exp,
        regions="chr1",
        which="test",
        link_mat=link_mats["chr1"],
        out_file=out_file,
        show=False,
    )
    assert out_file.exists()
    dense = exp.to_dense("chr1", which="test").to_numpy()
    order = sch.leaves_list(link_mats["chr1"])
    image = plt.gcf().axes[0].images[0].get_array()
    np.testing.assert_allclose(
        np.ma.filled(image, np.nan), dense[order], equal_nan=True
    )


def test_plot_meth_prob_link_mat_orders_data_rows(methplot):
    values = np.random.default_rng(4).random((6, 5))
    _, link_mat = utils.compute_linkage(values)
    methplot.plot_meth_prob(values, link_mat=link_mat, show=False)
    image = plt.gcf().axes[0].images[0].get_array()
    order = sch.leaves_list(link_mat)
    np.testing.assert_allclose(np.ma.getdata(image), values[order])
    assert plt.gcf().axes[0].get_ylabel() == "Row (leaf order)"


def test_plot_meth_prob_link_mat_size_mismatch_raises(methplot):
    _, link_mat = utils.compute_linkage(np.random.rand(4, 3))
    with pytest.raises(ValueError, match="4 leaves but the data has 6"):
        methplot.plot_meth_prob(
            np.random.rand(6, 3), link_mat=link_mat, show=False
        )


def test_plot_meth_prob_with_nan_values(methplot, tmp_path):
    values = np.random.default_rng(8).random((5, 4))
    values[0, 0] = np.nan
    values[2, :] = np.nan

    out_file = tmp_path / "nan_methmap.png"
    methplot.plot_meth_prob(values, out_file=out_file, show=False)
    assert out_file.exists()


def test_plot_meth_prob_cmap_override_does_not_mutate_instance(
    methplot, tmp_path
):
    values = np.random.default_rng(9).random((5, 4))

    out_file = tmp_path / "override_methmap.png"
    methplot.plot_meth_prob(
        values, cmap="viridis", out_file=out_file, show=False
    )
    assert out_file.exists()
    assert methplot.cmap == "OrRd"


def test_plot_meth_prob_warns_above_render_limit(methplot, monkeypatch):
    monkeypatch.setattr("catella._plotting._RENDER_WARN_BYTES", 1000)
    values = np.random.default_rng(6).random((8, 3))

    with pytest.warns(UserWarning, match="8 rows x 3 bp"):
        methplot.plot_meth_prob(values, show=False)


def test_plot_meth_prob_no_warning_below_render_limit(methplot, monkeypatch):
    monkeypatch.setattr("catella._plotting._RENDER_WARN_BYTES", 10**4)
    values = np.random.default_rng(7).random((8, 3))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        methplot.plot_meth_prob(values, show=False)
    assert not any(issubclass(w.category, UserWarning) for w in caught)


@pytest.mark.parametrize("kind", ["h5array", "dataframe", "ndarray"])
def test_plot_meth_energy_smoke_across_input_types(methplot, tmp_path, kind):
    values = np.random.default_rng(10).random((5, 4))
    if kind == "h5array":
        data = _h5array(values)
    elif kind == "dataframe":
        data = pd.DataFrame(values)
    else:
        data = values

    out_file = tmp_path / "energymap.png"
    methplot.plot_meth_energy(data, out_file=out_file, show=False)
    assert out_file.exists()


def _drawn(methplot, values, **kwargs):
    methplot.plot_meth_energy(values, show=False, **kwargs)
    fig = plt.gcf()
    image = fig.axes[0].images[0]
    return {
        "data": np.ma.getdata(image.get_array()),
        "vmin": image.norm.vmin,
        "vmax": image.norm.vmax,
        "cmap": image.cmap.name,
        "cbar_label": fig.axes[-1].get_ylabel(),
    }


def test_plot_meth_energy_transforms_to_logit(methplot):
    values = np.random.default_rng(11).random((4, 3))
    drawn = _drawn(methplot, values)
    np.testing.assert_allclose(drawn["data"], logit(values))


def test_plot_meth_energy_default_vmin_vmax_symmetric(methplot):
    values = np.random.default_rng(12).random((4, 3))
    drawn = _drawn(methplot, values)
    assert drawn["vmin"] == -drawn["vmax"]
    assert drawn["vmax"] == pytest.approx(np.nanmax(np.abs(logit(values))))


def test_plot_meth_energy_explicit_vmin_vmax_passthrough(methplot):
    values = np.random.default_rng(13).random((4, 3))
    drawn = _drawn(methplot, values, vmin=-5, vmax=5)
    assert (drawn["vmin"], drawn["vmax"]) == (-5, 5)


def test_plot_meth_energy_asymmetric_vmin_vmax_centered_at_zero(methplot):
    values = np.random.default_rng(17).random((4, 3))
    drawn = _drawn(methplot, values, vmin=-3, vmax=10)
    assert (drawn["vmin"], drawn["vmax"]) == (-10, 10)

    drawn = _drawn(methplot, values, vmax=7)
    assert (drawn["vmin"], drawn["vmax"]) == (-7, 7)


def test_plot_meth_energy_emax_clamps_and_sets_default_range(methplot):
    values = np.random.default_rng(14).random((4, 3))
    drawn = _drawn(methplot, values, emax=1.0)
    assert (drawn["vmin"], drawn["vmax"]) == (-1.0, 1.0)
    assert np.all(drawn["data"] >= -1.0) and np.all(drawn["data"] <= 1.0)


def test_plot_meth_energy_extreme_probabilities_do_not_break_range(methplot):
    values = np.array([[0.0, 0.5], [1.0, 0.5]])
    drawn = _drawn(methplot, values)
    assert np.isfinite(drawn["vmin"]) and np.isfinite(drawn["vmax"])


def test_plot_meth_energy_nan_passthrough(methplot):
    values = np.random.default_rng(15).random((4, 3))
    values[0, 0] = np.nan
    drawn = _drawn(methplot, values)
    assert np.isnan(drawn["data"][0, 0])


def test_plot_meth_energy_default_cmap_and_label(methplot):
    values = np.random.default_rng(16).random((4, 3))
    drawn = _drawn(methplot, values)
    assert drawn["cmap"] == "RdBu_r"
    assert drawn["cbar_label"] == r"Energy [$k_BT$]"

    drawn = _drawn(methplot, values, cmap="viridis", cbar_label="custom")
    assert drawn["cmap"] == "viridis"
    assert drawn["cbar_label"] == "custom"


def _mol_qc_exp(tmp_path):
    # refseq "AAAAAAAAAACG": 10 A-sites, 1 CG-site. Two molecules
    # with different coverage, so groups have >1 value to sort.
    region, refseq = "chr1", "AAAAAAAAAACG"
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {region: len(refseq)})
    fasta = tmp_path / "ref.fa"
    write_fasta(fasta, {region: refseq})
    test_file = tmp_path / "test.tsv"
    rows = [("m0", i, region, "+", 0.5, "a") for i in range(9)] + [
        ("m1", i, region, "+", 0.5, "a") for i in range(5)
    ]
    write_tsv(test_file, rows)
    return MethPrintExperiment.load_raw(
        chromsize=chromsize,
        test_file=test_file,
        fasta_file=fasta,
        mtase=["A", "CG"],
    )


def _two_region_exp(tmp_path):
    refseq = "AAAAAAAAAACG"
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {"chr1": len(refseq), "chr2": len(refseq)})
    fasta = tmp_path / "ref.fa"
    write_fasta(fasta, {"chr1": refseq, "chr2": refseq})
    test_file = tmp_path / "test.tsv"
    rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(9)] + [
        ("m1", i, "chr2", "+", 0.5, "a") for i in range(5)
    ]
    write_tsv(test_file, rows)
    return MethPrintExperiment.load_raw(
        chromsize=chromsize,
        test_file=test_file,
        fasta_file=fasta,
        mtase=["A", "CG"],
    )


def _legend_labels():
    return plt.gcf().axes[0].get_legend_handles_labels()[1]


class TestPlotQCECDF:
    def test_end_to_end_smoke(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        out_file = tmp_path / "dropout_ecdf.png"
        MethPlot().plot_qc_ecdf(
            fracs, "chr1", out_file=out_file, show=False
        )
        assert out_file.exists()
        exp.close()

    def test_which_filter_narrows_lines(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        out_file = tmp_path / "dropout_ecdf_which.png"
        MethPlot().plot_qc_ecdf(
            fracs, "chr1", which="test", out_file=out_file, show=False
        )
        assert out_file.exists()
        exp.close()

    def test_unknown_region_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError):
            MethPlot().plot_qc_ecdf(fracs, "bogus", show=False)
        exp.close()

    def test_unknown_which_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError):
            MethPlot().plot_qc_ecdf(
                fracs, "chr1", which="meth", show=False
            )
        exp.close()

    def test_multi_region_legend_shows_varying_fields(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc(channels=["A"])

        MethPlot().plot_qc_ecdf(fracs, ["chr1", "chr2"], show=False)
        assert _legend_labels() == ["chr1", "chr2"]
        assert plt.gcf().axes[0].get_title() == "test/A"
        plt.close("all")
        exp.close()

    def test_single_region_legend_unchanged_fields(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc(regions=["chr1"])

        MethPlot().plot_qc_ecdf(fracs, "chr1", show=False)
        assert _legend_labels() == ["A", "CG", "all"]
        assert plt.gcf().axes[0].get_title() == "chr1/test"
        plt.close("all")
        exp.close()

    def test_nan_left_out(self):
        fracs = {("r", "test", "A"): np.array([0.3, np.nan, 0.1])}
        MethPlot().plot_qc_ecdf(fracs, "r", show=False)
        line = plt.gcf().axes[0].lines[0]
        assert line.get_xdata().tolist() == [0.1, 0.3]
        assert line.get_ydata().tolist() == [50.0, 100.0]
        plt.close("all")

    def test_unknown_region_in_list_raises(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError):
            MethPlot().plot_qc_ecdf(
                fracs, ["chr1", "bogus"], show=False
            )
        exp.close()

    def test_empty_regions_raises(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError):
            MethPlot().plot_qc_ecdf(fracs, [], show=False)
        exp.close()

    def test_pooled_false_omits_all(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc(regions=["chr1"])

        MethPlot().plot_qc_ecdf(fracs, "chr1", pooled=False, show=False)
        assert _legend_labels() == ["A", "CG"]
        plt.close("all")
        exp.close()

    def test_pooled_false_single_channel_still_plots(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc(regions=["chr1"], channels=["A"])

        out_file = tmp_path / "single.png"
        MethPlot().plot_qc_ecdf(
            fracs, "chr1", pooled=False, out_file=out_file, show=False
        )
        assert out_file.exists()
        plt.close("all")
        exp.close()

    def test_split_by_channel_one_panel_per_channel(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc()

        MethPlot().plot_qc_ecdf(
            fracs, ["chr1", "chr2"], split_by="channel", show=False
        )
        visible = [ax for ax in plt.gcf().axes if ax.get_visible()]
        assert [ax.get_title() for ax in visible] == ["A", "CG", "all"]
        assert visible[0].get_legend_handles_labels()[1] == ["chr1", "chr2"]
        assert plt.gcf()._suptitle.get_text() == "test"
        plt.close("all")
        exp.close()

    def test_split_by_grid_hides_unused_panels(self, tmp_path):
        fracs = {
            (f"chr{i}", "test", "A"): np.array([0.1, 0.2])
            for i in range(5)
        }
        MethPlot().plot_qc_ecdf(
            fracs, [k[0] for k in fracs], split_by="region", show=False
        )
        axes = plt.gcf().axes
        assert len([ax for ax in axes if ax.get_visible()]) == 5
        assert len([ax for ax in axes if not ax.get_visible()]) == 3
        plt.close("all")

    def test_sharex_default_same_xlim(self):
        fracs = {
            ("r", "test", "A"): np.array([0.1, 0.2]),
            ("r", "meth", "A"): np.array([0.7, 0.9]),
        }
        MethPlot().plot_qc_ecdf(fracs, "r", split_by="source", show=False)
        axes = plt.gcf().axes
        assert axes[0].get_xlim() == axes[1].get_xlim()
        plt.close("all")

    def test_no_sharex_fits_each_panel(self):
        fracs = {
            ("r", "test", "A"): np.array([0.1, 0.2]),
            ("r", "meth", "A"): np.array([0.7, 0.9]),
        }
        MethPlot().plot_qc_ecdf(
            fracs, "r", split_by="source", sharex=False, show=False
        )
        (lo0, hi0), (lo1, hi1) = [ax.get_xlim() for ax in plt.gcf().axes]
        assert lo0 <= 0.1 and 0.2 <= hi0 < 0.7
        assert 0.2 < lo1 <= 0.7 and 0.9 <= hi1
        plt.close("all")

    def test_no_sharex_hidden_panels(self):
        fracs = {
            (f"chr{i}", "test", "A"): np.array([0.1 * i, 0.1 * i + 0.05])
            for i in range(5)
        }
        MethPlot().plot_qc_ecdf(
            fracs, [k[0] for k in fracs], split_by="region", sharex=False,
            show=False,
        )
        visible = [ax for ax in plt.gcf().axes if ax.get_visible()]
        assert len(visible) == 5
        assert len({ax.get_xlim() for ax in visible}) == 5
        plt.close("all")

    def test_more_than_10_lines_warns(self):
        fracs = {
            (f"chr{i}", "test", "A"): np.array([0.1, 0.2])
            for i in range(11)
        }
        with pytest.warns(UserWarning, match="colors repeat"):
            MethPlot().plot_qc_ecdf(
                fracs, [k[0] for k in fracs], show=False
            )
        plt.close("all")

    def test_10_lines_does_not_warn(self):
        fracs = {
            (f"chr{i}", "test", "A"): np.array([0.1, 0.2])
            for i in range(10)
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MethPlot().plot_qc_ecdf(
                fracs, [k[0] for k in fracs], show=False
            )
        plt.close("all")

    def test_split_by_region_many_regions_does_not_warn(self):
        fracs = {
            (f"chr{i}", "test", "A"): np.array([0.1, 0.2])
            for i in range(11)
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MethPlot().plot_qc_ecdf(
                fracs, [k[0] for k in fracs], split_by="region", show=False
            )
        plt.close("all")

    def test_invalid_split_by_raises(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError):
            MethPlot().plot_qc_ecdf(
                fracs, "chr1", split_by="bogus", show=False
            )
        exp.close()

    def test_curve_is_monotonic_and_bounded(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        frac = np.sort(fracs[("chr1", "test", "A")])
        n = len(frac)
        ecdf_pct = 100 * np.arange(1, n + 1) / n
        assert np.all(np.diff(ecdf_pct) >= 0)
        assert ecdf_pct.min() >= 0
        assert ecdf_pct.max() <= 100
        exp.close()

    def test_vlines_on_every_panel(self, tmp_path):
        exp = _two_region_exp(tmp_path)
        fracs = exp.mol_qc(channels=["A"])

        fig = MethPlot().plot_qc_ecdf(
            fracs, ["chr1", "chr2"], split_by="region", vlines=[0.1, 0.8],
            show=False,
        )
        for ax in fig.axes[:2]:
            assert _dashed_x(ax) == [0.1, 0.8]
        assert "" not in _legend_labels()
        exp.close()

    def test_vlines_number(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        fig = MethPlot().plot_qc_ecdf(
            fracs, "chr1", vlines=0.5, show=False
        )
        assert _dashed_x(fig.axes[0]) == [0.5]
        exp.close()

    @pytest.mark.parametrize("bad", [[1.5], [-0.1], [np.nan], {"a": 0.1}])
    def test_vlines_invalid_raises(self, tmp_path, bad):
        exp = _mol_qc_exp(tmp_path)
        fracs = exp.mol_qc()

        with pytest.raises(ValueError, match="vlines"):
            MethPlot().plot_qc_ecdf(
                fracs, "chr1", vlines=bad, show=False
            )
        exp.close()

    def test_api_passes_vlines(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)

        fig = catella.plot_qc_ecdf(
            exp, regions="chr1", vlines=[0.2], show=False
        )
        assert _dashed_x(fig.axes[0]) == [0.2]
        exp.close()

    def test_vlines_dict_per_panel(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc()
        fig = MethPlot().plot_qc_ecdf(
            values,
            "chr1",
            split_by="channel",
            vlines={"A": [0.1, 0.2], "CG": 0.5, "bogus": [0.9]},
            show=False,
        )
        got = {ax.get_title(): _dashed_x(ax) for ax in fig.axes}
        assert got["A"] == [0.1, 0.2]
        assert got["CG"] == [0.5]
        assert got["all"] == []
        exp.close()

    def test_vlines_dict_without_split_by_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc()
        with pytest.raises(ValueError, match="requires split_by"):
            MethPlot().plot_qc_ecdf(
                values, "chr1", vlines={"A": 0.1}, show=False
            )
        exp.close()

    def test_vlines_dict_out_of_range_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc()
        with pytest.raises(ValueError, match=r"vlines must be in \[0, 1\]"):
            MethPlot().plot_qc_ecdf(
                values,
                "chr1",
                split_by="channel",
                vlines={"A": 1.5},
                show=False,
            )
        exp.close()

    def test_api_passes_vlines_dict(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        fig = catella.plot_qc_ecdf(
            exp,
            regions="chr1",
            split_by="channel",
            vlines={"CG": [0.3]},
            show=False,
        )
        got = {ax.get_title(): _dashed_x(ax) for ax in fig.axes}
        assert got["CG"] == [0.3]
        assert got["A"] == []
        exp.close()

    def test_mad_lines_one_curve(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", metric="mean_score", which="test",
            vlines="mad", show=False,
        )
        _, _, lo, hi = _mad_range(_MAD_VALUES[("chr1", "test", "A")], 2.0, "")
        assert _dashed_x(fig.axes[0]) == pytest.approx([lo, hi])
        exp_color = fig.axes[0].get_lines()[0].get_color()
        assert {c for _, c in _dashed(fig.axes[0])} == {exp_color}

    def test_mad_lines_per_curve_in_curve_color(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", metric="mean_score", vlines="mad",
            show=False,
        )
        ax = fig.axes[0]
        curves = {
            line.get_label(): line.get_color()
            for line in ax.get_lines()
            if line.get_linestyle() != "--"
        }
        got = sorted(_dashed(ax))
        expected = []
        for src in ("test", "meth"):
            _, _, lo, hi = _mad_range(_MAD_VALUES[("chr1", src, "A")], 2.0, "")
            expected += [(lo, curves[src]), (hi, curves[src])]
        assert [c for _, c in got] == [c for _, c in sorted(expected)]
        assert [x for x, _ in got] == pytest.approx(
            [x for x, _ in sorted(expected)]
        )
        assert sorted(_legend_labels()) == ["meth", "test"]

    def test_mad_nmad_widens_range(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", metric="mean_score", which="test",
            vlines="mad", nmad=3.0, show=False,
        )
        _, _, lo, hi = _mad_range(_MAD_VALUES[("chr1", "test", "A")], 3.0, "")
        assert _dashed_x(fig.axes[0]) == pytest.approx([lo, hi])

    def test_mad_lines_split_unshared_x(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", metric="mean_score", split_by="source",
            sharex=False, vlines="mad", show=False,
        )
        for ax in fig.axes[:2]:
            assert len(_dashed_x(ax)) == 2

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"vlines": "mad"}, "metric"),
            ({"vlines": "md", "metric": "mean_score"}, "vlines"),
            ({"vlines": "mad", "metric": "mean_score", "nmad": 0}, "nmad"),
        ],
    )
    def test_mad_invalid_raises(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            MethPlot().plot_qc_ecdf(_MAD_VALUES, "chr1", show=False, **kwargs)

    def test_api_mad_with_subset_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        exp.filter_mols(dropout=(None, 1.0))
        with pytest.raises(ValueError, match="subset=None"):
            catella.plot_qc_ecdf(
                exp, regions="chr1", metric="mean_score", vlines="mad",
                subset="kept", show=False,
            )
        exp.close()

    def test_api_mad_matches_filter_mols(self, tmp_path):
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "A" * 10})
        test_file = tmp_path / "test.tsv"
        scores = _MAD_VALUES[("chr1", "test", "A")]
        write_tsv(
            test_file,
            [(f"m{i}", 0, "chr1", "+", s, "a") for i, s in enumerate(scores)],
        )
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta,
            mtase="A",
        )
        fig = catella.plot_qc_ecdf(
            exp, regions="chr1", metric="mean_score", vlines="mad",
            nmad=3.0, show=False,
        )
        exp.filter_mols(mean_score="mad", nmad=3.0)
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert _dashed_x(fig.axes[0]) == pytest.approx(
            [table.loc[0, "lo"], table.loc[0, "hi"]]
        )
        exp.close()

    def test_pct_line_one_curve(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", which="test", vlines="80%", show=False,
        )
        ax = fig.axes[0]
        assert _dashed_x(ax) == pytest.approx([0.38])
        assert {c for _, c in _dashed(ax)} == {ax.get_lines()[0].get_color()}
        v = _MAD_VALUES[("chr1", "test", "A")]
        assert np.mean(v <= 0.38) >= 0.8

    def test_pct_lines_per_curve_in_curve_color(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", vlines=(None, "80%"), show=False,
        )
        ax = fig.axes[0]
        curves = {
            line.get_label(): line.get_color()
            for line in ax.get_lines()
            if line.get_linestyle() != "--"
        }
        assert sorted(_dashed(ax)) == [
            (pytest.approx(0.38), curves["test"]),
            (pytest.approx(0.62), curves["meth"]),
        ]

    def test_pct_mixed_with_number(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", which="test", vlines=[0.2, "80%"],
            show=False,
        )
        ax = fig.axes[0]
        curve = ax.get_lines()[0].get_color()
        colors = {round(x, 6): c for x, c in _dashed(ax)}
        assert sorted(colors) == [0.2, 0.38]
        assert colors[0.38] == curve
        assert colors[0.2] != curve

    def test_none_in_number_sequence_skipped(self):
        fig = MethPlot().plot_qc_ecdf(
            _MAD_VALUES, "chr1", which="test", vlines=(None, 0.2),
            show=False,
        )
        assert _dashed_x(fig.axes[0]) == pytest.approx([0.2])

    @pytest.mark.parametrize(
        "vlines", ["x%", "95", "101%", ["mad"], ("mad", 0.1), [0.1, "a"]]
    )
    def test_pct_invalid_raises(self, vlines):
        with pytest.raises(ValueError, match="vlines"):
            MethPlot().plot_qc_ecdf(
                _MAD_VALUES, "chr1", vlines=vlines, show=False
            )

    def test_api_pct_with_subset_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        exp.filter_mols(dropout=(None, 1.0))
        with pytest.raises(ValueError, match="subset=None"):
            catella.plot_qc_ecdf(
                exp, regions="chr1", vlines=(None, "95%"), subset="kept",
                show=False,
            )
        exp.close()

    def test_api_pct_matches_filter_mols(self, tmp_path):
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "A" * 10})
        test_file = tmp_path / "test.tsv"
        scores = _MAD_VALUES[("chr1", "test", "A")]
        write_tsv(
            test_file,
            [(f"m{i}", 0, "chr1", "+", s, "a") for i, s in enumerate(scores)],
        )
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta,
            mtase="A",
        )
        fig = catella.plot_qc_ecdf(
            exp, regions="chr1", metric="mean_score",
            vlines=("10%", "80%"), show=False,
        )
        exp.filter_mols(mean_score=("10%", "80%"))
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert _dashed_x(fig.axes[0]) == pytest.approx(
            [table.loc[0, "lo"], table.loc[0, "hi"]]
        )
        exp.close()

    @pytest.mark.parametrize(
        ("metric", "xlabel"),
        [
            ("dropout", "Dropout rate"),
            ("mean_score", "Mean methylation score"),
        ],
    )
    def test_metric_sets_xlabel(self, tmp_path, metric, xlabel):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc(metric=metric)
        fig = MethPlot().plot_qc_ecdf(
            values, "chr1", metric=metric, show=False
        )
        assert fig.axes[0].get_xlabel() == xlabel
        exp.close()

    def test_metric_split_sets_supxlabel(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc(metric="mean_score")
        fig = MethPlot().plot_qc_ecdf(
            values,
            "chr1",
            metric="mean_score",
            split_by="channel",
            show=False,
        )
        assert fig.get_supxlabel() == "Mean methylation score"
        exp.close()

    def test_invalid_metric_raises(self, tmp_path):
        exp = _mol_qc_exp(tmp_path)
        values = exp.mol_qc()
        with pytest.raises(ValueError, match="metric"):
            MethPlot().plot_qc_ecdf(
                values, "chr1", metric="bogus", show=False
            )
        exp.close()

    @pytest.mark.parametrize("missing", ["skip", "zero"])
    def test_api_plots_mean_score(self, tmp_path, missing):
        exp = _mol_qc_exp(tmp_path)
        expected = exp.mol_qc(
            metric="mean_score", missing=missing, channels="A"
        )[("chr1", "test", "A")]
        fig = catella.plot_qc_ecdf(
            exp,
            regions="chr1",
            metric="mean_score",
            missing=missing,
            channels="A",
            show=False,
        )
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Mean methylation score"
        xs = ax.get_lines()[0].get_xdata()
        np.testing.assert_allclose(xs, np.sort(expected))
        exp.close()


def _dashed_x(ax):
    return sorted(
        float(line.get_xdata()[0])
        for line in ax.get_lines()
        if line.get_linestyle() == "--"
    )


def _dashed(ax):
    return [
        (float(line.get_xdata()[0]), line.get_color())
        for line in ax.get_lines()
        if line.get_linestyle() == "--"
    ]


_MAD_VALUES = {
    ("chr1", "test", "A"): np.array([0.30, 0.32, 0.34, 0.36, 0.38, 0.90]),
    ("chr1", "meth", "A"): np.array([0.50, 0.55, 0.60, 0.62, 0.70, 0.10]),
}


def _hm_ax(fig, title):
    return next(ax for ax in fig.axes if ax.get_title() == title)


def _prob_exp(tmp_path):
    exp = _two_region_exp(tmp_path)
    rng = np.random.default_rng(3)
    for r in exp.regions:
        nbp = exp.region_coords.loc[r, "nbp"]
        exp.analysis[r]["meth_prob"] = rng.uniform(0.1, 0.9, (1, nbp))
    return exp


def _coords(exp):
    table = exp.region_coords.copy()
    table["ref_start"] = [100, 500]
    table["ref_end"] = table["ref_start"] + table["nbp"]
    return table


class TestVlines:
    def test_data_sequence(self, methplot):
        values = np.random.default_rng(0).random((5, 10))
        fig = methplot.plot_meth_prob(values, vlines=[2, 7.5], show=False)
        assert _dashed_x(fig.axes[0]) == [2.0, 7.5]

    def test_data_number(self, methplot):
        values = np.random.default_rng(0).random((5, 10))
        fig = methplot.plot_meth_prob(values, vlines=3, show=False)
        assert _dashed_x(fig.axes[0]) == [3.0]

    def test_outside_skipped_keeps_xlim(self, methplot):
        values = np.random.default_rng(0).random((5, 10))
        with pytest.warns(UserWarning, match="outside"):
            fig = methplot.plot_meth_prob(values, vlines=[3, 20], show=False)
        assert _dashed_x(fig.axes[0]) == [3.0]
        assert fig.axes[0].get_xlim() == (0.0, 10.0)

    def test_dict_with_data_raises(self, methplot):
        values = np.random.default_rng(0).random((5, 10))
        with pytest.raises(ValueError, match="requires an experiment"):
            methplot.plot_meth_prob(values, vlines={"a": [1]}, show=False)

    def test_no_data_no_exp_raises(self, methplot):
        with pytest.raises(ValueError, match="provide an array"):
            methplot.plot_meth_prob(show=False)

    def test_non_finite_raises(self, methplot):
        values = np.random.default_rng(0).random((5, 10))
        with pytest.raises(ValueError, match="finite"):
            methplot.plot_meth_prob(values, vlines=[np.nan], show=False)

    def test_energy_data_sequence(self, methplot):
        values = np.random.default_rng(1).uniform(0.1, 0.9, (5, 10))
        fig = methplot.plot_meth_energy(values, vlines=[1, 6], show=False)
        assert _dashed_x(fig.axes[0]) == [1.0, 6.0]

    def test_sequence_on_every_region(self, methplot, tmp_path):
        exp = _prob_exp(tmp_path)
        fig = methplot.plot_meth_prob(
            exp=exp, regions=["chr1", "chr2"], data_name="meth_prob",
            vlines=[4], show=False,
        )
        assert _dashed_x(_hm_ax(fig, "chr1")) == [4.0]
        assert _dashed_x(_hm_ax(fig, "chr2")) == [4.0]
        exp.close()

    def test_dict_genomic(self, methplot, tmp_path):
        exp = _prob_exp(tmp_path)
        fig = methplot.plot_meth_prob(
            exp=exp, regions=["chr1", "chr2"], data_name="meth_prob",
            coords=_coords(exp), vlines={"chr1": [105], "chr2": [502, 512]},
            show=False,
        )
        assert _dashed_x(_hm_ax(fig, "chr1")) == [5.0]
        assert _dashed_x(_hm_ax(fig, "chr2")) == [2.0, 12.0]
        exp.close()

    def test_dict_missing_region_gets_none(self, methplot, tmp_path):
        exp = _prob_exp(tmp_path)
        fig = methplot.plot_meth_prob(
            exp=exp, regions=["chr1", "chr2"], data_name="meth_prob",
            vlines={"chr2": [1]}, show=False,
        )
        assert _dashed_x(_hm_ax(fig, "chr1")) == []
        assert _dashed_x(_hm_ax(fig, "chr2")) == [1.0]
        exp.close()

    def test_skipped_region_keeps_lines_aligned(self, tmp_path):
        exp = _prob_exp(tmp_path)
        exp.subsets["chr1"]["test_kept"] = [False]
        exp.subsets["chr2"]["test_kept"] = [True]
        with pytest.warns(UserWarning, match="skipped"):
            fig = catella.plot_meth(
                exp, regions=["chr1", "chr2"], data_name="meth_prob",
                subset="kept", vlines={"chr1": [2], "chr2": [9]},
                show=False,
            )
        assert _dashed_x(fig.axes[0]) == [9.0]
        exp.close()

    def test_api_energy_passes_vlines(self, tmp_path):
        exp = _prob_exp(tmp_path)
        fig = catella.plot_meth(
            exp, value="energy", regions="chr1", data_name="meth_prob",
            coords=_coords(exp), vlines=[110], show=False,
        )
        assert _dashed_x(fig.axes[0]) == [10.0]
        exp.close()
