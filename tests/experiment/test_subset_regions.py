# test_subset_regions.py

import catella
import numpy as np
import pandas as pd
import pytest
from catella.experiment.plot import MethPlot
from catella.experiment.preprocessing import MethPrintAnalysis

from tests._helpers.io import write_chromsize, write_fasta, write_tsv

SEQ = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT" * 8
REGIONS = ("chr1", "chr2", "chr3")
NMOL = 4


def _load(tmp_path):
    rng = np.random.default_rng(0)
    rows = [
        (f"{r}_m{m}", p, r, "+", round(float(rng.random()), 3), "a")
        for r in REGIONS
        for m in range(NMOL)
        for p in range(0, len(SEQ), 2)
    ]
    test_file = tmp_path / "test.tsv"
    write_tsv(test_file, rows)
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, dict.fromkeys(REGIONS, len(SEQ)))
    fasta_file = tmp_path / "ref.fa"
    write_fasta(fasta_file, dict.fromkeys(REGIONS, SEQ))
    return catella.load_raw(
        chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
    )


def _with_subsets(tmp_path, empty=("chr2",), missing=()):
    exp = _load(tmp_path)
    for r in REGIONS:
        if r in missing:
            continue
        keep = [r not in empty] * NMOL
        keep[0] = False
        exp.subsets[r]["test_kept"] = keep
    return exp


class TestSubsetRegions:
    def test_none_returns_regions(self, tmp_path):
        exp = _load(tmp_path)
        assert exp._subset_regions(["chr2", "chr1"], None) == ("chr2", "chr1")

    def test_missing_regions_listed_together(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=(), missing=("chr1", "chr3"))
        with pytest.raises(KeyError, match=r"\['chr1', 'chr3'\]"):
            exp._subset_regions(REGIONS, "kept")

    def test_empty_region_skipped_with_warning(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.warns(UserWarning, match=r"\['chr2'\]; skipped"):
            got = exp._subset_regions(REGIONS, "kept")
        assert got == ("chr1", "chr3")

    def test_every_region_empty_raises(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=REGIONS)
        with pytest.raises(ValueError, match="any of regions"):
            exp._subset_regions(REGIONS, "kept")

    def test_skip_empty_false_keeps_region(self, tmp_path):
        exp = _with_subsets(tmp_path)
        got = exp._subset_regions(REGIONS, "kept", skip_empty=False)
        assert got == REGIONS

    def test_control_only_subset_counts_as_present(self, tmp_path):
        exp = _load(tmp_path)
        for r in REGIONS:
            exp.subsets[r]["test_kept"] = [True] * NMOL
        del exp.subsets["chr3"]["test_kept"]
        with pytest.raises(KeyError, match=r"\['chr3'\]"):
            exp._subset_regions(REGIONS, "kept")


class TestUpfrontCheck:
    def test_smooth_writes_nothing_on_missing_subset(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=(), missing=("chr3",))
        with pytest.raises(KeyError, match="chr3"):
            MethPrintAnalysis().smooth(exp, lwin=5, subset="kept")
        assert "smoothed_params" not in exp.global_analysis
        assert all("test_smoothed" not in exp.analysis[r] for r in REGIONS)

    def test_model_prob_writes_nothing_on_missing_subset(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=(), missing=("chr2",))
        with pytest.raises(KeyError, match="chr2"):
            catella.compute_model_prob(exp, lnuc=30, subset="kept")
        assert len(exp.global_analysis) == 0

    def test_smooth_skips_empty_region(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.warns(UserWarning, match="skipped"):
            MethPrintAnalysis().smooth(exp, lwin=5, subset="kept")
        assert "test_smoothed" in exp.analysis["chr1"]
        assert "test_smoothed" not in exp.analysis["chr2"]
        assert "test_smoothed" in exp.analysis["chr3"]

    def test_model_prob_skips_empty_region(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.warns(UserWarning, match="skipped"):
            catella.compute_model_prob(exp, lnuc=30, subset="kept")
        assert "meth_prob" in exp.analysis["chr1"]
        assert "meth_prob" not in exp.analysis["chr2"]
        calib = exp.global_analysis["meth_prob_calib"]
        assert "chr2" not in set(calib["region"])

    def test_empirical_prob_reuses_smoothing_past_empty_first(
        self, tmp_path
    ):
        exp = _with_subsets(tmp_path, empty=("chr1",))
        with pytest.warns(UserWarning, match="skipped"):
            catella.compute_empirical_prob(exp, lnuc=5, subset="kept")
        cached = exp.analysis["chr2"]["test_smoothed"]
        with pytest.warns(UserWarning, match="skipped"):
            catella.compute_empirical_prob(exp, lnuc=5, subset="kept")
        assert exp.analysis["chr2"]["test_smoothed"] is cached
        assert "meth_prob" not in exp.analysis["chr1"]

    def test_qc_reports_empty_region(self, tmp_path):
        exp = _with_subsets(tmp_path)
        table = catella.qc(exp, subset="kept")
        empty = table[table["region"] == "chr2"]
        assert len(empty) > 0
        assert (empty["nmol_test"] == 0).all()
        chr1 = table[table["region"] == "chr1"]
        assert (chr1["nmol_test"] == NMOL - 1).all()

    def test_qc_missing_subset_raises(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=(), missing=("chr2",))
        with pytest.raises(KeyError, match="chr2"):
            catella.qc(exp, subset="kept")
        assert "qc" not in exp.global_analysis

    def test_sort_by_linkage_skips_empty_region(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.warns(UserWarning, match="skipped"):
            got = catella.sort_by_linkage(
                exp, which="test", subset="kept", fill_nan="mean"
            )
        assert set(got) == {"chr1", "chr3"}

    def test_energy_scale_skips_empty_region(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=("chr2", "chr3"))
        with pytest.warns(UserWarning, match="skipped"):
            catella.compute_empirical_prob(exp, lnuc=5, subset="kept")
        with pytest.warns(UserWarning, match="skipped"):
            scale = catella.estimate_energy_scale(exp, subset="kept")
        assert np.isfinite(scale)


class TestToDense:
    def test_missing_subset_raises(self, tmp_path):
        exp = _with_subsets(tmp_path, empty=(), missing=("chr2",))
        with pytest.raises(KeyError, match="subset 'kept' not found"):
            exp.to_dense("chr2", subset="kept")

    def test_empty_subset_raises(self, tmp_path):
        exp = _with_subsets(tmp_path)
        with pytest.raises(ValueError, match="no 'test' molecules kept"):
            exp.to_dense("chr2", subset="kept")


class TestPlot:
    def test_skipped_region_keeps_coords_aligned(self, tmp_path):
        exp = _with_subsets(tmp_path)
        coords = pd.DataFrame(
            {
                "ref_chrom": ["c1", "c2", "c3"],
                "ref_start": [100, 200, 300],
                "ref_end": [100 + len(SEQ), 200 + len(SEQ), 300 + len(SEQ)],
                "nbp": [len(SEQ)] * 3,
            },
            index=list(REGIONS),
        )
        plot = MethPlot()
        with pytest.warns(UserWarning, match="skipped"):
            sources = plot._meth_sources(
                None,
                exp=exp,
                regions=list(REGIONS),
                data_name=None,
                which="test",
                mols=None,
                subset="kept",
                link_mat=None,
            )
        assert [s["region"] for s in sources] == ["chr1", "chr3"]
        for s in sources:
            s["data"].close()
        with pytest.warns(UserWarning, match="skipped"):
            fig = plot.plot_meth_prob(
                exp=exp,
                regions=list(REGIONS),
                which="test",
                subset="kept",
                coords=coords,
                show=False,
            )
        assert fig is not None
