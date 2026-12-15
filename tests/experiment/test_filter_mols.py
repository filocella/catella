# test_filter_mols.py

import numpy as np
import pandas as pd
import pytest
from catella.experiment._filter import _mad_range, _pct_cut
from catella.experiment.methdata import MethPrintExperiment

from tests._helpers.io import write_chromsize, write_fasta, write_tsv


def _load(
    tmp_path,
    refseq,
    rows,
    *,
    mtase,
    region="chr1",
    wrap=False,
):
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {region: len(refseq)})
    fasta = tmp_path / "ref.fa"
    write_fasta(fasta, {region: refseq})
    test_file = tmp_path / "test.tsv"
    write_tsv(test_file, rows)
    return MethPrintExperiment.load_raw(
        chromsize=chromsize,
        test_file=test_file,
        fasta_file=fasta,
        mtase=mtase,
        wrap=wrap,
    )


class TestValidation:
    def test_missing_mtase_raises(self, tmp_path):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase=None
        )
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0))
        exp.close()

    def test_missing_refseq_raises(self, tmp_path):
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 2})
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, [("m0", 0, "chr1", "+", 0.5, "a")])
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, mtase="A"
        )
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0))
        exp.close()

    @pytest.mark.parametrize(
        "bad",
        [
            (None, 1.5),
            (-0.1, None),
            (0.5, 0.2),
            (0.1,),
            (0.1, 0.2, 0.3),
            0.5,
            ("a", None),
            (True, None),
            (np.nan, None),
        ],
    )
    def test_bad_dropout_raises(self, tmp_path, bad):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        with pytest.raises(ValueError, match="dropout"):
            exp.filter_mols(dropout=bad)
        exp.close()

    @pytest.mark.parametrize(
        "rng", [(None, None), (0.0, None), (None, 1.0), (0.2, 0.2)]
    )
    def test_valid_dropout_accepted(self, tmp_path, rng):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        exp.filter_mols(dropout=rng)
        assert "test_kept" in exp.subsets["chr1"]
        exp.close()

    def test_bad_unmapped_strand_raises(self, tmp_path):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), unmapped_strand="bogus")
        exp.close()

    def test_bad_method_raises(self, tmp_path):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), method="bogus")
        exp.close()

    def test_missing_channel_raises(self, tmp_path):
        exp = _load(
            tmp_path, "A", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), which="meth")
        exp.close()


class TestAContext:
    # refseq "AT": pos0=A, pos1=T.
    def test_strand_aware_coverage(self, tmp_path):
        rows = [
            ("plus_at_A", 0, "chr1", "+", 0.5, "a"),
            ("plus_at_T", 1, "chr1", "+", 0.5, "a"),
            ("minus_at_T", 1, "chr1", "-", 0.5, "a"),
            ("minus_at_A", 0, "chr1", "-", 0.5, "a"),
        ]
        with pytest.warns(UserWarning, match=r"dropped 2 molecule\(s\)"):
            exp = _load(tmp_path, "AT", rows, mtase="A")
        exp.filter_mols(which="test", dropout=(None, 0.2))
        mol_id = exp.raw["chr1"].test.mol_id
        kept = exp.subsets["chr1"]["test_kept"]
        keep = dict(zip(mol_id, kept))
        assert keep == {"plus_at_A": True, "minus_at_T": True}
        exp.close()


class TestDinucleotideContext:
    # refseq "CG": CG+ -> idx0 (the C); CG- -> idx1.
    def test_cg_strand_offset(self, tmp_path):
        rows = [
            ("plus_at_0", 0, "chr1", "+", 0.5, "m"),
            ("plus_at_1", 1, "chr1", "+", 0.5, "m"),
            ("minus_at_1", 1, "chr1", "-", 0.5, "m"),
            ("minus_at_0", 0, "chr1", "-", 0.5, "m"),
        ]
        with pytest.warns(UserWarning, match=r"dropped 2 molecule\(s\)"):
            exp = _load(tmp_path, "CG", rows, mtase="CG")
        exp.filter_mols(which="test", dropout=(None, 0.2))
        mol_id = exp.raw["chr1"].test.mol_id
        keep = dict(
            zip(mol_id, exp.subsets["chr1"]["test_kept"])
        )
        assert keep == {"plus_at_0": True, "minus_at_1": True}
        exp.close()

    # refseq "GC": GC+ -> idx1 (the C); GC- -> idx0.
    def test_gc_strand_offset(self, tmp_path):
        rows = [
            ("plus_at_1", 1, "chr1", "+", 0.5, "m"),
            ("plus_at_0", 0, "chr1", "+", 0.5, "m"),
            ("minus_at_0", 0, "chr1", "-", 0.5, "m"),
            ("minus_at_1", 1, "chr1", "-", 0.5, "m"),
        ]
        with pytest.warns(UserWarning, match=r"dropped 2 molecule\(s\)"):
            exp = _load(tmp_path, "GC", rows, mtase="GC")
        exp.filter_mols(which="test", dropout=(None, 0.2))
        mol_id = exp.raw["chr1"].test.mol_id
        keep = dict(
            zip(mol_id, exp.subsets["chr1"]["test_kept"])
        )
        assert keep == {"plus_at_1": True, "minus_at_0": True}
        exp.close()


class TestMultiLabel:
    # refseq "AGCGA": GC match at (1,2), CG match at (2,3), sharing idx2.
    def test_gcg_shared_measurement_counts_for_both_labels(self, tmp_path):
        exp = _load(
            tmp_path,
            "AGCGA",
            [("m0", 2, "chr1", "+", 0.5, "m")],
            mtase=["CG", "GC"],
        )
        exp.filter_mols(which="test", dropout=(None, 0.2), method="separate")
        keep = exp.subsets["chr1"]["test_kept"].tolist()
        assert keep == [True]
        exp.close()

    def test_separate_requires_every_label(self, tmp_path):
        # 10 A-sites (idx0-9), 1 CG-site (idx10='C' of "CG" at end).
        refseq = "AAAAAAAAAACG"
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(9)]
        exp = _load(tmp_path, refseq, rows, mtase=["A", "CG"])
        exp.filter_mols(which="test", dropout=(None, 0.2), method="separate")
        keep = exp.subsets["chr1"]["test_kept"].tolist()
        # A: 9/10 covered (dropout 0.1, passes). CG: 0/1 covered
        # (dropout 1.0, fails) -> overall False under "separate".
        assert keep == [False]
        exp.close()

    def test_aggregate_pools_across_labels(self, tmp_path):
        refseq = "AAAAAAAAAACG"
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(9)]
        exp = _load(tmp_path, refseq, rows, mtase=["A", "CG"])
        exp.filter_mols(which="test", dropout=(None, 0.2), method="aggregate")
        keep = exp.subsets["chr1"]["test_kept"].tolist()
        # pooled: covered=9, total=11 -> dropout_frac = 2/11 = 0.182 <= 0.2
        assert keep == [True]
        exp.close()

    def test_aggregate_is_not_a_plain_mean(self, tmp_path):
        # A label has many more sites than CG, so aggregate should be
        # dominated by A's coverage, not a 50/50 average of the two
        # labels' fractions.
        refseq = "AAAAAAAAAACG"  # 10 A-sites, 1 CG-site
        # Cover ALL 10 A-sites but 0/1 CG-sites.
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(10)]
        exp = _load(tmp_path, refseq, rows, mtase=["A", "CG"])
        exp.filter_mols(which="test", dropout=(None, 0.2), method="aggregate")
        keep = exp.subsets["chr1"]["test_kept"].tolist()
        # plain mean of fractions: (0 + 1.0)/2 = 0.5 -> would fail 0.2.
        # pooled: covered=10, total=11 -> dropout_frac=1/11=0.0909 <= 0.2
        assert keep == [True]
        exp.close()


class TestThresholdRange:
    # refseq "N" + "A"*8: pos0='N' is not methylatable; pos1-8 are the
    # 8 A-sites used to vary each molecule's dropout fraction. 8 sites
    # (a power of two) keeps dropout fractions exact in binary floating
    # point.
    def _make(self, tmp_path):
        refseq = "N" + "A" * 8
        rows = (
            [("mol_mid", i, "chr1", "+", 0.5, "a") for i in range(5)]
            + [("mol_high", i, "chr1", "+", 0.5, "a") for i in range(8)]
            + [("mol_full", i, "chr1", "+", 0.5, "a") for i in range(9)]
        )
        return _load(tmp_path, refseq, rows, mtase="A")

    def test_mol_qc_subset(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.2))
        full = exp.mol_qc()[("chr1", "test", "A")]
        got = exp.mol_qc(subset="kept")[("chr1", "test", "A")]
        keep = exp.subsets["chr1"]["test_kept"]
        assert len(got) == keep.sum() == 2
        np.testing.assert_array_equal(got, full[keep])
        exp.close()

    def test_mol_qc_missing_subset_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(KeyError, match="subset 'kept' not found"):
            exp.mol_qc(subset="kept")
        exp.close()

    def test_range_keeps_only_middle_dropout(self, tmp_path):
        exp = self._make(tmp_path)
        # dropout fractions: mol_mid=0.5, mol_high=0.125, mol_full=0.0
        exp.filter_mols(which="test", dropout=(0.2, 0.8))
        mol_id = exp.raw["chr1"].test.mol_id
        keep = dict(
            zip(mol_id, exp.subsets["chr1"]["test_kept"])
        )
        assert keep["mol_mid"] == True
        assert keep["mol_high"] == False
        assert keep["mol_full"] == False
        exp.close()

    def test_range_bounds_are_inclusive(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(which="test", dropout=(0.125, 0.5))
        mol_id = exp.raw["chr1"].test.mol_id
        keep = dict(
            zip(mol_id, exp.subsets["chr1"]["test_kept"])
        )
        assert keep["mol_mid"] == True
        assert keep["mol_high"] == True
        assert keep["mol_full"] == False
        exp.close()


class TestUnmappedStrand:
    # refseq "AT": A+ mask=idx0, A- mask=idx1. molecule on '.' strand
    # with signal at idx1 (a T).
    @pytest.mark.parametrize(
        "mode,expected",
        [
            ("union", False),  # union total=2, covered=1 -> 0.5 > 0.2
            ("drop", False),  # covered forced 0 -> 1.0 > 0.2
            ("+", False),  # + mask doesn't include idx1 -> 1.0 > 0.2
            ("-", True),  # - mask includes idx1 -> 0.0 <= 0.2
        ],
    )
    def test_modes(self, tmp_path, mode, expected):
        exp = _load(
            tmp_path, "AT", [("m0", 1, "chr1", ".", 0.5, "a")], mtase="A"
        )
        exp.filter_mols(
            which="test", dropout=(None, 0.2), unmapped_strand=mode
        )
        keep = exp.subsets["chr1"]["test_kept"].tolist()
        assert keep == [expected]
        exp.close()


class TestRecordedStrand:
    # refseq "AT": A+ mask=idx0, A- mask=idx1. molecule recorded on
    # '+' strand with signal only at idx1 (a T, valid on '-').
    def test_call_off_its_strand_dropped(self, tmp_path):
        with pytest.raises(ValueError, match="has a kept call"):
            _load(
                tmp_path, "AT", [("m0", 1, "chr1", "+", 0.5, "a")], mtase="A"
            )


# refseq "AATT": '+' sites idx0-1, '-' sites idx2-3
_BOTH_ROWS = (
    ("b0", 0, "chr1", "+", 0.5, "a"),
    ("b0", 3, "chr1", "-", 0.5, "a"),
    ("p0", 0, "chr1", "+", 0.5, "a"),
    ("p0", 1, "chr1", "+", 0.5, "a"),
)


class TestBothStrands:
    def test_both_strand_molecule_reads_both_strands(self, tmp_path):
        exp = _load(tmp_path, "AATT", _BOTH_ROWS, mtase="A")
        fracs = exp.mol_qc(unmapped_strand="drop")
        assert fracs[("chr1", "test", "A")] == pytest.approx([0.5, 0.0])
        exp.close()


class TestWhichAndSubsetName:
    def test_which_none_covers_all_present_channels(self, tmp_path):
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 2})
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "AT"})
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, [("m0", 0, "chr1", "+", 0.5, "a")])
        meth_file = tmp_path / "meth.tsv"
        write_tsv(meth_file, [("m0", 0, "chr1", "+", 0.9, "a")])

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            meth_file=meth_file,
            fasta_file=fasta,
            mtase="A",
        )
        exp.filter_mols(which=None, dropout=(None, 0.2))
        assert "test_kept" in exp.subsets["chr1"]
        assert "meth_kept" in exp.subsets["chr1"]
        assert "unmeth_kept" not in exp.subsets["chr1"]
        exp.close()

    def test_custom_subset(self, tmp_path):
        exp = _load(
            tmp_path, "AT", [("m0", 0, "chr1", "+", 0.5, "a")], mtase="A"
        )
        exp.filter_mols(which="test", dropout=(None, 0.2), subset="qc")
        assert "test_qc" in exp.subsets["chr1"]
        assert "test_kept" not in exp.subsets["chr1"]
        exp.close()


class TestSaveLoadRoundTrip:
    def test_subset_survives_save_and_load(self, tmp_path):
        # Regression test: the subset's 'keep' column must round-trip
        # through save()/load() with correct bool semantics. A bool
        # column stored via h5_utils comes back as literal "True"/
        # "False" text (not bool), and casting that text to bool makes
        # every entry truthy -- silently turning the subset into a
        # no-op. filter_mols stores 'keep' as int specifically to
        # avoid this.
        rows = [
            ("full", 0, "chr1", "+", 0.5, "a"),
            ("full", 1, "chr1", "+", 0.5, "a"),
            ("partial", 0, "chr1", "+", 0.5, "a"),
        ]
        exp = _load(tmp_path, "AAT", rows, mtase="A")
        exp.filter_mols(which="test", dropout=(None, 0.2))
        before = exp.subsets["chr1"]["test_kept"].tolist()

        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()

        exp2 = MethPrintExperiment.load(exp_file)
        after = exp2.subsets["chr1"]["test_kept"].tolist()
        assert [bool(v) for v in after] == [bool(v) for v in before]
        assert [bool(v) for v in after] == [True, False]

        dense = exp2.to_dense(
            "chr1", which="test", as_h5array=False, subset="kept"
        )
        assert not np.isnan(dense.loc[0]).all()
        assert np.isnan(dense.loc[1]).all()
        exp2.close()


class TestChannelSubset:
    # refseq "AGCG": A-site at idx0; CG match at (2,3), C at idx2.
    # m0 covers only the A-site.
    def _make(self, tmp_path):
        return _load(
            tmp_path,
            "AGCG",
            [("m0", 0, "chr1", "+", 0.5, "a")],
            mtase=["A", "CG"],
        )

    def test_unassayed_channel_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), channels=["GC"])
        exp.close()

    def test_unknown_channel_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), channels=["bogus"])
        exp.close()

    def test_subset_narrows_evaluated_channels(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.0), subset="full")
        assert exp.subsets["chr1"]["test_full"].tolist() == [False]
        exp.filter_mols(channels=["A"], dropout=(None, 0.0), subset="a_only")
        assert exp.subsets["chr1"]["test_a_only"].tolist() == [True]
        exp.close()

    def test_default_none_is_one_channel_per_mtase(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(
            channels=["A", "CG"], dropout=(None, 0.0), subset="explicit"
        )
        exp.filter_mols(dropout=(None, 0.0), subset="implicit")
        explicit = exp.subsets["chr1"]["test_explicit"].tolist()
        implicit = exp.subsets["chr1"]["test_implicit"].tolist()
        assert explicit == implicit == [False]
        exp.close()


class TestRegionsSubset:
    # chr1 refseq "AAAA" (4 A-sites, fully covered by m0); chr2 has no
    # refseq at all, so touching it raises -- proves a restricted
    # `regions` never evaluates the excluded region.
    def _make(self, tmp_path):
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(4)] + [
            ("m0", 0, "chr2", "+", 0.5, "a")
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4, "chr2": 4})
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "AAAA"})
        return MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta,
            mtase="A",
        )

    def test_unknown_region_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0), regions=["bogus"])
        exp.close()

    def test_str_region(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0), regions="chr1")
        assert "test_kept" in exp.subsets["chr1"]
        assert "test_kept" not in exp.subsets["chr2"]
        fractions = exp.mol_qc(regions="chr1")
        assert {key[0] for key in fractions} == {"chr1"}
        exp.close()

    def test_empty_regions_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match="must not be empty"):
            exp.filter_mols(dropout=(0.0, 1.0), regions=[])
        exp.close()

    def test_duplicate_regions_once(self, tmp_path):
        exp = self._make(tmp_path)
        fractions = exp.mol_qc(regions=["chr1", "chr1"])
        assert list(fractions) == [("chr1", "test", "A")]
        exp.close()

    def test_qc_str_region(self, tmp_path):
        exp = self._make(tmp_path)
        table = exp.qc(regions="chr1")
        assert set(table["region"]) == {"chr1"}
        exp.close()

    def test_default_none_touches_every_region_and_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.filter_mols(dropout=(0.0, 1.0))
        exp.close()

    def test_filter_mols_restricts_to_given_regions(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(regions=["chr1"], dropout=(None, 0.0))
        assert "test_kept" in exp.subsets["chr1"]
        assert "test_kept" not in exp.subsets["chr2"]
        exp.close()

    def test_mol_qc_restricts_to_given_regions(self, tmp_path):
        exp = self._make(tmp_path)
        fractions = exp.mol_qc(regions=["chr1"])
        assert {key[0] for key in fractions} == {"chr1"}
        exp.close()


class TestDropOthers:
    def _make(self, tmp_path):
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(4)] + [
            (f"m{m}", 0, "chr2", "+", 0.5, "a") for m in (1, 2)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        unmeth_file = tmp_path / "unmeth.tsv"
        unmeth_rows = [
            ("u0", 0, "chr1", "+", 0.1, "a"),
            ("u1", 0, "chr2", "+", 0.1, "a"),
        ]
        write_tsv(unmeth_file, unmeth_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4, "chr2": 4})
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "AAAA"})
        return MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            unmeth_file=unmeth_file,
            fasta_file=fasta,
            mtase="A",
        )

    def test_unselected_region_all_dropped(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0), regions=["chr1"], drop_others=True)
        assert exp.subsets["chr2"]["test_kept"].tolist() == [False, False]
        assert exp.subsets["chr2"]["unmeth_kept"].tolist() == [False]
        exp.close()

    def test_selected_region_unchanged(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0), regions=["chr1"])
        plain = {k: v.copy() for k, v in exp.subsets["chr1"].items()}
        exp.filter_mols(dropout=(0.0, 1.0), regions=["chr1"], drop_others=True)
        assert set(exp.subsets["chr1"]) == set(plain)
        for key, value in plain.items():
            np.testing.assert_array_equal(exp.subsets["chr1"][key], value)
        exp.close()

    def test_stale_subset_overwritten(self, tmp_path):
        exp = self._make(tmp_path)
        exp.subsets["chr2"]["test_kept"] = [True, True]
        exp.filter_mols(dropout=(0.0, 1.0), regions=["chr1"], drop_others=True)
        assert not exp.subsets["chr2"]["test_kept"].any()
        exp.close()

    def test_which_respected(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(
            dropout=(0.0, 1.0),
            regions=["chr1"],
            which="test",
            drop_others=True,
        )
        assert "test_kept" in exp.subsets["chr2"]
        assert "unmeth_kept" not in exp.subsets["chr2"]
        exp.close()

    def test_absent_source_skipped(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(
            dropout=(0.0, 1.0),
            regions=["chr1"],
            which="test",
            drop_others=True,
        )
        exp.filter_mols(
            dropout=(0.0, 1.0),
            regions=["chr1"],
            which="unmeth",
            subset="u",
            drop_others=True,
        )
        assert set(exp.subsets["chr2"]) == {"test_kept", "unmeth_u"}
        exp.close()

    def test_region_then_skipped_downstream(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0), regions=["chr1"], drop_others=True)
        with pytest.warns(UserWarning, match=r"\['chr2'\]; skipped"):
            assert exp._subset_regions(exp.regions, "kept") == ("chr1",)
        exp.close()

    def test_without_regions_warns_and_does_nothing_extra(self, tmp_path):
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(4)]
        exp = _load(tmp_path, "AAAA", rows, mtase="A")
        exp.filter_mols(dropout=(None, 0.5))
        with pytest.warns(UserWarning, match="no effect without regions"):
            exp.filter_mols(dropout=(None, 0.5), subset="b", drop_others=True)
        np.testing.assert_array_equal(
            exp.subsets["chr1"]["test_b"], exp.subsets["chr1"]["test_kept"]
        )
        assert exp.subsets["chr1"]["test_b"].all()
        exp.close()


class TestMolQC:
    # refseq "AAAAAAAAAACG": 10 A-sites (idx0-9), 1 CG-site (idx10=C).
    # m0 covers 9/10 A-sites (idx0-8) and 0/1 CG-site; m1 covers none.
    def _make(self, tmp_path):
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(9)]
        return _load(tmp_path, "AAAAAAAAAACG", rows, mtase=["A", "CG"])

    def test_keys_and_values(self, tmp_path):
        exp = self._make(tmp_path)
        fracs = exp.mol_qc()
        assert set(fracs) == {
            ("chr1", "test", "A"),
            ("chr1", "test", "CG"),
            ("chr1", "test", "all"),
        }
        assert fracs[("chr1", "test", "A")] == pytest.approx([0.1])
        assert fracs[("chr1", "test", "CG")] == pytest.approx([1.0])
        assert fracs[("chr1", "test", "all")] == pytest.approx(
            [1.0 - 9 / 11]
        )
        exp.close()

    def test_channel_subset_no_all_key(self, tmp_path):
        exp = self._make(tmp_path)
        fracs = exp.mol_qc(channels=["A"])
        assert set(fracs) == {("chr1", "test", "A")}
        exp.close()

    def test_unassayed_channel_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.mol_qc(channels=["GC"])
        exp.close()

    def test_both_c_mtases_default_unmerged(self, tmp_path):
        # "AGCAACGAGCG", + strand: A at 0,3,4,7; GCH at 2; HCG at 5;
        # GCG at 9. m0 covers 0, 2, 9.
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 2, "chr1", "+", 0.5, "m"),
            ("m0", 9, "chr1", "+", 0.5, "m"),
        ]
        exp = _load(
            tmp_path, "AGCAACGAGCG", rows, mtase=["A", "CG", "GC"]
        )
        fracs = exp.mol_qc()
        assert {key[2] for key in fracs} == {
            "A", "GCH", "HCG", "GCG", "all"
        }
        assert fracs[("chr1", "test", "A")] == pytest.approx([0.75])
        assert fracs[("chr1", "test", "GCH")] == pytest.approx([0.0])
        assert fracs[("chr1", "test", "HCG")] == pytest.approx([1.0])
        assert fracs[("chr1", "test", "GCG")] == pytest.approx([0.0])
        assert fracs[("chr1", "test", "all")] == pytest.approx(
            [1.0 - 3 / 7]
        )
        exp.close()

    def test_no_mtase_raises(self, tmp_path):
        exp = _load(
            tmp_path, "AAAA", [("m0", 0, "chr1", "+", 0.5, "a")], mtase=None
        )
        with pytest.raises(ValueError):
            exp.mol_qc()
        exp.close()

    def test_missing_source_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.mol_qc(which="meth")
        exp.close()


class TestMolQCMeanScore:
    def _make(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.2, "a"),
            ("m0", 1, "chr1", "+", 0.4, "a"),
            ("m0", 2, "chr1", "+", 0.6, "a"),
            ("m0", 3, "chr1", "+", 0.8, "a"),
            ("m0", 10, "chr1", "+", 1.0, "m"),
            ("m1", 5, "chr1", "+", 0.0, "a"),
        ]
        return _load(tmp_path, "AAAAAAAAAACG", rows, mtase=["A", "CG"])

    def _get(self, exp, **kwargs):
        got = exp.mol_qc(metric="mean_score", **kwargs)
        mol_id = list(exp.raw["chr1"].test.mol_id)
        order = [mol_id.index("m0"), mol_id.index("m1")]
        return {key[2]: np.asarray(val)[order] for key, val in got.items()}

    def test_skip_averages_called_sites(self, tmp_path):
        exp = self._make(tmp_path)
        got = self._get(exp)
        np.testing.assert_allclose(got["A"], [0.5, 0.0])
        np.testing.assert_allclose(got["CG"], [1.0, np.nan])
        np.testing.assert_allclose(got["all"], [0.6, 0.0])
        exp.close()

    def test_zero_averages_all_sites(self, tmp_path):
        exp = self._make(tmp_path)
        got = self._get(exp, missing="zero")
        np.testing.assert_allclose(got["A"], [0.2, 0.0])
        np.testing.assert_allclose(got["CG"], [1.0, 0.0])
        np.testing.assert_allclose(got["all"], [3.0 / 11, 0.0])
        exp.close()

    def test_default_metric_is_dropout(self, tmp_path):
        exp = self._make(tmp_path)
        a = exp.mol_qc()
        b = exp.mol_qc(metric="dropout", missing="zero")
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        exp.close()

    def test_subset_restricts_molecules(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.8))
        keep = exp.subsets["chr1"]["test_kept"]
        full = exp.mol_qc(metric="mean_score")
        got = exp.mol_qc(metric="mean_score", subset="kept")
        for key in full:
            np.testing.assert_array_equal(got[key], full[key][keep])
        assert keep.sum() == 1
        exp.close()

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [({"metric": "bogus"}, "metric"), ({"missing": "bogus"}, "missing")],
    )
    def test_invalid_option_raises(self, tmp_path, kwargs, match):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match=match):
            exp.mol_qc(**kwargs)
        exp.close()


class TestFilterMeanScore:
    def _keep(self, tmp_path, **kwargs):
        exp = TestMolQCMeanScore()._make(tmp_path)
        exp.filter_mols(**kwargs)
        mol_id = list(exp.raw["chr1"].test.mol_id)
        keep = exp.subsets["chr1"]["test_kept"]
        got = [bool(keep[mol_id.index(m)]) for m in ("m0", "m1")]
        exp.close()
        return got

    def test_no_range_raises(self, tmp_path):
        exp = TestMolQCMeanScore()._make(tmp_path)
        with pytest.raises(ValueError, match="at least one of"):
            exp.filter_mols()
        exp.close()

    def test_lower_bound_separate(self, tmp_path):
        assert self._keep(tmp_path, mean_score=(0.3, None)) == [True, False]

    def test_upper_bound_separate_skips_nan_channel(self, tmp_path):
        assert self._keep(tmp_path, mean_score=(None, 0.7)) == [False, True]

    def test_upper_bound_aggregate(self, tmp_path):
        got = self._keep(tmp_path, mean_score=(None, 0.7), method="aggregate")
        assert got == [True, True]

    def test_zero_missing(self, tmp_path):
        got = self._keep(
            tmp_path,
            mean_score=(0.1, None),
            missing="zero",
            method="aggregate",
        )
        assert got == [True, False]

    @pytest.mark.parametrize(
        ("dropout", "mean_score", "expected"),
        [
            ((None, 0.95), (None, 0.5), [False, True]),
            ((None, 0.6), (None, 0.7), [True, False]),
        ],
    )
    def test_both_ranges_must_pass(
        self, tmp_path, dropout, mean_score, expected
    ):
        got = self._keep(
            tmp_path,
            dropout=dropout,
            mean_score=mean_score,
            method="aggregate",
        )
        assert got == expected

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"mean_score": (0.5, 0.2)}, "mean_score"),
            ({"mean_score": (None, 1.5)}, "mean_score"),
            ({"mean_score": (0.1, None), "missing": "bogus"}, "missing"),
        ],
    )
    def test_invalid_raises(self, tmp_path, kwargs, match):
        exp = TestMolQCMeanScore()._make(tmp_path)
        with pytest.raises(ValueError, match=match):
            exp.filter_mols(**kwargs)
        exp.close()


_A_SCORES = [0.30, 0.32, 0.34, 0.36, 0.38, 0.90]
_CG_SCORES = [0.10, 0.50, 0.30, 0.62, 0.20, 0.35]


class TestFilterMad:
    def _make(self, tmp_path, cg=False):
        rows = []
        for i, score in enumerate(_A_SCORES):
            rows.append((f"m{i}", 0, "chr1", "+", score, "a"))
            if cg:
                rows.append((f"m{i}", 10, "chr1", "+", _CG_SCORES[i], "m"))
        mtase = ["A", "CG"] if cg else "A"
        return _load(tmp_path, "AAAAAAAAAACG", rows, mtase=mtase)

    def _keep(self, exp, subset="kept"):
        mol_id = list(exp.raw["chr1"].test.mol_id)
        keep = exp.subsets["chr1"][f"test_{subset}"]
        return [bool(keep[mol_id.index(f"m{i}")]) for i in range(6)]

    def test_drops_outlier(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad")
        assert self._keep(exp) == [True] * 5 + [False]
        exp.close()

    def test_array_range_still_accepted(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score=np.array([0.0, 0.5]))
        assert self._keep(exp) == [True] * 5 + [False]
        exp.close()

    def test_large_nmad_keeps_all(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad", nmad=20.0)
        assert self._keep(exp) == [True] * 6
        exp.close()

    def test_separate_uses_range_per_channel(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        vals = exp.mol_qc(metric="mean_score")
        expected = np.ones(6, dtype=bool)
        for ch in ("A", "CG"):
            v = vals[("chr1", "test", ch)]
            _, _, lo, hi = _mad_range(v, 2.0, ch)
            expected &= (v >= lo) & (v <= hi)
        exp.filter_mols(mean_score="mad")
        got = exp.subsets["chr1"]["test_kept"]
        np.testing.assert_array_equal(got, expected)
        assert not expected.all()
        exp.close()

    def test_aggregate_uses_pooled_range(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        v = exp.mol_qc(metric="mean_score")[("chr1", "test", "all")]
        _, _, lo, hi = _mad_range(v, 2.0, "all")
        exp.filter_mols(mean_score="mad", method="aggregate")
        got = exp.subsets["chr1"]["test_kept"]
        np.testing.assert_array_equal(got, (v >= lo) & (v <= hi))
        exp.close()

    def test_one_channel_methods_agree(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad", subset="sep")
        exp.filter_mols(mean_score="mad", method="aggregate", subset="agg")
        assert self._keep(exp, "sep") == self._keep(exp, "agg")
        exp.close()

    def test_combines_with_dropout(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        exp.filter_mols(mean_score="mad", subset="mad")
        exp.filter_mols(dropout=(None, 0.85), subset="drop")
        exp.filter_mols(mean_score="mad", dropout=(None, 0.85))
        expected = [
            a and b
            for a, b in zip(self._keep(exp, "mad"), self._keep(exp, "drop"))
        ]
        assert self._keep(exp) == expected
        exp.close()

    @pytest.mark.parametrize("value", ["md", "MAD", "ab"])
    def test_invalid_str_raises(self, tmp_path, value):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match='pair or "mad"'):
            exp.filter_mols(mean_score=value)
        exp.close()

    @pytest.mark.parametrize("nmad", [0, -1.0, np.inf, np.nan, True, "2"])
    def test_invalid_nmad_raises(self, tmp_path, nmad):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match="nmad"):
            exp.filter_mols(mean_score="mad", nmad=nmad)
        exp.close()

    def test_stores_mad_row(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad")
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert list(table.columns) == [
            "metric", "channel", "rule", "median", "mad", "nmad", "lo",
            "hi", "n", "kept",
        ]
        assert table[["metric", "channel", "rule"]].values.tolist() == [
            ["mean_score", "A", "mad"]
        ]
        med, mad, lo, hi = _mad_range(np.array(_A_SCORES), 2.0, "g")
        got = table.loc[0, ["median", "mad", "nmad", "lo", "hi", "n", "kept"]]
        np.testing.assert_allclose(
            got.to_numpy(dtype=float), [med, mad, 2.0, lo, hi, 6, 5 / 6]
        )
        exp.close()

    def test_stores_fixed_rows(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.85), mean_score=(0.1, 0.5))
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table[["metric", "rule"]].values.tolist() == [
            ["dropout", ",0.85"], ["mean_score", "0.1,0.5"]
        ]
        np.testing.assert_array_equal(table["lo"], [-np.inf, 0.1])
        np.testing.assert_array_equal(table["hi"], [0.85, 0.5])
        assert table[["median", "mad", "nmad"]].isna().all().all()
        exp.close()

    @pytest.mark.parametrize(
        ("method", "channels"),
        [("separate", ["A", "CG", "A", "CG"]),
         ("aggregate", ["all", "all"])],
    )
    def test_table_rows_per_metric_and_channel(
        self, tmp_path, method, channels
    ):
        exp = self._make(tmp_path, cg=True)
        exp.filter_mols(
            dropout=(None, 0.85), mean_score="mad", method=method
        )
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table["channel"].tolist() == channels
        half = len(channels) // 2
        assert table["metric"].tolist() == (
            ["dropout"] * half + ["mean_score"] * half
        )
        exp.close()

    def test_n_and_kept_match_mol_qc(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        exp.filter_mols(mean_score=(0.25, 0.6))
        table = exp.analysis["chr1"]["test_kept_filter"]
        vals = exp.mol_qc(metric="mean_score")
        for ch, row in zip(table["channel"], table.itertuples()):
            v = vals[("chr1", "test", ch)]
            v = v[np.isfinite(v)]
            assert row.n == v.size
            assert row.kept == pytest.approx(
                np.mean((v >= 0.25) & (v <= 0.6))
            )
        exp.close()

    def test_one_channel_aggregate_uses_channel_name(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad", method="aggregate")
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table["channel"].tolist() == ["A"]
        exp.close()

    def test_key_follows_subset(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad", subset="strict")
        assert "test_strict_filter" in exp.analysis["chr1"]
        assert "test_kept_filter" not in exp.analysis["chr1"]
        exp.close()

    def test_same_subset_replaces_table(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.85), mean_score="mad")
        exp.filter_mols(dropout=(None, 0.5))
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table[["metric", "rule"]].values.tolist() == [
            ["dropout", ",0.5"]
        ]
        exp.close()

    def test_other_subset_keeps_table(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score="mad")
        exp.filter_mols(mean_score=(0.1, None), subset="other")
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table["rule"].tolist() == ["mad"]
        assert "test_other_filter" in exp.analysis["chr1"]
        exp.close()

    @pytest.mark.filterwarnings("ignore:MAD is 0")
    def test_per_source_calls_keep_other_tables(self, tmp_path):
        exp = TestDropOthers()._make(tmp_path)
        exp.filter_mols(which="test", mean_score="mad", regions="chr1")
        exp.filter_mols(
            which="unmeth", mean_score=(None, 1.0), regions="chr1"
        )
        analysis = exp.analysis["chr1"]
        assert analysis["test_kept_filter"]["rule"].tolist() == ["mad"]
        assert analysis["unmeth_kept_filter"]["rule"].tolist() == [",1"]
        exp.close()

    def test_drop_others_deletes_table(self, tmp_path):
        exp = TestDropOthers()._make(tmp_path)
        exp.analysis["chr2"]["test_kept_filter"] = pd.DataFrame(
            {"lo": [0.0], "hi": [1.0]}
        )
        exp.filter_mols(
            dropout=(0.0, 1.0), regions=["chr1"], drop_others=True
        )
        assert "test_kept_filter" in exp.analysis["chr1"]
        assert "test_kept_filter" not in exp.analysis["chr2"]
        exp.close()

    def test_table_survives_save_load(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.85), mean_score="mad")
        table = exp.analysis["chr1"]["test_kept_filter"]
        out = tmp_path / "saved.h5"
        exp.save(out)
        exp.close()
        got = MethPrintExperiment.load(out)
        pd.testing.assert_frame_equal(
            got.analysis["chr1"]["test_kept_filter"], table
        )
        got.close()

    @pytest.mark.parametrize("subset", [None, 1, ["kept"]])
    def test_non_str_subset_raises(self, tmp_path, subset):
        exp = self._make(tmp_path)
        with pytest.raises(TypeError, match="subset must be a str"):
            exp.filter_mols(mean_score="mad", subset=subset)
        exp.close()

    def test_empty_subset_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match="subset must not be empty"):
            exp.filter_mols(mean_score="mad", subset="")
        exp.close()

    @pytest.mark.parametrize("mean_score", [None, "mad"])
    def test_dropout_mad_raises(self, tmp_path, mean_score):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match="dropout"):
            exp.filter_mols(dropout="mad", mean_score=mean_score)
        exp.close()


def _inv_cdf(v, q):
    v = v[np.isfinite(v)]
    return np.percentile(v, q, method="inverted_cdf")


class TestFilterPct:
    _make = TestFilterMad._make
    _keep = TestFilterMad._keep

    def test_upper_pct_drops_top(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score=(None, "80%"))
        assert self._keep(exp) == [True] * 5 + [False]
        exp.close()

    def test_lower_pct_drops_bottom(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score=("20%", None))
        assert self._keep(exp) == [False] + [True] * 5
        exp.close()

    def test_mixed_number_and_pct(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score=(0.31, "80%"))
        assert self._keep(exp) == [False] + [True] * 4 + [False]
        exp.close()

    def test_separate_uses_pct_per_channel(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        vals = exp.mol_qc(metric="mean_score")
        expected = np.ones(6, dtype=bool)
        for ch in ("A", "CG"):
            v = vals[("chr1", "test", ch)]
            expected &= (v >= _inv_cdf(v, 10)) & (v <= _inv_cdf(v, 70))
        exp.filter_mols(mean_score=("10%", "70%"))
        got = exp.subsets["chr1"]["test_kept"]
        np.testing.assert_array_equal(got, expected)
        assert not expected.all()
        exp.close()

    def test_aggregate_uses_pooled_pct(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        v = exp.mol_qc(metric="mean_score")[("chr1", "test", "all")]
        exp.filter_mols(mean_score=(None, "70%"), method="aggregate")
        got = exp.subsets["chr1"]["test_kept"]
        np.testing.assert_array_equal(got, v <= _inv_cdf(v, 70))
        exp.close()

    def test_one_call_equals_two_calls_anded(self, tmp_path):
        exp = self._make(tmp_path, cg=True)
        exp.filter_mols(dropout=(None, "50%"), subset="drop")
        exp.filter_mols(mean_score=("10%", "70%"), subset="score")
        exp.filter_mols(dropout=(None, "50%"), mean_score=("10%", "70%"))
        expected = [
            a and b
            for a, b in zip(
                self._keep(exp, "drop"), self._keep(exp, "score")
            )
        ]
        assert self._keep(exp) == expected
        exp.close()

    def test_table_row(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(mean_score=(None, " 80.0% "))
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table["rule"].tolist() == [",80%"]
        assert table.loc[0, "lo"] == -np.inf
        assert table.loc[0, "hi"] == pytest.approx(0.38)
        assert table.loc[0, "kept"] == pytest.approx(5 / 6)
        assert table[["median", "mad", "nmad"]].isna().all().all()
        exp.close()

    @pytest.mark.parametrize(
        "bound", ["95", "x%", "nan%", "inf%", "101%", "-1%", "%"]
    )
    def test_invalid_pct_raises(self, tmp_path, bound):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match='"q%"'):
            exp.filter_mols(mean_score=(None, bound))
        exp.close()

    def test_pct_lo_above_hi_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError, match="lo <= hi"):
            exp.filter_mols(dropout=("90%", "10%"))
        exp.close()

    def test_empty_mixed_range_warns(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.warns(UserWarning, match="range is empty"):
            exp.filter_mols(mean_score=(0.5, "50%"))
        assert self._keep(exp) == [False] * 6
        table = exp.analysis["chr1"]["test_kept_filter"]
        assert table.loc[0, "lo"] > table.loc[0, "hi"]
        assert table.loc[0, "kept"] == 0
        exp.close()

    def test_channel_without_values_warns(self, tmp_path):
        rows = [
            (f"m{i}", 0, "chr1", "+", s, "a")
            for i, s in enumerate(_A_SCORES)
        ]
        exp = _load(tmp_path, "AAAAAAAAAACG", rows, mtase=["A", "CG"])
        with pytest.warns(UserWarning, match="no values to compute"):
            exp.filter_mols(mean_score=(None, "80%"))
        table = exp.analysis["chr1"]["test_kept_filter"]
        row = table[table["channel"] == "CG"].iloc[0]
        assert row["hi"] == np.inf
        assert row["n"] == 0
        exp.close()


class TestWrap:
    def _make(self, tmp_path):
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(5, 10)]
        return _load(tmp_path, "A" * 10, rows, mtase="A", wrap=True)

    def test_mol_qc_on_folded_sites(self, tmp_path):
        exp = self._make(tmp_path)
        fracs = exp.mol_qc()
        assert fracs[("chr1", "test", "A")] == pytest.approx([0.0])
        exp.close()

    def test_filter_mols_keeps_fully_covered(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.1))
        keep = exp.subsets["chr1"]["test_kept"]
        assert keep.tolist() == [True]
        exp.close()

    def test_bad_unmapped_strand_raises(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(ValueError):
            exp.mol_qc(unmapped_strand="bogus")
        exp.close()


class TestIsKept:
    def _make(self, tmp_path):
        return TestThresholdRange()._make(tmp_path)

    def test_matches_stored_flags(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.2, 0.8))
        got = exp.is_kept("chr1")
        assert got.dtype == bool
        stored = exp.subsets["chr1"]["test_kept"]
        np.testing.assert_array_equal(got, stored)
        mol_id = list(exp.raw["chr1"].test.mol_id)
        assert got[mol_id.index("mol_mid")]
        assert not got[mol_id.index("mol_full")]
        exp.close()

    def test_custom_subset(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(None, 0.2), subset="strict")
        exp.filter_mols(dropout=(None, 1.0))
        strict = exp.is_kept("chr1", subset="strict")
        loose = exp.is_kept("chr1")
        assert strict.sum() < loose.sum()
        exp.close()

    def test_none_keeps_every_molecule(self, tmp_path):
        exp = self._make(tmp_path)
        got = exp.is_kept("chr1", subset=None)
        assert got.dtype == bool
        assert got.tolist() == [True] * len(exp.raw["chr1"].test.mol_id)
        exp.close()

    def test_missing_flags_raise(self, tmp_path):
        exp = self._make(tmp_path)
        with pytest.raises(KeyError, match="run filter_mols"):
            exp.is_kept("chr1")
        exp.close()

    def test_absent_source_raises(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0))
        with pytest.raises(KeyError, match="no 'meth' data"):
            exp.is_kept("chr1", which="meth")
        exp.close()

    def test_subset_stored_in_subsets_not_analysis(self, tmp_path):
        exp = self._make(tmp_path)
        exp.filter_mols(dropout=(0.0, 1.0))
        assert "test_kept" in exp.subsets["chr1"]
        assert "test_kept" not in exp.analysis["chr1"]
        assert exp.subsets["chr1"]["test_kept"].dtype == bool
        exp.close()


def _partial_rows():
    return [("m0", p, "chr1", "+", 0.5, "a") for p in range(10)] + [
        ("m1", p, "chr1", "+", 0.5, "a") for p in range(20)
    ]


class TestSpan:
    def _keep(self, exp):
        return exp.subsets["chr1"]["test_kept"].tolist()

    def test_full_penalizes_partial_read(self, tmp_path):
        exp = _load(tmp_path, "A" * 20, _partial_rows(), mtase="A")
        exp.filter_mols(dropout=(None, 0.2))
        assert self._keep(exp) == [0, 1]
        exp.close()

    @pytest.mark.parametrize("span", ["read", "calls"])
    def test_partial_read_kept(self, tmp_path, span):
        exp = _load(tmp_path, "A" * 20, _partial_rows(), mtase="A")
        exp.filter_mols(dropout=(None, 0.2), span=span)
        assert self._keep(exp) == [1, 1]
        exp.close()

    def test_fractions_follow_span(self, tmp_path):
        exp = _load(tmp_path, "A" * 20, _partial_rows(), mtase="A")
        full = exp.mol_qc(which="test")[("chr1", "test", "A")]
        read = exp.mol_qc(which="test", span="read")
        assert full.tolist() == [0.5, 0.0]
        assert read[("chr1", "test", "A")].tolist() == [0.0, 0.0]
        exp.close()

    def test_invalid_span_raises(self, tmp_path):
        exp = _load(tmp_path, "A" * 20, _partial_rows(), mtase="A")
        with pytest.raises(ValueError, match="span must be one of"):
            exp.filter_mols(dropout=(0.0, 1.0), span="bogus")
        exp.close()

    def test_read_without_extents_raises(self, tmp_path):
        exp = _load(
            tmp_path, "A" * 20, _partial_rows(), mtase="A", wrap=True
        )
        with pytest.raises(ValueError, match="requires read extents"):
            exp.filter_mols(dropout=(0.0, 1.0), span="read")
        exp.close()


class TestNoSites:
    def test_channel_without_sites_is_nan(self, tmp_path):
        exp = _load(
            tmp_path,
            "AGCGA",
            [("m0", 2, "chr1", "+", 0.5, "m")],
            mtase=["CG", "GC"],
        )
        fracs = exp.mol_qc(which="test")
        assert np.isnan(fracs[("chr1", "test", "GCH")]).all()
        assert fracs[("chr1", "test", "GCG")].tolist() == [0.0]
        exp.close()

    def test_region_without_sites_warns_and_drops(self, tmp_path):
        exp = _load(
            tmp_path, "C" * 10, [("m0", 0, "chr1", ".", 0.5, "a")], mtase="A"
        )
        with pytest.warns(UserWarning, match="no sites of channel"):
            exp.filter_mols(dropout=(0.0, 1.0))
        assert exp.subsets["chr1"]["test_kept"].tolist() == [
            0
        ]
        exp.close()


_EXACT = [0.1, 0.2, 0.3, 0.4, 0.5]


class TestMadRange:
    def test_exact_values(self):
        med, mad, lo, hi = _mad_range(np.array(_EXACT), 1.0, "g")
        assert med == pytest.approx(0.3)
        assert mad == pytest.approx(0.14826)
        assert lo == pytest.approx(0.3 - 0.14826)
        assert hi == pytest.approx(0.3 + 0.14826)

    def test_nmad_scales_half_width(self):
        _, mad, lo, hi = _mad_range(np.array(_EXACT), 2.0, "g")
        assert hi - lo == pytest.approx(4 * mad)

    def test_normal_sample_mad_matches_sd(self):
        rng = np.random.default_rng(0)
        vals = rng.normal(0.3, 0.05, size=100000)
        med, mad, lo, hi = _mad_range(vals, 2.0, "g")
        assert med == pytest.approx(0.3, abs=1e-3)
        assert mad == pytest.approx(0.05, rel=0.02)
        assert lo == pytest.approx(0.2, abs=3e-3)
        assert hi == pytest.approx(0.4, abs=3e-3)

    def test_clips_to_unit_interval(self):
        _, _, lo, _ = _mad_range(np.array([0.0, 0.01, 0.02, 0.2]), 3.0, "g")
        _, _, _, hi = _mad_range(np.array([0.8, 0.98, 0.99, 1.0]), 3.0, "g")
        assert lo == 0.0
        assert hi == 1.0

    def test_ignores_nan_and_inf(self):
        vals = np.array(_EXACT + [np.nan, np.inf, -np.inf])
        assert _mad_range(vals, 1.0, "g") == pytest.approx(
            _mad_range(np.array(_EXACT), 1.0, "g")
        )

    def test_accepts_list(self):
        assert _mad_range(_EXACT, 1.0, "g") == pytest.approx(
            _mad_range(np.array(_EXACT), 1.0, "g")
        )

    @pytest.mark.parametrize("vals", [[np.nan, np.nan], []])
    def test_no_finite_values_keeps_all(self, vals):
        with pytest.warns(UserWarning, match="no values .* for grp"):
            med, mad, lo, hi = _mad_range(np.array(vals), 2.0, "grp")
        assert np.isnan(med)
        assert np.isnan(mad)
        assert lo == -np.inf
        assert hi == np.inf

    def test_zero_mad_warns_and_collapses(self):
        vals = np.array([0.2, 0.2, 0.2, 0.2, 0.3])
        with pytest.warns(UserWarning, match="MAD is 0 for grp"):
            med, mad, lo, hi = _mad_range(vals, 2.0, "grp")
        assert med == pytest.approx(0.2)
        assert mad == 0.0
        assert lo == hi == pytest.approx(0.2)


class TestPctCut:
    def test_small_sample_takes_observed_value(self):
        vals = np.arange(1, 11) / 100
        assert _pct_cut(vals, 95) == pytest.approx(0.10)
        assert _pct_cut(vals, 90) == pytest.approx(0.09)

    def test_ends(self):
        vals = np.array([0.3, 0.1, 0.2])
        assert _pct_cut(vals, 0) == pytest.approx(0.1)
        assert _pct_cut(vals, 100) == pytest.approx(0.3)

    def test_ties_at_cut(self):
        vals = np.array([0.0, 0.0, 0.0, 0.1])
        assert _pct_cut(vals, 50) == 0.0

    @pytest.mark.parametrize("n", [7, 50, 333])
    @pytest.mark.parametrize("q", [5, 50, 90, 95])
    def test_keeps_at_least_target(self, n, q):
        vals = np.random.default_rng(n).integers(0, 20, size=n) / 20
        cut = _pct_cut(vals, q)
        assert np.mean(vals <= cut) >= q / 100
        assert np.mean(vals >= cut) >= 1 - q / 100
