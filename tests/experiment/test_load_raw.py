# test_load_raw.py

import contextlib
import gzip
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
from catella._regions import Region
from catella.experiment._reads import _mol_strand
from catella.experiment.methdata import MethPrintData, MethPrintExperiment

from tests._helpers.io import (
    TSV_HEADER,
    write_bgzf,
    write_chromsize,
    write_fasta,
    write_tsv,
)


def _make_rows(region, mol_ids, positions, seed=0, strand="+", code="a"):
    rng = np.random.default_rng(seed)
    rows = []
    for mol in mol_ids:
        for pos in positions:
            rows.append(
                (mol, pos, region, strand, round(float(rng.random()), 4), code)
            )
    return rows


def _legacy_reference(
    test_rows, chromsize, wrap=False, max_nmol=None, seed=None
):
    # Standalone re-implementation of the pre-streaming algorithm, used
    # only to verify the streaming version reproduces it exactly.
    df = pd.DataFrame(
        test_rows,
        columns=["mol_id", "upos", "region", "strand", "mod_qual", "mod_code"],
    )
    df_size = pd.DataFrame(
        list(chromsize.items()), columns=["region", "length"]
    )
    rng = None if max_nmol is None else np.random.default_rng(seed)
    if max_nmol is not None:
        mol_map = df[["region", "mol_id"]].drop_duplicates()
        sampled = []
        for region, group in mol_map.groupby("region"):
            mols = group["mol_id"].values
            if len(mols) > max_nmol:
                mols = rng.choice(mols, max_nmol, replace=False)
            sampled.append(mols)
        sampled = np.concatenate(sampled)
        df = df.set_index("mol_id").loc[sampled].reset_index()
    df = pd.merge(df, df_size, on="region")
    if wrap:
        df["pos"] = np.where(
            df["upos"] > (df["length"] - 1) / 2,
            df["length"] - df["upos"] - 1,
            df["upos"],
        )
    else:
        df["pos"] = df["upos"]
    df = df.sort_values(["region", "mol_id", "pos"]).reset_index(drop=True)
    df["mol_index"] = df.groupby("region")["mol_id"].transform(
        lambda x: pd.factorize(x)[0]
    )
    mol_ids = {r: g["mol_id"].unique() for r, g in df.groupby("region")}
    keep = ["region", "mol_index", "pos", "strand", "mod_qual", "mod_code"]
    dfs = {r: g[keep].drop(columns="region") for r, g in df.groupby("region")}
    return mol_ids, dfs


class TestBasicIngestion:
    def test_multi_region(self, tmp_path):
        rows = _make_rows(
            "chr1", ["m0", "m1", "m2"], [10, 20, 30], seed=0
        ) + _make_rows("chr2", ["m0", "m1"], [5, 15], seed=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 50})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, chunk_size=4
        )
        assert set(exp.regions) == {"chr1", "chr2"}

        raw1 = exp.raw["chr1"]
        assert raw1.nbp == 100
        assert sorted(raw1.test.mol_id) == ["m0", "m1", "m2"]
        assert set(raw1.test.data["pos"]) == {10, 20, 30}

        raw2 = exp.raw["chr2"]
        assert raw2.nbp == 50
        assert sorted(raw2.test.mol_id) == ["m0", "m1"]
        exp.close()

    def test_pos_and_mol_index_are_integers_after_reload(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, _make_rows("chr1", ["m0", "m1"], [10, 20]))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        df = exp.raw["chr1"].test.data
        assert np.issubdtype(df["pos"].dtype, np.integer)
        assert np.issubdtype(df["mol_index"].dtype, np.integer)

        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved)
        df = reloaded.raw["chr1"].test.data
        assert np.issubdtype(df["pos"].dtype, np.integer)
        assert np.issubdtype(df["mol_index"].dtype, np.integer)
        assert set(df["pos"]) == {10, 20}
        reloaded.close()

    def test_multi_character_mod_code_is_preserved(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(
            test_file,
            [
                ("m0", 10, "chr1", "+", 0.5, "76792"),
                ("m0", 20, "chr1", "+", 0.5, "a"),
            ],
        )
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        codes = exp.raw["chr1"].test.data["mod_code"].tolist()
        assert sorted(codes) == ["76792", "a"]
        exp.close()

    def test_numeric_region_names(self, tmp_path):
        rows = _make_rows("601", ["m0", "m1"], [10, 20]) + _make_rows(
            "1", ["m0"], [5], seed=1
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"601": 100, "1": 50})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        assert set(exp.regions) == {"601", "1"}
        assert sorted(exp.raw["601"].test.mol_id) == ["m0", "m1"]
        assert exp.raw["1"].nbp == 50
        exp.close()

    def test_chunk_size_does_not_change_result(self, tmp_path):
        rows = _make_rows(
            "chr1", [f"m{i}" for i in range(12)], [1, 2, 3, 4], seed=3
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp_a = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, chunk_size=10_000
        )
        exp_b = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, chunk_size=3
        )

        a = (
            exp_a.raw["chr1"]
            .test.data.sort_values(["mol_index", "pos"])
            .reset_index(drop=True)
        )
        b = (
            exp_b.raw["chr1"]
            .test.data.sort_values(["mol_index", "pos"])
            .reset_index(drop=True)
        )
        np.testing.assert_array_equal(
            a["mol_index"].to_numpy(), b["mol_index"].to_numpy()
        )
        np.testing.assert_array_equal(a["pos"].to_numpy(), b["pos"].to_numpy())
        np.testing.assert_array_equal(
            a["mod_qual"].to_numpy(), b["mod_qual"].to_numpy()
        )
        exp_a.close()
        exp_b.close()


class TestDownsamplingAndWrap:
    def test_max_nmol_matches_legacy_algorithm(self, tmp_path):
        rows = _make_rows(
            "chr1", [f"m{i}" for i in range(20)], [1, 2, 3], seed=5
        ) + _make_rows("chr2", [f"n{i}" for i in range(8)], [1, 2], seed=6)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        sizes = {"chr1": 1000, "chr2": 500}
        write_chromsize(chromsize, sizes)

        seed, max_nmol = 123, 7
        legacy_ids, legacy_dfs = _legacy_reference(
            rows, sizes, max_nmol=max_nmol, seed=seed
        )

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=max_nmol,
            seed=seed,
            chunk_size=5,
        )

        for region in ("chr1", "chr2"):
            raw = exp.raw[region]
            assert np.array_equal(np.sort(legacy_ids[region]), raw.test.mol_id)
            l = (
                legacy_dfs[region]
                .sort_values(["mol_index", "pos"])
                .reset_index(drop=True)
            )
            n = raw.test.data.sort_values(["mol_index", "pos"]).reset_index(
                drop=True
            )
            np.testing.assert_array_equal(
                l["mol_index"].to_numpy(), n["mol_index"].to_numpy()
            )
            np.testing.assert_array_equal(
                l["pos"].to_numpy(), n["pos"].to_numpy()
            )
            np.testing.assert_array_equal(
                l["mod_qual"].to_numpy(), n["mod_qual"].to_numpy()
            )
        exp.close()

    def test_wrap_folds_positions_around_center(self, tmp_path):
        # length=100 -> fold threshold at (100-1)/2=49.5; upos>49.5 folds
        rows = [
            ("m0", 10, "chr1", "+", 0.1, "a"),
            ("m0", 90, "chr1", "+", 0.2, "a"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, wrap=True
        )
        raw = exp.raw["chr1"]
        assert raw.nbp == 50
        positions = sorted(raw.test.data["pos"].tolist())
        # upos=10 stays 10 (below threshold); upos=90 -> 100-90-1=9
        assert positions == [9, 10]
        exp.close()

    def test_region_mismatch_raises(self, tmp_path):
        test_rows = _make_rows("chr1", ["m0"], [1, 2])
        unmeth_rows = _make_rows("chr2", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        unmeth_file = tmp_path / "unmeth.tsv"
        write_tsv(test_file, test_rows)
        write_tsv(unmeth_file, unmeth_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 100})

        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                unmeth_file=unmeth_file,
            )


def _strand_counts(raw):
    df = raw.test.data
    first = df.groupby("mol_index")["strand"].first()
    return first.value_counts().to_dict()


class TestBalanceStrand:
    def _setup(self, tmp_path, nplus, nminus, nunmapped=0, size=100):
        rows = (
            _make_rows("chr1", [f"p{i}" for i in range(nplus)], [10, 90])
            + _make_rows(
                "chr1", [f"q{i}" for i in range(nminus)], [10, 90], strand="-"
            )
            + _make_rows(
                "chr1", [f"u{i}" for i in range(nunmapped)], [10], strand="."
            )
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": size})
        return chromsize, test_file

    def test_both_strand_molecule_raises(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 4, 4)
        with open(test_file, "a") as f:
            f.write("b0\t10\tchr1\t+\t0.5\ta\nb0\t90\tchr1\t-\t0.5\ta\n")
        with pytest.raises(ValueError, match="balance_strand"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                max_nmol=4,
                balance_strand=True,
            )

    def test_equal_counts_when_both_strands_large(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 20, 30)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=10,
            balance_strand=True,
            seed=1,
        )
        assert _strand_counts(exp.raw["chr1"]) == {"+": 5, "-": 5}
        exp.close()

    @pytest.mark.filterwarnings("error")
    def test_no_warning_when_both_strands_large(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 20, 30)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=10,
            balance_strand=True,
        )
        exp.close()

    def test_shortfall_keeps_min_per_strand_and_warns(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 3, 20)
        with pytest.warns(UserWarning, match="only 3 '\\+' strand"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                max_nmol=10,
                balance_strand=True,
            )
        assert _strand_counts(exp.raw["chr1"]) == {"+": 3, "-": 3}
        exp.close()

    def test_odd_max_nmol_rounds_down(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 10, 10)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=7,
            balance_strand=True,
        )
        assert _strand_counts(exp.raw["chr1"]) == {"+": 3, "-": 3}
        exp.close()

    def test_unmapped_strand_dropped(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 5, 5, nunmapped=10)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=10,
            balance_strand=True,
        )
        raw = exp.raw["chr1"]
        assert not any(m.startswith("u") for m in raw.test.mol_id)
        assert _strand_counts(raw) == {"+": 5, "-": 5}
        exp.close()

    def test_same_seed_same_molecules(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 20, 30)
        kwargs = {
            "chromsize": chromsize,
            "test_file": test_file,
            "max_nmol": 10,
            "balance_strand": True,
            "seed": 3,
        }
        exp_a = MethPrintExperiment.load_raw(**kwargs)
        exp_b = MethPrintExperiment.load_raw(**kwargs)
        assert np.array_equal(
            exp_a.raw["chr1"].test.mol_id, exp_b.raw["chr1"].test.mol_id
        )
        exp_a.close()
        exp_b.close()

    def test_wrap_keeps_balance_and_molecules(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 20, 30)
        kwargs = {
            "chromsize": chromsize,
            "test_file": test_file,
            "max_nmol": 10,
            "balance_strand": True,
            "seed": 4,
        }
        exp_plain = MethPrintExperiment.load_raw(**kwargs)
        exp_wrap = MethPrintExperiment.load_raw(wrap=True, **kwargs)
        raw = exp_wrap.raw["chr1"]
        assert _strand_counts(raw) == {"+": 5, "-": 5}
        assert np.array_equal(
            exp_plain.raw["chr1"].test.mol_id, raw.test.mol_id
        )
        exp_plain.close()
        exp_wrap.close()

    def test_one_strand_only_gives_empty_region(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 10, 0)
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "A" * 100})
        with pytest.warns(UserWarning, match="only 0 '-' strand"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                fasta_file=fasta_file,
                mtase="A",
                max_nmol=10,
                balance_strand=True,
            )
        assert len(exp.raw["chr1"].test.mol_id) == 0
        assert len(exp.qc()) == 1
        exp.close()

    def test_requires_max_nmol(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 2, 2)
        with pytest.raises(ValueError, match="requires max_nmol"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file, balance_strand=True
            )

    def test_max_nmol_below_two_raises(self, tmp_path):
        chromsize, test_file = self._setup(tmp_path, 2, 2)
        with pytest.raises(ValueError, match="at least 2"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                max_nmol=1,
                balance_strand=True,
            )


class TestCanonicalCallFiltering:
    def test_drops_canonical_mod_code_rows(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "a"),
            ("m0", 2, "chr1", "+", 0.8, "-"),
            ("m0", 3, "chr1", "+", 0.7, "m"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        raw = exp.raw["chr1"]
        assert sorted(raw.test.data["pos"]) == [1, 3]
        assert "-" not in raw.test.data["mod_code"].to_numpy()
        exp.close()

    def test_all_canonical_file_raises(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", 0.9, "-")]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        with pytest.raises(ValueError, match="has a kept call"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )

    def test_all_canonical_molecule_dropped(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "-"),
            ("m1", 2, "chr1", "+", 0.8, "a"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        with pytest.warns(UserWarning, match=r"dropped 1 molecule\(s\)"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )
        raw = exp.raw["chr1"]
        assert raw.test.mol_id.tolist() == ["m1"]
        assert raw.test.data["pos"].tolist() == [2]
        exp.close()


class TestOutOfBoundsRows:
    def _setup(self, tmp_path, with_fasta):
        rows = [
            ("m0", -1, "chr1", "+", 0.9, "a"),
            ("m0", 1, "chr1", "+", 0.8, "a"),
            ("m0", 8, "chr1", "+", 0.7, "a"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 8})
        kwargs = {"chromsize": chromsize, "test_file": test_file}
        if with_fasta:
            fasta = tmp_path / "ref.fa"
            write_fasta(fasta, {"chr1": "AAAAAAAA"})
            kwargs.update(fasta_file=fasta, mtase="A")
        return kwargs

    @pytest.mark.parametrize("with_fasta", [False, True])
    def test_rows_dropped_with_warning(self, tmp_path, with_fasta):
        kwargs = self._setup(tmp_path, with_fasta)
        with pytest.warns(UserWarning, match="dropped 2 row"):
            exp = MethPrintExperiment.load_raw(**kwargs)
        assert exp.raw["chr1"].test.data["pos"].tolist() == [1]
        exp.close()

    def test_no_warning_when_in_bounds(self, tmp_path, recwarn):
        rows = [("m0", 1, "chr1", "+", 0.8, "a")]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 8})
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        exp.close()
        assert not [w for w in recwarn if "dropped" in str(w.message)]


_FLAG_HEADER = (
    "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\tflag\n"
)


class TestNonPrimaryRows:
    def _load(self, tmp_path, rows):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows, header=_FLAG_HEADER)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})
        return MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )

    def test_secondary_and_supplementary_rows_dropped(self, tmp_path):
        rows = [
            ("m0", 10, "chr1", "+", 0.9, "a", 0),
            ("m0", 20, "chr1", "+", 0.8, "a", 16 | 0),
            ("m0", 30, "chr1", "+", 0.7, "a", 2048),
            ("m0", 40, "chr1", "-", 0.6, "a", 256 | 16),
        ]
        with pytest.warns(UserWarning, match="dropped 2 row"):
            exp = self._load(tmp_path, rows)
        raw = exp.raw["chr1"]
        assert raw.test.data["pos"].tolist() == [10, 20]
        assert raw.test.mol_end.tolist() == [21]
        exp.close()

    def test_molecule_with_only_supplementary_rows_not_kept(self, tmp_path):
        rows = [
            ("m0", 10, "chr1", "+", 0.9, "a", 0),
            ("m1", 50, "chr1", "+", 0.8, "a", 2048),
        ]
        with pytest.warns(UserWarning, match="supplementary"):
            exp = self._load(tmp_path, rows)
        assert list(exp.raw["chr1"].test.mol_id) == ["m0"]
        exp.close()

    def test_no_warning_for_primary_rows(self, tmp_path, recwarn):
        rows = [
            ("m0", 10, "chr1", "+", 0.9, "a", 0),
            ("m1", 50, "chr1", "-", 0.8, "a", 16),
        ]
        exp = self._load(tmp_path, rows)
        assert sorted(exp.raw["chr1"].test.mol_id) == ["m0", "m1"]
        exp.close()
        assert not [w for w in recwarn if "supplementary" in str(w.message)]


class TestLoadRawChecks:
    def _files(self, tmp_path, sizes):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, _make_rows(next(iter(sizes)), ["m0"], [1]))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, sizes)
        return chromsize, test_file

    def test_positional_arguments_rejected(self, tmp_path):
        chromsize, test_file = self._files(tmp_path, {"chr1": 100})
        with pytest.raises(TypeError):
            MethPrintExperiment.load_raw(chromsize, test_file)

    def test_chrom_over_1_mb_raises(self, tmp_path):
        chromsize, test_file = self._files(tmp_path, {"chr1": 2000000})
        with pytest.raises(ValueError, match="pass regions="):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )

    def test_chrom_over_100_kb_warns(self, tmp_path):
        chromsize, test_file = self._files(tmp_path, {"chr1": 200000})
        with pytest.warns(UserWarning, match="longer than 100000 bp"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )
        exp.close()

    def test_unsafe_chrom_name_raises(self, tmp_path):
        chromsize, test_file = self._files(tmp_path, {"chr1:alt": 100})
        with pytest.raises(ValueError, match="must not contain"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )

    def test_length_checked_before_names(self, tmp_path):
        sizes = {"chr1": 100, "HLA-A*01:01": 2000000}
        chromsize, test_file = self._files(tmp_path, sizes)
        with pytest.raises(ValueError, match="pass regions="):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )

    def test_selected_regions_only_are_checked(self, tmp_path):
        sizes = {"chr1": 100, "HLA-A*01:01": 2000000}
        chromsize, test_file = self._files(tmp_path, sizes)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, regions=["chr1"]
        )
        assert exp.regions == ("chr1",)
        exp.close()


class TestColidx:
    def test_headerless_file_with_colidx(self, tmp_path):
        # File columns: extra, region, upos, strand, mod_qual, mod_code, mol_id
        rows = [
            ("junk", "chr1", 5, "+", 0.5, "a", "mol1"),
            ("junk", "chr1", 6, "-", 0.6, "h", "mol1"),
        ]
        test_file = tmp_path / "test.tsv"
        with open(test_file, "w") as f:
            f.writelines("\t".join(str(x) for x in r) + "\n" for r in rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        # colidx positional order: read_id, ref_position, region,
        # ref_strand, mod_qual, mod_code
        colidx = [6, 2, 1, 3, 4, 5]
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, colidx=colidx
        )
        raw = exp.raw["chr1"]
        assert list(raw.test.mol_id) == ["mol1"]
        assert sorted(raw.test.data["pos"].tolist()) == [5, 6]
        exp.close()


class TestRegionSelection:
    def test_selects_subset_of_regions(self, tmp_path):
        rows = (
            _make_rows("chr1", ["m0"], [1, 2])
            + _make_rows("chr2", ["m0"], [1, 2])
            + _make_rows("chr3", ["m0"], [1, 2])
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 100, "chr3": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, regions=["chr1", "chr3"]
        )
        assert set(exp.regions) == {"chr1", "chr3"}
        with pytest.raises(KeyError):
            exp.raw["chr2"]
        exp.close()

    def test_unknown_region_raises(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file, regions=["chrX"]
            )

    def _scoped_setup(self, tmp_path, with_chr0):
        rows = _make_rows(
            "chr1", [f"p{i}" for i in range(20)], [10, 90]
        ) + _make_rows(
            "chr1", [f"q{i}" for i in range(20)], [10, 90], strand="-"
        )
        if with_chr0:
            rows = (
                _make_rows("chr0", [f"r{i}" for i in range(20)], [10, 90])
                + rows
            )
        test_file = tmp_path / f"test_{with_chr0}.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr0": 100, "chr1": 100})
        return chromsize, test_file

    @pytest.mark.filterwarnings("error")
    def test_balance_strand_ignores_excluded_regions(self, tmp_path):
        chromsize, test_file = self._scoped_setup(tmp_path, True)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            regions=["chr1"],
            max_nmol=10,
            balance_strand=True,
        )
        assert set(exp.regions) == {"chr1"}
        exp.close()

    @pytest.mark.parametrize("balance_strand", [False, True])
    def test_excluded_regions_do_not_affect_sampling(
        self, tmp_path, balance_strand
    ):
        kwargs = {
            "regions": ["chr1"],
            "max_nmol": 10,
            "balance_strand": balance_strand,
            "seed": 5,
        }
        chromsize, file_a = self._scoped_setup(tmp_path, False)
        _, file_b = self._scoped_setup(tmp_path, True)
        exp_a = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=file_a, **kwargs
        )
        exp_b = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=file_b, **kwargs
        )
        assert np.array_equal(
            exp_a.raw["chr1"].test.mol_id, exp_b.raw["chr1"].test.mol_id
        )
        exp_a.close()
        exp_b.close()


class TestRegionCoords:
    def _load(self, tmp_path, **kwargs):
        rows = _make_rows("chr1", ["m0"], [1, 5]) + _make_rows(
            "chr2", ["m1"], [2]
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 60})
        return MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, **kwargs
        )

    def test_whole_chrom_coords(self, tmp_path):
        exp = self._load(tmp_path)
        assert exp.raw["chr1"].coords == Region("chr1", 0, 100, "chr1", ".")
        table = exp.region_coords
        assert table.index.tolist() == ["chr1", "chr2"]
        assert table.loc["chr2"].tolist() == ["chr2", 0, 60, ".", 60]
        exp.close()

    def test_wrap_keeps_full_length(self, tmp_path):
        exp = self._load(tmp_path, wrap=True)
        row = exp.region_coords.loc["chr1"]
        assert (row["ref_end"], row["nbp"]) == (100, 50)
        exp.close()

    def test_save_and_subset_load(self, tmp_path):
        exp = self._load(tmp_path)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved, regions=["chr2"])
        assert reloaded.region_coords.index.tolist() == ["chr2"]
        assert reloaded.raw["chr2"].coords.end == 60
        reloaded.close()

    def test_multi_file_merge_keeps_coords(self, tmp_path):
        unmeth = tmp_path / "unmeth.tsv"
        write_tsv(
            unmeth,
            _make_rows("chr1", ["u0"], [3]) + _make_rows("chr2", ["u1"], [4]),
        )
        exp = self._load(tmp_path, unmeth_file=unmeth)
        assert exp.region_coords["ref_end"].tolist() == [100, 60]
        exp.close()

    def test_old_file_without_coords(self, tmp_path):
        exp = self._load(tmp_path)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "a") as h5:
            for region in ("chr1", "chr2"):
                attrs = h5[f"raw_data/{region}/metadata"].attrs
                for key in ("ref_chrom", "ref_start", "ref_end", "ref_strand"):
                    del attrs[key]
        reloaded = MethPrintExperiment.load(saved)
        assert reloaded.raw["chr1"].coords is None
        table = reloaded.region_coords
        assert table["ref_start"].isna().all()
        assert table["nbp"].tolist() == [100, 60]
        reloaded.close()

    def test_in_memory_experiment(self):
        raw = MethPrintData._create(
            region="r1",
            nbp=10,
            coords=Region("chr9", 5, 15, "r1", "-"),
            test_mol_id=np.array(["m0"], dtype=object),
            test_data=pd.DataFrame(
                {
                    "mol_index": [0],
                    "pos": [1],
                    "strand": ["+"],
                    "mod_qual": [0.5],
                    "mod_code": ["a"],
                }
            ),
        )
        exp = MethPrintExperiment._create(_raw_data={"r1": raw})
        assert exp.region_coords.loc["r1"].tolist() == [
            "chr9", 5, 15, "-", 10
        ]

    def test_returns_a_copy(self, tmp_path):
        exp = self._load(tmp_path)
        table = exp.region_coords
        table.loc["chr1", "nbp"] = -1
        assert exp.region_coords.loc["chr1", "nbp"] == 100
        exp.close()


class TestRefseq:
    def test_refseq_loaded_into_raw_data(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "ACGTACGTAC"})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
        )
        assert exp.raw["chr1"].refseq == "ACGTACGTAC"
        exp.close()

    def test_refseq_persists_through_save_load_roundtrip(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "ACGTACGTAC"})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
        )
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()

        exp2 = MethPrintExperiment.load(exp_file)
        assert exp2.raw["chr1"].refseq == "ACGTACGTAC"

    def test_length_mismatch_raises(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "ACGT"})

        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
            )

    def test_region_missing_from_fasta_stays_none(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2]) + _make_rows(
            "chr2", ["m0"], [1, 2]
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10, "chr2": 8})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "ACGTACGTAC"})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
        )
        assert exp.raw["chr1"].refseq == "ACGTACGTAC"
        assert exp.raw["chr2"].refseq is None
        exp.close()

    def test_no_fasta_file_backward_compatible(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        assert exp.raw["chr1"].refseq is None
        exp.close()

    def test_wrap_validates_against_full_length(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})

        full_fasta = tmp_path / "full.fa"
        write_fasta(full_fasta, {"chr1": "A" * 20})
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            wrap=True,
            fasta_file=full_fasta,
        )
        assert exp.raw["chr1"].nbp == 10
        assert exp.raw["chr1"].refseq == "A" * 20
        exp.close()

        halved_fasta = tmp_path / "halved.fa"
        write_fasta(halved_fasta, {"chr1": "A" * 10})
        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                wrap=True,
                fasta_file=halved_fasta,
            )

    def test_regions_filter_ignores_excluded_fasta_records(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2]) + _make_rows(
            "chr3", ["m0"], [1, 2]
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10, "chr2": 8, "chr3": 6})
        fasta_file = tmp_path / "ref.fa"
        # chr2 is excluded via regions=, and deliberately wrong-length
        write_fasta(
            fasta_file, {"chr1": "ACGTACGTAC", "chr2": "AAA", "chr3": "TTTTTT"}
        )

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            regions=["chr1", "chr3"],
        )
        assert exp.raw["chr1"].refseq == "ACGTACGTAC"
        assert exp.raw["chr3"].refseq == "TTTTTT"
        exp.close()


class TestStrandConsistency:
    def test_drops_row_inconsistent_with_mtase_and_strand(self, tmp_path):
        # seq: A(0) T(1) C(2) G(3) A(4) T(5) C(6) G(7)
        seq = "ATCGATCG"
        rows = [
            ("m0", 0, "chr1", "+", 0.9, "a"),  # valid: ref 'A' on '+'
            ("m0", 1, "chr1", "+", 0.9, "a"),  # invalid: ref 'T' on '+'
            ("m0", 1, "chr1", "-", 0.9, "a"),
        ]  # valid: ref 'T' on '-'
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        assert sorted(exp.raw["chr1"].test.data["pos"].tolist()) == [0, 1]
        exp.close()

    def test_respects_dinucleotide_context(self, tmp_path):
        seq = "ACATCG"  # 'C' at index 1 not followed by 'G' -- not a CpG site
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "m"),
            ("m1", 4, "chr1", "+", 0.9, "m"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        with pytest.warns(UserWarning, match=r"dropped 1 molecule\(s\)"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                fasta_file=fasta_file,
                mtase="CG",
            )
        assert exp.raw["chr1"].test.data["pos"].tolist() == [4]
        exp.close()

    def test_unmapped_strand_rows_kept(self, tmp_path):
        seq = "ATCG"
        rows = [("m0", 2, "chr1", ".", 0.9, "a")]  # ref 'C', can't validate
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        assert len(exp.raw["chr1"].test.data) == 1
        exp.close()

    def test_no_mtase_skips_filtering(self, tmp_path):
        seq = "ATCG"
        rows = [("m0", 1, "chr1", "+", 0.9, "a")]  # invalid for mtase 'A'
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
        )
        assert len(exp.raw["chr1"].test.data) == 1
        exp.close()

    def test_composes_with_wrap_using_unfolded_position(self, tmp_path):
        seq = "ATCGATCG"
        rows = [("m0", 5, "chr1", "-", 0.9, "a")]  # ref[5]='T', valid on '-'
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
            wrap=True,
        )
        raw = exp.raw["chr1"]
        assert len(raw.test.data) == 1
        assert raw.test.data["pos"].iloc[0] == 2  # folded: 8-5-1=2
        exp.close()

    def test_row_off_its_strand_dropped(self, tmp_path):
        seq = "ATCGATCG"
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "a"),  # ref 'T': invalid on '+'
            ("m1", 0, "chr1", "+", 0.9, "a"),
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(seq)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": seq})

        with pytest.warns(UserWarning, match=r"dropped 1 molecule\(s\)"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                fasta_file=fasta_file,
                mtase="A",
            )
        assert exp.raw["chr1"].test.data["pos"].tolist() == [0]
        exp.close()


class TestModCodes:
    def _load(
        self, tmp_path, rows, seq=None, mtase="A", length=None, **kwargs
    ):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": length or len(seq)})
        if seq is not None:
            fasta_file = tmp_path / "ref.fa"
            write_fasta(fasta_file, {"chr1": seq})
            kwargs["fasta_file"] = fasta_file
        return MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, mtase=mtase, **kwargs
        )

    def _calls(self, exp):
        df = exp.raw["chr1"].test.data
        return sorted(zip(df["pos"], df["mod_code"].astype(str)))

    def test_c_calls_at_reference_a_dropped_and_warned(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 1, "chr1", "+", 0.4, "21839"),
            ("m0", 1, "chr1", "+", 0.1, "m"),
            ("m0", 2, "chr1", "+", 0.3, "a"),
        ]
        with pytest.warns(UserWarning, match=r"dropped 2 call\(s\)"):
            exp = self._load(tmp_path, rows, seq="AAAA")
        assert self._calls(exp) == [(0, "a"), (2, "a")]
        dense = exp.to_dense("chr1", which="test")
        assert dense.shape == (1, 4)
        assert dense.iloc[0, 0] == pytest.approx(0.5)
        assert np.isnan(dense.iloc[0, 1])
        exp.close()

    def test_warning_names_original_gzip_file(self, tmp_path):
        plain = tmp_path / "plain.tsv"
        write_tsv(
            plain,
            [
                ("m0", 0, "chr1", "+", 0.5, "a"),
                ("m0", 1, "chr1", "+", 0.1, "m"),
            ],
        )
        test_file = tmp_path / "test.tsv.gz"
        with open(plain, "rb") as src, gzip.open(test_file, "wb") as dst:
            dst.write(src.read())
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "AAAA"})
        with pytest.warns(UserWarning) as record:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                fasta_file=fasta_file,
                mtase="A",
            )
        message = next(
            str(w.message) for w in record if "mod_code" in str(w.message)
        )
        assert message.endswith(f"in {test_file}")
        exp.close()

    def test_chebi_code_kept(self, tmp_path):
        rows = [("m0", 0, "chr1", "+", 0.5, "28871")]
        exp = self._load(tmp_path, rows, seq="AAAA")
        assert self._calls(exp) == [(0, "28871")]
        exp.close()

    def test_code_checked_per_label(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "m"),
            ("m0", 2, "chr1", "+", 0.5, "a"),
            ("m0", 2, "chr1", "+", 0.5, "m"),
            ("m0", 3, "chr1", "+", 0.5, "a"),
        ]
        with pytest.warns(UserWarning) as record:
            exp = self._load(tmp_path, rows, seq="AGCA", mtase=["A", "GC"])
        assert self._calls(exp) == [(2, "m"), (3, "a")]
        messages = [str(w.message) for w in record]
        assert any(
            "dropped 2 call(s) (50% of all calls) not at a site of their "
            "mtase in the reference (1 'a' not at 'A' sites; 1 'm' not at "
            "'GC' sites)"
            in m
            for m in messages
        )
        exp.close()

    def test_off_site_and_unused_codes_warned_apart(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "m"),
            ("m0", 1, "chr1", "+", 0.5, "h"),
            ("m0", 3, "chr1", "+", 0.5, "m"),
        ]
        with pytest.warns(UserWarning) as record:
            exp = self._load(
                tmp_path, rows, seq="ACGCA", mtase=["A", "CG", "GC"]
            )
        assert self._calls(exp) == [(3, "m")]
        messages = [str(w.message) for w in record]
        assert any(
            "dropped 1 call(s) (33.3% of all calls) not at a site of their "
            "mtase in the reference (1 'm' not at 'CG' or 'GC' sites)" in m
            for m in messages
        )
        assert any(
            "dropped 1 call(s) (33.3% of all calls) with mod_code(s) "
            "['h'], which mtase ['A', 'CG', 'GC'] does not use" in m
            for m in messages
        )
        exp.close()

    def test_calls_at_non_target_bases_not_warned(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 1, "chr1", "+", 0.5, "m"),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exp = self._load(tmp_path, rows, seq="AC")
        assert self._calls(exp) == [(0, "a")]
        exp.close()

    def test_without_fasta_unknown_codes_dropped(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 1, "chr1", "+", 0.5, "m"),
        ]
        with pytest.warns(UserWarning, match=r"mod_code\(s\) \['m'\]"):
            exp = self._load(tmp_path, rows, length=4)
        assert self._calls(exp) == [(0, "a")]
        exp.close()

    def test_no_known_code_raises(self, tmp_path):
        rows = [("m0", 0, "chr1", "+", 0.5, "x")]
        with pytest.raises(ValueError, match="no call in .* has a mod_code"):
            self._load(tmp_path, rows, seq="AAAA")

    def test_no_mtase_keeps_every_code(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 1, "chr1", "+", 0.5, "m"),
            ("m0", 2, "chr1", "+", 0.5, "x"),
        ]
        exp = self._load(tmp_path, rows, seq="AAAA", mtase=None)
        assert self._calls(exp) == [(0, "a"), (1, "m"), (2, "x")]
        exp.close()

    def test_5mc_and_5hmc_at_one_base_summed(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.3, "m"),
            ("m0", 1, "chr1", "+", 0.4, "h"),
            ("m0", 2, "chr1", "+", 0.2, "m"),
            ("m1", 1, "chr1", "+", 0.1, "h"),
        ]
        exp = self._load(tmp_path, rows, seq="AAAA", mtase=None)
        df = exp.raw["chr1"].test.data.sort_values(["mol_index", "pos"])
        assert df["pos"].tolist() == [1, 2, 1]
        assert df["mod_qual"].tolist() == pytest.approx([0.7, 0.2, 0.1])
        assert df["mod_code"].astype(str).tolist() == ["mh", "m", "h"]
        assert exp.to_dense("chr1", which="test").shape == (2, 4)
        exp.close()

    def test_summed_qual_at_most_one(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.8, "m"),
            ("m0", 1, "chr1", "+", 0.4, "h"),
        ]
        exp = self._load(tmp_path, rows, seq="AAAA", mtase=None)
        assert exp.raw["chr1"].test.data["mod_qual"].tolist() == [1.0]
        exp.close()

    def test_mixed_codes_raise(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.3, "a"),
            ("m0", 1, "chr1", "+", 0.4, "m"),
            ("m0", 2, "chr1", "+", 0.2, "a"),
        ]
        with pytest.raises(
            ValueError, match=r"1 read position\(s\) .* \['a', 'm'\]"
        ):
            self._load(tmp_path, rows, seq="AAAA", mtase=None)

    def test_mixed_codes_with_5hmc_raise(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.3, "x"),
            ("m0", 1, "chr1", "+", 0.4, "h"),
        ]
        with pytest.raises(ValueError, match=r"\['h', 'x'\]"):
            self._load(tmp_path, rows, seq="AAAA", mtase=None)

    def test_repeated_code_raises(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.3, "a"),
            ("m0", 1, "chr1", "+", 0.4, "a"),
        ]
        with pytest.raises(ValueError, match="repeat a mod_code"):
            self._load(tmp_path, rows, seq="AAAA")

    def _5hmc_rows(self):
        return [
            ("m0", 1, "chr1", "+", 0.3, "m"),
            ("m0", 1, "chr1", "+", 0.2, "h"),
            ("m0", 5, "chr1", "+", 0.4, "76792"),
        ]

    def test_5hmc_dropped_by_default(self, tmp_path):
        with pytest.warns(
            UserWarning, match=r"dropped 2 call\(s\).*count_5hmc=True"
        ):
            exp = self._load(
                tmp_path, self._5hmc_rows(), seq="ACGAGCA", mtase=["CG", "GC"]
            )
        df = exp.raw["chr1"].test.data
        assert df["pos"].tolist() == [1]
        assert df["mod_qual"].tolist() == pytest.approx([0.3])
        exp.close()

    def test_count_5hmc_sums_with_5mc(self, tmp_path):
        exp = self._load(
            tmp_path,
            self._5hmc_rows(),
            seq="ACGAGCA",
            mtase=["CG", "GC"],
            count_5hmc=True,
        )
        df = exp.raw["chr1"].test.data.sort_values("pos")
        assert df["pos"].tolist() == [1, 5]
        assert df["mod_qual"].tolist() == pytest.approx([0.5, 0.4])
        assert df["mod_code"].astype(str).tolist() == ["mh", "76792"]
        exp.close()

    def test_chebi_5mc_and_5hmc_labeled_mh(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.3, "27551"),
            ("m0", 1, "chr1", "+", 0.2, "76792"),
        ]
        exp = self._load(
            tmp_path, rows, seq="ACGA", mtase=["CG"], count_5hmc=True
        )
        df = exp.raw["chr1"].test.data
        assert df["mod_qual"].tolist() == pytest.approx([0.5])
        assert df["mod_code"].astype(str).tolist() == ["mh"]
        exp.close()

    def test_count_5hmc_ignored_for_a(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.5, "a"),
            ("m0", 1, "chr1", "+", 0.5, "h"),
        ]
        with pytest.warns(
            UserWarning, match=r"mod_code\(s\) \['h'\]"
        ) as record:
            exp = self._load(tmp_path, rows, seq="AAAA", count_5hmc=True)
        assert self._calls(exp) == [(0, "a")]
        assert not any("count_5hmc=True" in str(w.message) for w in record)
        exp.close()


class TestMtase:
    def test_no_mtase_defaults_to_none(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        assert exp.mtase is None
        exp.close()

    def test_single_string_normalized_to_tuple(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2], code="m")
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, mtase="CG"
        )
        assert exp.mtase == ("CG",)
        exp.close()

    def test_list_of_labels_preserved(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2], code="m")
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, mtase=["CG", "GC"]
        )
        assert exp.mtase == ("CG", "GC")
        exp.close()

    @pytest.mark.parametrize("bad", ["X", "AT", "XX", "cg", "ga"])
    def test_unknown_label_raises(self, tmp_path, bad):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file, mtase=bad
            )

    def test_duplicate_labels_raise(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file, mtase=["CG", "CG"]
            )

    def test_persists_through_save_load_roundtrip(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, mtase=["A", "GC"]
        )
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()

        exp2 = MethPrintExperiment.load(exp_file)
        assert exp2.mtase == ("A", "GC")


class TestWrapAttribute:
    def test_defaults_to_false(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        assert exp.wrap is False
        exp.close()

    def test_true_when_requested(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, wrap=True
        )
        assert exp.wrap is True
        exp.close()

    def test_persists_through_save_load_roundtrip(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file, wrap=True
        )
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()

        exp2 = MethPrintExperiment.load(exp_file)
        assert exp2.wrap is True


class TestMolStrand:
    def _load(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "a"),
            ("m0", 3, "chr1", "+", 0.8, "a"),
            ("m1", 2, "chr1", "-", 0.7, "a"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        return MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)

    def test_stored_at_ingest(self, tmp_path):
        exp = self._load(tmp_path)
        assert exp.raw["chr1"].test.mol_strand.tolist() == ["+", "-"]
        exp.close()

    def test_survives_save_and_load(self, tmp_path):
        exp = self._load(tmp_path)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved)
        assert reloaded.raw["chr1"].test.mol_strand.tolist() == ["+", "-"]
        reloaded.close()

    def test_derived_from_rows_without_dataset(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", 0.9, "a"),
            ("m0", 3, "chr1", "-", 0.8, "a"),
            ("m1", 2, "chr1", "-", 0.7, "a"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "a") as h:
            del h["raw_data/chr1/data/test_mol_strand"]
        reloaded = MethPrintExperiment.load(saved)
        labels = _mol_strand(reloaded, "chr1", "test")
        assert labels.tolist() == ["b", "-"]
        reloaded.close()

    def test_old_file_falls_back_to_first_row(self, tmp_path):
        exp = self._load(tmp_path)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "a") as f:
            del f["raw_data/chr1/data/test_mol_strand"]
        reloaded = MethPrintExperiment.load(saved)
        assert reloaded.raw["chr1"].test.mol_strand is None
        labels = _mol_strand(reloaded, "chr1", "test")
        assert labels.tolist() == ["+", "-"]
        reloaded.close()


_MOD_STRAND_HEADER = (
    "read_id\tref_position\tchrom\tref_strand\tref_mod_strand\t"
    "mod_qual\tmod_code\n"
)


class TestRefModStrand:
    _SEQ = "ATCGATCG"

    def _setup(self, tmp_path, rows, header=_MOD_STRAND_HEADER):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows, header=header)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(self._SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": self._SEQ})
        return chromsize, test_file, fasta_file

    def _load(self, chromsize, test_file, fasta_file, **kwargs):
        return MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
            **kwargs,
        )

    def test_opposite_strand_call_kept(self, tmp_path):
        rows = [
            ("m0", 1, "chr1", "+", "-", 0.9, "a"),
            ("m0", 5, "chr1", "+", "-", 0.8, "a"),
        ]
        exp = self._load(*self._setup(tmp_path, rows))
        test = exp.raw["chr1"].test
        assert sorted(test.data["pos"].tolist()) == [1, 5]
        assert set(test.data["strand"]) == {"-"}
        assert test.mol_strand.tolist() == ["-"]
        exp.close()

    def test_calls_on_both_strands_labelled_b(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", "+", 0.9, "a"),
            ("m0", 1, "chr1", "+", "-", 0.8, "a"),
            ("m1", 4, "chr1", "-", "+", 0.7, "a"),
        ]
        exp = self._load(*self._setup(tmp_path, rows))
        test = exp.raw["chr1"].test
        assert test.mol_strand.tolist() == ["b", "+"]
        assert sorted(test.data["pos"].tolist()) == [0, 1, 4]
        exp.close()

    def test_ref_strand_used_without_column(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.9, "a"),
            ("m1", 1, "chr1", "+", 0.9, "a"),
        ]
        with pytest.warns(UserWarning, match=r"dropped 1 molecule\(s\)"):
            exp = self._load(*self._setup(tmp_path, rows, header=TSV_HEADER))
        assert exp.raw["chr1"].test.data["pos"].tolist() == [0]
        assert exp.strand_source == "ref_strand"
        exp.close()

    def test_strand_source_ref_mod_strand(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", "-", 0.9, "a")]
        exp = self._load(*self._setup(tmp_path, rows))
        assert exp.strand_source == "ref_mod_strand"
        exp.close()

    def test_strand_source_colidx(self, tmp_path):
        rows = [("m0", 0, "chr1", "+", 0.9, "a")]
        chromsize, test_file, fasta_file = self._setup(
            tmp_path, rows, header=None
        )
        exp = self._load(
            chromsize, test_file, fasta_file, colidx=[0, 1, 2, 3, 4, 5]
        )
        assert exp.strand_source == "colidx"
        exp.close()

    def test_strand_source_mixed(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", "-", 0.9, "a")]
        chromsize, test_file, fasta_file = self._setup(tmp_path, rows)
        unmeth_file = tmp_path / "unmeth.tsv"
        write_tsv(unmeth_file, [("u0", 0, "chr1", "+", 0.1, "a")])
        meth_file = tmp_path / "meth.tsv"
        write_tsv(meth_file, [("p0", 0, "chr1", "+", 0.9, "a")])
        exp = self._load(
            chromsize,
            test_file,
            fasta_file,
            unmeth_file=unmeth_file,
            meth_file=meth_file,
        )
        assert exp.strand_source == "mixed"
        exp.close()

    def test_strand_source_from_gzip(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", "-", 0.9, "a")]
        chromsize, plain, fasta_file = self._setup(tmp_path, rows)
        test_file = tmp_path / "test.tsv.gz"
        with open(plain, "rb") as src, gzip.open(test_file, "wb") as dst:
            dst.write(src.read())
        exp = self._load(chromsize, test_file, fasta_file)
        assert exp.strand_source == "ref_mod_strand"
        assert exp.raw["chr1"].test.data["pos"].tolist() == [1]
        exp.close()

    def test_strand_source_survives_save_and_load(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", "-", 0.9, "a")]
        exp = self._load(*self._setup(tmp_path, rows))
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved)
        assert reloaded.strand_source == "ref_mod_strand"
        reloaded.close()

    def test_absent_strand_source_defaults_to_ref_strand(self, tmp_path):
        rows = [("m0", 1, "chr1", "+", "-", 0.9, "a")]
        exp = self._load(*self._setup(tmp_path, rows))
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "a") as f:
            del f.attrs["strand_source"]
        reloaded = MethPrintExperiment.load(saved)
        assert reloaded.strand_source == "ref_strand"
        reloaded.close()


class TestLazyAndScratchLifecycle:
    def test_raw_data_loaded_lazily(self, tmp_path):
        rows = _make_rows("chr1", ["m0"], [1, 2]) + _make_rows(
            "chr2", ["m0"], [1, 2]
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 100})

        with patch.object(
            MethPrintData, "_load", wraps=MethPrintData._load
        ) as spy:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )
            assert spy.call_count == 0
            exp.raw["chr1"]
            assert spy.call_count == 1
            exp.raw["chr2"]
            assert spy.call_count == 2
        exp.close()

    def test_staging_uses_lzf_and_save_uses_gzip(self, tmp_path):
        import glob

        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, _make_rows("chr1", ["m0", "m1"], [10, 20]))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})
        key = "raw_data/chr1/data/test_data/int_pos"

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        (staging,) = glob.glob(f"{exp.resolve_tmp_dir()}/*.h5")
        with h5py.File(staging, "r") as f:
            assert f[key].compression == "lzf"
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "r") as f:
            assert f[key].compression == "gzip"

    def test_scratch_dir_cleaned_up_on_close(self, tmp_path):
        import os

        rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=test_file
        )
        tmp_dir = exp.resolve_tmp_dir()
        assert os.path.isdir(tmp_dir)
        exp.close()
        assert not os.path.exists(tmp_dir)

    @pytest.mark.usefixtures("isolated_tempdir")
    def test_staging_dir_cleaned_up_when_load_raw_raises(self, tmp_path):
        import os
        import tempfile

        test_rows = _make_rows("chr1", ["m0"], [1, 2])
        unmeth_rows = _make_rows("chr2", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        unmeth_file = tmp_path / "unmeth.tsv"
        write_tsv(test_file, test_rows)
        write_tsv(unmeth_file, unmeth_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 100})

        before = set(os.listdir(tempfile.gettempdir()))
        with pytest.raises(ValueError):
            MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                unmeth_file=unmeth_file,
            )
        after = set(os.listdir(tempfile.gettempdir()))
        leaked = [d for d in after - before if d.startswith("catella_")]
        assert not leaked

    @pytest.mark.usefixtures("isolated_tempdir")
    def test_staging_dir_cleaned_up_on_keyboard_interrupt(self, tmp_path):
        import os
        import tempfile

        test_rows = _make_rows("chr1", ["m0"], [1, 2])
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, test_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        before = set(os.listdir(tempfile.gettempdir()))
        with (
            patch(
                "catella.experiment._ingest._stream_rows_to_staging",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )
        after = set(os.listdir(tempfile.gettempdir()))
        leaked = [d for d in after - before if d.startswith("catella_")]
        assert not leaked


def _raw_snapshot(exp, regions):
    # Comparable snapshot of an experiment's raw data across sources
    # actually present (test, and unmeth/meth if given).
    snapshot = {}
    for region in regions:
        raw = exp.raw[region]
        snapshot[region] = {}
        for src, source in raw.sources.items():
            data = source.data.sort_values(["mol_index", "pos"]).reset_index(
                drop=True
            )
            snapshot[region][src] = (sorted(source.mol_id), data)
    return snapshot


def _assert_snapshots_equal(a, b):
    assert a.keys() == b.keys()
    for region in a:
        assert a[region].keys() == b[region].keys()
        for src in a[region]:
            ids_a, df_a = a[region][src]
            ids_b, df_b = b[region][src]
            assert ids_a == ids_b
            pd.testing.assert_frame_equal(df_a, df_b)


class TestParallelReading:
    @pytest.mark.parametrize("nworker", [1, 3])
    def test_warnings_attributed_to_caller_in_file_order(
        self, tmp_path, nworker
    ):
        files = {}
        for name in ("test", "unmeth", "meth"):
            files[name] = tmp_path / f"{name}.tsv"
            write_tsv(
                files[name],
                [
                    (f"{name}0", 0, "chr1", "+", 0.5, "a"),
                    (f"{name}0", 1, "chr1", "+", 0.5, "m"),
                ],
            )
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "AAAA"})
        with pytest.warns(UserWarning) as record:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=files["test"],
                unmeth_file=files["unmeth"],
                meth_file=files["meth"],
                fasta_file=fasta_file,
                mtase="A",
                nworker=nworker,
            )
        dropped = [w for w in record if "mod_code" in str(w.message)]
        assert [str(w.message).rsplit(" ", 1)[-1] for w in dropped] == [
            str(files[name]) for name in ("test", "unmeth", "meth")
        ]
        assert all(w.filename == __file__ for w in dropped)
        exp.close()

    def test_nworker_matches_sequential(self, tmp_path):
        test_rows = _make_rows(
            "chr1", [f"t{i}" for i in range(6)], [1, 2, 3], seed=0
        ) + _make_rows("chr2", [f"t{i}" for i in range(4)], [1, 2], seed=1)
        unmeth_rows = _make_rows(
            "chr1", [f"u{i}" for i in range(6)], [1, 2, 3], seed=2
        ) + _make_rows("chr2", [f"u{i}" for i in range(4)], [1, 2], seed=3)
        meth_rows = _make_rows(
            "chr1", [f"m{i}" for i in range(6)], [1, 2, 3], seed=4
        ) + _make_rows("chr2", [f"m{i}" for i in range(4)], [1, 2], seed=5)
        test_file = tmp_path / "test.tsv"
        unmeth_file = tmp_path / "unmeth.tsv"
        meth_file = tmp_path / "meth.tsv"
        write_tsv(test_file, test_rows)
        write_tsv(unmeth_file, unmeth_rows)
        write_tsv(meth_file, meth_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 50})

        exp1 = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            unmeth_file=unmeth_file,
            meth_file=meth_file,
            chunk_size=3,
            nworker=1,
        )
        snap1 = _raw_snapshot(exp1, ["chr1", "chr2"])
        exp1.close()

        exp3 = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            unmeth_file=unmeth_file,
            meth_file=meth_file,
            chunk_size=3,
            nworker=3,
        )
        snap3 = _raw_snapshot(exp3, ["chr1", "chr2"])
        exp3.close()

        _assert_snapshots_equal(snap1, snap3)

    def test_seeded_downsampling_deterministic_across_nworker(self, tmp_path):
        test_rows = _make_rows(
            "chr1", [f"t{i}" for i in range(20)], [1, 2], seed=0
        )
        unmeth_rows = _make_rows(
            "chr1", [f"u{i}" for i in range(20)], [1, 2], seed=1
        )
        test_file = tmp_path / "test.tsv"
        unmeth_file = tmp_path / "unmeth.tsv"
        write_tsv(test_file, test_rows)
        write_tsv(unmeth_file, unmeth_rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})

        def run(nworker):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize,
                test_file=test_file,
                unmeth_file=unmeth_file,
                max_nmol=5,
                seed=7,
                chunk_size=3,
                nworker=nworker,
            )
            snapshot = _raw_snapshot(exp, ["chr1"])
            exp.close()
            return snapshot

        snap_1a = run(1)
        snap_1b = run(1)
        snap_3 = run(3)
        _assert_snapshots_equal(snap_1a, snap_1b)
        _assert_snapshots_equal(snap_1a, snap_3)

    def test_gzip_input_matches_plain(self, tmp_path):
        import gzip

        rows = _make_rows(
            "chr1", ["t0", "t1", "t2"], [1, 2, 3], seed=0
        ) + _make_rows("chr2", ["t0", "t1"], [5, 15], seed=1)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100, "chr2": 50})

        plain_file = tmp_path / "test.tsv"
        write_tsv(plain_file, rows)
        exp_plain = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=plain_file, chunk_size=3
        )
        snap_plain = _raw_snapshot(exp_plain, ["chr1", "chr2"])
        exp_plain.close()

        gz_file = tmp_path / "test.tsv.gz"
        with gzip.open(gz_file, "wt") as f:
            f.write(TSV_HEADER)
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")
        exp_gz = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=gz_file, chunk_size=3
        )
        snap_gz = _raw_snapshot(exp_gz, ["chr1", "chr2"])
        exp_gz.close()

        _assert_snapshots_equal(snap_plain, snap_gz)


_ALIGN_HEADER = (
    "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\t"
    "alignment_start\talignment_end\n"
)


def _extent_setup(tmp_path, rows, header=TSV_HEADER, sizes=None, name="t"):
    data_file = tmp_path / f"{name}.tsv"
    write_tsv(data_file, rows, header=header)
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, sizes or {"chr1": 100})
    return chromsize, data_file


def _extent(raw, src="test"):
    source = raw.sources[src]
    return source.mol_start.tolist(), source.mol_end.tolist()


class TestReadExtents:
    def test_from_alignment_columns(self, tmp_path):
        rows = [
            ("m0", 12, "chr1", "+", 0.9, "a", 10, 40),
            ("m0", 30, "chr1", "+", 0.8, "a", 10, 40),
            ("m1", 60, "chr1", "-", 0.7, "a", 55, 90),
        ]
        chromsize, f = _extent_setup(tmp_path, rows, header=_ALIGN_HEADER)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        assert _extent(exp.raw["chr1"]) == ([10, 55], [40, 90])
        exp.close()

    def test_fallback_to_first_and_last_row(self, tmp_path):
        rows = [
            ("m0", 12, "chr1", "+", 0.9, "a"),
            ("m0", 30, "chr1", "+", 0.8, "a"),
            ("m1", 60, "chr1", "+", 0.7, "a"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        assert _extent(exp.raw["chr1"]) == ([12, 60], [31, 61])
        exp.close()

    def test_filtered_rows_keep_extent(self, tmp_path):
        rows = [
            ("m0", 5, "chr1", "+", 0.9, "-"),
            ("m0", 20, "chr1", "+", 0.8, "a"),
            ("m0", 50, "chr1", "+", 0.7, "-"),
            ("m1", 70, "chr1", "+", 0.7, "-"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        with pytest.warns(UserWarning, match=r"dropped 1 molecule\(s\)"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f
            )
        raw = exp.raw["chr1"]
        assert _extent(raw) == ([5], [51])
        assert raw.test.data["pos"].tolist() == [20]
        exp.close()

    def test_clipped_to_region(self, tmp_path):
        rows = [("m0", 5, "chr1", "+", 0.9, "a", -3, 140)]
        chromsize, f = _extent_setup(tmp_path, rows, header=_ALIGN_HEADER)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        assert _extent(exp.raw["chr1"]) == ([0], [100])
        exp.close()

    def test_out_of_bounds_rows_do_not_widen_fallback(self, tmp_path):
        rows = [
            ("m0", -1, "chr1", "+", 0.9, "a"),
            ("m0", 7, "chr1", "+", 0.8, "a"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        with pytest.warns(UserWarning, match="dropped 1 row"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f
            )
        assert _extent(exp.raw["chr1"]) == ([7], [8])
        exp.close()

    def test_chunks_do_not_change_extent(self, tmp_path):
        rows = [("m0", p, "chr1", "+", 0.5, "a") for p in (40, 3, 77, 15)]
        chromsize, f = _extent_setup(tmp_path, rows)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, chunk_size=1
        )
        assert _extent(exp.raw["chr1"]) == ([3], [78])
        exp.close()

    def test_colidx_with_alignment_columns(self, tmp_path):
        rows = [("m0", 12, "chr1", "+", 0.9, "a", 10, 40)]
        chromsize, f = _extent_setup(tmp_path, rows, header=None)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=f,
            colidx=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        assert _extent(exp.raw["chr1"]) == ([10], [40])
        exp.close()

    def test_colidx_without_alignment_columns(self, tmp_path):
        rows = [("m0", 12, "chr1", "+", 0.9, "a", 10, 40)]
        chromsize, f = _extent_setup(tmp_path, rows, header=None)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, colidx=[0, 1, 2, 3, 4, 5]
        )
        assert _extent(exp.raw["chr1"]) == ([12], [13])
        exp.close()

    def test_none_with_wrap(self, tmp_path):
        rows = [("m0", 12, "chr1", "+", 0.9, "a", 10, 40)]
        chromsize, f = _extent_setup(tmp_path, rows, header=_ALIGN_HEADER)
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, wrap=True
        )
        raw = exp.raw["chr1"]
        assert raw.test.mol_start is None
        assert raw.test.mol_end is None
        exp.close()

    def test_multi_file_stores_each_source(self, tmp_path):
        test_rows = [("m0", 12, "chr1", "+", 0.9, "a", 10, 40)]
        ctrl_rows = [("u0", 50, "chr1", "+", 0.1, "a", 45, 95)]
        chromsize, f = _extent_setup(
            tmp_path, test_rows, header=_ALIGN_HEADER
        )
        _, uf = _extent_setup(
            tmp_path, ctrl_rows, header=_ALIGN_HEADER, name="u"
        )
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, unmeth_file=uf
        )
        raw = exp.raw["chr1"]
        assert _extent(raw) == ([10], [40])
        assert _extent(raw, "unmeth") == ([45], [95])
        assert raw.meth is None
        exp.close()

    def test_save_load_roundtrip(self, tmp_path):
        rows = [
            ("m0", 12, "chr1", "+", 0.9, "a", 10, 40),
            ("m1", 60, "chr1", "-", 0.7, "a", 55, 90),
        ]
        chromsize, f = _extent_setup(tmp_path, rows, header=_ALIGN_HEADER)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved)
        raw = reloaded.raw["chr1"]
        assert _extent(raw) == ([10, 55], [40, 90])
        assert raw.test.mol_start.dtype == np.int64
        reloaded.close()

    def test_old_file_without_extents_loads(self, tmp_path):
        import h5py

        rows = [("m0", 12, "chr1", "+", 0.9, "a", 10, 40)]
        chromsize, f = _extent_setup(tmp_path, rows, header=_ALIGN_HEADER)
        exp = MethPrintExperiment.load_raw(chromsize=chromsize, test_file=f)
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        with h5py.File(saved, "a") as h5:
            gdata = h5["raw_data/chr1/data"]
            del gdata["test_mol_start"]
            del gdata["test_mol_end"]
        reloaded = MethPrintExperiment.load(saved)
        raw = reloaded.raw["chr1"]
        assert raw.test.mol_start is None
        assert raw.test.mol_end is None
        assert list(raw.test.mol_id) == ["m0"]
        reloaded.close()


_GAP_HEADER = (
    "read_id\tforward_read_position\tref_position\tchrom\tref_strand\t"
    "mod_qual\tmod_code\n"
)


def _gap_rows():
    return [
        ("m0", 0, 10, "chr1", "+", 0.9, "a"),
        ("m0", 4, 14, "chr1", "+", 0.8, "-"),
        ("m0", 10, 60, "chr1", "+", 0.7, "a"),
        ("m1", 50, 20, "chr1", "-", 0.6, "a"),
        ("m1", 45, 25, "chr1", "-", 0.5, "a"),
    ]


def _gaps(raw, src="test"):
    source = raw.sources[src]
    return source.gaps.tolist(), source.gap_offset.tolist()


class TestInternalGaps:
    def _load(self, tmp_path, rows=None, header=_GAP_HEADER, **kwargs):
        chromsize, f = _extent_setup(
            tmp_path, rows or _gap_rows(), header=header
        )
        return MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, **kwargs
        )

    def test_inferred_from_read_positions(self, tmp_path):
        exp = self._load(tmp_path)
        assert _gaps(exp.raw["chr1"]) == ([[15, 60]], [0, 1, 1])
        exp.close()

    def test_canonical_rows_used_before_filtering(self, tmp_path):
        rows = _gap_rows()
        rows[1] = ("m0", 4, 50, "chr1", "+", 0.8, "-")
        exp = self._load(tmp_path, rows)
        raw = exp.raw["chr1"]
        assert _gaps(raw) == ([[11, 50]], [0, 1, 1])
        assert 50 not in raw.test.data["pos"].tolist()
        exp.close()

    def test_min_gap_threshold(self, tmp_path):
        exp = self._load(tmp_path, min_gap=50)
        assert _gaps(exp.raw["chr1"]) == ([], [0, 0, 0])
        exp.close()

    def test_min_gap_none_records_nothing(self, tmp_path):
        exp = self._load(tmp_path, min_gap=None)
        raw = exp.raw["chr1"]
        assert raw.test.gaps is None
        assert raw.test.gap_offset is None
        exp.close()

    @pytest.mark.parametrize("bad", [0, -5, 2.5, True, "20"])
    def test_invalid_min_gap_raises(self, tmp_path, bad):
        with pytest.raises(ValueError, match="min_gap must be None"):
            self._load(tmp_path, min_gap=bad)

    def test_no_read_position_column_records_nothing(self, tmp_path):
        rows = [r[:1] + r[2:] for r in _gap_rows()]
        exp = self._load(tmp_path, rows, header=TSV_HEADER)
        assert exp.raw["chr1"].test.gaps is None
        exp.close()

    def test_none_with_wrap(self, tmp_path):
        exp = self._load(tmp_path, wrap=True)
        assert exp.raw["chr1"].test.gaps is None
        exp.close()

    def test_unordered_molecule_warns(self, tmp_path):
        rows = _gap_rows() + [("m0", 12, 30, "chr1", "+", 0.4, "a")]
        with pytest.warns(UserWarning, match="not ordered"):
            exp = self._load(tmp_path, rows)
        assert _gaps(exp.raw["chr1"]) == ([], [0, 0, 0])
        exp.close()

    def test_chunks_do_not_change_gaps(self, tmp_path):
        exp = self._load(tmp_path, chunk_size=1)
        assert _gaps(exp.raw["chr1"]) == ([[15, 60]], [0, 1, 1])
        exp.close()

    def test_multi_file_and_save_load(self, tmp_path):
        chromsize, f = _extent_setup(tmp_path, _gap_rows(), header=_GAP_HEADER)
        ctrl = [
            ("u0", 0, 5, "chr1", "+", 0.1, "a"),
            ("u0", 3, 70, "chr1", "+", 0.1, "a"),
        ]
        _, uf = _extent_setup(tmp_path, ctrl, header=_GAP_HEADER, name="u")
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, unmeth_file=uf
        )
        saved = tmp_path / "exp.h5"
        exp.save(saved)
        exp.close()
        reloaded = MethPrintExperiment.load(saved)
        raw = reloaded.raw["chr1"]
        assert _gaps(raw) == ([[15, 60]], [0, 1, 1])
        assert _gaps(raw, "unmeth") == ([[6, 70]], [0, 1])
        assert raw.meth is None
        reloaded.close()


def _bed_line(region, start, end, name, sizes, starts):
    return (
        f"{region}\t{start}\t{end}\t{name}\t60\t+\t{start}\t{end}\t"
        f"0\t{len(sizes)}\t{','.join(map(str, sizes))},\t"
        f"{','.join(map(str, starts))},\n"
    )


def _write_bed(path, lines):
    with open(path, "w") as f:
        f.writelines(_bed_line(*line) for line in lines)
    return path


class TestGapsBed:
    def _load(self, tmp_path, bed_lines, rows=None, header=_GAP_HEADER, **kw):
        chromsize, f = _extent_setup(
            tmp_path, rows or _gap_rows(), header=header
        )
        bed = _write_bed(tmp_path / "reads.bed", bed_lines)
        return MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=f, gaps_bed=bed, **kw
        )

    def test_listed_molecule_uses_bed_blocks(self, tmp_path):
        lines = [
            ("chr1", 0, 70, "m0", [10, 5], [0, 65]),
            ("chr1", 20, 120, "m1", [10, 30], [0, 70]),
        ]
        exp = self._load(tmp_path, lines)
        assert _gaps(exp.raw["chr1"]) == ([[10, 65], [30, 90]], [0, 1, 2])
        exp.close()

    def test_unlisted_molecule_keeps_inferred_gaps(self, tmp_path):
        lines = [("chr1", 20, 120, "m1", [10, 30], [0, 70])]
        with pytest.warns(UserWarning, match="inferred from rows"):
            exp = self._load(tmp_path, lines)
        assert _gaps(exp.raw["chr1"]) == ([[15, 60], [30, 90]], [0, 1, 2])
        exp.close()

    def test_short_bed_gap_ignored(self, tmp_path):
        lines = [
            ("chr1", 0, 70, "m0", [10, 50], [0, 20]),
            ("chr1", 20, 120, "m1", [10, 30], [0, 70]),
        ]
        exp = self._load(tmp_path, lines)
        assert _gaps(exp.raw["chr1"]) == ([[30, 90]], [0, 0, 1])
        exp.close()

    def test_multi_line_molecule_counts_as_unlisted(self, tmp_path):
        lines = [
            ("chr1", 0, 70, "m0", [10, 5], [0, 65]),
            ("chr1", 20, 120, "m1", [10, 30], [0, 70]),
            ("chr1", 20, 60, "m1", [40], [0]),
        ]
        with pytest.warns(UserWarning, match="1 listed more than once"):
            exp = self._load(tmp_path, lines)
        assert _gaps(exp.raw["chr1"]) == ([[10, 65]], [0, 1, 1])
        exp.close()

    def test_without_read_position_column(self, tmp_path):
        rows = [r[:1] + r[2:] for r in _gap_rows()]
        lines = [("chr1", 20, 120, "m1", [10, 30], [0, 70])]
        with pytest.warns(UserWarning, match="not recorded"):
            exp = self._load(tmp_path, lines, rows=rows, header=TSV_HEADER)
        assert _gaps(exp.raw["chr1"]) == ([[30, 90]], [0, 0, 1])
        exp.close()

    @pytest.mark.parametrize(
        "kw", [{"wrap": True}, {"min_gap": None}], ids=["wrap", "no_gap"]
    )
    def test_invalid_combination_raises(self, tmp_path, kw):
        with pytest.raises(ValueError, match="gaps_bed requires"):
            self._load(tmp_path, [], **kw)


_INTERVALS = [("chr1", 10, 40, "A"), ("chr1", 25, 70, "B", "-")]


def _interval_rows():
    return (
        _make_rows("chr1", ["m0"], [12, 30])
        + _make_rows("chr1", ["m1"], [60])
        + _make_rows("chr2", ["m2"], [5])
    )


class TestIntervalRegions:
    def _load(self, tmp_path, rows=None, regions=None, **kwargs):
        chromsize, f = _extent_setup(
            tmp_path,
            rows or _interval_rows(),
            sizes={"chr1": 100, "chr2": 50},
        )
        return MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=f,
            regions=regions or _INTERVALS,
            **kwargs,
        )

    def test_rows_split_and_shifted(self, tmp_path):
        exp = self._load(tmp_path)
        assert exp.regions == ("A", "B")
        a, b = exp.raw["A"], exp.raw["B"]
        assert (a.nbp, b.nbp) == (30, 45)
        assert a.test.mol_id.tolist() == ["m0"]
        assert a.test.data["pos"].tolist() == [2, 20]
        assert b.test.mol_id.tolist() == ["m0", "m1"]
        assert b.test.data["pos"].tolist() == [5, 35]
        exp.close()

    @pytest.mark.parametrize("chunk_size", [1, 1000000])
    def test_extents_use_rows_outside_region(self, tmp_path, chunk_size):
        exp = self._load(tmp_path, chunk_size=chunk_size)
        assert _extent(exp.raw["A"]) == ([2], [21])
        assert _extent(exp.raw["B"]) == ([0, 35], [6, 36])
        exp.close()

    def test_coords(self, tmp_path):
        exp = self._load(tmp_path)
        assert exp.raw["B"].coords == Region("chr1", 25, 70, "B", "-")
        assert exp.region_coords.loc["B"].tolist() == [
            "chr1", 25, 70, "-", 45
        ]
        exp.close()

    def test_bed_file(self, tmp_path):
        bed = tmp_path / "regions.bed"
        bed.write_text("chr1\t10\t40\tA\n")
        exp = self._load(tmp_path, regions=bed)
        assert exp.regions == ("A",)
        assert exp.raw["A"].test.data["pos"].tolist() == [2, 20]
        exp.close()

    def test_refseq_sliced(self, tmp_path):
        seq = "ACGT" * 25
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": seq, "chr2": "A" * 50})
        exp = self._load(tmp_path, fasta_file=fasta)
        assert exp.raw["A"].refseq == seq[10:40]
        assert exp.raw["B"].refseq == seq[25:70]
        exp.close()

    def test_fasta_length_mismatch_raises(self, tmp_path):
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "A" * 90})
        with pytest.raises(ValueError, match="does not match"):
            self._load(tmp_path, fasta_file=fasta)

    def test_gap_across_region_start(self, tmp_path):
        chromsize, f = _extent_setup(
            tmp_path, _gap_rows(), header=_GAP_HEADER
        )
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=f,
            regions=[("chr1", 30, 80, "R")],
        )
        raw = exp.raw["R"]
        assert raw.test.mol_id.tolist() == ["m0"]
        assert _gaps(raw) == ([[0, 30]], [0, 1])
        assert _extent(raw) == ([0], [31])
        exp.close()

    def test_gaps_bed_shifted(self, tmp_path):
        chromsize, f = _extent_setup(
            tmp_path, _gap_rows(), header=_GAP_HEADER
        )
        bed = _write_bed(
            tmp_path / "reads.bed", [("chr1", 0, 70, "m0", [10, 5], [0, 65])]
        )
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize,
            test_file=f,
            regions=[("chr1", 30, 80, "R")],
            gaps_bed=bed,
        )
        assert _gaps(exp.raw["R"]) == ([[0, 35]], [0, 1])
        exp.close()

    def test_unknown_chrom_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not found in chromsize"):
            self._load(tmp_path, regions=[("chr9", 0, 10)])

    def test_end_past_chrom_raises(self, tmp_path):
        with pytest.raises(ValueError, match="past the end of 'chr1'"):
            self._load(tmp_path, regions=[("chr1", 90, 120)])

    def test_wrap_raises(self, tmp_path):
        with pytest.raises(ValueError, match="require wrap=False"):
            self._load(tmp_path, wrap=True)

    def test_region_without_reads_dropped(self, tmp_path):
        regions = [*_INTERVALS, ("chr2", 40, 50, "E")]
        with pytest.warns(UserWarning, match="dropped 1 region.*'E'"):
            exp = self._load(tmp_path, regions=regions)
        assert exp.regions == ("A", "B")
        exp.close()

    def test_region_without_control_dropped(self, tmp_path):
        ctrl = tmp_path / "unmeth.tsv"
        write_tsv(ctrl, _make_rows("chr1", ["u0"], [15]))
        with pytest.warns(UserWarning, match="dropped 1 region.*'B'"):
            exp = self._load(tmp_path, unmeth_file=ctrl)
        assert exp.regions == ("A",)
        assert exp.raw["A"].unmeth.mol_id.tolist() == ["u0"]
        exp.close()

    def test_no_region_kept_raises(self, tmp_path):
        with pytest.raises(ValueError, match="no region has molecules"):
            self._load(tmp_path, regions=[("chr2", 40, 50, "E")])


class TestMinOverlap:
    def _load(self, tmp_path, rows=None, regions=None, **kwargs):
        return TestIntervalRegions()._load(tmp_path, rows, regions, **kwargs)

    def test_short_overlap_dropped(self, tmp_path):
        exp = self._load(tmp_path, min_overlap=6)
        assert exp.raw["A"].test.mol_id.tolist() == ["m0"]
        assert exp.raw["B"].test.mol_id.tolist() == ["m0"]
        exp.close()

    def test_region_left_empty_dropped(self, tmp_path):
        with pytest.warns(UserWarning, match="dropped 1 region.*'B'"):
            exp = self._load(tmp_path, min_overlap=7)
        assert exp.regions == ("A",)
        exp.close()

    def test_filter_before_sampling(self, tmp_path):
        short = [f"s{i}" for i in range(10)]
        long = ["l0", "l1", "l2"]
        rows = _make_rows("chr1", short, [30]) + _make_rows(
            "chr1", long, [26, 60]
        )
        exp = self._load(
            tmp_path,
            rows=rows,
            regions=[("chr1", 25, 70, "B")],
            min_overlap=10,
            max_nmol=2,
            seed=0,
        )
        kept = exp.raw["B"].test.mol_id.tolist()
        assert len(kept) == 2
        assert set(kept) <= set(long)
        exp.close()

    @pytest.mark.parametrize("bad", [-1, 2.5, True, "5"])
    def test_invalid_value_raises(self, tmp_path, bad):
        with pytest.raises(ValueError, match="min_overlap must be"):
            self._load(tmp_path, min_overlap=bad)

    def test_wrap_raises(self, tmp_path):
        chromsize, f = _extent_setup(tmp_path, _make_rows("chr1", ["m"], [1]))
        with pytest.raises(ValueError, match="min_overlap requires"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f, wrap=True, min_overlap=1
            )


class TestEmptyMolecules:
    def test_wrong_code_molecule_dropped(self, tmp_path):
        rows = [
            ("m0", 0, "chr1", "+", 0.9, "m"),
            ("m1", 1, "chr1", "+", 0.8, "a"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        fasta = tmp_path / "ref.fa"
        write_fasta(fasta, {"chr1": "A" * 100})
        with pytest.warns(UserWarning) as record:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f, fasta_file=fasta, mtase="A"
            )
        messages = [str(w.message) for w in record]
        assert any("dropped 1 molecule(s)" in m for m in messages)
        assert any("dropped 1 call(s)" in m for m in messages)
        assert exp.raw["chr1"].test.mol_id.tolist() == ["m1"]
        exp.close()

    def test_max_nmol_counts_only_kept(self, tmp_path):
        rows = [(f"e{i}", 1, "chr1", "+", 0.9, "-") for i in range(5)]
        rows += [(f"k{i}", 2, "chr1", "+", 0.8, "a") for i in range(3)]
        chromsize, f = _extent_setup(tmp_path, rows)
        with pytest.warns(UserWarning, match=r"dropped 5 molecule\(s\)"):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f, max_nmol=3, seed=0
            )
        assert exp.raw["chr1"].test.mol_id.tolist() == ["k0", "k1", "k2"]
        exp.close()

    def test_region_without_kept_calls_omitted(self, tmp_path):
        rows = [
            ("m0", 12, "chr1", "+", 0.9, "a"),
            ("m1", 60, "chr1", "+", 0.8, "-"),
        ]
        chromsize, f = _extent_setup(tmp_path, rows)
        with pytest.warns(UserWarning) as record:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=f, regions=_INTERVALS
            )
        messages = [str(w.message) for w in record]
        assert any("dropped 1 molecule(s)" in m for m in messages)
        assert any("dropped 1 region(s)" in m for m in messages)
        assert exp.regions == ("A",)
        exp.close()

    def test_warning_names_original_gzip_file(self, tmp_path):
        plain = tmp_path / "plain.tsv"
        write_tsv(
            plain,
            [
                ("m0", 1, "chr1", "+", 0.9, "-"),
                ("m1", 2, "chr1", "+", 0.8, "a"),
            ],
        )
        test_file = tmp_path / "test.tsv.gz"
        with open(plain, "rb") as src, gzip.open(test_file, "wb") as dst:
            dst.write(src.read())
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 100})
        with pytest.warns(UserWarning, match="molecule") as record:
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=test_file
            )
        message = next(
            str(w.message) for w in record if "molecule" in str(w.message)
        )
        assert message.endswith(f"in {test_file}")
        exp.close()


def _ranged_rows(nmol=12):
    rng = np.random.default_rng(3)
    rows = []
    for m in range(nmol):
        chrom = "chr1" if m % 3 else "chr2"
        strand = "+" if m % 2 else "-"
        ref, read = 5 + 7 * m, 0
        for _ in range(6):
            code = "-" if rng.random() < 0.2 else "a"
            qual = round(float(rng.random()), 3)
            rows.append((f"m{m:02d}", read, ref, chrom, strand, qual, code))
            ref += 40 if rng.random() < 0.3 else 3
            read += 3
    return rows


class TestBoundedRanges:
    def _load(self, data_file, chromsize, max_bytes, **kwargs):
        target = "catella.experiment._rawfile._MAX_CHUNK_BYTES"
        with patch(target, max_bytes):
            exp = MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=data_file, **kwargs
            )
        snap = _raw_snapshot(exp, sorted(exp.regions))
        extra = {}
        for region in sorted(exp.regions):
            src = exp.raw[region].test
            extra[region] = (
                None if src.gaps is None else src.gaps.tolist(),
                None if src.gap_offset is None else src.gap_offset.tolist(),
                None if src.mol_start is None else src.mol_start.tolist(),
                list(src.mol_strand),
            )
        exp.close()
        return snap, extra

    def _assert_same(self, data_file, chromsize, **kwargs):
        whole = self._load(data_file, chromsize, 1 << 30, **kwargs)
        split = self._load(data_file, chromsize, 200, **kwargs)
        _assert_snapshots_equal(split[0], whole[0])
        assert split[1] == whole[1]

    def _files(self, tmp_path, header=_GAP_HEADER):
        return _extent_setup(
            tmp_path,
            _ranged_rows(),
            header=header,
            sizes={"chr1": 400, "chr2": 300},
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"max_nmol": 3, "seed": 7},
            {"max_nmol": 4, "seed": 1, "balance_strand": True},
            {"wrap": True},
            {"mtase": "A"},
        ],
    )
    def test_many_ranges_match_one(self, tmp_path, kwargs):
        chromsize, data_file = self._files(tmp_path)
        self._assert_same(data_file, chromsize, **kwargs)

    def test_headerless_colidx(self, tmp_path):
        chromsize, data_file = self._files(tmp_path, header="")
        self._assert_same(data_file, chromsize, colidx=[0, 2, 3, 4, 5, 6])

    def test_gzip_input(self, tmp_path):
        chromsize, data_file = self._files(tmp_path)
        gz_file = tmp_path / "t.tsv.gz"
        with open(data_file, "rb") as src, gzip.open(gz_file, "wb") as dst:
            dst.write(src.read())
        self._assert_same(gz_file, chromsize)

    def test_small_limit_splits_into_many_ranges(self, tmp_path):
        from catella.experiment import _rawfile

        chromsize, data_file = self._files(tmp_path)
        seen = []
        real = _rawfile._read_ranges

        def spy(*args, **kwargs):
            out = real(*args, **kwargs)
            seen.append(out)
            return out

        with patch.object(_rawfile, "_read_ranges", spy):
            self._load(data_file, chromsize, 200)
        assert seen
        assert all(len(ranges) > 3 for ranges in seen)


@contextlib.contextmanager
def _inline_pool(nworker, ingest_kwargs):
    from catella.experiment import _ingest

    _ingest._init_reader(_ingest._reader_static(ingest_kwargs))
    yield SimpleNamespace(map=map)


def _load_parted(chromsize, data_file, nworker, *, inline=True, **kwargs):
    from catella.experiment import _ingest, _rawfile

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(_rawfile, "_MAX_CHUNK_BYTES", 200))
        stack.enter_context(patch.object(_rawfile, "_MIN_PART_BYTES", 1))
        if inline:
            stack.enter_context(
                patch(
                    "catella.experiment.methdata._read_pool", _inline_pool
                )
            )
        spy = stack.enter_context(
            patch.object(
                _ingest, "_stream_in_parts", wraps=_ingest._stream_in_parts
            )
        )
        record = stack.enter_context(warnings.catch_warnings(record=True))
        warnings.simplefilter("always")
        exp = MethPrintExperiment.load_raw(
            chromsize=chromsize, test_file=data_file, nworker=nworker, **kwargs
        )
    snap = _raw_snapshot(exp, sorted(exp.regions))
    extra = {}
    for region in sorted(exp.regions):
        src = exp.raw[region].test
        extra[region] = (
            None if src.gaps is None else src.gaps.tolist(),
            None if src.gap_offset is None else src.gap_offset.tolist(),
            None if src.mol_start is None else src.mol_start.tolist(),
            None if src.mol_end is None else src.mol_end.tolist(),
            list(src.mol_strand),
        )
    exp.close()
    messages = [str(w.message) for w in record]
    return snap, extra, messages, spy.call_count


class TestPartedReading:
    def _files(self, tmp_path, rows=None, header=_GAP_HEADER):
        return _extent_setup(
            tmp_path,
            _ranged_rows(24) if rows is None else rows,
            header=header,
            sizes={"chr1": 400, "chr2": 300},
        )

    def _assert_same(self, chromsize, data_file, nfile=1, **kwargs):
        serial = _load_parted(chromsize, data_file, 1, **kwargs)
        parted = _load_parted(chromsize, data_file, 3, **kwargs)
        assert serial[3] == 0
        assert parted[3] == nfile
        _assert_snapshots_equal(parted[0], serial[0])
        assert parted[1] == serial[1]
        assert parted[2] == serial[2]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"max_nmol": 3, "seed": 7},
            {"max_nmol": 4, "seed": 1, "balance_strand": True},
            {"wrap": True},
            {"mtase": "A"},
            {"min_overlap": 20},
            {"min_gap": None},
        ],
    )
    def test_parts_match_serial(self, tmp_path, kwargs):
        chromsize, data_file = self._files(tmp_path)
        self._assert_same(chromsize, data_file, **kwargs)

    def test_headerless_colidx(self, tmp_path):
        chromsize, data_file = self._files(tmp_path, header="")
        self._assert_same(chromsize, data_file, colidx=[0, 2, 3, 4, 5, 6])

    def test_gzip_input(self, tmp_path):
        chromsize, data_file = self._files(tmp_path)
        gz_file = tmp_path / "t.tsv.gz"
        with open(data_file, "rb") as src, gzip.open(gz_file, "wb") as dst:
            dst.write(src.read())
        self._assert_same(chromsize, gz_file)

    def test_bgzf_input(self, tmp_path):
        from catella.experiment import _rawfile

        chromsize, data_file = self._files(tmp_path)
        gz_file = write_bgzf(tmp_path / "t.tsv.gz", data_file.read_bytes(), 97)
        with (
            patch.object(_rawfile, "_BGZF_RUN_BYTES", 200),
            patch.object(
                _rawfile, "_decompress_bgzf", wraps=_rawfile._decompress_bgzf
            ) as spy,
        ):
            self._assert_same(chromsize, gz_file)
        assert spy.call_count == 1
        offsets = spy.call_args.args[2][0]
        assert len(set((offsets // 200).tolist())) > 1

    def test_controls_with_seed(self, tmp_path):
        chromsize, data_file = self._files(tmp_path)
        self._assert_same(
            chromsize,
            data_file,
            nfile=3,
            unmeth_file=data_file,
            meth_file=data_file,
            max_nmol=3,
            seed=2,
        )

    def test_non_contiguous_read_warns_and_matches_serial(self, tmp_path):
        rows = _ranged_rows(24)
        rows += [
            ("m01", 30, 350, "chr1", "+", 0.5, "a"),
            ("m01", 33, 353, "chr1", "+", 0.6, "a"),
        ]
        chromsize, data_file = self._files(tmp_path, rows)
        serial = _load_parted(chromsize, data_file, 1)
        parted = _load_parted(chromsize, data_file, 3)
        assert parted[3] == 0
        _assert_snapshots_equal(parted[0], serial[0])
        assert parted[1] == serial[1]
        extra = [m for m in parted[2] if m not in serial[2]]
        assert len(extra) == 1
        assert "not contiguous" in extra[0]

    def test_repeated_mod_code_raises_as_serial(self, tmp_path):
        rows = _ranged_rows(24)
        last = max(i for i, r in enumerate(rows) if r[0] == "m20")
        rows.insert(last + 1, rows[last])
        chromsize, data_file = self._files(tmp_path, rows)
        errors = []
        for nworker in (1, 3):
            with pytest.raises(ValueError, match="repeat") as info:
                _load_parted(chromsize, data_file, nworker)
            errors.append(str(info.value))
        assert errors[0] == errors[1]

    def test_mixed_mod_codes_raise_as_serial(self, tmp_path):
        rows = _ranged_rows(24)
        last = max(
            i for i, r in enumerate(rows) if r[0] == "m20" and r[6] == "a"
        )
        rows.insert(last + 1, (*rows[last][:6], "m"))
        chromsize, data_file = self._files(tmp_path, rows)
        errors = []
        for nworker in (1, 3):
            with pytest.raises(ValueError, match="several mod_codes") as info:
                _load_parted(chromsize, data_file, nworker)
            errors.append(str(info.value))
        assert errors[0] == errors[1]

    @pytest.mark.usefixtures("isolated_tempdir")
    def test_staging_dir_cleaned_up_on_keyboard_interrupt(self, tmp_path):
        import os
        import tempfile

        chromsize, data_file = self._files(tmp_path)
        before = set(os.listdir(tempfile.gettempdir()))
        with (
            patch(
                "catella.experiment._ingest._stream_in_parts",
                side_effect=KeyboardInterrupt,
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            _load_parted(chromsize, data_file, 3)
        after = set(os.listdir(tempfile.gettempdir()))
        assert not [d for d in after - before if d.startswith("catella_")]

    @pytest.mark.parametrize("nworker", [0, -1, 1.5, True])
    def test_invalid_nworker_raises(self, tmp_path, nworker):
        chromsize, data_file = self._files(tmp_path)
        with pytest.raises(ValueError, match="nworker must be a positive"):
            MethPrintExperiment.load_raw(
                chromsize=chromsize, test_file=data_file, nworker=nworker
            )

    def test_worker_processes_match_serial(self, tmp_path):
        chromsize, data_file = self._files(tmp_path)
        kwargs = {"mtase": "A", "max_nmol": 4, "seed": 3}
        serial = _load_parted(chromsize, data_file, 1, **kwargs)
        parted = _load_parted(
            chromsize, data_file, 2, inline=False, **kwargs
        )
        assert parted[3] == 1
        _assert_snapshots_equal(parted[0], serial[0])
        assert parted[1] == serial[1]
        assert parted[2] == serial[2]

    def test_worker_process_error_propagates(self, tmp_path):
        rows = _ranged_rows(24)
        rows[-1] = (*rows[-1][:2], "x", *rows[-1][3:])
        chromsize, data_file = self._files(tmp_path, rows)
        with pytest.raises(Exception, match="x") as info:
            _load_parted(chromsize, data_file, 1)
        with pytest.raises(type(info.value)):
            _load_parted(chromsize, data_file, 2, inline=False)
