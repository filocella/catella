# test_cli.py

import io
import json
import re
import shutil

import matplotlib

matplotlib.use("Agg")

import catella
import h5py
import numpy as np
import pandas as pd
import pytest
import typer
from catella import utils
from catella.cli import (
    app,
    qc_vlines_parser,
    range_parser,
    score_range_parser,
)
from catella.experiment.methdata import MethPrintExperiment
from catella.experiment.preprocessing import MethPrintAnalysis
from catella.h5_array import H5Array
from catella.simulation.analysis import SimAnalysis
from catella.simulation.config import SimSettings
from catella.simulation.engine import SimManager
from catella.simulation.results import SimDataset
from typer.testing import CliRunner

from tests._helpers.exp import make_empirical_exp
from tests._helpers.io import (
    make_test_rows,
    write_chromsize,
    write_fasta,
    write_tsv,
)
from tests._helpers.sim import make_dataset

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _close_all_h5arrays(obj):
    # Loading eagerly opens a handle per analysis entry, not just the
    # one a test reads; leaving any open blocks a Windows rename.
    for data in list(obj.analysis.values()) + [obj.global_analysis]:
        for entry in data.values():
            if isinstance(entry, H5Array):
                entry.close()


def _untagged_file(tmp_path):
    path = tmp_path / "untagged.h5"
    with h5py.File(path, "w") as f:
        f.create_group("raw_data")
    return path


def _squashed(output):
    return re.sub(r"[\s│]", "", _ANSI.sub("", output))


def _settings_dict(**overrides):
    defaults = {
        "lnuc": 5,
        "llink": 2,
        "elink": 1.0,
        "mu": -1.0,
        "start_temp": 1.0,
        "end_temp": 0.1,
        "cool_option": "linear",
        "nsweep": 2,
        "print_freq": 1,
        "emax": 5.0,
    }
    defaults.update(overrides)
    return defaults


def _write_settings_json(path, **overrides):
    with open(path, "w") as f:
        json.dump(_settings_dict(**overrides), f)


def _make_dataset(tmp_path, *, nmol=4, nbp=20, nsim=2, seed=1, name="results"):
    return make_dataset(
        tmp_path,
        nmol=nmol,
        nbp=nbp,
        nsim=nsim,
        seed=seed,
        settings=SimSettings(**_settings_dict()),
        out_name="sim_out",
        dataset_name=name,
    )


class TestLoadRaw:
    def test_regions_bed_file(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, make_test_rows(nmol=3, nbp=30))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})
        bed = tmp_path / "regions.bed"
        bed.write_text("chr1\t5\t25\tmid\n")
        out = tmp_path / "exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(out),
                "--regions",
                str(bed),
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(out)
        assert got.regions == ("mid",)
        assert got.raw["mid"].nbp == 20
        got.close()

    def test_count_5hmc_forwarded(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(
            test_file,
            [
                ("m0", 1, "chr1", "+", 0.3, "m"),
                ("m0", 1, "chr1", "+", 0.2, "h"),
            ],
        )
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 5})
        out = tmp_path / "exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(out),
                "--mtase",
                "CG",
                "--count-5hmc",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(out)
        qual = got.raw["chr1"].test.data["mod_qual"].tolist()
        assert qual == pytest.approx([0.5])
        got.close()

    def test_min_overlap_forwarded(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, make_test_rows(nmol=3, nbp=30))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})
        bed = tmp_path / "regions.bed"
        bed.write_text("chr1\t5\t25\tmid\n")
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(tmp_path / "exp.h5"),
                "--regions",
                str(bed),
                "--min-overlap",
                "21",
            ],
        )
        assert result.exit_code != 0
        assert "no region has molecules" in str(result.exception)

    def test_fasta_file_populates_refseq(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "A" * 30})

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(cli_out),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(cli_out)
        assert got.raw["chr1"].refseq == "A" * 30

    def test_mtase_populates_experiment(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30, code="m")
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(cli_out),
                "--mtase",
                "CG,GC",
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(cli_out)
        assert got.mtase == ("CG", "GC")

    def test_max_nmol_and_seed_subset_molecules(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(cli_out),
                "--max-nmol",
                "3",
                "--seed",
                "7",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize, test_file=test_file, max_nmol=3, seed=7
        )
        got = MethPrintExperiment.load(cli_out)
        assert len(got.raw["chr1"].test.mol_id) == 3
        assert sorted(got.raw["chr1"].test.mol_id) == sorted(
            expected.raw["chr1"].test.mol_id
        )

    def test_balance_strand_matches_api(self, tmp_path):
        rows = [
            (m, p, c, "-" if int(m[1:]) % 2 else "+", q, a)
            for m, p, c, _, q, a in make_test_rows(nmol=10, nbp=30)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(cli_out),
                "--max-nmol",
                "4",
                "--balance-strand",
                "--seed",
                "7",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            max_nmol=4,
            balance_strand=True,
            seed=7,
        )
        got = MethPrintExperiment.load(cli_out)
        mol_ids = got.raw["chr1"].test.mol_id
        assert sum(int(m[1:]) % 2 for m in mol_ids) == 2
        assert sorted(mol_ids) == sorted(expected.raw["chr1"].test.mol_id)

    def test_regions_restricts_loaded_regions(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30, "chr2": 30})

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(cli_out),
                "--regions",
                "chr1",
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(cli_out)
        assert got.regions == ("chr1",)


def _load_raw_a_mtase(tmp_path, *, nmol=5, nbp=30, step=1):
    rows = make_test_rows(nmol=nmol, nbp=nbp, step=step)
    test_file = tmp_path / "test.tsv"
    write_tsv(test_file, rows)
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {"chr1": nbp})
    fasta_file = tmp_path / "ref.fa"
    write_fasta(fasta_file, {"chr1": "A" * nbp})

    raw_file = tmp_path / "raw_exp.h5"
    result = runner.invoke(
        app,
        [
            "load_raw",
            str(chromsize),
            str(test_file),
            str(raw_file),
            "--fasta-file",
            str(fasta_file),
            "--mtase",
            "A",
        ],
    )
    assert result.exit_code == 0, result.output
    return raw_file, chromsize, test_file, fasta_file


class TestRangeParser:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("0,0.8", (0.0, 0.8)),
            (",0.8", (None, 0.8)),
            ("0.08,", (0.08, None)),
            (",", (None, None)),
            (None, None),
            (",95%", (None, "95%")),
            ("5%,95%", ("5%", "95%")),
            (" 0.1 , 95% ", (0.1, "95%")),
        ],
    )
    def test_parses(self, value, expected):
        assert range_parser(value) == expected

    @pytest.mark.parametrize(
        "value", ["1", "a,b", "1,2,3", "", "x%,", ",%", "95%"]
    )
    def test_bad_raises(self, value):
        with pytest.raises(typer.BadParameter):
            range_parser(value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("mad", "mad"),
            ("0,0.8", (0.0, 0.8)),
            ("5%,95%", ("5%", "95%")),
            (None, None),
        ],
    )
    def test_score_parses(self, value, expected):
        assert score_range_parser(value) == expected

    @pytest.mark.parametrize("value", ["MAD", "md", "1"])
    def test_score_bad_raises(self, value):
        with pytest.raises(typer.BadParameter):
            score_range_parser(value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("mad", "mad"),
            ("0.1,0.8", [0.1, 0.8]),
            (",95%", ["95%"]),
            ("0.1, 5%,95%", [0.1, "5%", "95%"]),
            (None, None),
        ],
    )
    def test_qc_vlines_parses(self, value, expected):
        assert qc_vlines_parser(value) == expected

    @pytest.mark.parametrize("value", ["MAD", "md", "x%", "0.1,mad"])
    def test_qc_vlines_bad_raises(self, value):
        with pytest.raises(typer.BadParameter):
            qc_vlines_parser(value)


class TestFilterMols:
    def test_matches_direct_api_call_and_persists_subset(self, tmp_path):
        raw_file, chromsize, test_file, fasta_file = _load_raw_a_mtase(
            tmp_path
        )

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                ",0.5",
                "--out-file",
                str(cli_out),
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        catella.filter_mols(expected, dropout=(None, 0.5))

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_array_equal(
            got.subsets["chr1"]["test_kept"],
            expected.subsets["chr1"]["test_kept"],
        )

    def test_mean_score_matches_direct_api_call(self, tmp_path):
        raw_file, chromsize, test_file, fasta_file = _load_raw_a_mtase(
            tmp_path
        )

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--mean-score",
                "0.3,",
                "--missing",
                "zero",
                "--out-file",
                str(cli_out),
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        catella.filter_mols(expected, mean_score=(0.3, None), missing="zero")

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_array_equal(
            got.subsets["chr1"]["test_kept"],
            expected.subsets["chr1"]["test_kept"],
        )

    def test_mean_score_mad_matches_direct_api_call(self, tmp_path):
        raw_file, chromsize, test_file, fasta_file = _load_raw_a_mtase(
            tmp_path
        )

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--mean-score",
                "mad",
                "--nmad",
                "3",
                "--out-file",
                str(cli_out),
            ],
        )
        assert result.exit_code == 0, result.output
        lines = [
            line
            for line in result.output.splitlines()
            if line.startswith(("region\t", "chr1\t"))
        ]
        assert lines[0].split("\t") == [
            "region", "source", "metric", "channel", "rule", "median",
            "mad", "nmad", "lo", "hi", "n", "kept",
        ]
        assert lines[1].split("\t")[:5] == [
            "chr1", "test", "mean_score", "A", "mad"
        ]

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        catella.filter_mols(expected, mean_score="mad", nmad=3.0)

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_array_equal(
            got.subsets["chr1"]["test_kept"],
            expected.subsets["chr1"]["test_kept"],
        )

    def test_pct_dropout_matches_direct_api_call(self, tmp_path):
        raw_file, chromsize, test_file, fasta_file = _load_raw_a_mtase(
            tmp_path
        )
        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                ",95%",
                "--out-file",
                str(cli_out),
            ],
        )
        assert result.exit_code == 0, result.output
        rows = [
            line.split("\t")
            for line in result.output.splitlines()
            if line.startswith("chr1\t")
        ]
        assert rows[0][:5] == ["chr1", "test", "dropout", "A", ",95%"]

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        catella.filter_mols(expected, dropout=(None, "95%"))
        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_array_equal(
            got.subsets["chr1"]["test_kept"],
            expected.subsets["chr1"]["test_kept"],
        )

    def test_fixed_range_prints_no_table(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                ",0.9",
                "--out-file",
                str(tmp_path / "out.h5"),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "region\tsource" not in result.output

    def test_no_range_fails(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        result = runner.invoke(app, ["filter_mols", str(raw_file)])
        assert result.exit_code != 0
        assert "at least one of" in str(result.exception)

    def test_subset_option(self,tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                ",0.5",
                "--subset",
                "qc_subset",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(raw_file)
        assert "test_qc_subset" in reloaded.subsets["chr1"]

    def test_drop_others_option(self, tmp_path):
        rows = [
            (f"m{m}", p, r, "+", 0.5, "a")
            for r in ("chr1", "chr2")
            for m in range(3)
            for p in range(10)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10, "chr2": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "A" * 10, "chr2": "A" * 10})
        raw_file = tmp_path / "two.h5"
        exp = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        exp.save(raw_file)
        exp.close()

        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                "0,1",
                "--regions",
                "chr1",
                "--drop-others",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(raw_file)
        assert reloaded.subsets["chr1"]["test_kept"].all()
        assert not reloaded.subsets["chr2"]["test_kept"].any()

    def test_remove_writes_filtered_file(self, tmp_path):
        rows = [
            (f"m{m}", p, "chr1", "+", 0.5, "a")
            for m in range(5)
            for p in (range(10) if m < 2 else [0])
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "A" * 10})
        raw_file = tmp_path / "raw.h5"
        exp = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        exp.save(raw_file)
        exp.close()

        out = tmp_path / "filtered.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                ",0.5",
                "--remove",
                "--out-file",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(out)
        assert list(got.raw["chr1"].test.mol_id) == ["m0", "m1"]
        assert len(got.subsets["chr1"]) == 0
        assert len(MethPrintExperiment.load(raw_file).subsets["chr1"]) == 0

    def test_remove_with_regions(self, tmp_path):
        rows = [
            (f"m{m}", p, r, "+", 0.5, "a")
            for r in ("chr1", "chr2")
            for m in range(3)
            for p in range(10)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 10, "chr2": 10})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "A" * 10, "chr2": "A" * 10})
        raw_file = tmp_path / "two.h5"
        exp = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            mtase="A",
        )
        exp.save(raw_file)
        exp.close()

        out = tmp_path / "filtered.h5"
        result = runner.invoke(
            app,
            [
                "filter_mols",
                str(raw_file),
                "--dropout",
                "0,1",
                "--regions",
                "chr1",
                "--remove",
                "--out-file",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert MethPrintExperiment.load(out).regions == ("chr1",)

    def test_remove_requires_out_file(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        result = runner.invoke(
            app, ["filter_mols", str(raw_file), "--remove"]
        )
        assert result.exit_code != 0
        assert "--remove requires --out-file" in _ANSI.sub("", result.output)

    def test_channels_option(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        args = ["filter_mols", str(raw_file), "--dropout", "0,1"]
        ok = runner.invoke(app, [*args, "--channels", "A"])
        assert ok.exit_code == 0, ok.output

        bad = runner.invoke(app, [*args, "--channels", "GC"])
        assert bad.exit_code != 0

    def test_span_option(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        args = ["filter_mols", str(raw_file), "--dropout", "0,1"]
        ok = runner.invoke(app, [*args, "--span", "read"])
        assert ok.exit_code == 0, ok.output

        bad = runner.invoke(app, [*args, "--span", "bogus"])
        assert bad.exit_code != 0
        assert "span must be one of" in str(bad.exception)


class TestQC:
    def test_prints_tsv_writes_tsv_and_saves(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        expected = catella.qc(
            MethPrintExperiment.load(raw_file), percentiles=[25, 75]
        )

        tsv_out = tmp_path / "qc.tsv"
        result = runner.invoke(
            app,
            [
                "qc",
                str(raw_file),
                "--percentiles",
                "25,75",
                "--tsv-file",
                str(tsv_out),
            ],
        )
        assert result.exit_code == 0, result.output
        printed = pd.read_csv(io.StringIO(result.stdout), sep="\t")
        pd.testing.assert_frame_equal(printed, expected, check_dtype=False)

        got = pd.read_csv(tsv_out, sep="\t")
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)

        reloaded = MethPrintExperiment.load(raw_file)
        assert "qc" in reloaded.global_analysis

    def test_rerun_needs_overwrite(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        assert runner.invoke(app, ["qc", str(raw_file)]).exit_code == 0

        result = runner.invoke(app, ["qc", str(raw_file)])
        assert result.exit_code != 0

        result = runner.invoke(app, ["qc", str(raw_file), "--overwrite"])
        assert result.exit_code == 0, result.output

    def test_span_option(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        ok = runner.invoke(app, ["qc", str(raw_file), "--span", "read"])
        assert ok.exit_code == 0, ok.output

        bad = runner.invoke(
            app, ["qc", str(raw_file), "--span", "bogus", "--overwrite"]
        )
        assert bad.exit_code != 0
        assert "span must be one of" in str(bad.exception)


class TestPlotQCECDF:
    def test_writes_figure_file(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "dropout.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_mean_score_metric(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "mean_score.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--metric",
                "mean_score",
                "--missing",
                "zero",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_mad_vlines(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "mad.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--metric",
                "mean_score",
                "--vlines",
                "mad",
                "--nmad",
                "3",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_pct_vlines(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "pct.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--vlines",
                ",95%",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_no_sharex(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "no_sharex.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--split-by",
                "channel",
                "--no-sharex",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_bad_metric_fails(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        result = runner.invoke(
            app,
            ["plot_qc_ecdf", str(raw_file), "chr1", "--metric", "bogus",
             "--no-show"],
        )
        assert result.exit_code != 0
        assert "metric must be one of" in str(result.exception)

    def test_vlines_draws_cutoffs(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        out_file = tmp_path / "dropout.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--vlines",
                "0.1,0.8",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_vlines_out_of_range_fails(self, tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)

        result = runner.invoke(
            app,
            ["plot_qc_ecdf", str(raw_file), "chr1", "--vlines", "1.5",
             "--no-show"],
        )
        assert result.exit_code != 0
        assert "vlines must be in [0, 1]" in str(result.exception)

    def test_subset_option(self,tmp_path):
        raw_file, *_ = _load_raw_a_mtase(tmp_path)
        filtered = runner.invoke(
            app, ["filter_mols", str(raw_file), "--dropout", "0,1"]
        )
        assert filtered.exit_code == 0, filtered.output

        out_file = tmp_path / "dropout.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--subset",
                "kept",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_skips_regions_missing_refseq(self, tmp_path):
        # chr2 has no refseq; plotting chr1 must not touch it (before
        # the regions= restriction, mol_qc() always looped
        # over every region and would raise here).
        rows = [("m0", i, "chr1", "+", 0.5, "a") for i in range(4)] + [
            ("m0", 0, "chr2", "+", 0.5, "a")
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4, "chr2": 4})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "AAAA"})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
                "--mtase",
                "A",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        out_file = tmp_path / "dropout.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_multi_regions_no_pooled_and_split_by(self, tmp_path):
        rows = [
            ("m0", i, "chr1", "+", 0.5, "m" if i == 2 else "a")
            for i in range(4)
        ] + [
            ("m1", i, "chr2", "+", 0.5, "a") for i in range(2)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4, "chr2": 4})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": "AACG", "chr2": "AACG"})
        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
                "--mtase",
                "A,CG",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        out_file = tmp_path / "dropout.png"
        result = runner.invoke(
            app,
            [
                "plot_qc_ecdf",
                str(raw_file),
                "chr1,chr2",
                "--no-pooled",
                "--split-by",
                "channel",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()


class TestComputeEmpiricalProb:
    def test_matches_direct_api_call(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--max-nmol",
                "3",
                "--seed",
                "7",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_empirical_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "5",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize, test_file=test_file, max_nmol=3, seed=7
        )
        catella.compute_empirical_prob(expected, lnuc=5)

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_allclose(
            got.analysis["chr1"]["meth_prob"].to_numpy(),
            expected.analysis["chr1"]["meth_prob"].to_numpy(),
        )

    def test_no_out_file_overwrites_source_file(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app, ["load_raw", str(chromsize), str(test_file), str(raw_file)]
        )
        assert load_result.exit_code == 0, load_result.output

        result = runner.invoke(
            app, ["compute_empirical_prob", str(raw_file), "--lnuc", "5"]
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(raw_file)
        assert "meth_prob" in reloaded.analysis["chr1"]

    def test_span_option(self, tmp_path):
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, make_test_rows(nmol=5, nbp=30))
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})
        raw_file = tmp_path / "raw_exp.h5"
        runner.invoke(
            app, ["load_raw", str(chromsize), str(test_file), str(raw_file)]
        )
        args = ["compute_empirical_prob", str(raw_file), "--lnuc", "5"]

        ok = runner.invoke(app, [*args, "--span", "read"])
        assert ok.exit_code == 0, ok.output

        bad = runner.invoke(app, [*args, "--span", "bogus"])
        assert bad.exit_code != 0
        assert "span must be one of" in str(bad.exception)

    def test_prob_name_renames_stored_probabilities(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app, ["load_raw", str(chromsize), str(test_file), str(raw_file)]
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_empirical_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "5",
                "--prob-name",
                "custom_prob",
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(cli_out)
        assert "custom_prob" in got.analysis["chr1"]
        assert "meth_prob" not in got.analysis["chr1"]

    def test_fill_edge_seed_propagate(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--max-nmol",
                "3",
                "--seed",
                "7",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_empirical_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "5",
                "--fill-edge",
                "0.5",
                "--seed",
                "9",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize, test_file=test_file, max_nmol=3, seed=7
        )
        catella.compute_empirical_prob(
            expected, lnuc=5, fill_edge=0.5, seed=9
        )

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_allclose(
            got.analysis["chr1"]["meth_prob"].to_numpy(),
            expected.analysis["chr1"]["meth_prob"].to_numpy(),
            equal_nan=True,
        )


_MODEL_SEQ = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT" * 8


class TestComputeModelProb:
    def test_matches_direct_api_call(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
                "--max-nmol",
                "3",
                "--seed",
                "7",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            fasta_file=fasta_file,
            max_nmol=3,
            seed=7,
        )
        catella.compute_model_prob(expected, lnuc=30)

        got = MethPrintExperiment.load(cli_out)
        np.testing.assert_allclose(
            got.analysis["chr1"]["meth_prob"].to_numpy(),
            expected.analysis["chr1"]["meth_prob"].to_numpy(),
        )

    def test_span_option_is_forwarded(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})
        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--span",
                "calls",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(cli_out)
        assert got.global_analysis["meth_prob_params"]["span"][0] == "calls"

    def _load_model_raw(self, tmp_path, extra=(), code="a"):
        rows = make_test_rows(
            nmol=5, nbp=len(_MODEL_SEQ), step=1, code=code
        )
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})
        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
                *extra,
            ],
        )
        assert load_result.exit_code == 0, load_result.output
        return raw_file

    def test_channels_option_is_forwarded(self, tmp_path):
        raw_file = self._load_model_raw(tmp_path)
        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--channels",
                "GCG,GCH",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(cli_out)
        params = got.global_analysis["meth_prob_params"]
        assert params["channels"][0] == "GCH,GCG"
        eta_row = got.global_analysis["meth_prob_eta"].iloc[0]
        assert set(eta_row.index) == {"eta_GCH", "eta_GCG"}

    def test_merged_channel_is_forwarded(self, tmp_path):
        raw_file = self._load_model_raw(
            tmp_path, ("--mtase", "GC"), code="m"
        )
        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--channels",
                "GC",
                "--eta",
                "0.8",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(cli_out)
        params = got.global_analysis["meth_prob_params"]
        assert params["channels"][0] == "GC"
        eta_row = got.global_analysis["meth_prob_eta"].iloc[0]
        assert eta_row.to_dict() == {"eta_GC": 0.8}

    def test_merged_channel_without_mtase_fails(self, tmp_path):
        raw_file = self._load_model_raw(tmp_path)
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(tmp_path / "cli_exp.h5"),
                "--lnuc",
                "30",
                "--channels",
                "GC",
            ],
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)
        assert "requires mtase" in str(result.exception)

    def test_unknown_channel_fails(self, tmp_path):
        raw_file = self._load_model_raw(tmp_path)
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(tmp_path / "cli_exp.h5"),
                "--lnuc",
                "30",
                "--channels",
                "GpC",
            ],
        )
        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)

    def test_q_thres_option_is_forwarded(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})
        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--q-thres",
                "0.7",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(cli_out)
        assert got.global_analysis["meth_prob_params"]["q_thres"][0] == 0.7

    def test_lbin_option_is_forwarded(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})
        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--lbin",
                "15",
            ],
        )
        assert result.exit_code == 0, result.output
        got = MethPrintExperiment.load(cli_out)
        assert got.global_analysis["meth_prob_params"]["lbin"][0] == 15

    def test_no_out_file_overwrites_source_file(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
                "--max-nmol",
                "3",
                "--seed",
                "7",
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--lnuc",
                "30",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(raw_file)
        assert "meth_prob" in reloaded.analysis["chr1"]

    def test_store_rho_propagates(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1, seed=11)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--eta-max-lag",
                "4",
                "--store-rho",
            ],
        )
        assert result.exit_code == 0, result.output

        expected = catella.load_raw(
            chromsize=chromsize, test_file=test_file, fasta_file=fasta_file
        )
        catella.compute_model_prob(
            expected, lnuc=30, eta_max_lag=4, store_rho=True
        )

        got = MethPrintExperiment.load(cli_out)
        assert ("meth_prob_rho" in got.global_analysis) == (
            "meth_prob_rho" in expected.global_analysis
        )
        if "meth_prob_rho" in expected.global_analysis:
            pd.testing.assert_frame_equal(
                got.global_analysis["meth_prob_rho"],
                expected.global_analysis["meth_prob_rho"],
                check_dtype=False,
            )

    def test_prob_name_renames_stored_probabilities(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})
        fasta_file = tmp_path / "ref.fa"
        write_fasta(fasta_file, {"chr1": _MODEL_SEQ})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app,
            [
                "load_raw",
                str(chromsize),
                str(test_file),
                str(raw_file),
                "--fasta-file",
                str(fasta_file),
            ],
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            [
                "compute_model_prob",
                str(raw_file),
                "--out-file",
                str(cli_out),
                "--lnuc",
                "30",
                "--prob-name",
                "custom_prob",
            ],
        )
        assert result.exit_code == 0, result.output

        got = MethPrintExperiment.load(cli_out)
        assert "custom_prob" in got.analysis["chr1"]
        assert "meth_prob" not in got.analysis["chr1"]

    def test_cli_requires_fasta_file(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})

        raw_file = tmp_path / "raw_exp.h5"
        load_result = runner.invoke(
            app, ["load_raw", str(chromsize), str(test_file), str(raw_file)]
        )
        assert load_result.exit_code == 0, load_result.output

        cli_out = tmp_path / "cli_exp.h5"
        result = runner.invoke(
            app,
            ["compute_model_prob", str(raw_file), "--out-file", str(cli_out)],
        )
        assert result.exit_code != 0

    def test_api_requires_fasta_file(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=len(_MODEL_SEQ), step=1)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": len(_MODEL_SEQ)})

        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        with pytest.raises(ValueError):
            catella.compute_model_prob(exp)


class TestRun:
    def test_matches_direct_api_call_with_mols_subset(self, tmp_path):
        rows = make_test_rows(nmol=5, nbp=30)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 30})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)

        settings_file = tmp_path / "settings.json"
        _write_settings_json(settings_file)
        out_dir = tmp_path / "sim_out"

        result = runner.invoke(
            app,
            [
                "run",
                "--regions",
                "chr1",
                "--nsim",
                "2",
                "--settings",
                str(settings_file),
                "--exp-file",
                str(exp_file),
                "--out-dir",
                str(out_dir),
                "--dataset-name",
                "myrun",
                "--seed",
                "42",
                "--mols",
                "0,1",
                "--nworker",
                "1",
                "--no-verbose",
            ],
        )
        assert result.exit_code == 0, result.output
        cli_dataset = SimDataset.load(out_dir / "myrun.h5")
        assert list(cli_dataset.regions) == ["chr1"]
        # nmol is the full molecule-index space, not the simulated
        # count; confirm --mols restricted simulation to mols 0 and 1.
        with pytest.raises(ValueError):
            cli_dataset.raw["chr1", 2, 0]

        exp_data = MethPrintExperiment.load(exp_file)
        meth_prob = exp_data.analysis["chr1"]["meth_prob"].to_numpy()
        expected = catella.run(
            regions="chr1",
            nsim=2,
            settings=SimSettings(**_settings_dict()),
            meth_prob={"chr1": meth_prob},
            out_dir=tmp_path / "direct_out",
            dataset_name="direct",
            seed=42,
            mols=[0, 1],
            nworker=1,
            verbose=False,
        )
        for mol in range(2):
            for run_idx in range(2):
                np.testing.assert_allclose(
                    cli_dataset.raw["chr1", mol, run_idx].energy,
                    expected.raw["chr1", mol, run_idx].energy,
                )
                np.testing.assert_array_equal(
                    cli_dataset.raw["chr1", mol, run_idx].position[-1],
                    expected.raw["chr1", mol, run_idx].position[-1],
                )

    def test_method_tm_creates_tm_dataset(self, tmp_path):
        rows = make_test_rows(nmol=3, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)

        settings_file = tmp_path / "settings.json"
        _write_settings_json(settings_file)
        out_dir = tmp_path / "tm_out"

        result = runner.invoke(
            app,
            [
                "run",
                "--regions",
                "chr1",
                "--nsim",
                "0",
                "--settings",
                str(settings_file),
                "--exp-file",
                str(exp_file),
                "--out-dir",
                str(out_dir),
                "--dataset-name",
                "tmrun",
                "--method",
                "tm",
                "--seed",
                "42",
                "--nworker",
                "1",
                "--no-verbose",
            ],
        )
        assert result.exit_code == 0, result.output
        cli_dataset = SimDataset.load(out_dir / "tmrun.h5")
        assert cli_dataset.method == "tm"
        assert cli_dataset.nsim == 0

    @pytest.mark.parametrize(
        ("value", "expected"), [("0.5", 0.5), ("mean", "mean")]
    )
    def test_fill_nan_is_stored(self, tmp_path, value, expected):
        rows = make_test_rows(nmol=3, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        settings_file = tmp_path / "settings.json"
        _write_settings_json(settings_file)
        out_dir = tmp_path / "fill_out"

        result = runner.invoke(
            app,
            [
                "run",
                "--regions",
                "chr1",
                "--nsim",
                "0",
                "--settings",
                str(settings_file),
                "--exp-file",
                str(exp_file),
                "--out-dir",
                str(out_dir),
                "--method",
                "tm",
                "--fill-nan",
                value,
                "--no-verbose",
            ],
        )
        assert result.exit_code == 0, result.output
        assert SimDataset.load(out_dir / "results.h5").nan_fill == expected

    def _run_tm(self, tmp_path, exp_file, settings_lnuc, extra=()):
        settings_file = tmp_path / "settings.json"
        _write_settings_json(settings_file, lnuc=settings_lnuc)
        return runner.invoke(
            app,
            [
                "run",
                "--regions",
                "chr1",
                "--nsim",
                "0",
                "--settings",
                str(settings_file),
                "--exp-file",
                str(exp_file),
                "--out-dir",
                str(tmp_path / "lnuc_out"),
                "--method",
                "tm",
                "--no-verbose",
                *extra,
            ],
        )

    @pytest.mark.parametrize(
        ("flag", "expected"),
        [("--no-occupy-read-ends", False), ("--occupy-read-ends", True)],
    )
    def test_occupy_read_ends_is_stored(self, tmp_path, flag, expected):
        exp_file = tmp_path / "exp.h5"
        make_empirical_exp(tmp_path).save(exp_file)
        settings_file = tmp_path / "settings.json"
        _write_settings_json(settings_file)
        result = runner.invoke(
            app,
            [
                "run",
                "--regions",
                "chr1",
                "--nsim",
                "0",
                "--settings",
                str(settings_file),
                "--exp-file",
                str(exp_file),
                "--out-dir",
                str(tmp_path / "ends_out"),
                "--method",
                "tm",
                flag,
                "--no-verbose",
            ],
        )
        assert result.exit_code == 0, result.output
        dataset = SimDataset.load(tmp_path / "ends_out" / "results.h5")
        assert dataset.occupy_read_ends is expected

    def test_lnuc_mismatch_raises(self, tmp_path):
        exp_file = tmp_path / "exp.h5"
        make_empirical_exp(tmp_path).save(exp_file)
        result = self._run_tm(tmp_path, exp_file, settings_lnuc=7)
        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)
        assert "lnuc" in str(result.exception)
        assert not (tmp_path / "lnuc_out").exists()

    def test_lnuc_match_runs(self, tmp_path):
        exp_file = tmp_path / "exp.h5"
        make_empirical_exp(tmp_path).save(exp_file)
        result = self._run_tm(tmp_path, exp_file, settings_lnuc=5)
        assert result.exit_code == 0, result.output

    def test_lnuc_check_skipped_without_params(self, tmp_path):
        exp_file = tmp_path / "exp.h5"
        exp = make_empirical_exp(tmp_path)
        del exp.global_analysis["meth_prob_params"]
        exp.save(exp_file)
        result = self._run_tm(tmp_path, exp_file, settings_lnuc=7)
        assert result.exit_code == 0, result.output

    def test_custom_prob_name_runs(self, tmp_path):
        exp_file = tmp_path / "exp.h5"
        exp = make_empirical_exp(tmp_path)
        exp.analysis["chr1"]["alt"] = exp.analysis["chr1"]["meth_prob"]
        exp.save(exp_file)
        result = self._run_tm(
            tmp_path, exp_file, settings_lnuc=5, extra=("--prob-name", "alt")
        )
        assert result.exit_code == 0, result.output

    def test_missing_prob_name_fails(self, tmp_path):
        exp_file = tmp_path / "exp.h5"
        make_empirical_exp(tmp_path).save(exp_file)
        result = self._run_tm(
            tmp_path,
            exp_file,
            settings_lnuc=5,
            extra=("--prob-name", "missing"),
        )
        assert isinstance(result.exception, KeyError)


class TestComputeOccup:
    def test_matches_direct_api_call(self, tmp_path):
        cli_dataset = _make_dataset(tmp_path, nmol=6, nbp=15, name="cli")
        direct_dataset = SimDataset.load(cli_dataset._dataset_file)

        result = runner.invoke(
            app,
            [
                "compute_occup",
                str(cli_dataset._dataset_file),
                "--occup-name",
                "my_occup",
                "--mean-nnuc-name",
                "my_nnuc",
            ],
        )
        assert result.exit_code == 0, result.output

        catella.compute_occup(
            direct_dataset,
            occup_name="my_occup",
            mean_nnuc_name="my_nnuc",
        )

        reloaded = SimDataset.load(cli_dataset._dataset_file)
        np.testing.assert_allclose(
            reloaded.analysis["chr1"]["my_occup"].to_numpy(),
            direct_dataset.analysis["chr1"]["my_occup"].to_numpy(),
        )
        np.testing.assert_allclose(
            reloaded.analysis["chr1"]["my_nnuc"].to_numpy(),
            direct_dataset.analysis["chr1"]["my_nnuc"].to_numpy(),
        )

    def test_compute_var_flag_on_tm_dataset(self, tmp_path):
        rng = np.random.default_rng(3)
        meth_prob = rng.random((3, 15))
        manager = SimManager(nworker=1, verbose=False)
        dataset = manager.run(
            regions="chr1",
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob=meth_prob,
            out_dir=tmp_path / "tm_sim",
            dataset_name="tm_results",
            seed=1,
        )

        result = runner.invoke(
            app,
            [
                "compute_occup",
                str(dataset._dataset_file),
                "--compute-var",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = SimDataset.load(dataset._dataset_file)
        assert "var_nnuc" in reloaded.analysis["chr1"]
        assert "var_occup" in reloaded.analysis["chr1"]

    def test_regions_and_nworker_on_tm_dataset(self, tmp_path):
        rng = np.random.default_rng(4)
        dataset = SimManager(nworker=1, verbose=False).run(
            regions=["chr1", "chr2"],
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob={
                "chr1": rng.random((3, 15)),
                "chr2": rng.random((2, 15)),
            },
            out_dir=tmp_path / "tm_sim",
            seed=1,
        )
        direct = SimDataset.load(dataset._dataset_file)

        result = runner.invoke(
            app,
            [
                "compute_occup",
                str(dataset._dataset_file),
                "--regions",
                "chr2",
                "--nworker",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output

        catella.compute_occup(direct, regions="chr2")
        reloaded = SimDataset.load(dataset._dataset_file)
        assert "occup" not in reloaded.analysis["chr1"]
        np.testing.assert_allclose(
            reloaded.analysis["chr2"]["occup"].to_numpy(),
            direct.analysis["chr2"]["occup"].to_numpy(),
        )


class TestComputeConfig:
    def _dataset(self, tmp_path):
        meth_prob = np.random.default_rng(5).random((3, 15))
        meth_prob[1] = np.nan
        return SimManager(nworker=1, verbose=False).run(
            regions="chr1",
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob=meth_prob,
            out_dir=tmp_path / "tm_sim",
            seed=1,
        )

    def test_matches_api_and_writes_tsv(self, tmp_path):
        dataset = self._dataset(tmp_path)
        direct = SimDataset.load(dataset._dataset_file)
        tsv_file = tmp_path / "calls.tsv"

        result = runner.invoke(
            app,
            [
                "compute_config",
                str(dataset._dataset_file),
                "--gamma",
                "2",
                "--name",
                "bm2",
                "--tsv-file",
                str(tsv_file),
            ],
        )
        assert result.exit_code == 0, result.output

        catella.compute_config(direct, gamma=2.0, name="bm2")
        want = catella.extract_config(direct, region="chr1", name="bm2")
        reloaded = SimDataset.load(dataset._dataset_file)
        got = catella.extract_config(reloaded, region="chr1", name="bm2")
        assert got[1] is None
        for mol in (0, 2):
            np.testing.assert_array_equal(got[mol], want[mol])

        table = pd.read_csv(
            tsv_file, sep="\t", keep_default_na=False, dtype=str
        )
        assert list(table.columns) == ["region", "mol", "starts"]
        assert list(table["mol"]) == ["0", "1", "2"]
        assert table["starts"].iloc[1] == "NA"
        assert table["starts"].iloc[0] == ",".join(str(s) for s in want[0])

    def test_most_likely_default_name(self, tmp_path):
        dataset = self._dataset(tmp_path)
        result = runner.invoke(
            app,
            [
                "compute_config",
                str(dataset._dataset_file),
                "--method",
                "most_likely",
            ],
        )
        assert result.exit_code == 0, result.output
        reloaded = SimDataset.load(dataset._dataset_file)
        assert "most_likely_energy" in reloaded.analysis["chr1"]


class TestDownsample:
    @pytest.mark.parametrize("batch_size", ["0", "-5"])
    def test_nonpositive_batch_size_rejected(self, tmp_path, batch_size):
        dataset = _make_dataset(tmp_path, nmol=4, nbp=10)
        dataset.save()
        result = runner.invoke(
            app,
            [
                "downsample",
                str(dataset._dataset_file),
                "chr1",
                "occup",
                "3",
                "--batch-size",
                batch_size,
            ],
        )
        assert result.exit_code == 2
        assert "x>=1" in result.output

    def test_dataset_downsample_matches_utils(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=8, nbp=10)
        SimAnalysis().compute_occup(dataset)
        dataset.save()
        occup = dataset.analysis["chr1"]["occup"].to_numpy()
        expected = utils.downsample(occup, 3, how="mean")

        result = runner.invoke(
            app,
            [
                "downsample",
                str(dataset._dataset_file),
                "chr1",
                "occup",
                "3",
                "--how",
                "mean",
                "--out-key",
                "occup_small",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = SimDataset.load(dataset._dataset_file)
        got = reloaded.analysis["chr1"]["occup_small"]
        assert isinstance(got, pd.DataFrame)
        np.testing.assert_allclose(got.to_numpy(), expected)

    def test_experiment_downsample_matches_utils(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        exp = MethPrintExperiment.load(exp_file)
        expected = utils.downsample(
            exp.analysis["chr1"]["meth_prob"], 2, how="mean"
        )
        _close_all_h5arrays(exp)

        result = runner.invoke(
            app,
            [
                "downsample",
                str(exp_file),
                "chr1",
                "meth_prob",
                "2",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(exp_file)
        got = reloaded.analysis["chr1"]["meth_prob_downsampled"]
        np.testing.assert_allclose(got.to_numpy(), expected)

    def test_untagged_file_rejected(self, tmp_path):
        path = _untagged_file(tmp_path)
        result = runner.invoke(
            app, ["downsample", str(path), "chr1", "occup", "3"]
        )
        assert result.exit_code == 2
        assert "notacatellafile" in _squashed(result.output)


class TestSortByLinkage:
    def test_untagged_file_rejected(self, tmp_path):
        path = _untagged_file(tmp_path)
        result = runner.invoke(app, ["sort_by_linkage", str(path)])
        assert result.exit_code == 2
        assert "notacatellafile" in _squashed(result.output)

    def test_experiment_which_passed_through(self, tmp_path, monkeypatch):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        catella.load_raw(chromsize=chromsize, test_file=test_file).save(
            exp_file
        )
        seen = {}
        monkeypatch.setattr(
            catella, "sort_by_linkage", lambda obj, **kw: seen.update(kw)
        )

        result = runner.invoke(
            app,
            ["sort_by_linkage", str(exp_file), "--which", "unmeth"],
        )
        assert result.exit_code == 0, result.output
        assert seen["which"] == "unmeth"

    def test_dataset_linkage_matches_oracle_and_is_stored(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=6, nbp=10)
        SimAnalysis().compute_occup(dataset)
        dataset.save()
        occup = dataset.analysis["chr1"]["occup"].to_numpy()
        _, ref_link = utils.compute_linkage(occup)

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = SimDataset.load(dataset._dataset_file)
        link_mat = reloaded.analysis["chr1"]["occup_linkage"].to_numpy()
        np.testing.assert_allclose(link_mat, ref_link)
        assert "occup_sorted" not in reloaded.analysis["chr1"]

    def test_experiment_store_link_mat_false_skips_persistence(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        exp = MethPrintExperiment.load(exp_file)
        before = set(exp.analysis["chr1"])
        _close_all_h5arrays(exp)

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(exp_file),
                "--data-name",
                "meth_prob",
                "--no-store-link-mat",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(exp_file)
        assert set(reloaded.analysis["chr1"]) == before

    def test_dataset_regions_restricts_processing(self, tmp_path):
        rng = np.random.default_rng(3)
        nmol, nbp = 4, 20
        meth_prob = {
            region: rng.random((nmol, nbp)) for region in ("chr1", "chr2")
        }
        manager = SimManager(nworker=1, verbose=False)
        dataset = manager.run(
            regions=["chr1", "chr2"],
            nsim=2,
            settings=SimSettings(**_settings_dict()),
            meth_prob=meth_prob,
            out_dir=tmp_path / "sim_out",
            dataset_name="results",
            seed=3,
        )
        SimAnalysis().compute_occup(dataset)
        dataset.save()

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
                "--regions",
                "chr1",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = SimDataset.load(dataset._dataset_file)
        assert "occup_linkage" in reloaded.analysis["chr1"]
        assert "occup_linkage" not in reloaded.analysis["chr2"]

    def test_experiment_regions_restricts_processing(self, tmp_path):
        rng = np.random.default_rng(2)
        rows = [
            (f"m{m}", pos, region, "+", round(float(rng.random()), 3), "a")
            for region in ("chr1", "chr2")
            for m in range(6)
            for pos in range(0, 20, 5)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20, "chr2": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(exp_file),
                "--data-name",
                "meth_prob",
                "--regions",
                "chr1",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = MethPrintExperiment.load(exp_file)
        assert "meth_prob_linkage" in reloaded.analysis["chr1"]
        assert "meth_prob_linkage" not in reloaded.analysis["chr2"]

    def test_dataset_config_name(self, tmp_path):
        dataset = SimManager(nworker=1, verbose=False).run(
            regions="chr1",
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob=np.random.default_rng(5).random((4, 15)),
            out_dir=tmp_path / "tm_sim",
            seed=1,
        )
        catella.compute_config(dataset)
        dataset.save()

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
                "--config-name",
                "best_match",
            ],
        )
        assert result.exit_code == 0, result.output
        reloaded = SimDataset.load(dataset._dataset_file)
        assert "best_match_linkage" in reloaded.analysis["chr1"]

    def test_all_nan_row_clusters_without_fill_nan(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=6, nbp=10)
        SimAnalysis().compute_occup(dataset)
        occup = dataset.analysis["chr1"]["occup"].to_numpy()
        occup[0, :] = np.nan
        dataset.analysis["chr1"]["occup_nan"] = pd.DataFrame(occup)
        dataset.save()

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
                "--data-name",
                "occup_nan",
            ],
        )
        assert result.exit_code == 0, result.output
        reloaded = SimDataset.load(dataset._dataset_file)
        link_mat = reloaded.analysis["chr1"]["occup_nan_linkage"].to_numpy()
        assert np.isfinite(link_mat).all()

    def test_fill_nan_avoids_crash_on_all_nan_row(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=6, nbp=10)
        SimAnalysis().compute_occup(dataset)
        occup = dataset.analysis["chr1"]["occup"].to_numpy()
        occup[0, :] = np.nan
        dataset.analysis["chr1"]["occup_nan"] = pd.DataFrame(occup)
        dataset.save()

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
                "--data-name",
                "occup_nan",
                "--fill-nan",
                "mean",
            ],
        )
        assert result.exit_code == 0, result.output

        reloaded = SimDataset.load(dataset._dataset_file)
        link_mat = reloaded.analysis["chr1"]["occup_nan_linkage"].to_numpy()
        assert np.isfinite(link_mat).all()

    def test_fill_nan_invalid_value_rejected(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=4, nbp=10)
        SimAnalysis().compute_occup(dataset)
        dataset.save()

        result = runner.invoke(
            app,
            [
                "sort_by_linkage",
                str(dataset._dataset_file),
                "--fill-nan",
                "bogus",
            ],
        )
        assert result.exit_code != 0


class TestPlotConfig:
    def test_writes_figure_file(self, tmp_path):
        dataset = SimManager(nworker=1, verbose=False).run(
            regions="chr1",
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob=np.random.default_rng(2).random((4, 15)),
            out_dir=tmp_path / "tm_sim",
            seed=1,
        )
        catella.compute_config(dataset)
        dataset.save()
        out_file = tmp_path / "configs.png"

        result = runner.invoke(
            app,
            [
                "plot_config",
                "chr1",
                str(dataset._dataset_file),
                "--name",
                "best_match",
                "--mols",
                "2",
                "--mols",
                "0",
                "--max-rows",
                "1",
                "--downsample-how",
                "mean",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def _two_region_file(self, tmp_path):
        rng = np.random.default_rng(2)
        dataset = SimManager(nworker=1, verbose=False).run(
            regions=["chr1", "chr2"],
            nsim=0,
            method="tm",
            settings=SimSettings(**_settings_dict()),
            meth_prob={
                "chr1": rng.random((4, 15)),
                "chr2": rng.random((3, 20)),
            },
            out_dir=tmp_path / "tm_sim",
            seed=1,
        )
        catella.compute_config(dataset)
        dataset.save()
        return dataset._dataset_file

    def test_several_regions(self, tmp_path):
        dataset_file = self._two_region_file(tmp_path)
        out_file = tmp_path / "configs_two.png"

        result = runner.invoke(
            app,
            [
                "plot_config",
                "chr1,chr2",
                str(dataset_file),
                "--name",
                "best_match",
                "--sharex",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_plot_mean_and_edata(self, tmp_path):
        dataset_file = self._two_region_file(tmp_path)
        out_file = tmp_path / "configs_mean.png"

        result = runner.invoke(
            app,
            [
                "plot_config",
                "chr1,chr2",
                str(dataset_file),
                "--name",
                "best_match",
                "--plot-mean",
                "--plot-edata",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_mols_with_several_regions_fails(self, tmp_path):
        dataset_file = self._two_region_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "plot_config",
                "chr1,chr2",
                str(dataset_file),
                "--mols",
                "0",
                "--no-show",
            ],
        )
        assert result.exit_code != 0
        assert "single region" in result.output


class TestPlotOccup:
    # Plot content is not asserted (matches the repo's existing plotting
    # test convention in tests/experiment/test_plot.py); this only checks
    # the CLI wires arguments through to a successful render.
    @pytest.mark.filterwarnings(
        "ignore:__array__ implementation doesn't accept a copy keyword"
        ":DeprecationWarning"
    )
    def test_writes_figure_file(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=6, nbp=10)
        SimAnalysis().compute_occup(dataset)
        SimAnalysis().sort_by_linkage(dataset)
        dataset.save()
        out_file = tmp_path / "occup_sorted.png"

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1",
                str(dataset._dataset_file),
                "--link-mat",
                "occup_linkage",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    @pytest.mark.parametrize("command", ["plot_occup", "plot_config"])
    def test_coords_from_experiment_file(
        self, tmp_path, monkeypatch, command
    ):
        dataset = _make_dataset(tmp_path, nmol=2, nbp=10)
        test_file = tmp_path / "test.tsv"
        write_tsv(
            test_file,
            [("m0", 500 + p, "chrA", "+", 0.5, "a") for p in range(10)],
        )
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chrA": 1000})
        exp = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            regions=[("chrA", 500, 510, "chr1")],
        )
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()
        seen = {}
        monkeypatch.setattr(
            catella, command, lambda *args, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [
                command,
                "chr1",
                str(dataset._dataset_file),
                "--coords-from",
                str(exp_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen["coords"].loc["chr1", "ref_start"] == 500
        assert seen["coords"].loc["chr1", "ref_chrom"] == "chrA"

    @pytest.mark.parametrize("command", ["plot_occup", "plot_config"])
    @pytest.mark.parametrize(
        ("flags", "dendro"),
        [([], None), (["--dendro"], True), (["--no-dendro"], False)],
    )
    def test_dendro_option(
        self, tmp_path, monkeypatch, command, flags, dendro
    ):
        dataset = _make_dataset(tmp_path, nmol=2, nbp=10)
        seen = {}
        monkeypatch.setattr(
            catella, command, lambda *args, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [command, "chr1", str(dataset._dataset_file), "--no-show",
             *flags],
        )
        assert result.exit_code == 0, result.output
        assert seen["dendro"] is dendro

    @pytest.mark.parametrize("command", ["plot_occup", "plot_config"])
    @pytest.mark.parametrize(
        ("flags", "vlines"), [([], None), (["--vlines", "1,2.5"], [1, 2.5])]
    )
    def test_vlines_option(
        self, tmp_path, monkeypatch, command, flags, vlines
    ):
        dataset = _make_dataset(tmp_path, nmol=2, nbp=10)
        seen = {}
        monkeypatch.setattr(
            catella, command, lambda *args, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [command, "chr1", str(dataset._dataset_file), "--no-show",
             *flags],
        )
        assert result.exit_code == 0, result.output
        assert seen["vlines"] == vlines

    @pytest.mark.parametrize("command", ["plot_occup", "plot_config"])
    def test_subset_option(self,tmp_path, monkeypatch, command):
        dataset = _make_dataset(tmp_path, nmol=2, nbp=10)
        seen = {}
        monkeypatch.setattr(
            catella, command, lambda *args, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [command, "chr1", str(dataset._dataset_file), "--no-show",
             "--subset", "kept"],
        )
        assert result.exit_code == 0, result.output
        assert seen["subset"] == "kept"

    @pytest.mark.filterwarnings(
        "ignore:__array__ implementation doesn't accept a copy keyword"
        ":DeprecationWarning"
    )
    def test_with_mols_cmap(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=6, nbp=10)
        SimAnalysis().compute_occup(dataset)
        dataset.save()
        out_file = tmp_path / "occup_subset.png"

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1",
                str(dataset._dataset_file),
                "--mols",
                "0",
                "--mols",
                "2",
                "--cmap",
                "viridis",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    @pytest.mark.filterwarnings(
        "ignore:__array__ implementation doesn't accept a copy keyword"
        ":DeprecationWarning"
    )
    def test_with_time_computes_occup(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=4, nbp=10)
        out_file = tmp_path / "occup_time.png"

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1",
                str(dataset._dataset_file),
                "--time",
                "0",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    @pytest.mark.filterwarnings(
        "ignore:__array__ implementation doesn't accept a copy keyword"
        ":DeprecationWarning"
    )
    def test_plot_mean_and_edata(self, tmp_path):
        dataset = _make_dataset(tmp_path, nmol=4, nbp=10)
        out_file = tmp_path / "occup_mean.png"

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1",
                str(dataset._dataset_file),
                "--time",
                "0",
                "--plot-mean",
                "--plot-edata",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def _two_region_file(self, tmp_path):
        rng = np.random.default_rng(2)
        dataset = SimManager(nworker=1, verbose=False).run(
            regions=["chr1", "chr2"],
            nsim=2,
            settings=SimSettings(**_settings_dict()),
            meth_prob={
                "chr1": rng.random((4, 20)),
                "chr2": rng.random((3, 30)),
            },
            out_dir=tmp_path / "sim_out",
            seed=2,
        )
        for region, shape in (("chr1", (4, 20)), ("chr2", (3, 30))):
            dataset.analysis[region]["occup"] = pd.DataFrame(rng.random(shape))
        SimAnalysis().sort_by_linkage(dataset)
        dataset.save()
        return dataset._dataset_file

    @pytest.mark.filterwarnings(
        "ignore:__array__ implementation doesn't accept a copy keyword"
        ":DeprecationWarning"
    )
    def test_several_regions(self, tmp_path):
        dataset_file = self._two_region_file(tmp_path)
        out_file = tmp_path / "occup_two.png"

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1,chr2",
                str(dataset_file),
                "--link-mat",
                "occup_linkage",
                "--sharex",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_mols_with_several_regions_fails(self, tmp_path):
        dataset_file = self._two_region_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "plot_occup",
                "chr1,chr2",
                str(dataset_file),
                "--mols",
                "0",
                "--no-show",
            ],
        )
        assert result.exit_code != 0
        assert "single region" in result.output


class TestPlotMeth:
    def test_with_link_mat_name(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        exp = MethPrintExperiment.load(exp_file)
        MethPrintAnalysis().sort_by_linkage(exp, data_name="meth_prob")
        exp.save()
        out_file = tmp_path / "methmap_sorted.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--key",
                "meth_prob",
                "--link-mat",
                "meth_prob_linkage",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_with_cmap(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        out_file = tmp_path / "methmap_cmap.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--key",
                "meth_prob",
                "--cmap",
                "viridis",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_with_cbar_label(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        out_file = tmp_path / "methmap_cbar_label.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--key",
                "meth_prob",
                "--cbar-label",
                "Custom label",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_with_raw(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        exp.save(exp_file)
        out_file = tmp_path / "methmap_raw.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--which",
                "test",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_which_passed_through(self, tmp_path, monkeypatch):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        exp.save(exp_file)
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kw: seen.update(kw)
        )

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--key",
                "unmeth_smoothed",
                "--which",
                "unmeth",
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen["which"] == "unmeth"

    def test_raw_test_without_key_or_which(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        exp.save(exp_file)
        out_file = tmp_path / "methmap_default.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def _two_region_exp_file(self, tmp_path):
        rng = np.random.default_rng(7)
        rows = make_test_rows(nmol=6, nbp=20) + [
            (f"n{m}", pos, "chr2", "+", round(float(rng.random()), 3), "a")
            for m in range(4)
            for pos in range(0, 30, 5)
        ]
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20, "chr2": 30})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        exp = MethPrintExperiment.load(exp_file)
        MethPrintAnalysis().sort_by_linkage(
            exp, data_name="meth_prob", fill_nan=0.0
        )
        exp.save()
        return exp_file

    @pytest.mark.parametrize("value", ["prob", "energy"])
    def test_several_regions_with_key(self, tmp_path, value):
        exp_file = self._two_region_exp_file(tmp_path)
        out_file = tmp_path / f"methmap_two_{value}.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1,chr2",
                "--key",
                "meth_prob",
                "--value",
                value,
                "--link-mat",
                "meth_prob_linkage",
                "--sharex",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_coords_labels_genomic_positions(self, tmp_path, monkeypatch):
        test_file = tmp_path / "test.tsv"
        write_tsv(
            test_file,
            [("m0", 3170000 + p, "chr1", "+", 0.5, "a") for p in range(20)],
        )
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 4000000})
        exp = catella.load_raw(
            chromsize=chromsize,
            test_file=test_file,
            regions=[("chr1", 3170000, 3170020, "reg")],
        )
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "reg",
                "--which",
                "test",
                "--coords",
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen["coords"] is True

    @pytest.mark.parametrize(
        ("flags", "dendro"),
        [([], None), (["--dendro"], True), (["--no-dendro"], False)],
    )
    def test_dendro_option(self, tmp_path, monkeypatch, flags, dendro):
        exp_file = self._two_region_exp_file(tmp_path)
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            ["plot_meth", str(exp_file), "chr1", "--which", "test",
             "--no-show", *flags],
        )
        assert result.exit_code == 0, result.output
        assert seen["dendro"] is dendro

    @pytest.mark.parametrize(
        ("value", "ok"), [("5", True), ("3,7.5", True), ("a", False)]
    )
    def test_vlines_option(self, tmp_path, monkeypatch, value, ok):
        exp_file = self._two_region_exp_file(tmp_path)
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            ["plot_meth", str(exp_file), "chr1", "--which", "test",
             "--vlines", value, "--no-show"],
        )
        if ok:
            assert result.exit_code == 0, result.output
            assert seen["vlines"] == [float(v) for v in value.split(",")]
        else:
            assert result.exit_code != 0
            assert "vlines must be comma-separated numbers" in result.output

    @pytest.mark.parametrize(
        ("value", "ok"), [("10,3", True), ("10", False), ("a,b", False)]
    )
    def test_figsize_option(self, tmp_path, monkeypatch, value, ok):
        exp_file = self._two_region_exp_file(tmp_path)
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--which",
                "test",
                "--figsize",
                value,
                "--no-show",
            ],
        )
        if ok:
            assert result.exit_code == 0, result.output
            assert seen["figsize"] == (10.0, 3.0)
        else:
            assert result.exit_code != 0
            assert "figsize must be W,H" in result.output

    def test_fontsize_option(self, tmp_path, monkeypatch):
        exp_file = self._two_region_exp_file(tmp_path)
        seen = {}
        monkeypatch.setattr(
            catella, "plot_meth", lambda obj, **kwargs: seen.update(kwargs)
        )
        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--which",
                "test",
                "--fontsize",
                "11",
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert seen["fontsize"] == 11.0

    def test_several_regions_with_raw(self, tmp_path):
        exp_file = self._two_region_exp_file(tmp_path)
        out_file = tmp_path / "methmap_two_raw.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1,chr2",
                "--which",
                "test",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()


class TestPlotMethEnergy:
    def _make_exp_file(self, tmp_path):
        rows = make_test_rows(nmol=6, nbp=20)
        test_file = tmp_path / "test.tsv"
        write_tsv(test_file, rows)
        chromsize = tmp_path / "sizes.tsv"
        write_chromsize(chromsize, {"chr1": 20})
        exp_file = tmp_path / "exp.h5"
        exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
        catella.compute_empirical_prob(exp, out_file=exp_file, lnuc=5)
        return exp_file

    def test_writes_figure_file(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        out_file = tmp_path / "energymap.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--value",
                "energy",
                "--key",
                "meth_prob",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_with_emax(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        out_file = tmp_path / "energymap_emax.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--value",
                "energy",
                "--key",
                "meth_prob",
                "--emax",
                "30",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_with_cmap_and_cbar_label(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        out_file = tmp_path / "energymap_cmap.png"

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--value",
                "energy",
                "--key",
                "meth_prob",
                "--cmap",
                "viridis",
                "--cbar-label",
                "Custom label",
                "--out-file",
                str(out_file),
                "--no-show",
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()

    def test_energy_without_key_fails(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "plot_meth",
                str(exp_file),
                "chr1",
                "--value",
                "energy",
                "--which",
                "test",
                "--no-show",
            ],
        )
        assert result.exit_code != 0


class TestView:
    @staticmethod
    def _make_exp_file(tmp_path):
        exp = make_empirical_exp(tmp_path)
        exp_file = tmp_path / "exp.h5"
        exp.save(exp_file)
        exp.close()
        return exp_file

    def test_experiment_listing(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        result = runner.invoke(app, ["view", str(exp_file)])
        assert result.exit_code == 0, result.output
        assert result.output.startswith(f"EXPERIMENT: {exp_file}")
        assert "REGION chr1" in result.output
        assert "GLOBAL ANALYSIS" in result.output

    def test_dataset_listing(self, tmp_path):
        ds = make_dataset(tmp_path)
        result = runner.invoke(app, ["view", str(ds._dataset_file)])
        assert result.exit_code == 0, result.output
        assert result.output.startswith("DATASET: ")
        assert "SETTINGS" in result.output

    def test_region_option(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        result = runner.invoke(
            app, ["view", str(exp_file), "--region", "chr1"]
        )
        assert result.exit_code == 0, result.output
        assert "REGION chr1" in result.output

    def test_unknown_region(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        result = runner.invoke(app, ["view", str(exp_file), "--region", "x"])
        assert result.exit_code != 0
        output = " ".join(_ANSI.sub("", result.output).split())
        assert "region 'x' not in file; available: chr1" in output

    def test_not_hdf5(self, tmp_path):
        path = tmp_path / "x.h5"
        path.write_text("hello")
        result = runner.invoke(app, ["view", str(path)])
        assert result.exit_code != 0
        assert "notanHDF5file" in _squashed(result.output)

    def test_untagged_file(self, tmp_path):
        path = _untagged_file(tmp_path)
        result = runner.invoke(app, ["view", str(path)])
        assert result.exit_code != 0
        assert "notacatellafile" in _squashed(result.output)

    def test_dataset_without_raw_dir(self, tmp_path):
        ds = make_dataset(tmp_path)
        ds_file = ds._dataset_file
        raw_dir = ds._raw_dir
        ds.close()
        shutil.rmtree(raw_dir)
        result = runner.invoke(app, ["view", str(ds_file)])
        assert result.exit_code == 0, result.output
        assert "raw_dir not found" in result.output
        assert "DATASET: " in result.output

    def test_key_preview(self, tmp_path):
        exp_file = self._make_exp_file(tmp_path)
        result = runner.invoke(
            app, ["view", str(exp_file), "--key", "meth_prob", "--head", "1"]
        )
        assert result.exit_code == 0, result.output
        assert result.output.startswith("analysis/chr1/meth_prob  (3 x 20")
        assert "first 1 row)" in result.output

    def test_global_preview(self, tmp_path):
        ds = make_dataset(tmp_path)
        with SimDataset.load(ds._dataset_file) as loaded:
            loaded.global_analysis["params"] = pd.DataFrame({"lnuc": [5]})
            loaded.save()
        result = runner.invoke(
            app,
            ["view", str(ds._dataset_file), "--key", "params", "--global"],
        )
        assert result.exit_code == 0, result.output
        assert result.output.startswith("global_analysis/params")

    @pytest.mark.parametrize(
        ("flags", "msg"),
        [
            (["--global"], "--global requires --key"),
            (["--head", "3"], "--head requires --key"),
            (
                ["--key", "k", "--global", "--region", "chr1"],
                "--global and --region are mutually exclusive",
            ),
            (["--key", "zz"], "key 'zz' not found"),
            (
                ["--key", "meth_prob", "--head", "0"],
                "head must be positive, got 0",
            ),
        ],
    )
    def test_option_errors(self, tmp_path, flags, msg):
        exp_file = self._make_exp_file(tmp_path)
        result = runner.invoke(app, ["view", str(exp_file), *flags])
        assert result.exit_code != 0
        assert msg in " ".join(_ANSI.sub("", result.output).split())
