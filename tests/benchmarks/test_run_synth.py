# test_run_synth.py

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import run_synth
from typer.testing import CliRunner

from tests._helpers.bench import has_env, pdf_pages

runner = CliRunner()

needs_env = pytest.mark.skipif(
    not has_env(run_synth.ENV),
    reason=f"conda env {run_synth.ENV} not available",
)


class TestDatasetSpecs:
    def test_full_count(self):
        specs = run_synth.dataset_specs()
        n_test = len(run_synth.CONDITIONS) * len(run_synth.TEST_SEEDS)
        assert len(specs) == 1 + n_test

    def test_tuning_dataset_first(self):
        spec = run_synth.dataset_specs()[0]
        assert spec["cond"] == "tune"
        assert spec["seed"] == run_synth.TUNE_SEED
        assert spec["seed"] not in run_synth.TEST_SEEDS

    def test_overrides_applied(self):
        specs = run_synth.dataset_specs()
        for spec in specs[1:]:
            override = run_synth.CONDITIONS[spec["cond"]]
            for key, value in override.items():
                assert spec["params"][key] == value
            for key, value in run_synth.BASE_PARAMS.items():
                if key not in override:
                    assert spec["params"][key] == value

    def test_common_params(self):
        for spec in run_synth.dataset_specs():
            params = spec["params"]
            assert params["controls"] is True
            assert params["double_strand"] is True
            assert params["nmol"] == run_synth.NMOL
            assert params["seed"] == spec["seed"]

    def test_quick(self):
        specs = run_synth.dataset_specs(quick=True)
        assert [s["cond"] for s in specs] == ["tune", "default"]
        assert all(s["params"]["nmol"] == run_synth.QUICK_NMOL for s in specs)


class TestRunTasks:
    def test_serial_and_pool_match(self, tmp_path):
        args = [(tmp_path, "c", seed) for seed in range(5)]
        serial = run_synth._run_tasks(run_synth.dataset_dir, args, 1)
        pooled = run_synth._run_tasks(run_synth.dataset_dir, args, 2)
        assert serial == pooled
        assert serial[3] == tmp_path / "data" / "c" / "s3"


class TestDatasetDir:
    def test_layout(self, tmp_path):
        path = run_synth.dataset_dir(tmp_path, "default", 2)
        assert path == tmp_path / "data" / "default" / "s2"


class TestMakeData:
    def test_writes_datasets_without_conversion(self, tmp_path):
        specs = run_synth.make_data(tmp_path, quick=True, convert=False)
        assert len(specs) == 2
        for spec in specs:
            ddir = run_synth.dataset_dir(tmp_path, spec["cond"], spec["seed"])
            assert spec["dir"] == str(ddir)
            for name in (
                "synth.tsv",
                "synth.sam",
                "synth.meth.tsv",
                "synth.unmeth.sam",
                "synth.truth.bed",
            ):
                assert (ddir / name).exists()
            fai = ddir / "synth.fa.fai"
            assert fai.read_text().split("\t")[:2] == [
                "chr1",
                str(run_synth.NBP),
            ]
            assert fai.stat().st_mtime >= (ddir / "synth.fa").stat().st_mtime
        record = json.loads((tmp_path / "datasets.json").read_text())
        assert record["quick"] is True
        assert len(record["datasets"]) == 2
        assert record["grids"] == json.loads(json.dumps(run_synth.GRIDS))

    def test_parallel_matches_serial(self, tmp_path):
        run_synth.make_data(tmp_path / "a", quick=True, convert=False)
        run_synth.make_data(
            tmp_path / "b", quick=True, convert=False, nworker=2
        )
        files_a = sorted(
            p.relative_to(tmp_path / "a")
            for p in (tmp_path / "a" / "data").rglob("*")
            if p.is_file()
        )
        assert files_a
        for rel in files_a:
            a = (tmp_path / "a" / rel).read_bytes()
            b = (tmp_path / "b" / rel).read_bytes()
            assert a == b

    @needs_env
    def test_writes_indexed_bams(self, tmp_path):
        run_synth.make_data(tmp_path, quick=True)
        ddir = run_synth.dataset_dir(tmp_path, "default", 1)
        for name in ("synth", "synth.meth", "synth.unmeth"):
            assert (ddir / f"{name}.bam").exists()
            assert (ddir / f"{name}.bam.bai").exists()


class TestReadTruth:
    def test_columns(self, tmp_path):
        run_synth.make_data(tmp_path, quick=True, convert=False)
        ddir = run_synth.dataset_dir(tmp_path, "default", 1)
        truth = run_synth.read_truth(ddir)
        assert list(truth.columns) == ["mol_id", "start", "end"]
        assert truth["mol_id"].nunique() == run_synth.QUICK_NMOL


class TestMcc:
    def test_perfect(self):
        truth = np.array([1, 1, 0, 0, 1], dtype=bool)
        assert run_synth.mcc(truth, truth) == pytest.approx(1.0)

    def test_inverted(self):
        truth = np.array([1, 1, 0, 0, 1], dtype=bool)
        assert run_synth.mcc(truth, ~truth) == pytest.approx(-1.0)

    def test_constant_prediction(self):
        truth = np.array([1, 1, 0, 0, 1], dtype=bool)
        assert run_synth.mcc(truth, np.ones(5, dtype=bool)) == 0.0

    def test_known_value(self):
        truth = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
        pred = np.array([1, 1, 0, 0, 0, 1], dtype=bool)
        assert run_synth.mcc(truth, pred) == pytest.approx(1 / 3)


class TestScoreCalls:
    def _truth(self):
        return pd.DataFrame(
            {
                "mol_id": ["a", "a", "b"],
                "start": [10, 40, 20],
                "end": [30, 60, 50],
            }
        )

    def test_perfect_calls(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a", "b"], 80)
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores["mol_id"].tolist() == ["a", "b"]
        assert scores["mcc"].tolist() == pytest.approx([1.0, 1.0])
        assert scores["count_err"].tolist() == [0, 0]

    def test_merged_calls(self):
        truth = self._truth()
        merged = pd.DataFrame({"mol_id": ["a"], "start": [10], "end": [60]})
        calls = run_synth.intervals_to_calls(merged, ["a"], 80)
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores["count_err"].tolist() == [-1]
        assert 0 < scores["mcc"].iloc[0] < 1

    def test_probability_occupancy(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a", "b"], 80)
        calls.occ = 0.4 + 0.2 * calls.occ
        calls.count = np.array([2.4, 0.8])
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores["mcc"].tolist() == pytest.approx([1.0, 1.0])
        assert scores["count_err"].tolist() == pytest.approx([0.4, -0.2])

    def test_trim_excludes_ends(self):
        truth = pd.DataFrame({"mol_id": ["a"], "start": [0], "end": [10]})
        empty = pd.DataFrame(columns=["mol_id", "start", "end"])
        calls = run_synth.intervals_to_calls(empty, ["a"], 80)
        calls.occ[0, 40:50] = 1
        truth_mid = pd.concat(
            [
                truth,
                pd.DataFrame({"mol_id": ["a"], "start": [40], "end": [50]}),
            ]
        )
        scores = run_synth.score_calls(calls, truth_mid, nbp=80, trim=20)
        assert scores["mcc"].iloc[0] == pytest.approx(1.0)
        assert scores["brier"].iloc[0] == pytest.approx(0.0)

    def test_brier_perfect(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a", "b"], 80)
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores["brier"].tolist() == pytest.approx([0.0, 0.0])

    def test_brier_probability_occupancy(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a", "b"], 80)
        calls.occ = 0.4 + 0.2 * calls.occ
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores["brier"].tolist() == pytest.approx([0.16, 0.16])

    def test_columns(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a", "b"], 80)
        scores = run_synth.score_calls(calls, truth, nbp=80, trim=5)
        assert scores.columns.tolist() == [
            "mol_id", "mcc", "count_err", "brier"
        ]


class TestBrier:
    def test_perfect(self):
        truth = np.array([True, False, True])
        assert run_synth.brier(truth, truth.astype(float)) == 0.0

    def test_all_wrong(self):
        truth = np.array([True, False])
        assert run_synth.brier(truth, np.array([0.0, 1.0])) == 1.0

    def test_known_value(self):
        truth = np.array([1, 0])
        prob = np.array([0.6, 0.4])
        assert run_synth.brier(truth, prob) == pytest.approx(0.16)


class TestGridCombos:
    def test_product(self):
        combos = run_synth.grid_combos({"a": [1, 2], "b": ["x", "y"]})
        assert combos == [
            {"a": 1, "b": "x"},
            {"a": 1, "b": "y"},
            {"a": 2, "b": "x"},
            {"a": 2, "b": "y"},
        ]

    def test_competitor_grids_have_four_combos(self):
        for tool in run_synth.TOOLS:
            if tool != "catella":
                assert len(run_synth.grid_combos(run_synth.GRIDS[tool])) == 4

    def test_catella_is_not_tuned(self):
        assert run_synth.grid_combos(run_synth.GRIDS["catella"]) == [{}]

    def test_ft_grid_combined_not_shorter(self):
        for params in run_synth.grid_combos(run_synth.GRIDS["ft"]):
            assert params["combined_length"] >= params["nucleosome_length"]


class TestSummarize:
    def _results(self):
        rows = []
        for seed, (cat, ft) in enumerate([(0.9, 0.7), (0.8, 0.85)], 1):
            for mol, shift in (("m0", 0.05), ("m1", -0.05)):
                rows.append(("catella", "tuned", "c", seed, mol, cat + shift))
                rows.append(("ft", "tuned", "c", seed, mol, ft + shift))
        results = pd.DataFrame(
            rows, columns=["tool", "variant", "cond", "seed", "mol_id", "mcc"]
        )
        results["count_err"] = 1.0
        return results

    def test_per_tool(self):
        per_tool, _ = run_synth.summarize(self._results())
        cat = per_tool[per_tool["tool"] == "catella"].iloc[0]
        assert cat["mcc_mean"] == pytest.approx(0.85)
        assert cat["mcc_sd"] == pytest.approx(np.std([0.9, 0.8], ddof=1))
        assert cat["count_err_mean"] == pytest.approx(1.0)
        assert cat["n"] == 2
        assert "brier_mean" not in per_tool.columns

    def test_per_tool_brier(self):
        results = self._results()
        results["brier"] = np.where(results["seed"] == 1, 0.1, 0.3)
        per_tool, _ = run_synth.summarize(results)
        cat = per_tool[per_tool["tool"] == "catella"].iloc[0]
        assert cat["brier_mean"] == pytest.approx(0.2)
        assert cat["brier_sd"] == pytest.approx(np.std([0.1, 0.3], ddof=1))
        assert cat["mcc_mean"] == pytest.approx(0.85)

    def test_paired(self):
        _, paired = run_synth.summarize(self._results())
        assert len(paired) == 1
        row = paired.iloc[0]
        assert row["other"] == "ft"
        assert row["diff_mean"] == pytest.approx((0.2 - 0.05) / 2)
        assert row["wins"] == 1
        assert row["n"] == 2


FAKE_VERSIONS = {
    "catella": "0.1.0",
    "fibertools": "0.13.1",
    "fiberhmm": "3.0.2",
    "samtools": "1.25",
}


@pytest.fixture
def fake_tools(monkeypatch):
    runs = []

    def fake_run_tool(tool, ddir, workdir, params, env=run_synth.ENV):
        runs.append(tool)
        truth = run_synth.read_truth(ddir)
        mol_ids = list(dict.fromkeys(truth["mol_id"]))
        perfect = tool == "catella" or 85 in params.values()
        if not perfect:
            truth = truth.iloc[::2]
        return run_synth.intervals_to_calls(truth, mol_ids, run_synth.NBP)

    monkeypatch.setattr(run_synth, "run_tool", fake_run_tool)
    monkeypatch.setattr(
        run_synth, "tool_versions", lambda env=run_synth.ENV: FAKE_VERSIONS
    )
    return runs


@pytest.fixture
def tuned_out(tmp_path, fake_tools):
    run_synth.make_data(tmp_path, quick=True, convert=False)
    run_synth.tune(tmp_path)
    fake_tools.clear()
    return tmp_path


class TestEvaluateUnits:
    def test_one_result_file_per_unit(self, tuned_out):
        run_synth.evaluate(tuned_out)
        for tool in run_synth.TOOLS:
            path = run_synth.unit_result_path(tuned_out, tool, "default", 1)
            assert path.suffix == ".tsv"
            table = pd.read_csv(path, sep="\t")
            assert set(table["tool"]) == {tool}
            assert set(table["variant"]) == {"tuned", "default"}
            assert len(table) == 2 * run_synth.QUICK_NMOL

    def test_existing_units_skipped(self, tuned_out, fake_tools):
        run_synth.evaluate(tuned_out)
        assert len(fake_tools) == 2 * len(run_synth.TOOLS)
        fake_tools.clear()
        run_synth.evaluate(tuned_out)
        assert fake_tools == []
        run_synth.evaluate(tuned_out, tools=["ft"], overwrite=True)
        assert fake_tools == ["ft", "ft"]

    def test_filters(self, tuned_out, fake_tools):
        run_synth.evaluate(tuned_out, tools=["ft"], conds=["default"])
        assert set(fake_tools) == {"ft"}
        results = pd.read_csv(tuned_out / "results.tsv", sep="\t")
        assert set(results["tool"]) == {"ft"}

    @pytest.mark.parametrize(
        "kwargs",
        [{"tools": ["nope"]}, {"conds": ["nope"]}, {"seeds": [99]}],
    )
    def test_unknown_filter_values_raise(self, tuned_out, kwargs):
        with pytest.raises(ValueError):
            run_synth.evaluate(tuned_out, **kwargs)

    def test_partial_summary(self, tuned_out):
        run_synth.evaluate(tuned_out, tools=["catella", "ft"])
        paired = pd.read_csv(tuned_out / "summary_paired.tsv", sep="\t")
        assert set(paired["other"]) == {"ft"}
        assert (tuned_out / "summary.md").exists()

    def test_moved_output_directory(self, tuned_out, tmp_path_factory):
        moved = tmp_path_factory.mktemp("moved") / "out"
        shutil.move(str(tuned_out), str(moved))
        results = run_synth.evaluate(moved)
        assert len(results) == len(run_synth.TOOLS) * 2 * run_synth.QUICK_NMOL

    def test_summary_without_results_raises(self, tmp_path):
        with pytest.raises(ValueError):
            run_synth.write_summary(tmp_path)

    def test_versions_recorded(self, tuned_out):
        run_synth.evaluate(tuned_out)
        saved = json.loads((tuned_out / "versions.json").read_text())
        assert saved == FAKE_VERSIONS
        text = (tuned_out / "summary.md").read_text()
        assert "## Tool versions" in text
        assert "- fibertools: 0.13.1" in text

    def test_summary_without_versions(self, tuned_out):
        run_synth.evaluate(tuned_out)
        (tuned_out / "versions.json").unlink()
        run_synth.write_summary(tuned_out)
        text = (tuned_out / "summary.md").read_text()
        assert "## Tool versions" not in text


@pytest.fixture
def evaluated_out(tuned_out):
    run_synth.evaluate(tuned_out)
    return tuned_out


class TestRescore:
    def test_scores_unchanged(self, evaluated_out, fake_tools):
        before = pd.read_csv(evaluated_out / "results.tsv", sep="\t")
        fake_tools.clear()
        after = run_synth.rescore(evaluated_out)
        assert fake_tools == []
        pd.testing.assert_frame_equal(
            before.reset_index(drop=True), after.reset_index(drop=True)
        )

    def test_adds_new_columns(self, evaluated_out):
        path = run_synth.unit_result_path(evaluated_out, "ft", "default", 1)
        table = pd.read_csv(path, sep="\t").drop(columns="brier")
        table.to_csv(path, sep="\t", index=False)
        results = run_synth.rescore(evaluated_out)
        assert results["brier"].notna().all()
        assert "brier" in pd.read_csv(path, sep="\t").columns

    def test_missing_calls_raise(self, evaluated_out):
        shutil.rmtree(evaluated_out / "calls" / "ft_default")
        with pytest.raises(ValueError):
            run_synth.rescore(evaluated_out)

    def test_no_results_raise(self, tmp_path):
        with pytest.raises(ValueError):
            run_synth.rescore(tmp_path)

    def test_cli(self, evaluated_out):
        result = runner.invoke(run_synth.app, ["rescore", str(evaluated_out)])
        assert result.exit_code == 0, result.output
        assert (evaluated_out / "summary.md").exists()


PER_PAGE = run_synth._occupancy_per_page(len(run_synth.TOOLS) + 2)


class TestPlotOccupancy:
    def test_default_path_and_pages(self, evaluated_out):
        path = run_synth.plot_occupancy(evaluated_out, "default", 1)
        expected = (
            evaluated_out / "plots" / "occupancy_default_s1_tuned.pdf"
        )
        assert path == expected
        assert path.read_bytes().startswith(b"%PDF")
        assert pdf_pages(path) == -(-run_synth.QUICK_NMOL // PER_PAGE)

    def test_nmol(self, evaluated_out, tmp_path):
        path = run_synth.plot_occupancy(
            evaluated_out, "default", 1, nmol=5, path=tmp_path / "a.pdf"
        )
        assert pdf_pages(path) == -(-5 // PER_PAGE)

    def test_nmol_larger_than_dataset(self, evaluated_out, tmp_path):
        path = run_synth.plot_occupancy(
            evaluated_out, "default", 1, nmol=999, path=tmp_path / "a.pdf"
        )
        assert pdf_pages(path) == -(-run_synth.QUICK_NMOL // PER_PAGE)

    def test_explicit_per_page(self, evaluated_out, tmp_path):
        path = run_synth.plot_occupancy(
            evaluated_out, "default", 1, per_page=2, path=tmp_path / "a.pdf"
        )
        assert pdf_pages(path) == -(-run_synth.QUICK_NMOL // 2)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"nmol": 0},
            {"per_page": 0},
            {"per_page": PER_PAGE + 1},
            {"tools": ["nope"]},
        ],
    )
    def test_invalid_args(self, evaluated_out, kwargs):
        with pytest.raises(ValueError):
            run_synth.plot_occupancy(evaluated_out, "default", 1, **kwargs)

    def test_tool_subset_and_default_variant(self, evaluated_out, tmp_path):
        path = run_synth.plot_occupancy(
            evaluated_out,
            "default",
            1,
            variant="default",
            tools=["ft", "catella"],
            path=tmp_path / "a.pdf",
        )
        assert path.exists()

    def test_missing_tool_calls_skipped(self, evaluated_out, tmp_path):
        shutil.rmtree(evaluated_out / "calls" / "ft_tuned")
        path = run_synth.plot_occupancy(
            evaluated_out, "default", 1, path=tmp_path / "a.pdf"
        )
        assert path.exists()

    def test_no_calls_raises(self, tuned_out):
        with pytest.raises(ValueError):
            run_synth.plot_occupancy(tuned_out, "default", 1)

    def test_cli(self, evaluated_out):
        result = runner.invoke(
            run_synth.app,
            [
                "plot_occupancy",
                str(evaluated_out),
                "--cond",
                "default",
                "--seed",
                "1",
                "--nmol",
                "3",
            ],
        )
        assert result.exit_code == 0, result.output
        path = evaluated_out / "plots" / "occupancy_default_s1_tuned.pdf"
        assert pdf_pages(path) == 1


class TestPlotSummary:
    def test_all_pages(self, evaluated_out):
        path = run_synth.plot_summary(evaluated_out)
        assert path == evaluated_out / "plots" / "summary.pdf"
        assert pdf_pages(path) == 6

    def test_partial_results(self, tuned_out):
        run_synth.evaluate(tuned_out, tools=["catella", "ft"])
        path = run_synth.plot_summary(tuned_out)
        assert pdf_pages(path) == 6

    def test_without_catella_skips_paired_page(self, tuned_out):
        run_synth.evaluate(tuned_out, tools=["ft", "fiberhmm"])
        path = run_synth.plot_summary(tuned_out)
        assert pdf_pages(path) == 5

    def test_without_brier_skips_brier_page(self, evaluated_out, tmp_path):
        path = evaluated_out / "results.tsv"
        results = pd.read_csv(path, sep="\t").drop(columns="brier")
        results.to_csv(path, sep="\t", index=False)
        path = run_synth.plot_summary(evaluated_out, path=tmp_path / "s.pdf")
        assert pdf_pages(path) == 5

    def test_without_tune_scores(self, evaluated_out, tmp_path):
        (evaluated_out / "tune_scores.tsv").unlink()
        path = run_synth.plot_summary(evaluated_out, path=tmp_path / "s.pdf")
        assert path == tmp_path / "s.pdf"
        assert pdf_pages(path) == 5

    def test_without_results_raises(self, tmp_path):
        with pytest.raises(ValueError):
            run_synth.plot_summary(tmp_path)

    @pytest.mark.parametrize("command", ["summarize", "plot_summary"])
    def test_cli(self, evaluated_out, command):
        (evaluated_out / "plots" / "summary.pdf").unlink(missing_ok=True)
        result = runner.invoke(run_synth.app, [command, str(evaluated_out)])
        assert result.exit_code == 0, result.output
        assert pdf_pages(evaluated_out / "plots" / "summary.pdf") == 6


class TestReliability:
    def _truth(self):
        return pd.DataFrame({"mol_id": ["a"], "start": [10], "end": [30]})

    def test_perfect_calls_fill_end_bins(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a"], 40)
        bins = run_synth.reliability(calls, truth, nbins=10, nbp=40, trim=0)
        assert len(bins) == 10
        assert bins["n"].tolist() == [20] + [0] * 8 + [20]
        assert bins["y_sum"].tolist() == [0] + [0] * 8 + [20]
        assert bins["occ_sum"].iloc[-1] == pytest.approx(20.0)

    def test_known_binning(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a"], 40)
        calls.occ = 0.3 + 0.4 * calls.occ
        bins = run_synth.reliability(calls, truth, nbins=2, nbp=40, trim=5)
        assert bins["lo"].tolist() == [0.0, 0.5]
        assert bins["n"].tolist() == [10, 20]
        assert bins["y_sum"].tolist() == [0, 20]
        assert bins["occ_sum"].tolist() == pytest.approx([3.0, 14.0])

    def test_invalid_nbins(self):
        truth = self._truth()
        calls = run_synth.intervals_to_calls(truth, ["a"], 40)
        with pytest.raises(ValueError):
            run_synth.reliability(calls, truth, nbins=0, nbp=40)


class TestPlotReliability:
    def test_default_path(self, evaluated_out):
        path = run_synth.plot_reliability(evaluated_out)
        assert path == evaluated_out / "plots" / "reliability_tuned.pdf"
        assert pdf_pages(path) == 1

    def test_missing_tool_skipped(self, evaluated_out, tmp_path):
        shutil.rmtree(evaluated_out / "calls" / "hiddenfoot_tuned")
        path = run_synth.plot_reliability(
            evaluated_out, path=tmp_path / "r.pdf"
        )
        assert path.exists()

    def test_no_calls_raises(self, tuned_out):
        with pytest.raises(ValueError):
            run_synth.plot_reliability(tuned_out)

    @pytest.mark.parametrize(
        "kwargs", [{"conds": ["nope"]}, {"tools": ["nope"]}]
    )
    def test_invalid_args(self, evaluated_out, kwargs):
        with pytest.raises(ValueError):
            run_synth.plot_reliability(evaluated_out, **kwargs)

    def test_cli(self, evaluated_out):
        result = runner.invoke(
            run_synth.app,
            [
                "plot_reliability",
                str(evaluated_out),
                "--tool",
                "ft",
                "--variant",
                "default",
            ],
        )
        assert result.exit_code == 0, result.output
        path = evaluated_out / "plots" / "reliability_default.pdf"
        assert path.exists()


class TestTuneEvaluate:
    def test_pipeline(self, tmp_path, fake_tools):
        run_synth.make_data(tmp_path, quick=True, convert=False)
        tuned = run_synth.tune(tmp_path)
        assert set(tuned) == set(run_synth.TOOLS)
        assert tuned["ft"]["nucleosome_length"] == 85
        scores = pd.read_csv(tmp_path / "tune_scores.tsv", sep="\t")
        assert len(scores) == sum(
            len(run_synth.grid_combos(run_synth.GRIDS[t]))
            for t in run_synth.TOOLS
        )
        saved = json.loads((tmp_path / "tuned_params.json").read_text())
        assert saved == tuned

        results = run_synth.evaluate(tmp_path)
        n_rows = len(run_synth.TOOLS) * 2 * run_synth.QUICK_NMOL
        assert len(results) == n_rows
        assert set(results["variant"]) == {"tuned", "default"}
        calls = run_synth.load_calls(
            tmp_path / "calls" / "ft_tuned" / "default" / "s1.h5"
        )
        assert calls.occ.shape == (run_synth.QUICK_NMOL, run_synth.NBP)
        for name in (
            "results.tsv",
            "summary_per_tool.tsv",
            "summary_paired.tsv",
            "summary.md",
        ):
            assert (tmp_path / name).exists()
        paired = pd.read_csv(tmp_path / "summary_paired.tsv", sep="\t")
        tuned_ft = paired[
            (paired["variant"] == "tuned") & (paired["other"] == "ft")
        ]
        assert tuned_ft["diff_mean"].iloc[0] == pytest.approx(0.0)

    def test_tune_selected_tools_keeps_others(self, tuned_out, fake_tools):
        path = tuned_out / "tuned_params.json"
        before = json.loads(path.read_text())
        scores = pd.read_csv(tuned_out / "tune_scores.tsv", sep="\t")
        before["ft"] = {"stale": 1}
        path.write_text(json.dumps(before))
        tuned = run_synth.tune(tuned_out, tools=["catella"])
        assert set(fake_tools) == {"catella"}
        assert tuned["ft"] == {"stale": 1}
        assert set(tuned) == set(before)
        after = pd.read_csv(tuned_out / "tune_scores.tsv", sep="\t")
        assert len(after) == len(scores)
        assert set(after["tool"]) == set(scores["tool"])

    def test_tune_rejects_unknown_tool(self, tuned_out):
        with pytest.raises(ValueError, match="tools"):
            run_synth.tune(tuned_out, tools=["nope"])


class TestHiddenFootOption:
    @pytest.mark.parametrize("command", ["tune", "evaluate"])
    def test_cli_option(self, tuned_out, monkeypatch, command):
        monkeypatch.setenv("HIDDENFOOT", "unset")
        monkeypatch.chdir(tuned_out)
        result = runner.invoke(
            run_synth.app, [command, str(tuned_out), "--hiddenfoot", "hf"]
        )
        assert result.exit_code == 0, result.output
        assert os.environ["HIDDENFOOT"] == os.path.abspath("hf")
