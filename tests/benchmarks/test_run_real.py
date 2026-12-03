# test_run_real.py

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import callers
import catella
import numpy as np
import pandas as pd
import pytest
import run_real
import synthgen

COMP = str.maketrans("ACGT", "TGCA")


def _revcomp(seq):
    return seq.translate(COMP)[::-1]


def _fibre_with_601(starts, length=1200, seed=0):
    seq = list(synthgen.random_sequence(length, seed=seed))
    core = _revcomp(run_real.CORE_601)
    for start in starts:
        seq[start : start + len(core)] = core
    return "".join(seq)


def _modkit_rows(read_id, doubled, rng, codes=("a", "m"), chrom="601"):
    rows = []
    for code in codes:
        mtase = run_real.MTASE_OF_CODE[code]
        for pos in synthgen.eligible_sites(doubled, mtase, "+"):
            rows.append((read_id, pos, chrom, "+", rng.random(), code))
    return rows


def _write_raw(raw, fibre, nread, seed=0):
    raw.mkdir(parents=True, exist_ok=True)
    doubled = fibre + _revcomp(fibre)
    synthgen.write_fasta({"601": doubled}, raw / "segments.fa")
    rng = np.random.default_rng(seed)
    cols = ["read_id", "ref_position", "chrom", "ref_strand", "mod_qual",
            "mod_code"]
    for sample in run_real.SAMPLES:
        rows = []
        for i in range(nread):
            rows += _modkit_rows(f"{sample}_{i}", doubled, rng)
        table = pd.DataFrame(rows, columns=cols)
        with gzip.open(raw / f"{sample}.tsv.gz", "wt") as fh:
            table.to_csv(fh, sep="\t", index=False)
    return doubled


class TestFind601Dyads:
    def test_both_orientations(self):
        seq = list(synthgen.random_sequence(1500, seed=1))
        seq[100:247] = run_real.CORE_601
        seq[700:847] = _revcomp(run_real.CORE_601)
        dyads = run_real.find_601_dyads("".join(seq))
        assert dyads.tolist() == [173, 773]

    def test_variant_beyond_anchor(self):
        core = list(_revcomp(run_real.CORE_601))
        core[105], core[106] = core[106], core[105]
        seq = list(synthgen.random_sequence(600, seed=2))
        seq[200:347] = core
        assert run_real.find_601_dyads("".join(seq)).tolist() == [273]

    def test_none(self):
        seq = synthgen.random_sequence(600, seed=3)
        assert run_real.find_601_dyads(seq).size == 0


class TestUnwrapCalls:
    def _calls(self, rows):
        return pd.DataFrame(
            rows,
            columns=["read_id", "ref_position", "ref_strand", "mod_qual",
                     "mod_code"],
        )

    def test_fold_and_filter(self):
        fibre = synthgen.random_sequence(200, seed=4)
        doubled = fibre + _revcomp(fibre)
        n = len(fibre)
        lower = int(synthgen.eligible_sites(doubled, "A", "+")[0])
        upper = int(synthgen.eligible_sites(doubled, "A", "+")[-1])
        wrong = int(np.flatnonzero(np.array(list(doubled)) == "C")[0])
        calls = self._calls(
            [
                ("r", lower, "+", 0.9, "a"),
                ("r", upper, "+", 0.2, "a"),
                ("r", wrong, "+", 0.5, "a"),
            ]
        )
        out = run_real.unwrap_calls(calls, doubled)
        assert out["pos"].tolist() == sorted([lower, 2 * n - 1 - upper])
        assert fibre[2 * n - 1 - upper] == "T"
        assert set(out["mod_qual"]) == {0.9, 0.2}

    def test_duplicates_averaged(self):
        fibre = synthgen.random_sequence(200, seed=5)
        doubled = fibre + _revcomp(fibre)
        pos = int(synthgen.eligible_sites(doubled, "A", "+")[0])
        calls = self._calls(
            [("r", pos, "+", 0.2, "a"), ("r", pos, "+", 0.6, "a")]
        )
        out = run_real.unwrap_calls(calls, doubled)
        assert out["mod_qual"].tolist() == pytest.approx([0.4])

    def test_junction_dropped(self):
        fibre = synthgen.random_sequence(200, seed=6)
        n = len(fibre)
        j = next(i for i in range(n) if fibre[i] in "CG")
        doubled = list(fibre + _revcomp(fibre))
        doubled[2 * n - 1 - j] = "A"
        doubled = "".join(doubled)
        calls = self._calls([("r", 2 * n - 1 - j, "+", 0.7, "a")])
        assert run_real.unwrap_calls(calls, doubled).empty

    def test_matches_catella_wrap(self, tmp_path):
        fibre = synthgen.random_sequence(300, seed=7)
        doubled = fibre + _revcomp(fibre)
        rng = np.random.default_rng(0)
        rows = []
        for i in range(3):
            rows += _modkit_rows(
                f"r{i}", doubled, rng, codes=("a",), chrom="fib"
            )
        cols = ["read_id", "ref_position", "chrom", "ref_strand",
                "mod_qual", "mod_code"]
        table = pd.DataFrame(rows, columns=cols)
        table.to_csv(tmp_path / "test.tsv", sep="\t", index=False)
        synthgen.write_fasta({"fib": doubled}, tmp_path / "ref.fa")
        synthgen.write_chromsize(
            {"fib": len(doubled)}, tmp_path / "ref.size"
        )
        exp = catella.load_raw(
            chromsize=tmp_path / "ref.size",
            test_file=tmp_path / "test.tsv",
            fasta_file=tmp_path / "ref.fa",
            mtase="A",
            wrap=True,
            tmp_dir=tmp_path,
        )
        raw = exp.raw["fib"]
        ids = np.asarray(raw.test.mol_id)
        theirs = raw.test.data.assign(
            mol_id=ids[raw.test.data["mol_index"].to_numpy(dtype=int)],
            pos=raw.test.data["pos"].astype(int),
        )
        ours = run_real.unwrap_calls(
            table.drop(columns="chrom"), doubled
        )
        key = ["mol_id", "pos"]
        theirs = theirs.sort_values(key)[key + ["mod_qual"]]
        ours = ours.sort_values(key)[key + ["mod_qual"]]
        np.testing.assert_array_equal(
            theirs[key].to_numpy(), ours[key].to_numpy()
        )
        np.testing.assert_allclose(
            theirs["mod_qual"].to_numpy(), ours["mod_qual"].to_numpy()
        )


class TestSelectMolecules:
    def _calls(self):
        return pd.DataFrame(
            {
                "mol_id": ["full"] * 2 + ["part"] * 2 + ["full2"] * 2,
                "pos": [0, 999, 0, 499, 5, 990],
                "mod_code": "a",
                "mod_qual": 0.5,
            }
        )

    def test_coverage_filter(self):
        ids = run_real.select_molecules(
            self._calls(), 1000, nmol=None, min_cover=0.8, seed=0
        )
        assert ids == ["full", "full2"]

    def test_nmol_deterministic(self):
        kwargs = {"nmol": 1, "min_cover": 0.0, "seed": 3}
        a = run_real.select_molecules(self._calls(), 1000, **kwargs)
        b = run_real.select_molecules(self._calls(), 1000, **kwargs)
        assert a == b and len(a) == 1

    def test_invalid_min_cover(self):
        with pytest.raises(ValueError):
            run_real.select_molecules(
                self._calls(), 1000, nmol=None, min_cover=1.5, seed=0
            )


class TestPrepare:
    def test_outputs(self, tmp_path):
        fibre = _fibre_with_601([100, 297, 494])
        _write_raw(tmp_path / "raw", fibre, nread=6)
        annotation = run_real.prepare(
            tmp_path / "raw", tmp_path / "out", nmol=4, convert=False
        )
        assert annotation["dyads"] == [173, 370, 567]
        assert annotation["fibre_length"] == len(fibre)
        assert all(len(v) == 4 for v in annotation["molecules"].values())
        saved = json.loads((tmp_path / "out" / "annotation.json").read_text())
        assert saved == annotation
        ids = annotation["molecules"]
        ddir = tmp_path / "out" / "test"
        for name, sample in (
            ("synth.tsv", "chromatin"),
            ("synth.meth.tsv", "methylated"),
            ("synth.unmeth.tsv", "unmethylated"),
        ):
            table = pd.read_csv(ddir / name, sep="\t")
            assert set(table["read_id"]) == set(ids[sample])
            assert set(table["mod_code"]) == {"a", "m"}
            assert table["ref_position"].max() < len(fibre)
        sizes = pd.read_csv(ddir / "synth.size", sep="\t")
        assert sizes["length"].tolist() == [len(fibre)]
        for stem in ("synth", "synth.meth", "synth.unmeth"):
            assert (ddir / f"{stem}.sam").exists()
            assert (ddir / f"{stem}.gpc.sam").exists()
        assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
            "annotation.json",
            "test",
        ]

    def test_catella_keeps_every_call(self, tmp_path):
        fibre = _fibre_with_601([100, 297, 494])
        _write_raw(tmp_path / "raw", fibre, nread=6)
        run_real.prepare(
            tmp_path / "raw", tmp_path / "out", nmol=4, convert=False
        )
        ddir = tmp_path / "out" / "test"
        table = pd.read_csv(ddir / "synth.tsv", sep="\t")
        assert set(table["ref_mod_strand"]) == {"+", "-"}
        exp = catella.load_raw(
            chromsize=ddir / "synth.size",
            test_file=ddir / "synth.tsv",
            fasta_file=ddir / "synth.fa",
            mtase=["A", "GC"],
            tmp_dir=tmp_path,
        )
        region = exp.regions[0]
        assert len(exp.raw[region].test.data) == len(table)
        exp.close()


DYADS = np.array([300, 497, 694])


def _calls(centres_per_mol, nbp=1000):
    occ = np.zeros((len(centres_per_mol), nbp), dtype=np.float32)
    for row, centres in enumerate(centres_per_mol):
        for c in centres:
            occ[row, c - 73 : c + 74] = 1
    ids = np.array([f"m{i}" for i in range(len(centres_per_mol))])
    return callers.Calls(ids, occ, occ.sum(axis=1) / 147)


def _spans(n, lo=0, hi=999):
    index = pd.Index([f"m{i}" for i in range(n)], name="mol_id")
    return pd.DataFrame({"lo": lo, "hi": hi}, index=index)


class TestOccupancyRuns:
    def test_runs(self):
        occ = np.array([0, 1, 1, 0, 0.6, 0.6, 0.4, 1])
        runs = run_real.occupancy_runs(occ)
        assert runs.tolist() == [[1, 3], [4, 6], [7, 8]]


class TestMoleculeMetrics:
    def test_perfect_calls(self):
        table = run_real.molecule_metrics(
            _calls([DYADS.tolist()]), _spans(1), DYADS, trim=0
        )
        row = table.loc["m0"]
        assert row["n_calls"] == 3 and row["n_hits"] == 3
        assert row["core"] == 1 and row["linker"] == 0
        assert row["n_pairs"] == 2 and row["n_regular"] == 2
        assert row["kb"] == 1.0
        assert row["lengths"] == [147, 147, 147]

    def test_shifted_calls(self):
        table = run_real.molecule_metrics(
            _calls([(DYADS + 50).tolist()]), _spans(1), DYADS, trim=0
        )
        assert table.loc["m0", "n_hits"] == 0
        assert table.loc["m0", "linker"] > 0

    def test_trim_excludes_edge_calls(self):
        table = run_real.molecule_metrics(
            _calls([DYADS.tolist()]), _spans(1, lo=0, hi=799), DYADS,
            trim=250,
        )
        assert table.loc["m0", "n_calls"] == 2
        assert table.loc["m0", "kb"] == 0.3


class TestAggregate:
    def test_pooled_values(self):
        table = run_real.molecule_metrics(
            _calls([DYADS.tolist(), (DYADS + 50).tolist()]),
            _spans(2), DYADS, trim=0,
        )
        values = run_real.aggregate(table)
        assert values["precision"] == pytest.approx(0.5)
        assert values["spacing"] == pytest.approx(1.0)
        assert values["per_mol"] == pytest.approx(3.0)


class TestFiberScores:
    def test_columns_and_values(self):
        table = run_real.molecule_metrics(
            _calls([DYADS.tolist(), (DYADS + 50).tolist(), []]),
            _spans(3), DYADS, trim=0,
        )
        df = run_real.fiber_scores(table, "test", "tuned", "catella")
        assert list(df.columns[:4]) == ["dataset", "variant", "tool", "mol_id"]
        assert "lengths" not in df.columns
        assert len(df) == 3
        assert set(df["tool"]) == {"catella"}
        df = df.set_index("mol_id")
        assert df.loc["m0", "precision"] == pytest.approx(1.0)
        assert df.loc["m1", "precision"] == pytest.approx(0.0)
        assert df.loc["m0", "contrast"] == pytest.approx(1.0)
        assert df.loc["m0", "spacing"] == pytest.approx(1.0)
        assert np.isnan(df.loc["m2", "precision"])
        assert np.isnan(df.loc["m2", "spacing"])


class TestEquivalenceLabel:
    def test_labels(self):
        rng = np.random.default_rng(0)
        same = np.zeros(1000)
        up = rng.normal(0.1, 0.01, 1000)
        noisy = rng.normal(0.0, 0.1, 1000)
        assert run_real.equivalence_label(same, 0.02, True) == "equivalent"
        assert run_real.equivalence_label(up, 0.02, True) == "better"
        assert run_real.equivalence_label(up, 0.02, False) == "worse"
        assert run_real.equivalence_label(-up, 0.02, False) == "better"
        assert run_real.equivalence_label(noisy, 0.02, True) == (
            "inconclusive"
        )
        assert run_real.equivalence_label(
            np.array([np.nan]), 0.02, True
        ) == "inconclusive"


class TestBootstrap:
    def test_paired_resamples(self):
        table = run_real.molecule_metrics(
            _calls([DYADS.tolist(), (DYADS + 50).tolist()] * 5),
            _spans(10), DYADS, trim=0,
        )
        boots = run_real.bootstrap(
            {"a": table, "b": table.copy()}, nboot=50, seed=1
        )
        assert boots["a"].shape == (50, 4)
        pd.testing.assert_frame_equal(boots["a"], boots["b"])


class TestScore:
    def test_outputs_and_labels(self, tmp_path):
        nmol = 20
        (tmp_path / "annotation.json").write_text(
            json.dumps({"dyads": DYADS.tolist()})
        )
        ddir = tmp_path / "test"
        ddir.mkdir()
        pd.DataFrame(
            {
                "read_id": [f"m{i}" for i in range(nmol)] * 2,
                "ref_position": [0] * nmol + [999] * nmol,
            }
        ).to_csv(ddir / "synth.tsv", sep="\t", index=False)
        good = _calls([DYADS.tolist()] * nmol)
        bad = _calls([(DYADS + 50).tolist()] * nmol)
        for tool, calls in (("catella", good), ("ft", bad)):
            callers.save_calls(
                calls, tmp_path / "calls" / f"{tool}_tuned" / "test.h5"
            )
        out = run_real.score(tmp_path, nboot=100)
        for name in ("real_results.tsv", "real_paired.tsv",
                     "real_summary.md", "real_per_mol.tsv"):
            assert (tmp_path / name).exists()
        per_mol = pd.read_csv(tmp_path / "real_per_mol.tsv", sep="\t")
        assert len(per_mol) == 2 * nmol
        assert set(per_mol["tool"]) == {"catella", "ft"}
        assert (per_mol.loc[per_mol["tool"] == "catella", "precision"]
                == 1).all()
        assert (per_mol.loc[per_mol["tool"] == "ft", "precision"] == 0).all()
        paired = out["paired"].set_index(["dataset", "metric"])["label"]
        assert paired[("test", "precision")] == "better"
        assert paired[("test", "contrast")] == "better"
        assert set(out["paired"]["metric"]) == set(run_real.MARGINS)
        results = out["results"]
        assert set(results["tool"]) == {"catella", "ft"}
        assert set(results["variant"]) == {"tuned"}


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    fibre = _fibre_with_601([300, 497, 694], length=1200)
    _write_raw(tmp_path / "raw", fibre, nread=4)
    out = tmp_path / "out"
    run_real.prepare(tmp_path / "raw", out, nmol=4, convert=False)
    tuned = tmp_path / "tuned_params.json"
    tuned.write_text(
        json.dumps({key: {} for key, _ in run_real.REAL_TOOLS.values()})
    )
    runs = []

    def fake_tool(tool, ddir, workdir, params, env="catella"):
        runs.append((tool, ddir.name))
        mol_ids = callers._test_mol_ids(ddir)
        occ = _calls([[373, 570]] * len(mol_ids), nbp=len(fibre)).occ
        return callers.Calls(
            np.asarray(mol_ids), occ, np.full(len(mol_ids), 2.0)
        )

    monkeypatch.setattr(run_real, "run_real_tool", fake_tool)
    monkeypatch.setattr(
        run_real.callers, "tool_versions", lambda env="catella": {}
    )
    return out, tuned, runs


class TestRealTools:
    def test_one_entry_per_tool_family(self):
        assert set(run_real.REAL_TOOLS) == {
            "catella",
            "hiddenfoot",
            "fiberhmm",
            "ft",
            "fiberhmm_pre_m6a",
        }

    def test_catella_uses_both_channels_with_no_fixed_llink(
        self, tmp_path, monkeypatch
    ):
        seen = {}

        def fake_runner(ddir, workdir, **kwargs):
            seen.update(kwargs)

        monkeypatch.setitem(
            run_real.callers.TOOLS, "catella", (fake_runner, {})
        )
        run_real.run_real_tool("catella", tmp_path, tmp_path, {})
        assert seen == {"mtase": ["A", "GC"]}


class TestEvaluate:
    def test_units_and_skip(self, prepared):
        out, tuned, runs = prepared
        paths = run_real.evaluate(out, tuned)
        assert len(paths) == len(run_real.DATASETS) * len(
            run_real.REAL_TOOLS
        ) * 2
        assert (out / "versions.json").exists()
        assert len(runs) == len(paths)
        runs.clear()
        run_real.evaluate(out, tuned, tools=["catella"])
        assert runs == []
        run_real.evaluate(out, tuned, tools=["catella"], overwrite=True)
        assert runs == [("catella", "test")] * 2

    def test_unknown_tool(self, prepared):
        out, tuned, _ = prepared
        with pytest.raises(ValueError):
            run_real.evaluate(out, tuned, tools=["nope"])

    def test_score_and_plot(self, prepared):
        out, tuned, _ = prepared
        run_real.evaluate(out, tuned)
        result = run_real.score(out, nboot=20)
        assert set(result["paired"]["other"]) == set(run_real.REAL_TOOLS) - {
            "catella"
        }
        path = run_real.plot(out, nmol=3)
        assert path == out / "plots" / "real_tuned.pdf"
        assert path.read_bytes().startswith(b"%PDF")

    def test_plot_without_calls(self, prepared):
        out, _, _ = prepared
        with pytest.raises(ValueError):
            run_real.plot(out)


@pytest.mark.skipif(sys.platform == "win32", reason="needs bash")
class TestRunRealScript:
    SCRIPT = Path(run_real.__file__).with_suffix(".sh")

    @pytest.fixture
    def wrapper(self, tmp_path):
        bindir = tmp_path / "bin"
        bindir.mkdir()
        log = tmp_path / "calls.log"
        fake = bindir / "python"
        fake.write_text(f'#!/bin/sh\nshift\necho "$*" >> "{log}"\n')
        fake.chmod(0o755)
        path = f"{bindir}{os.pathsep}{os.environ['PATH']}"
        env = {**os.environ, "PATH": path}
        env.pop("HIDDENFOOT", None)

        def run(*args):
            proc = subprocess.run(
                ["bash", str(self.SCRIPT), *args],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            calls = log.read_text().splitlines() if log.exists() else []
            return proc, calls

        return run

    def test_help(self, wrapper):
        proc, calls = wrapper("--help")
        assert proc.returncode == 0
        assert "--raw-dir" in proc.stdout
        assert calls == []

    def test_unknown_step(self, wrapper, tmp_path):
        proc, calls = wrapper(str(tmp_path / "o"), "--steps", "nope")
        assert proc.returncode == 1
        assert "unknown step: nope" in proc.stderr
        assert calls == []

    def test_prepare_needs_raw_dir(self, wrapper, tmp_path):
        out = tmp_path / "o"
        proc, calls = wrapper(str(out), "--tuned", "t.json")
        assert proc.returncode == 1
        assert "--raw-dir" in proc.stderr
        assert calls == []

    def test_evaluate_needs_tuned(self, wrapper, tmp_path):
        out = tmp_path / "o"
        proc, calls = wrapper(str(out), "--raw-dir", "raw")
        assert proc.returncode == 1
        assert "--tuned" in proc.stderr
        assert calls == []

    def test_score_and_plot_need_neither(self, wrapper, tmp_path):
        out = tmp_path / "o"
        proc, calls = wrapper(str(out), "--steps", "score,plot")
        assert proc.returncode == 0
        assert [c.split()[0] for c in calls] == ["score", "plot"]

    def test_pipeline_order(self, wrapper, tmp_path):
        out = tmp_path / "o"
        proc, calls = wrapper(
            str(out),
            "--steps",
            "plot,score,evaluate,prepare",
            "--raw-dir",
            "raw",
            "--tuned",
            "t.json",
        )
        assert proc.returncode == 0
        assert [c.split()[0] for c in calls] == [
            "prepare",
            "evaluate",
            "score",
            "plot",
        ]

    def test_prepare_skipped_when_annotated(self, wrapper, tmp_path):
        out = tmp_path / "o"
        out.mkdir()
        (out / "annotation.json").write_text("{}")
        proc, calls = wrapper(str(out), "--steps", "prepare,score")
        assert proc.returncode == 0
        assert "prepare skipped" in proc.stdout
        assert [c.split()[0] for c in calls] == ["score"]

    def test_options_forwarded(self, wrapper, tmp_path):
        out = tmp_path / "o"
        proc, calls = wrapper(
            str(out),
            "--raw-dir",
            "raw",
            "--tuned",
            "t.json",
            "--nmol",
            "50",
            "--ntrack",
            "4",
            "--nworker",
            "3",
            "--env",
            "myenv",
            "--hiddenfoot",
            "hf",
        )
        assert proc.returncode == 0
        assert calls == [
            f"prepare raw {out} --nmol 50 --env myenv",
            (
                f"evaluate {out} --tuned t.json --env myenv --nworker 3 "
                "--hiddenfoot hf"
            ),
            f"score {out}",
            f"plot {out} --nmol 4",
        ]
