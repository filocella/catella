# test_preprocessing.py

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catella import utils
from catella.experiment._calibration import _warn_call_frac_mismatch
from catella.experiment._contexts import (
    _reference_contexts,
    _resolve_channels,
    _strand_assay_masks,
)
from catella.experiment._controls import _context_prior_rate
from catella.experiment._eta import _resolve_eta_overrides
from catella.experiment._reads import _mol_strand, _read_sites
from catella.experiment.methdata import MethPrintData, MethPrintExperiment
from catella.experiment.preprocessing import (
    NONE,
    A,
    MethPrintAnalysis,
)
from catella.h5_array import H5Array


def _make_mol_data(nmol, nbp, rng, unmapped_mol=None):
    rows = []
    for m in range(nmol):
        npos = rng.integers(max(1, nbp // 2), nbp + 1)
        positions = rng.choice(nbp, size=npos, replace=False)
        if unmapped_mol is not None and m == unmapped_mol:
            strand = "."
        else:
            strand = "+" if m % 2 == 0 else "-"
        for p in positions:
            rows.append((m, int(p), strand, float(rng.random()), 0))
    df = pd.DataFrame(
        rows, columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"]
    )
    # object dtype matches what load_raw produces via Series.unique()
    mol_id = np.array([f"mol{m}" for m in range(nmol)], dtype=object)
    return mol_id, df


def _make_experiment(
    *, nmol=6, nbp=10, with_controls=True, seed=0, unmapped_test_mol=None
):
    rng = np.random.default_rng(seed)
    test_mol_id, test_data = _make_mol_data(
        nmol, nbp, rng, unmapped_mol=unmapped_test_mol
    )
    if with_controls:
        meth_mol_id, meth_data = _make_mol_data(nmol, nbp, rng)
        unmeth_mol_id, unmeth_data = _make_mol_data(nmol, nbp, rng)
    else:
        meth_mol_id = meth_data = unmeth_mol_id = unmeth_data = None

    raw = MethPrintData._create(
        region="chr1",
        nbp=nbp,
        test_mol_id=test_mol_id,
        test_data=test_data,
        meth_mol_id=meth_mol_id,
        meth_data=meth_data,
        unmeth_mol_id=unmeth_mol_id,
        unmeth_data=unmeth_data,
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


def _make_comparability_experiment(*, test_values, nbp=1):
    # Fixed (identical, non-random) meth/unmeth controls plus a given
    # test population, for testing that clip bounds derived from the
    # controls don't depend on what the test population looks like.
    cols = ["mol_index", "pos", "strand", "mod_qual", "mod_code"]
    meth_df = pd.DataFrame(
        [(m, 0, "+", v, 0) for m, v in enumerate([0.8, 0.9, 1.0, 0.95, 0.85])],
        columns=cols,
    )
    unmeth_df = pd.DataFrame(
        [
            (m, 0, "+", v, 0)
            for m, v in enumerate([0.0, 0.05, 0.1, 0.02, 0.08])
        ],
        columns=cols,
    )
    test_df = pd.DataFrame(
        [(m, 0, "+", v, 0) for m, v in enumerate(test_values)], columns=cols
    )

    meth_mol_id = np.array(
        [f"m{m}" for m in range(len(meth_df))], dtype=object
    )
    unmeth_mol_id = np.array(
        [f"u{m}" for m in range(len(unmeth_df))], dtype=object
    )
    test_mol_id = np.array(
        [f"t{m}" for m in range(len(test_values))], dtype=object
    )

    raw = MethPrintData._create(
        region="chr1",
        nbp=nbp,
        test_mol_id=test_mol_id,
        test_data=test_df,
        meth_mol_id=meth_mol_id,
        meth_data=meth_df,
        unmeth_mol_id=unmeth_mol_id,
        unmeth_data=unmeth_df,
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


def _make_single_mol_experiment(*, positions, values, nbp):
    # One molecule with data at explicit positions/values, gaps elsewhere.
    # Deterministic layout for testing nan_method/fill_edge behavior.
    rows = [(0, p, "+", v, 0) for p, v in zip(positions, values)]
    df = pd.DataFrame(
        rows, columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"]
    )
    mol_id = np.array(["mol0"], dtype=object)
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


class TestSmooth:
    def test_output_shape(self):
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, batch_size=100)
        arr = exp.analysis["chr1"]["test_smoothed"]
        assert isinstance(arr, H5Array)
        assert arr.shape == (5, 8)

    def test_batching_matches_single_batch(self):
        exp_a = _make_experiment(nmol=7, nbp=12)
        exp_b = _make_experiment(nmol=7, nbp=12)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp_a, batch_size=1000)
        ana.smooth(lwin=3, exp=exp_b, batch_size=2)

        for key in ("test_smoothed", "meth_smoothed", "unmeth_smoothed"):
            a = exp_a.analysis["chr1"][key].to_numpy()
            b = exp_b.analysis["chr1"][key].to_numpy()
            np.testing.assert_array_equal(a, b)

    def test_nan_method_interior_only(self):
        # Valid data at pos 1, 2, 5; interior gap at 3, 4 (bounded by
        # valid data on both sides); edge gaps at 0 (leading) and 6
        # (trailing). lnuc=1 keeps res identical to the raw pivot so
        # gap locations are exact.
        exp_mean = _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        exp_interp = _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        ana = MethPrintAnalysis()
        ana.smooth(
            lwin=1,
            exp=exp_mean,
            nan_method="mean",
            fill_edge=0.0,
            batch_size=100,
        )
        ana.smooth(
            lwin=1,
            exp=exp_interp,
            nan_method="interpolate",
            fill_edge=0.0,
            batch_size=100,
        )
        row_mean = exp_mean.analysis["chr1"]["test_smoothed"].to_numpy()[0]
        row_interp = exp_interp.analysis["chr1"]["test_smoothed"].to_numpy()[0]

        # nan_method="mean" fills both interior gap positions identically
        col_mean = (0.0 + 0.4 + 1.0) / 3
        np.testing.assert_allclose(row_mean[3:5], [col_mean, col_mean])

        # nan_method="interpolate" fills them along the line from pos 2 to
        # pos 5
        np.testing.assert_allclose(row_interp[3:5], [0.6, 0.8])

        # fill_edge is identical across both nan_method choices
        np.testing.assert_allclose(row_mean[[0, 6]], [0.0, 0.0])
        np.testing.assert_allclose(row_interp[[0, 6]], [0.0, 0.0])

    def test_nan_method_none_leaves_interior_gaps_unfilled(self):
        exp = _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        ana = MethPrintAnalysis()
        ana.smooth(lwin=1, exp=exp, nan_method="none", batch_size=100)
        row = exp.analysis["chr1"]["test_smoothed"].to_numpy()[0]
        assert np.isnan(row[[0, 3, 4, 6]]).all()
        np.testing.assert_allclose(row[[1, 2, 5]], [0.0, 0.4, 1.0])

    def test_fill_edge_choices(self):
        make = lambda: _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        ana = MethPrintAnalysis()

        exp_nan = make()
        ana.smooth(
            lwin=1,
            exp=exp_nan,
            nan_method="interpolate",
            fill_edge=np.nan,
            batch_size=100,
        )
        row_nan = exp_nan.analysis["chr1"]["test_smoothed"].to_numpy()[0]
        assert np.isnan(row_nan[0]) and np.isnan(row_nan[6])

        exp_lit = make()
        ana.smooth(
            lwin=1,
            exp=exp_lit,
            nan_method="interpolate",
            fill_edge=0.5,
            batch_size=100,
        )
        row_lit = exp_lit.analysis["chr1"]["test_smoothed"].to_numpy()[0]
        np.testing.assert_allclose(row_lit[[0, 6]], [0.5, 0.5])

        exp_avg = make()
        ana.smooth(
            lwin=1,
            exp=exp_avg,
            nan_method="interpolate",
            fill_edge="mean",
            batch_size=100,
        )
        row_avg = exp_avg.analysis["chr1"]["test_smoothed"].to_numpy()[0]
        # Mean of all non-edge values after interior interpolation
        expected = np.mean([0.0, 0.4, 0.6, 0.8, 1.0])
        np.testing.assert_allclose(row_avg[[0, 6]], [expected, expected])

        # Interior values are unchanged by fill_edge
        for row in (row_nan, row_lit, row_avg):
            np.testing.assert_allclose(row[3:5], [0.6, 0.8])

    def test_nan_method_invalid_raises(self):
        exp = _make_experiment(nmol=3, nbp=6)
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.smooth(lwin=2, exp=exp, nan_method="bogus", batch_size=100)

    def test_fill_edge_out_of_range_raises(self):
        exp = _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.smooth(lwin=1, exp=exp, fill_edge=1.5, batch_size=100)

    def test_exp_accepted_positionally(self):
        exp_kw = _make_experiment(nmol=5, nbp=8)
        exp_pos = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(exp_kw, lwin=3, batch_size=100)
        ana.smooth(exp_pos, lwin=3, batch_size=100)
        np.testing.assert_array_equal(
            exp_kw.analysis["chr1"]["test_smoothed"].to_numpy(),
            exp_pos.analysis["chr1"]["test_smoothed"].to_numpy(),
        )


class TestEmpiricalProb:
    def test_output_in_unit_range(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp,
            lnuc=3,
            batch_size=100,
            percentile_sample_size=1000,
            fill_edge=0.5,
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (6, 10)
        assert np.all(prob >= 0.0) and np.all(prob <= 1.0)

    @pytest.mark.parametrize("norm_by_strand", [False, True])
    def test_batching_matches_single_batch(self, norm_by_strand):
        exp_a = _make_experiment(nmol=8, nbp=10)
        exp_b = _make_experiment(nmol=8, nbp=10)
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp_a,
            lnuc=3,
            batch_size=1000,
            percentile_sample_size=1000,
            norm_by_strand=norm_by_strand,
            seed=0,
        )
        ana.empirical_prob(
            exp=exp_b,
            lnuc=3,
            batch_size=2,
            percentile_sample_size=1000,
            norm_by_strand=norm_by_strand,
            seed=0,
        )
        a = exp_a.analysis["chr1"]["meth_prob"].to_numpy()
        b = exp_b.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_allclose(a, b)

    def test_no_controls_skips_normalization(self):
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp,
            lnuc=2,
            batch_size=100,
            percentile_sample_size=1000,
            fill_edge=0.5,
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (4, 6)
        assert np.all(prob >= 0.0) and np.all(prob <= 1.0)

    def test_clip_bounds_independent_of_test_condition(self):
        # Same (fixed) meth/unmeth controls, but different test
        # populations -- one narrow, one wide -- sharing one common
        # "probe" value. Since clip bounds should come from the
        # controls (not the test signal's own range), the probe must
        # map to the same probability in both, regardless of what other
        # test molecules are present.
        probe = 0.5
        narrow_values = [0.48, probe, 0.52]
        wide_values = [probe, 0.6, 0.7, 0.8, 0.9]

        exp_narrow = _make_comparability_experiment(test_values=narrow_values)
        exp_wide = _make_comparability_experiment(test_values=wide_values)

        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp_narrow, lnuc=1, batch_size=100, percentile_sample_size=1000
        )
        ana.empirical_prob(
            exp=exp_wide, lnuc=1, batch_size=100, percentile_sample_size=1000
        )

        prob_narrow = exp_narrow.analysis["chr1"]["meth_prob"].to_numpy()
        prob_wide = exp_wide.analysis["chr1"]["meth_prob"].to_numpy()

        idx_narrow = narrow_values.index(probe)
        idx_wide = wide_values.index(probe)
        np.testing.assert_allclose(
            prob_narrow[idx_narrow, 0], prob_wide[idx_wide, 0]
        )

    def test_percentile_ignores_nan_in_control_channel(self):
        # unmeth mol 0 is missing pos 0, leaving it NaN after smoothing
        # (fill_edge defaults to np.nan). That NaN must not poison the
        # percentile-based vmin/vmax (and thus every probability).
        cols = ["mol_index", "pos", "strand", "mod_qual", "mod_code"]
        unmeth_df = pd.DataFrame(
            [
                (0, 1, "+", 0.05, 0),
                (0, 2, "+", 0.06, 0),
                (1, 0, "+", 0.10, 0),
                (1, 1, "+", 0.11, 0),
                (1, 2, "+", 0.12, 0),
            ],
            columns=cols,
        )
        meth_df = pd.DataFrame(
            [
                (0, 0, "+", 0.90, 0),
                (0, 1, "+", 0.91, 0),
                (0, 2, "+", 0.92, 0),
                (1, 0, "+", 0.95, 0),
                (1, 1, "+", 0.94, 0),
                (1, 2, "+", 0.93, 0),
            ],
            columns=cols,
        )
        test_df = pd.DataFrame(
            [
                (0, 0, "+", 0.50, 0),
                (0, 1, "+", 0.50, 0),
                (0, 2, "+", 0.50, 0),
            ],
            columns=cols,
        )

        unmeth_mol_id = np.array(["u0", "u1"], dtype=object)
        meth_mol_id = np.array(["m0", "m1"], dtype=object)
        test_mol_id = np.array(["t0"], dtype=object)

        raw = MethPrintData._create(
            region="chr1",
            nbp=3,
            test_mol_id=test_mol_id,
            test_data=test_df,
            meth_mol_id=meth_mol_id,
            meth_data=meth_df,
            unmeth_mol_id=unmeth_mol_id,
            unmeth_data=unmeth_df,
        )
        exp = MethPrintExperiment._create(_raw_data={"chr1": raw})

        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp, lnuc=1, batch_size=100, percentile_sample_size=1000
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        # Positions 1 and 2 are fully covered by both control molecules
        # and must not be NaN-poisoned by the gap at position 0.
        assert not np.any(np.isnan(prob[:, 1:]))

    def test_norm_by_strand_rejects_unmapped_strand(self):
        exp = _make_experiment(
            nmol=4, nbp=6, with_controls=True, unmapped_test_mol=0
        )
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.empirical_prob(
                exp=exp, lnuc=2, batch_size=100, norm_by_strand=True
            )

    def test_missing_positions_become_neutral_probability(self):
        # Positions 0, 3, 4, 6 have no raw data anywhere, so they can
        # never be covered by any window -- they must be filled with
        # the neutral, no-evidence probability 0.5, not imputed from
        # neighboring or molecule-mean values.
        exp = _make_single_mol_experiment(
            positions=[1, 2, 5], values=[0.0, 0.4, 1.0], nbp=7
        )
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp, lnuc=1, batch_size=100, percentile_sample_size=1000
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        missing = [0, 3, 4, 6]
        assert np.all(prob[0, missing] == 0.5)

    def test_lnuc_none_uses_cached_smooth_call(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, nan_method="none", batch_size=100)
        ana.empirical_prob(
            exp=exp, lnuc=None, batch_size=100, percentile_sample_size=1000
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (6, 10)

    def test_lnuc_none_raises_without_cache(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.empirical_prob(
                exp=exp, lnuc=None, batch_size=100, percentile_sample_size=1000
            )

    def test_exp_accepted_positionally(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp, lnuc=3, batch_size=100, percentile_sample_size=1000
        )
        assert "meth_prob" in exp.analysis["chr1"]


def _empirical_span_exp(**extra):
    rows = [(0, p, "+", 0.1 * (p % 5), 0) for p in range(2, 10)]
    df = pd.DataFrame(
        rows, columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"]
    )
    raw = MethPrintData._create(
        region="chr1",
        nbp=20,
        test_mol_id=np.array(["mol0"], dtype=object),
        test_data=df,
        **extra,
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


class TestEmpiricalProbSpan:
    def _prob(self, exp, **kwargs):
        MethPrintAnalysis().empirical_prob(
            exp=exp, lnuc=3, fill_edge=0.5, **kwargs
        )
        return exp.analysis["chr1"]["meth_prob"].to_numpy()[0]

    def test_full_without_gaps_is_finite(self):
        assert np.isfinite(self._prob(_empirical_span_exp())).all()

    def test_calls_nan_beyond_last_row(self):
        prob = self._prob(_empirical_span_exp(), span="calls")
        assert np.isfinite(prob[:10]).all()
        assert np.isnan(prob[10:]).all()

    def test_read_nan_outside_extent(self):
        exp = _empirical_span_exp(
            test_mol_start=np.array([0]), test_mol_end=np.array([12])
        )
        prob = self._prob(exp, span="read")
        assert np.isfinite(prob[:12]).all()
        assert np.isnan(prob[12:]).all()

    def test_window_inside_gap_is_nan_under_full(self):
        exp = _empirical_span_exp(
            test_gaps=np.array([[12, 18]]), test_gap_offset=np.array([0, 1])
        )
        prob = self._prob(exp)
        assert np.isnan(prob[12:16]).all()
        assert np.isfinite(prob[:12]).all()
        assert np.isfinite(prob[16:]).all()

    def test_read_without_extents_raises(self):
        with pytest.raises(ValueError, match="requires read extents"):
            self._prob(_empirical_span_exp(), span="read")

    def test_invalid_span_raises(self):
        with pytest.raises(ValueError, match="span must be one of"):
            self._prob(_empirical_span_exp(), span="bogus")


class TestEmpiricalProbParams:
    def test_params_store_lnuc(self):
        exp = _make_experiment(nmol=6, nbp=10)
        MethPrintAnalysis().empirical_prob(
            exp=exp, lnuc=3, batch_size=100, percentile_sample_size=1000
        )
        params = exp.global_analysis["meth_prob_params"]
        assert params["lnuc"].iloc[0] == 3
        assert params["span"].iloc[0] == "full"

    def test_params_stored_under_prob_name(self):
        exp = _make_experiment(nmol=6, nbp=10)
        MethPrintAnalysis().empirical_prob(
            exp=exp,
            lnuc=3,
            prob_name="emp",
            batch_size=100,
            percentile_sample_size=1000,
        )
        assert exp.global_analysis["emp_params"]["lnuc"].iloc[0] == 3
        assert "meth_prob_params" not in exp.global_analysis

    def test_params_replace_stale_params(self):
        exp = _make_experiment(nmol=6, nbp=10)
        exp.global_analysis["meth_prob_params"] = pd.DataFrame(
            [{"lnuc": 147, "lbin": 30}]
        )
        MethPrintAnalysis().empirical_prob(
            exp=exp, lnuc=3, batch_size=100, percentile_sample_size=1000
        )
        params = exp.global_analysis["meth_prob_params"]
        assert params["lnuc"].iloc[0] == 3
        assert "lbin" not in params


class TestEmpiricalProbResmooth:
    def test_fill_edge_applies_to_trailing_probability_columns(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp,
            lnuc=3,
            fill_edge=0.5,
            batch_size=100,
            percentile_sample_size=1000,
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.all(prob[:, -2:] == 0.5)

    def test_mismatched_lnuc_raises(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, nan_method="none", batch_size=100)
        with pytest.raises(ValueError):
            ana.empirical_prob(
                exp=exp, lnuc=5, batch_size=100, percentile_sample_size=1000
            )

    def test_reusing_smooth_not_run_with_nan_method_none_raises(self):
        # smooth() used the default "mean"; empirical_prob() requires
        # a prior smooth() to have used nan_method="none", so this is
        # caught as a mismatch.
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, batch_size=100)
        with pytest.raises(ValueError):
            ana.empirical_prob(
                exp=exp, lnuc=3, batch_size=100, percentile_sample_size=1000
            )

    def test_resmooth_recomputes_and_updates_params(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, nan_method="none", batch_size=100)
        ana.empirical_prob(
            exp=exp,
            lnuc=5,
            resmooth=True,
            batch_size=100,
            percentile_sample_size=1000,
        )
        assert exp.global_analysis["smoothed_params"]["lwin"].iloc[0] == 5

    def test_old_lnuc_smoothing_params_are_read(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, nan_method="none", batch_size=100)
        params = exp.global_analysis["smoothed_params"]
        exp.global_analysis["smoothed_params"] = params.rename(
            columns={"lwin": "lnuc"}
        )
        ana.empirical_prob(
            exp=exp, batch_size=100, percentile_sample_size=1000
        )
        with pytest.raises(ValueError, match="lwin"):
            ana.empirical_prob(
                exp=exp, lnuc=4, batch_size=100, percentile_sample_size=1000
            )

    def test_reuse_smooth_called_with_nan_method_none(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, nan_method="none", batch_size=100)
        ana.empirical_prob(
            exp=exp, batch_size=100, percentile_sample_size=1000
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (6, 10)

    def test_mask_name_not_required_to_match_smooth(self):
        # mask_name is reapplied fresh every call, independent of what
        # smooth() itself used -- not a "stale smoothing" mismatch.
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        exp.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True, False, True, True]}
        )
        ana = MethPrintAnalysis()
        ana.smooth(
            lwin=2, exp=exp, nan_method="none", batch_size=100
        )  # no mask_name
        ana.empirical_prob(
            exp=exp,
            lnuc=2,
            batch_size=100,
            percentile_sample_size=1000,
            mask_name="dropout_mask",
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[1]).all()


class TestMaskName:
    def test_smooth_nans_masked_rows(self):
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        exp.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True, False, True, False]}
        )
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=100, mask_name="dropout_mask")
        arr = exp.analysis["chr1"]["test_smoothed"].to_numpy()
        assert np.isnan(arr[1]).all()
        assert np.isnan(arr[3]).all()
        assert not np.isnan(arr[0]).all()
        assert not np.isnan(arr[2]).all()

    def test_smooth_no_mask_name_unaffected(self):
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        exp.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True, False, True, False]}
        )
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=100)
        arr = exp.analysis["chr1"]["test_smoothed"].to_numpy()
        assert not np.isnan(arr[1]).all()

    def test_smooth_missing_mask_raises(self):
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        ana = MethPrintAnalysis()
        with pytest.raises(KeyError):
            ana.smooth(
                lwin=2, exp=exp, batch_size=100, mask_name="nonexistent"
            )

    def test_meth_prob_masks_test_output(self):
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        exp.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True, False, True, False]}
        )
        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp,
            lnuc=2,
            batch_size=100,
            percentile_sample_size=1000,
            mask_name="dropout_mask",
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[1]).all()
        assert np.isnan(prob[3]).all()

    def test_meth_prob_masks_even_when_smooth_ran_unmasked_first(self):
        # Regression test: meth_prob only triggers smooth() itself when
        # no smoothed array exists yet. If smooth() already ran without
        # a mask, meth_prob(mask_name=...) must still mask its output
        # by applying the mask directly, not just by forwarding.
        exp = _make_experiment(nmol=4, nbp=6, with_controls=False)
        exp.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True, False, True, True]}
        )
        ana = MethPrintAnalysis()
        ana.smooth(
            lwin=2, exp=exp, nan_method="none", batch_size=100
        )  # no mask_name
        smoothed_before = exp.analysis["chr1"]["test_smoothed"].to_numpy()
        assert not np.isnan(smoothed_before[1]).all()

        ana.empirical_prob(
            exp=exp,
            lnuc=2,
            batch_size=100,
            percentile_sample_size=1000,
            mask_name="dropout_mask",
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[1]).all()

    def test_meth_prob_excludes_masked_controls_from_pooling(self):
        cols = ["mol_index", "pos", "strand", "mod_qual", "mod_code"]
        # meth control mol0 -> low values that would corrupt the
        # control average/percentile if included; mol1 -> the "real"
        # signal. mol0 is masked out.
        meth_df = pd.DataFrame(
            [
                (0, 0, "+", 0.1, 0),
                (0, 1, "+", 0.1, 0),
                (1, 0, "+", 0.9, 0),
                (1, 1, "+", 0.9, 0),
            ],
            columns=cols,
        )
        unmeth_df = pd.DataFrame(
            [
                (0, 0, "+", 0.0, 0),
                (0, 1, "+", 0.0, 0),
            ],
            columns=cols,
        )
        test_df = pd.DataFrame(
            [
                (0, 0, "+", 0.5, 0),
                (0, 1, "+", 0.5, 0),
            ],
            columns=cols,
        )
        meth_mol_id = np.array(["m0", "m1"], dtype=object)
        unmeth_mol_id = np.array(["u0"], dtype=object)
        test_mol_id = np.array(["t0"], dtype=object)

        raw_masked = MethPrintData._create(
            region="chr1",
            nbp=2,
            test_mol_id=test_mol_id,
            test_data=test_df,
            meth_mol_id=meth_mol_id,
            meth_data=meth_df,
            unmeth_mol_id=unmeth_mol_id,
            unmeth_data=unmeth_df,
        )
        exp_masked = MethPrintExperiment._create(
            _raw_data={"chr1": raw_masked}
        )
        exp_masked.analysis["chr1"]["test_dropout_mask"] = pd.DataFrame(
            {"keep": [True]}
        )
        exp_masked.analysis["chr1"]["meth_dropout_mask"] = pd.DataFrame(
            {"keep": [False, True]}
        )
        exp_masked.analysis["chr1"]["unmeth_dropout_mask"] = pd.DataFrame(
            {"keep": [True]}
        )

        # Reference: meth control physically only has the kept molecule.
        raw_ref = MethPrintData._create(
            region="chr1",
            nbp=2,
            test_mol_id=test_mol_id,
            test_data=test_df,
            meth_mol_id=np.array(["m1"], dtype=object),
            meth_data=pd.DataFrame(
                [
                    (0, 0, "+", 0.9, 0),
                    (0, 1, "+", 0.9, 0),
                ],
                columns=cols,
            ),
            unmeth_mol_id=unmeth_mol_id,
            unmeth_data=unmeth_df,
        )
        exp_reference = MethPrintExperiment._create(
            _raw_data={"chr1": raw_ref}
        )

        ana = MethPrintAnalysis()
        ana.empirical_prob(
            exp=exp_masked,
            lnuc=1,
            batch_size=100,
            percentile_sample_size=1000,
            mask_name="dropout_mask",
        )
        ana.empirical_prob(
            exp=exp_reference,
            lnuc=1,
            batch_size=100,
            percentile_sample_size=1000,
        )

        prob_masked = exp_masked.analysis["chr1"]["meth_prob"].to_numpy()
        prob_reference = exp_reference.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_allclose(prob_masked[0], prob_reference[0])


class TestSaveLoadRoundTrip:
    def test_h5array_analysis_round_trips(self, tmp_path):
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, nan_method="none", batch_size=2)
        ana.empirical_prob(
            exp=exp, lnuc=2, batch_size=2, percentile_sample_size=1000
        )

        expected = exp.analysis["chr1"]["meth_prob"].to_numpy()
        out_file = tmp_path / "experiment.h5"
        exp.save(out_file)

        loaded = MethPrintExperiment.load(out_file)
        arr = loaded.analysis["chr1"]["meth_prob"]
        assert isinstance(arr, H5Array)
        np.testing.assert_array_equal(arr.to_numpy(), expected)

    def test_resave_to_backing_file_keeps_h5array(self, tmp_path):
        exp = _make_experiment(nmol=3, nbp=4)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=2)

        out_file = tmp_path / "experiment.h5"
        exp.save(out_file)
        loaded = MethPrintExperiment.load(out_file)
        keys = set(loaded.analysis["chr1"])
        want = {
            k: v.to_numpy()
            for k, v in loaded.analysis["chr1"].items()
            if isinstance(v, H5Array)
        }
        assert want
        loaded.save(out_file)

        reloaded = MethPrintExperiment.load(out_file)
        assert set(reloaded.analysis["chr1"]) == keys
        for k, v in want.items():
            np.testing.assert_array_equal(
                reloaded.analysis["chr1"][k].to_numpy(), v
            )
            np.testing.assert_array_equal(
                loaded.analysis["chr1"][k].to_numpy(), v
            )


class TestSortByLinkage:
    def test_default_falls_back_to_raw_test_before_smoothing(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()

        link_mats = ana.sort_by_linkage(exp=exp, batch_size=2)
        dense = exp.to_dense("chr1", which="test").to_numpy()
        _, want = utils.compute_linkage(dense)
        np.testing.assert_allclose(link_mats["chr1"], want)
        assert "test_linkage" in exp.analysis["chr1"]

    def test_exp_accepted_positionally(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        link_mats = ana.sort_by_linkage(exp, batch_size=2)
        assert "chr1" in link_mats

    def test_stores_only_the_linkage(self):
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=2, fill_edge="mean")
        before = set(exp.analysis["chr1"])

        ana.sort_by_linkage(exp=exp, batch_size=2)
        assert set(exp.analysis["chr1"]) - before == {"test_smoothed_linkage"}

    def test_default_handles_unfilled_smoothing_edge_nan(self):
        # smooth()'s default fill_edge=np.nan leaves trailing-edge nan;
        # sort_by_linkage must not choke on it.
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=3, exp=exp, batch_size=2)

        ana.sort_by_linkage(exp=exp, batch_size=2)
        assert "test_smoothed_linkage" in exp.analysis["chr1"]

    def test_meth_prob_data_name_works(self):
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, nan_method="none", batch_size=2)
        ana.empirical_prob(
            exp=exp, lnuc=2, batch_size=2, percentile_sample_size=1000
        )

        link_mats = ana.sort_by_linkage(
            exp=exp, data_name="meth_prob", batch_size=2
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        _, want = utils.compute_linkage(prob)
        np.testing.assert_allclose(link_mats["chr1"], want)
        assert "meth_prob_linkage" in exp.analysis["chr1"]

    def test_raw_which_works_without_smoothing(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()

        ana.sort_by_linkage(exp=exp, raw_which="meth", batch_size=2)
        assert "meth_linkage" in exp.analysis["chr1"]

    def test_raw_which_takes_priority_over_data_name(self):
        exp = _make_experiment(nmol=5, nbp=8)
        ana = MethPrintAnalysis()

        ana.sort_by_linkage(
            exp=exp, raw_which="test", data_name="does_not_exist", batch_size=2
        )
        assert "test_linkage" in exp.analysis["chr1"]

    def test_missing_non_default_data_name_raises_key_error(self):
        exp = _make_experiment(nmol=4, nbp=6)
        ana = MethPrintAnalysis()
        with pytest.raises(KeyError):
            ana.sort_by_linkage(exp=exp, data_name="meth_prob")

    def test_custom_link_mat_name(self):
        exp = _make_experiment(nmol=4, nbp=6)
        ana = MethPrintAnalysis()
        ana.sort_by_linkage(exp=exp, link_mat_name="custom", batch_size=2)
        assert "custom" in exp.analysis["chr1"]

    def test_works_with_legacy_dataframe_source(self):
        exp = _make_experiment(nmol=5, nbp=6)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=2, fill_edge="mean")
        smoothed = exp.analysis["chr1"]["test_smoothed"].to_numpy()
        exp.analysis["chr1"]["test_df"] = pd.DataFrame(smoothed)

        link_mats = ana.sort_by_linkage(
            exp=exp, data_name="test_df", batch_size=2
        )
        _, want = utils.compute_linkage(smoothed)
        np.testing.assert_allclose(link_mats["chr1"], want)

    def test_mask_name_works_with_and_without_fill_nan(self):
        exp = _make_experiment(nmol=6, nbp=10)
        keep = np.array([i not in (1, 3) for i in range(6)])
        exp.analysis["chr1"]["meth_drop"] = pd.DataFrame({"keep": keep})
        ana = MethPrintAnalysis()

        link_mats = ana.sort_by_linkage(
            exp=exp, raw_which="meth", mask_name="drop", batch_size=2
        )
        assert np.isfinite(link_mats["chr1"]).all()
        link_mats = ana.sort_by_linkage(
            exp=exp,
            raw_which="meth",
            mask_name="drop",
            batch_size=2,
            fill_nan="mean",
        )
        assert len(link_mats["chr1"]) == 5

    def test_mask_name_without_raw_which_raises(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.sort_by_linkage(exp=exp, mask_name="drop", batch_size=2)

    def test_fill_nan_avoids_crash_on_all_nan_row(self):
        exp = _make_experiment(nmol=5, nbp=6)
        ana = MethPrintAnalysis()
        ana.smooth(lwin=2, exp=exp, batch_size=2, fill_edge="mean")
        smoothed = exp.analysis["chr1"]["test_smoothed"].to_numpy()
        smoothed[0, :] = np.nan
        exp.analysis["chr1"]["test_nan"] = pd.DataFrame(smoothed)

        link_mats = ana.sort_by_linkage(
            exp=exp, data_name="test_nan", batch_size=2
        )
        assert np.isfinite(link_mats["chr1"]).all()

        link_mats = ana.sort_by_linkage(
            exp=exp, data_name="test_nan", batch_size=2, fill_nan="mean"
        )
        assert np.isfinite(link_mats["chr1"]).all()

    def test_regions_restricts_processing_to_selected_regions(self):
        rng = np.random.default_rng(1)
        mol_id_1, data_1 = _make_mol_data(6, 10, rng)
        mol_id_2, data_2 = _make_mol_data(6, 10, rng)
        raw_1 = MethPrintData._create(
            region="chr1",
            nbp=10,
            test_mol_id=mol_id_1,
            test_data=data_1,
            meth_mol_id=None,
            meth_data=None,
            unmeth_mol_id=None,
            unmeth_data=None,
        )
        raw_2 = MethPrintData._create(
            region="chr2",
            nbp=10,
            test_mol_id=mol_id_2,
            test_data=data_2,
            meth_mol_id=None,
            meth_data=None,
            unmeth_mol_id=None,
            unmeth_data=None,
        )
        exp = MethPrintExperiment._create(
            _raw_data={"chr1": raw_1, "chr2": raw_2}
        )
        ana = MethPrintAnalysis()

        link_mats = ana.sort_by_linkage(exp=exp, regions="chr1", batch_size=2)

        assert "test_linkage" in exp.analysis["chr1"]
        assert "test_linkage" not in exp.analysis["chr2"]
        assert list(link_mats) == ["chr1"]

    def test_raw_which_closes_transient_scratch_file(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        tmp_dir = Path(exp.resolve_tmp_dir())
        before = set(tmp_dir.glob("*.h5"))

        ana.sort_by_linkage(exp=exp, raw_which="meth", batch_size=2)

        assert set(tmp_dir.glob("*.h5")) == before

    def test_default_fallback_closes_transient_scratch_file(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        tmp_dir = Path(exp.resolve_tmp_dir())
        before = set(tmp_dir.glob("*.h5"))

        ana.sort_by_linkage(exp=exp, batch_size=2)

        assert set(tmp_dir.glob("*.h5")) == before


def _make_footprint_experiment(
    *,
    nmol=20,
    meth_nmol=30,
    unmeth_nmol=30,
    with_controls=True,
    planted_edges=(30,),
    lnuc=30,
    seed=0,
    soft_q=False,
    corr_source=None,
    corr_channel=None,
    corr_lag=1,
    corr_strength=0.95,
    strand_of=None,
    strand_call_bias=None,
    unmapped_test_mol=None,
    mtase=None,
    own_strand_only=False,
    drop_zero_rows=False,
    binarize_at=None,
    mol_strand=None,
    ignore_strand=False,
):
    # Synthetic multi-channel footprinting experiment with a known
    # planted "protected" region, for testing model_prob end to end.
    # corr_source/corr_channel inject deterministic lag-k correlation
    # into one raw source's calls, for testing eta auto-estimation.
    # strand_of/strand_call_bias plant a strand-correlated call-rate
    # bias, for testing norm_by_strand. mtase sets exp.mtase, for
    # testing model_prob's channel restriction. strand_of may return
    # "b" (rows on each site's own strand; use own_strand_only), and
    # mol_strand forces the stored molecule labels.
    from catella.experiment._contexts import _reference_contexts
    from catella.experiment.preprocessing import (
        GCG,
        GCH,
        HCG,
        NONE,
        A,
    )

    if strand_of is None:
        strand_of = lambda m: "+"

    rng = np.random.default_rng(seed)
    seq = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT" * 8
    ctx = _reference_contexts(seq)
    L = len(seq)
    site = ctx != NONE

    from catella.experiment._ingest import _methylatable_positions

    strand_site = {".": site}
    for s in ("+", "-"):
        m = np.zeros(L, dtype=bool)
        for label in ("A", "CG", "GC"):
            m |= _methylatable_positions(seq, label, s)
        strand_site[s] = (m & site) if own_strand_only else site

    true_acc = np.zeros(L)
    true_fpr = np.zeros(L)
    rates = {
        A: (0.02, 0.60),
        GCH: (0.02, 0.75),
        HCG: (0.03, 0.50),
        GCG: (0.03, 0.80),
    }
    for code, (f, a) in rates.items():
        sel = ctx == code
        true_acc[sel] = np.clip(a + rng.normal(0, 0.10, sel.sum()), 0.05, 0.95)
        true_fpr[sel] = f
    rho_leak = 0.15

    occ = np.zeros(L, dtype=bool)
    for e in planted_edges:
        occ[e : e + lnuc] = True
    test_prob = np.where(
        occ, true_fpr + rho_leak * (true_acc - true_fpr), true_acc
    )

    def inject_corr(calls, channel, lag, strength):
        # Force calls[x+lag] to copy calls[x] (with probability
        # strength) for every x in the given channel that has a
        # same-channel partner exactly lag bp away.
        idx = np.where(ctx == channel)[0]
        idx_set = set(idx.tolist())
        for x in idx:
            y = x + lag
            if y in idx_set and rng.random() < strength:
                calls[y] = calls[x]
        return calls

    def make_df(n, prob, source_name):
        rows = []
        for m in range(n):
            strand = strand_of(m)
            if (
                source_name == "test"
                and unmapped_test_mol is not None
                and m == unmapped_test_mol
            ):
                strand = "."
            prob_eff = prob
            if strand_call_bias is not None and strand in strand_call_bias:
                prob_eff = np.clip(prob + strand_call_bias[strand], 0.0, 1.0)
            calls = rng.random(L) < prob_eff
            if source_name == corr_source and corr_channel is not None:
                calls = inject_corr(
                    calls, corr_channel, corr_lag, corr_strength
                )
            if soft_q:
                qual = np.where(
                    calls, rng.uniform(0.6, 0.95, L), rng.uniform(0.05, 0.4, L)
                )
            else:
                qual = calls.astype(float)
            if binarize_at is not None:
                qual = (qual >= binarize_at).astype(float)
            if strand == "b":
                sites = strand_site["+"] | strand_site["-"]
                row_strand = np.where(strand_site["+"], "+", "-")
            else:
                sites = strand_site[strand]
                row_strand = np.full(L, strand)
            for pos in np.where(sites)[0]:
                if drop_zero_rows and qual[pos] == 0.0:
                    continue
                rows.append(
                    (m, int(pos), str(row_strand[pos]), float(qual[pos]), 0)
                )
        return pd.DataFrame(
            rows,
            columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
        )

    test_df = make_df(nmol, test_prob, "test")
    test_mol_id = np.array([f"t{m}" for m in range(nmol)], dtype=object)

    if with_controls:
        meth_df = make_df(meth_nmol, true_acc, "meth")
        unmeth_df = make_df(unmeth_nmol, true_fpr, "unmeth")
        meth_mol_id = np.array(
            [f"m{m}" for m in range(meth_nmol)], dtype=object
        )
        unmeth_mol_id = np.array(
            [f"u{m}" for m in range(unmeth_nmol)], dtype=object
        )
    else:
        meth_df = unmeth_df = meth_mol_id = unmeth_mol_id = None

    raw = MethPrintData._create(
        region="chr1",
        nbp=L,
        refseq=seq,
        test_mol_id=test_mol_id,
        test_data=test_df,
        meth_mol_id=meth_mol_id,
        meth_data=meth_df,
        unmeth_mol_id=unmeth_mol_id,
        unmeth_data=unmeth_df,
        **{
            f"{src}_mol_strand": np.full(len(ids), mol_strand)
            for src, ids in (
                ("test", test_mol_id),
                ("meth", meth_mol_id),
                ("unmeth", unmeth_mol_id),
            )
            if mol_strand is not None and ids is not None
        },
    )
    mtase_tuple = tuple(mtase) if mtase is not None else None
    return MethPrintExperiment._create(
        _raw_data={"chr1": raw},
        _mtase=mtase_tuple,
        _ignore_strand=ignore_strand,
    )


class TestModelProb:
    def test_controls_path_favors_planted_region(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (20, len(exp.raw["chr1"].refseq))
        planted = np.nanmean(prob[:, 30])
        background = np.nanmean(prob[:, 0])
        assert planted < 0.1
        assert background > 0.5

    def test_exp_accepted_positionally(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp, lnuc=30, batch_size=7)
        assert "meth_prob" in exp.analysis["chr1"]

    def test_continuous_confidence_favors_planted_region(self):
        # mod_qual values are graded confidence scores rather than hard
        # 0/1 calls; exercises the continuous-q_x likelihood path.
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30, soft_q=True
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        planted = np.nanmean(prob[:, 30])
        background = np.nanmean(prob[:, 0])
        assert planted < background

    def test_no_controls_em_path_favors_planted_region(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        planted = np.nanmean(prob[:, 30])
        background = np.nanmean(prob[:, 0])
        assert planted < background

    def test_mask_name_excludes_dropped_molecules(self):
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=20,
            meth_nmol=30,
            unmeth_nmol=30,
            planted_edges=(30,),
            lnuc=30,
        )
        keep_test = np.array([i not in (1, 3) for i in range(20)])
        keep_ctrl = np.array([i not in (1, 3) for i in range(30)])
        exp.analysis["chr1"]["test_drop"] = pd.DataFrame({"keep": keep_test})
        exp.analysis["chr1"]["meth_drop"] = pd.DataFrame({"keep": keep_ctrl})
        exp.analysis["chr1"]["unmeth_drop"] = pd.DataFrame({"keep": keep_ctrl})

        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, mask_name="drop")
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[1]).all()
        assert np.isnan(prob[3]).all()
        assert not np.isnan(prob[0]).all()

    def test_missing_mask_raises(self):
        exp = _make_footprint_experiment(
            with_controls=True, nmol=10, meth_nmol=10, unmeth_nmol=10, lnuc=30
        )
        ana = MethPrintAnalysis()
        with pytest.raises(KeyError):
            ana.model_prob(exp=exp, lnuc=30, mask_name="nonexistent")

    def test_closes_transient_scratch_files(self):
        # with_controls=False also exercises the no-control EM
        # calibration path (_streamed_call_count/_streamed_window_count),
        # and the default eta calibration exercises
        # _accumulate_eta_source -- neither may leave scratch files
        # behind, same as the main per-region test_arr loop.
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        tmp_dir = Path(exp.resolve_tmp_dir())
        before = set(tmp_dir.glob("*.h5"))

        ana.model_prob(exp=exp, lnuc=30, batch_size=17)

        # Only the persisted meth_prob output (one H5Array per
        # region) should remain.
        new_files = set(tmp_dir.glob("*.h5")) - before
        assert len(new_files) == len(exp.regions)

    def test_closes_transient_scratch_file_on_early_raise(self):
        # CPython GC already cleans up transient arrays on the success
        # path, so that path cannot distinguish explicit close() from
        # implicit refcounting. Keeping excinfo bound keeps its
        # traceback, and thus the raising frame's locals, alive
        # instead, so this path can.
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        tmp_dir = Path(exp.resolve_tmp_dir())
        before = set(tmp_dir.glob("*.h5"))

        with pytest.raises(ValueError) as excinfo:
            # lbin longer than the fiber -> _streamed_window_count raises
            # "too few windows" after streaming its batches.
            ana.model_prob(exp=exp, lnuc=30, lbin=10**9, batch_size=17)

        assert set(tmp_dir.glob("*.h5")) == before
        del excinfo

    def test_missing_refseq_raises(self):
        exp = _make_experiment(nmol=6, nbp=10)
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.model_prob(exp=exp)

    def test_fill_edge_default_is_nan_on_trailing_positions(self):
        exp = _make_footprint_experiment(
            with_controls=True, nmol=10, meth_nmol=10, unmeth_nmol=10, lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=5)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        nbp = prob.shape[1]
        assert np.isnan(prob[:, nbp - 30 + 1 :]).all()
        assert not np.isnan(prob[:, : nbp - 30 + 1]).any()

    def test_fill_edge_custom_value(self):
        exp = _make_footprint_experiment(
            with_controls=True, nmol=10, meth_nmol=10, unmeth_nmol=10, lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=5, fill_edge=0.25)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        nbp = prob.shape[1]
        np.testing.assert_allclose(prob[:, nbp - 30 + 1 :], 0.25)

    def test_default_prob_name_matches_empirical_prob(self):
        exp = _make_footprint_experiment(
            with_controls=True, nmol=10, meth_nmol=10, unmeth_nmol=10, lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=5)
        assert "meth_prob" in exp.analysis["chr1"]


def _eta_from(exp, prob_name="meth_prob"):
    row = exp.global_analysis[f"{prob_name}_eta"].iloc[0]
    return {ch: row[f"eta_{ch}"] for ch in ("A", "GCH", "HCG", "GCG")}


class TestModelProbEta:
    def test_default_populates_channel_eta_for_present_channels(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        eta = _eta_from(exp)
        assert set(eta) == {"A", "GCH", "HCG", "GCG"}
        assert all(v > 0 for v in eta.values())

    def test_meth_control_correlation_lowers_that_channel_eta(self):
        from catella.experiment.preprocessing import A

        exp = _make_footprint_experiment(
            with_controls=True,
            planted_edges=(30,),
            lnuc=30,
            corr_source="meth",
            corr_channel=A,
            corr_lag=1,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        eta = _eta_from(exp)
        assert eta["A"] < 0.8
        assert eta["GCH"] > 0.8

    def test_test_data_correlation_does_not_move_estimate_with_controls(self):
        from catella.experiment.preprocessing import A

        exp = _make_footprint_experiment(
            with_controls=True,
            planted_edges=(30,),
            lnuc=30,
            corr_source="test",
            corr_channel=A,
            corr_lag=1,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        assert _eta_from(exp)["A"] > 0.8

    def test_no_controls_falls_back_to_test_data(self):
        from catella.experiment.preprocessing import A

        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
            corr_source="test",
            corr_channel=A,
            corr_lag=1,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17)
        assert _eta_from(exp)["A"] < 0.8

    def test_float_override_applies_uniformly(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, eta=0.5)
        assert _eta_from(exp) == {"A": 0.5, "GCH": 0.5, "HCG": 0.5, "GCG": 0.5}

    def test_dict_override_partial_leaves_rest_auto(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, eta={"A": 0.5})
        eta = _eta_from(exp)
        assert eta["A"] == 0.5
        assert eta["GCH"] != 0.5

    def test_unknown_channel_name_raises(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.model_prob(exp=exp, lnuc=30, batch_size=7, eta={"bogus": 0.5})

    def test_eta_max_lag_changes_estimate(self):
        from catella.experiment.preprocessing import A

        exp_short = _make_footprint_experiment(
            with_controls=True,
            planted_edges=(30,),
            lnuc=30,
            corr_source="meth",
            corr_channel=A,
            corr_lag=5,
        )
        exp_long = _make_footprint_experiment(
            with_controls=True,
            planted_edges=(30,),
            lnuc=30,
            corr_source="meth",
            corr_channel=A,
            corr_lag=5,
        )
        ana_short = MethPrintAnalysis()
        ana_short.model_prob(
            exp=exp_short, lnuc=30, batch_size=7, eta_max_lag=1
        )
        ana_long = MethPrintAnalysis()
        ana_long.model_prob(
            exp=exp_long, lnuc=30, batch_size=7, eta_max_lag=10
        )
        assert _eta_from(exp_short)["A"] != pytest.approx(
            _eta_from(exp_long)["A"], rel=1e-6
        )


class TestModelProbStoreRho:
    def test_default_does_not_store_rho(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        assert "meth_prob_rho" not in exp.global_analysis

    def test_stores_rho_for_auto_estimated_channels(self):
        exp = _make_footprint_experiment(
            with_controls=True, nmol=100, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(
            exp=exp, lnuc=30, batch_size=7, eta_max_lag=5, store_rho=True
        )
        rho = exp.global_analysis["meth_prob_rho"]
        assert list(rho["lag"]) == [1, 2, 3, 4, 5]
        assert {"rho_A", "rho_GCH", "rho_HCG", "rho_GCG"} <= set(rho.columns)

    def test_eta_is_inverse_inflation_factor_of_stored_rho(self):
        from catella.experiment.preprocessing import A

        exp = _make_footprint_experiment(
            with_controls=True,
            planted_edges=(30,),
            lnuc=30,
            corr_source="meth",
            corr_channel=A,
            corr_lag=1,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(
            exp=exp, lnuc=30, batch_size=7, eta_max_lag=5, store_rho=True
        )
        rho = exp.global_analysis["meth_prob_rho"]
        expected = 1.0 / (1.0 + 2.0 * rho["rho_A"].sum())
        assert _eta_from(exp)["A"] == pytest.approx(expected, rel=1e-12)

    def test_pinned_channel_excluded_from_rho(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(
            exp=exp, lnuc=30, batch_size=7, eta={"A": 0.5}, store_rho=True
        )
        rho = exp.global_analysis["meth_prob_rho"]
        assert "rho_A" not in rho.columns
        assert "rho_GCH" in rho.columns

    def test_all_channels_pinned_skips_rho_entry(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, eta=0.5, store_rho=True)
        assert "meth_prob_rho" not in exp.global_analysis


def _revcomp(seq):
    return seq.translate(str.maketrans("ACGT", "TGCA"))[::-1]


class TestModelProbWrap:
    def test_folds_ctx_and_runs(self):
        # A reverse-complement palindrome: S + revcomp(S) is always
        # symmetric around its center, matching what wrap requires.
        half = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT"
        seq = half + _revcomp(half)
        nbp = len(half)
        rng = np.random.default_rng(0)

        from catella.experiment._contexts import NONE, _reference_contexts

        site = np.where(_reference_contexts(seq)[:nbp] != NONE)[0]

        def make_df(n, prob):
            rows = [
                (
                    m,
                    int(pos),
                    "+",
                    float(
                        rng.uniform(0.6, 0.9)
                        if rng.random() < prob
                        else rng.uniform(0.05, 0.3)
                    ),
                    0,
                )
                for m in range(n)
                for pos in site
            ]
            return pd.DataFrame(
                rows,
                columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
            )

        nmol = 8
        test_mol_id = np.array([f"t{m}" for m in range(nmol)], dtype=object)
        meth_mol_id = np.array([f"m{m}" for m in range(10)], dtype=object)
        unmeth_mol_id = np.array([f"u{m}" for m in range(10)], dtype=object)
        raw = MethPrintData._create(
            region="chr1",
            nbp=nbp,
            refseq=seq,
            test_mol_id=test_mol_id,
            test_data=make_df(nmol, 0.5),
            meth_mol_id=meth_mol_id,
            meth_data=make_df(10, 0.8),
            unmeth_mol_id=unmeth_mol_id,
            unmeth_data=make_df(10, 0.05),
        )
        exp = MethPrintExperiment._create(_raw_data={"chr1": raw}, _wrap=True)

        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=10, rho_leak=0.1, batch_size=4)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert prob.shape == (nmol, nbp)

    def test_no_warning_when_fully_symmetric(self, recwarn):
        half = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT"
        seq = half + _revcomp(half)
        nbp = len(half)
        rng = np.random.default_rng(2)
        site = np.where(_reference_contexts(seq)[:nbp] != NONE)[0]

        def make_df(n, prob):
            rows = [
                (
                    m,
                    int(pos),
                    "+",
                    float(
                        rng.uniform(0.6, 0.9)
                        if rng.random() < prob
                        else rng.uniform(0.05, 0.3)
                    ),
                    0,
                )
                for m in range(n)
                for pos in site
            ]
            return pd.DataFrame(
                rows,
                columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
            )

        raw = MethPrintData._create(
            region="chr1",
            nbp=nbp,
            refseq=seq,
            test_mol_id=np.array(["t0", "t1"], dtype=object),
            test_data=make_df(2, 0.5),
            meth_mol_id=np.array([f"m{i}" for i in range(6)], dtype=object),
            meth_data=make_df(6, 0.8),
            unmeth_mol_id=np.array([f"u{i}" for i in range(6)], dtype=object),
            unmeth_data=make_df(6, 0.05),
        )
        exp = MethPrintExperiment._create(_raw_data={"chr1": raw}, _wrap=True)
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=10, rho_leak=0.1)
        assert not any(issubclass(w.category, UserWarning) for w in recwarn)

    def test_small_disagreement_ignored_in_output(self):
        # A single mismatched base near the center, mirroring the real
        # loop/junction region that motivated this behavior: it should
        # fold to no context and have zero effect on the output.
        half = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT"
        nbp = len(half)
        disagree_pos = 6
        seq = list(half + _revcomp(half))
        seq[disagree_pos] = "C"
        seq = "".join(seq)

        full_ctx = _reference_contexts(seq)
        lower = full_ctx[:nbp]
        upper = full_ctx[len(seq) - nbp :][::-1]
        assert lower[disagree_pos] != upper[disagree_pos]

        # Informative on at least one side pre-fold, so a call there
        # would matter if not properly excluded after folding.
        site = np.where((lower != NONE) | (upper != NONE))[0]
        rng = np.random.default_rng(1)

        def fixed_df(n, prob):
            rows = [
                (
                    m,
                    int(pos),
                    "+",
                    float(
                        rng.uniform(0.6, 0.9)
                        if rng.random() < prob
                        else rng.uniform(0.05, 0.3)
                    ),
                    0,
                )
                for m in range(n)
                for pos in site
            ]
            return pd.DataFrame(
                rows,
                columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
            )

        meth_df = fixed_df(6, 0.8)
        unmeth_df = fixed_df(6, 0.05)
        meth_mol_id = np.array([f"m{i}" for i in range(6)], dtype=object)
        unmeth_mol_id = np.array([f"u{i}" for i in range(6)], dtype=object)

        def make_test_df(qual_at_disagree):
            rows = [
                (0, int(pos), "+", 0.5, 0)
                for pos in site
                if pos != disagree_pos
            ]
            rows.append((0, disagree_pos, "+", qual_at_disagree, 0))
            return pd.DataFrame(
                rows,
                columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
            )

        def make_exp(qual_at_disagree):
            raw = MethPrintData._create(
                region="chr1",
                nbp=nbp,
                refseq=seq,
                test_mol_id=np.array(["t0"], dtype=object),
                test_data=make_test_df(qual_at_disagree),
                meth_mol_id=meth_mol_id,
                meth_data=meth_df,
                unmeth_mol_id=unmeth_mol_id,
                unmeth_data=unmeth_df,
            )
            return MethPrintExperiment._create(
                _raw_data={"chr1": raw}, _wrap=True
            )

        ana = MethPrintAnalysis()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            exp_low = make_exp(0.01)
            ana.model_prob(exp=exp_low, lnuc=10, rho_leak=0.1)
            exp_high = make_exp(0.99)
            ana.model_prob(exp=exp_high, lnuc=10, rho_leak=0.1)
        prob_low = exp_low.analysis["chr1"]["meth_prob"].to_numpy()
        prob_high = exp_high.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_allclose(prob_low, prob_high)

    def test_large_disagreement_warns(self):
        # No reverse-complement relationship at all -- almost every
        # wrap-mirrored pair disagrees on context.
        half = "AATTGCGTTAAGCTTTAACGTTAAGCGCAATT"
        seq = half + half
        nbp = len(half)
        rng = np.random.default_rng(3)
        site = np.where(_reference_contexts(seq)[:nbp] != NONE)[0]

        def make_df(n, prob):
            rows = [
                (
                    m,
                    int(pos),
                    "+",
                    float(
                        rng.uniform(0.6, 0.9)
                        if rng.random() < prob
                        else rng.uniform(0.05, 0.3)
                    ),
                    0,
                )
                for m in range(n)
                for pos in site
            ]
            return pd.DataFrame(
                rows,
                columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
            )

        raw = MethPrintData._create(
            region="chr1",
            nbp=nbp,
            refseq=seq,
            test_mol_id=np.array(["t0", "t1"], dtype=object),
            test_data=make_df(2, 0.5),
            meth_mol_id=np.array([f"m{i}" for i in range(6)], dtype=object),
            meth_data=make_df(6, 0.8),
            unmeth_mol_id=np.array([f"u{i}" for i in range(6)], dtype=object),
            unmeth_data=make_df(6, 0.05),
        )
        exp = MethPrintExperiment._create(_raw_data={"chr1": raw}, _wrap=True)
        ana = MethPrintAnalysis()
        with pytest.warns(UserWarning):
            ana.model_prob(exp=exp, lnuc=10, rho_leak=0.1)


class TestModelProbStrand:
    _strand_of = staticmethod(lambda m: "+" if m % 2 == 0 else "-")

    def test_rejects_unmapped_strand_with_controls(self):
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=10,
            meth_nmol=10,
            unmeth_nmol=10,
            lnuc=30,
            unmapped_test_mol=0,
        )
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.model_prob(exp=exp, lnuc=30, norm_by_strand=True)

    def test_rejects_unmapped_strand_no_controls(self):
        exp = _make_footprint_experiment(
            with_controls=False, nmol=10, lnuc=30, unmapped_test_mol=0
        )
        ana = MethPrintAnalysis()
        with pytest.raises(ValueError):
            ana.model_prob(exp=exp, lnuc=30, norm_by_strand=True)

    @pytest.mark.parametrize("norm_by_strand", [False, True])
    def test_batching_matches_single_batch(self, norm_by_strand):
        exp_a = _make_footprint_experiment(
            with_controls=True, nmol=40, lnuc=30, strand_of=self._strand_of
        )
        exp_b = _make_footprint_experiment(
            with_controls=True, nmol=40, lnuc=30, strand_of=self._strand_of
        )
        ana = MethPrintAnalysis()
        ana.model_prob(
            exp=exp_a, lnuc=30, batch_size=1000, norm_by_strand=norm_by_strand
        )
        ana.model_prob(
            exp=exp_b, lnuc=30, batch_size=3, norm_by_strand=norm_by_strand
        )
        a = exp_a.analysis["chr1"]["meth_prob"].to_numpy()
        b = exp_b.analysis["chr1"]["meth_prob"].to_numpy()
        np.testing.assert_allclose(a, b, equal_nan=True)

    def test_pooled_calibration_is_biased_by_strand_but_split_recovers_it(
        self,
    ):
        bias = {"+": 0.0, "-": 0.35}
        exp_pooled = _make_footprint_experiment(
            with_controls=True,
            nmol=40,
            planted_edges=(30,),
            lnuc=30,
            strand_of=self._strand_of,
            strand_call_bias=bias,
        )
        exp_split = _make_footprint_experiment(
            with_controls=True,
            nmol=40,
            planted_edges=(30,),
            lnuc=30,
            strand_of=self._strand_of,
            strand_call_bias=bias,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(
            exp=exp_pooled, lnuc=30, batch_size=7, norm_by_strand=False
        )
        ana.model_prob(
            exp=exp_split, lnuc=30, batch_size=7, norm_by_strand=True
        )

        neg = np.array([self._strand_of(m) for m in range(40)]) == "-"
        prob_pooled = exp_pooled.analysis["chr1"]["meth_prob"].to_numpy()
        prob_split = exp_split.analysis["chr1"]["meth_prob"].to_numpy()

        planted_pooled = np.nanmean(prob_pooled[neg, 30])
        planted_split = np.nanmean(prob_split[neg, 30])
        assert planted_split < planted_pooled
        assert planted_split < 0.1

    def test_no_controls_path_norm_by_strand_favors_planted_region(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=200,
            planted_edges=(30, 120, 200),
            lnuc=30,
            strand_of=self._strand_of,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17, norm_by_strand=True)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        planted = np.nanmean(prob[:, 30])
        background = np.nanmean(prob[:, 0])
        assert planted < background

    def test_eta_pooled_regardless_of_norm_by_strand(self):
        exp_a = _make_footprint_experiment(
            with_controls=True, nmol=40, strand_of=self._strand_of, seed=1
        )
        exp_b = _make_footprint_experiment(
            with_controls=True, nmol=40, strand_of=self._strand_of, seed=1
        )
        ana_a = MethPrintAnalysis()
        ana_a.model_prob(exp=exp_a, lnuc=30, norm_by_strand=False)
        ana_b = MethPrintAnalysis()
        ana_b.model_prob(exp=exp_b, lnuc=30, norm_by_strand=True)
        eta_a, eta_b = _eta_from(exp_a), _eta_from(exp_b)
        for channel in ("A", "GCH", "HCG", "GCG"):
            assert eta_b[channel] == pytest.approx(eta_a[channel], rel=0.1)


class TestModelProbEtaTable:
    def test_eta_table_always_created_and_separate_from_params(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        assert "meth_prob_eta" in exp.global_analysis
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        for ch in ("A", "GCH", "HCG", "GCG"):
            assert f"eta_{ch}" in eta_row
        params = exp.global_analysis["meth_prob_params"]
        assert not any(
            c.startswith("eta_") and c != "eta_max_lag" for c in params.columns
        )


class TestModelProbCalib:
    def test_no_controls_path_populates_calib_table(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17)
        calib = exp.global_analysis["meth_prob_calib"]
        assert len(calib) == 1
        row = calib.iloc[0]
        assert row["region"] == "chr1"
        assert row["has_controls"] == False
        frac_cols = [
            c for c in calib.columns if c.startswith("frac_informative_")
        ]
        assert frac_cols
        for c in frac_cols:
            assert 0 <= row[c] <= 1
        assert 1 <= row["iters"] <= 200
        assert np.isfinite(row["log_likelihood"])
        assert 0 <= row["frac_protected"] <= 1
        for ch in ("A", "GCH", "HCG", "GCG"):
            assert f"theta_prot_{ch}" in calib.columns
            assert f"theta_acc_{ch}" in calib.columns

    def test_pinned_rho_leak_row_has_no_em_diagnostics(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, rho_leak=0.1, batch_size=7)
        calib = exp.global_analysis["meth_prob_calib"]
        row = calib.iloc[0]
        assert row["has_controls"] == True
        frac_cols = [
            c for c in calib.columns if c.startswith("frac_informative_")
        ]
        assert frac_cols
        for c in frac_cols:
            assert 0 <= row[c] <= 1
        for col in ("iters", "log_likelihood", "frac_protected"):
            assert col not in calib.columns or pd.isna(row[col])

    def test_max_iters_caps_actual_iterations(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17, max_iters=1)
        calib = exp.global_analysis["meth_prob_calib"]
        assert calib.iloc[0]["iters"] <= 1

    def test_norm_by_strand_gives_two_rows_per_region(self):
        strand_of = lambda m: "+" if m % 2 == 0 else "-"
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=200,
            planted_edges=(30, 120, 200),
            lnuc=30,
            strand_of=strand_of,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17, norm_by_strand=True)
        calib = exp.global_analysis["meth_prob_calib"]
        assert len(calib) == 2
        assert set(calib["strand"]) == {"+", "-"}
        for _, row in calib.iterrows():
            assert 1 <= row["iters"] <= 200

    def test_params_table_has_max_iters_not_iters(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, max_iters=50)
        params = exp.global_analysis["meth_prob_params"]
        assert params.iloc[0]["max_iters"] == 50
        assert "iters" not in params.columns


class TestModelProbQThres:
    def _run(self, *, with_controls=True, binarize_at=None, **kwargs):
        exp = _make_footprint_experiment(
            with_controls=with_controls,
            planted_edges=(30,),
            lnuc=30,
            soft_q=True,
            binarize_at=binarize_at,
        )
        MethPrintAnalysis().model_prob(
            exp=exp, lnuc=30, batch_size=7, **kwargs
        )
        return exp

    def test_default_is_none(self):
        np.testing.assert_array_equal(
            self._run().analysis["chr1"]["meth_prob"].to_numpy(),
            self._run(q_thres=None).analysis["chr1"]["meth_prob"].to_numpy(),
        )

    def test_threshold_changes_soft_scores(self):
        default = self._run().analysis["chr1"]["meth_prob"].to_numpy()
        binary = self._run(q_thres=0.5).analysis["chr1"]["meth_prob"]
        assert not np.allclose(default, binary.to_numpy(), equal_nan=True)

    @pytest.mark.parametrize("with_controls", [True, False])
    @pytest.mark.parametrize("q_thres", [0.5, 0.7])
    def test_matches_binarized_input(self, with_controls, q_thres):
        got = self._run(with_controls=with_controls, q_thres=q_thres)
        want = self._run(with_controls=with_controls, binarize_at=q_thres)
        np.testing.assert_allclose(
            got.analysis["chr1"]["meth_prob"].to_numpy(),
            want.analysis["chr1"]["meth_prob"].to_numpy(),
            equal_nan=True,
        )
        pd.testing.assert_frame_equal(
            got.analysis["chr1"]["meth_prob_theta"],
            want.analysis["chr1"]["meth_prob_theta"],
        )
        pd.testing.assert_frame_equal(
            got.global_analysis["meth_prob_eta"],
            want.global_analysis["meth_prob_eta"],
        )

    def test_does_not_modify_raw_scores(self):
        exp = self._run(q_thres=0.5)
        qual = exp.raw["chr1"].test.data["mod_qual"].to_numpy()
        assert ((qual > 0.0) & (qual < 1.0)).any()

    @pytest.mark.parametrize("q_thres", [0.0, -0.1, 1.5])
    def test_invalid_value_raises(self, q_thres):
        with pytest.raises(ValueError, match="q_thres must be in"):
            self._run(q_thres=q_thres)

    def test_accepts_one(self):
        exp = self._run(q_thres=1.0, rho_leak=0.1)
        params = exp.global_analysis["meth_prob_params"]
        assert params["q_thres"].iloc[0] == 1.0

    def test_recorded_in_params(self):
        params = self._run(q_thres=0.7).global_analysis["meth_prob_params"]
        assert params["q_thres"].iloc[0] == 0.7

    def test_unset_recorded_as_nan(self):
        params = self._run().global_analysis["meth_prob_params"]
        assert np.isnan(params["q_thres"].iloc[0])


class TestModelProbLbin:
    def test_lbin_recorded_in_params(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, lbin=12, batch_size=7)
        assert exp.global_analysis["meth_prob_params"]["lbin"].iloc[0] == 12

    def test_lbin_changes_no_controls_fit(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        for name, lbin in (("a", 15), ("b", 60)):
            ana.model_prob(
                exp=exp,
                prob_name=name,
                lnuc=30,
                lbin=lbin,
                batch_size=17,
            )
        a = exp.global_analysis["a_calib"]["theta_prot_A"].iloc[0]
        b = exp.global_analysis["b_calib"]["theta_prot_A"].iloc[0]
        assert a != b

    def test_lbin_does_not_affect_pinned_rho_leak(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        for name, lbin in (("a", 10), ("b", 60)):
            ana.model_prob(
                exp=exp,
                prob_name=name,
                lnuc=30,
                lbin=lbin,
                rho_leak=0.1,
                batch_size=7,
            )
        np.testing.assert_array_equal(
            exp.analysis["chr1"]["a"].to_numpy(),
            exp.analysis["chr1"]["b"].to_numpy(),
        )

    def test_lbin_below_one_raises(self):
        exp = _make_footprint_experiment(
            with_controls=False, planted_edges=(30,), lnuc=30
        )
        with pytest.raises(ValueError, match="lbin"):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30, lbin=0)


class TestModelProbChannelSelection:
    def test_calib_and_params_record_channel_selection(self):
        exp = _make_footprint_experiment(with_controls=True, nmol=200)
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=50)
        row = exp.global_analysis["meth_prob_calib"].iloc[0]
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert params["min_rel_contrast"] == 0.2
        for ch in ("A", "GCH", "HCG", "GCG"):
            assert row[f"bic_margin_{ch}"] > 0
            assert 0 < row[f"rel_contrast_{ch}"] <= 1

    def test_full_relative_contrast_drops_all_channels(self):
        for with_controls in (True, False):
            exp = _make_footprint_experiment(
                with_controls=with_controls,
                nmol=120,
                planted_edges=(30, 120, 200),
            )
            MethPrintAnalysis().model_prob(
                exp=exp, lnuc=30, min_rel_contrast=1.0, batch_size=50
            )
            theta = exp.analysis["chr1"]["meth_prob_theta"]
            assert not theta["informative"].any()

    @pytest.mark.parametrize(
        "kwargs", [{"min_rel_contrast": 1.5}, {"min_rel_contrast": -0.1}]
    )
    def test_invalid_threshold_raises(self, kwargs):
        exp = _make_footprint_experiment(with_controls=True)
        with pytest.raises(ValueError, match="must be in"):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30, **kwargs)


class TestModelProbFitNu:
    def test_default_fits_nu_per_control_and_channel(self):
        exp = _make_footprint_experiment(with_controls=True, nmol=200)
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=50)
        row = exp.global_analysis["meth_prob_calib"].iloc[0]
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert np.isnan(params["nu"])
        for src in ("meth", "unmeth"):
            for ch in ("A", "GCH", "HCG", "GCG"):
                assert row[f"nu_{src}_{ch}"] > 0
                assert 0 < row[f"mean_rate_{src}_{ch}"] < 1

    def test_float_nu_skips_fit(self):
        exp = _make_footprint_experiment(with_controls=True, nmol=200)
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, nu=10.0)
        calib = exp.global_analysis["meth_prob_calib"]
        assert not any(c.startswith("nu_") for c in calib.columns)
        assert 0 < calib["mean_rate_meth_A"].iloc[0] < 1
        assert exp.global_analysis["meth_prob_params"]["nu"].iloc[0] == 10.0

    def test_negative_nu_raises(self):
        exp = _make_footprint_experiment(with_controls=True)
        with pytest.raises(ValueError, match="nu"):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30, nu=-1.0)


class TestModelProbFitTau:
    def _exp(self):
        return _make_footprint_experiment(
            with_controls=True,
            nmol=200,
            planted_edges=(30, 120, 210),
            lnuc=30,
        )

    def test_default_fits_tau_with_kappa_one(self):
        exp = self._exp()
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=50)
        row = exp.global_analysis["meth_prob_calib"].iloc[0]
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert np.isnan(params["rho_leak"])
        assert 1 <= row["iters"] <= 200
        for ch in ("A", "GCH", "HCG", "GCG"):
            assert row[f"kappa_{ch}"] == 1.0
            assert abs(row[f"tau_{ch}"] - 0.15) < 0.05
            assert row[f"rho_{ch}"] == row[f"tau_{ch}"]

    def test_float_rho_leak_skips_fit(self):
        exp = self._exp()
        MethPrintAnalysis().model_prob(
            exp=exp, lnuc=30, rho_leak=0.1, batch_size=50
        )
        calib = exp.global_analysis["meth_prob_calib"]
        assert not any(c.startswith("tau_") for c in calib.columns)


class TestModelProbMtase:
    def test_mtase_a_restricts_calib_and_eta_to_m6a(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30, mtase=["A"]
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        calib = exp.global_analysis["meth_prob_calib"]
        frac_cols = [
            c for c in calib.columns if c.startswith("frac_informative_")
        ]
        assert frac_cols == ["frac_informative_A"]
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        assert list(eta_row.index) == ["eta_A"]

    def test_mtase_cg_gives_hcg_and_gcg_only(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30, mtase=["CG"]
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        assert set(eta_row.index) == {"eta_HCG", "eta_GCG"}
        calib = exp.global_analysis["meth_prob_calib"]
        frac_cols = {
            c for c in calib.columns if c.startswith("frac_informative_")
        }
        assert frac_cols == {"frac_informative_HCG", "frac_informative_GCG"}

    def test_mtase_a_restricts_no_controls_theta_columns(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
            mtase=["A"],
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17)
        calib = exp.global_analysis["meth_prob_calib"]
        assert "theta_prot_A" in calib.columns
        assert "theta_acc_A" in calib.columns
        for ch in ("GCH", "HCG", "GCG"):
            assert f"theta_prot_{ch}" not in calib.columns
            assert f"theta_acc_{ch}" not in calib.columns


class TestResolveChannels:
    @staticmethod
    def _exp(mtase):
        from types import SimpleNamespace

        return SimpleNamespace(mtase=mtase)

    def test_none_gives_assayed_channels(self):
        from catella.experiment.preprocessing import GCG, GCH

        assert _resolve_channels(self._exp(("GC",)), None) == (GCH, GCG)

    def test_name_and_list_in_canonical_order(self):
        from catella.experiment.preprocessing import GCG, GCH

        exp = self._exp(("A", "GC"))
        assert _resolve_channels(exp, "GCH") == (GCH,)
        assert _resolve_channels(exp, ["GCG", "GCH", "GCH"]) == (GCH, GCG)

    def test_unset_mtase_allows_any_channel(self):
        from catella.experiment.preprocessing import HCG

        assert _resolve_channels(self._exp(None), ["HCG"]) == (HCG,)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            _resolve_channels(self._exp(None), [])

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="must be among"):
            _resolve_channels(self._exp(None), ["GpC"])

    def test_channel_not_assayed_raises(self):
        with pytest.raises(ValueError, match="assayed by mtase"):
            _resolve_channels(self._exp(("GC",)), "HCG")

    def test_merged_channels_resolve(self):
        from catella.experiment.preprocessing import CG, GC

        assert _resolve_channels(self._exp(("A", "GC")), "GC") == (GC,)
        assert _resolve_channels(self._exp(("CG",)), ["CG"]) == (CG,)

    def test_merged_channel_after_unmerged(self):
        from catella.experiment.preprocessing import GC

        exp = self._exp(("A", "GC"))
        assert _resolve_channels(exp, ["GC", "A"]) == (A, GC)

    def test_none_stays_unmerged(self):
        from catella.experiment.preprocessing import GCG, HCG

        assert _resolve_channels(self._exp(("CG",)), None) == (HCG, GCG)

    @pytest.mark.parametrize(
        "mtase, name",
        [
            (None, "GC"),
            (("A",), "GC"),
            (("CG",), "GC"),
            (("GC", "CG"), "GC"),
            (("GC", "CG"), "CG"),
            (("GC",), "CG"),
        ],
    )
    def test_merged_channel_bad_mtase_raises(self, mtase, name):
        with pytest.raises(ValueError, match=f"channel '{name}' requires"):
            _resolve_channels(self._exp(mtase), name)

    @pytest.mark.parametrize("part", ["GCH", "GCG"])
    def test_merged_channel_with_part_raises(self, part):
        with pytest.raises(ValueError, match="combined with its parts"):
            _resolve_channels(self._exp(("GC",)), ["GC", part])


class TestModelProbChannels:
    @staticmethod
    def _run(mtase=None, **kwargs):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30, mtase=mtase
        )
        MethPrintAnalysis().model_prob(
            exp=exp, lnuc=30, batch_size=7, **kwargs
        )
        return exp

    def test_gch_only_restricts_tables_and_is_recorded(self):
        exp = self._run(mtase=["A", "GC"], channels=["GCH"])
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        assert list(eta_row.index) == ["eta_GCH"]
        calib = exp.global_analysis["meth_prob_calib"]
        frac_cols = [
            c for c in calib.columns if c.startswith("frac_informative_")
        ]
        assert frac_cols == ["frac_informative_GCH"]
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert params["channels"] == "GCH"

    def test_str_matches_list(self):
        a = self._run(channels="GCH").analysis["chr1"]["meth_prob"]
        b = self._run(channels=["GCH"]).analysis["chr1"]["meth_prob"]
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())

    def test_matches_restricting_mtase(self):
        by_channels = self._run(channels="A").analysis["chr1"]["meth_prob"]
        by_mtase = self._run(mtase=["A"]).analysis["chr1"]["meth_prob"]
        np.testing.assert_array_equal(
            by_channels.to_numpy(), by_mtase.to_numpy()
        )

    def test_default_records_all_assayed_channels(self):
        exp = self._run(mtase=["A", "GC"])
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert params["channels"] == "A,GCH,GCG"

    def test_channel_not_assayed_raises(self):
        with pytest.raises(ValueError, match="assayed by mtase"):
            self._run(mtase=["GC"], channels="HCG")

    def test_merged_gc_auto_eta(self):
        exp = self._run(mtase=["A", "GC"], channels=["A", "GC"])
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        assert list(eta_row.index) == ["eta_A", "eta_GC"]
        assert np.isfinite(eta_row.to_numpy(dtype=float)).all()
        params = exp.global_analysis["meth_prob_params"].iloc[0]
        assert params["channels"] == "A,GC"

    def test_merged_gc_call_frac_for_all_sources(self):
        exp = self._run(mtase=["A", "GC"], channels=["GC"])
        calib = exp.global_analysis["meth_prob_calib"]
        frac_cols = sorted(
            c for c in calib.columns if c.startswith("call_frac_")
        )
        assert frac_cols == [
            "call_frac_meth_GC",
            "call_frac_test_GC",
            "call_frac_unmeth_GC",
        ]
        assert calib[frac_cols].notna().all().all()

    def test_float_eta_pins_merged_channel(self):
        exp = self._run(mtase=["A", "GC"], channels=["A", "GC"], eta=0.7)
        eta_row = exp.global_analysis["meth_prob_eta"].iloc[0]
        assert eta_row["eta_A"] == 0.7
        assert eta_row["eta_GC"] == 0.7


class TestResolveEtaOverrides:
    def test_none_is_empty(self):
        assert _resolve_eta_overrides(None, (A,)) == {}

    def test_float_covers_given_channels(self):
        from catella.experiment.preprocessing import GC

        assert _resolve_eta_overrides(0.5, (A, GC)) == {A: 0.5, GC: 0.5}

    def test_dict_accepts_merged_name(self):
        from catella.experiment.preprocessing import CG

        assert _resolve_eta_overrides({"CG": 0.8}, (CG,)) == {CG: 0.8}

    def test_dict_unknown_name_raises(self):
        with pytest.raises(ValueError, match="unrecognized eta channel"):
            _resolve_eta_overrides({"GpC": 0.8}, (A,))


class TestModelProbTheta:
    def test_theta_table_present_for_no_controls_path(self):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=17)
        theta = exp.analysis["chr1"]["meth_prob_theta"]
        nbp = len(exp.raw["chr1"].refseq)
        assert len(theta) == nbp
        assert set(theta.columns) == {
            "pos",
            "channel",
            "theta_prot",
            "theta_acc",
            "informative",
        }

    def test_theta_table_present_for_controls_path(self):
        exp = _make_footprint_experiment(
            with_controls=True, planted_edges=(30,), lnuc=30
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7)
        theta = exp.analysis["chr1"]["meth_prob_theta"]
        nbp = len(exp.raw["chr1"].refseq)
        assert len(theta) == nbp
        assert set(theta.columns) == {
            "pos",
            "channel",
            "theta_prot",
            "theta_acc",
            "informative",
        }
        informative = theta["informative"].to_numpy()
        assert informative.any()
        assert (
            theta["theta_acc"][informative] > theta["theta_prot"][informative]
        ).all()

    def test_norm_by_strand_gives_suffixed_columns(self):
        strand_of = lambda m: "+" if m % 2 == 0 else "-"
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=40,
            planted_edges=(30,),
            lnuc=30,
            strand_of=strand_of,
        )
        ana = MethPrintAnalysis()
        ana.model_prob(exp=exp, lnuc=30, batch_size=7, norm_by_strand=True)
        theta = exp.analysis["chr1"]["meth_prob_theta"]
        expected = {
            "pos",
            "channel",
            "theta_prot_pos",
            "theta_acc_pos",
            "informative_pos",
            "theta_prot_neg",
            "theta_acc_neg",
            "informative_neg",
        }
        assert set(theta.columns) == expected


class TestReadSites:
    def test_context_prior_rate_divides_by_reads_per_position(self):
        ctx = np.array([A, A, A, NONE])
        k = np.array([1.0, 2.0, 0.0, 0.0])
        n = np.array([2.0, 4.0, 0.0, 0.0])
        theta = _context_prior_rate(k, n, ctx, nu=0.0, eps=0.0)
        np.testing.assert_allclose(theta[:2], [0.5, 0.5])
        assert np.isnan(theta[2]) and np.isnan(theta[3])

    def test_context_prior_rate_shrinks_to_pooled_mean(self):
        ctx = np.array([A, A])
        k = np.array([3.0, 0.0])
        n = np.array([4.0, 0.0])
        theta = _context_prior_rate(k, n, ctx, nu=2.0, eps=0.0)
        np.testing.assert_allclose(theta, [0.75, 0.75])

    def test_fills_uncalled_read_sites_with_zero(self):
        batch = np.array([[0.7, np.nan, np.nan, np.nan]])
        assay = np.array([[True, True, False, True]])
        ctx_ok = np.array([True, True, True, False])
        q, read = _read_sites(batch, assay, ctx_ok)
        np.testing.assert_array_equal(read, [[True, True, False, False]])
        np.testing.assert_array_equal(q[read], [0.7, 0.0])
        assert np.isnan(q[~read]).all()

    def test_keeps_calls_outside_assay_mask(self):
        batch = np.array([[np.nan, 0.4]])
        q, read = _read_sites(
            batch, np.array([[False, False]]), np.array([True, True])
        )
        np.testing.assert_array_equal(read, [[False, True]])
        assert q[0, 1] == 0.4

    def test_calls_span_trims_to_first_and_last_call(self):
        batch = np.array([[np.nan, 0.2, np.nan, 0.9, np.nan]])
        assay = np.ones((1, 5), dtype=bool)
        q, read = _read_sites(batch, assay, np.ones(5, bool), span="calls")
        np.testing.assert_array_equal(read, [[False, True, True, True, False]])
        np.testing.assert_array_equal(q[read], [0.2, 0.0, 0.9])

    def test_calls_span_reads_nothing_without_calls(self):
        batch = np.full((1, 3), np.nan)
        assay = np.ones((1, 3), dtype=bool)
        _, read = _read_sites(batch, assay, np.ones(3, bool), span="calls")
        assert not read.any()

    def test_full_span_reads_molecule_without_calls(self):
        batch = np.full((1, 3), np.nan)
        assay = np.ones((1, 3), dtype=bool)
        q, read = _read_sites(batch, assay, np.ones(3, bool))
        assert read.all()
        np.testing.assert_array_equal(q, 0.0)

    def test_read_span_limits_to_extent(self):
        batch = np.array([[np.nan, np.nan, 0.8, np.nan, np.nan, np.nan]])
        assay = np.ones((1, 6), dtype=bool)
        extent = (np.array([1]), np.array([4]))
        q, read = _read_sites(
            batch, assay, np.ones(6, bool), span="read", extent=extent
        )
        np.testing.assert_array_equal(
            read, [[False, True, True, True, False, False]]
        )
        np.testing.assert_array_equal(q[read], [0.0, 0.8, 0.0])
        assert np.isnan(q[~read]).all()

    def test_read_span_drops_calls_outside_extent(self):
        batch = np.array([[0.3, np.nan, np.nan, np.nan, 0.9]])
        assay = np.ones((1, 5), dtype=bool)
        extent = (np.array([0]), np.array([3]))
        q, read = _read_sites(
            batch, assay, np.ones(5, bool), span="read", extent=extent
        )
        np.testing.assert_array_equal(read, [[True, True, True, False, False]])
        assert np.isnan(q[0, 4])

    def test_read_span_empty_extent_reads_nothing(self):
        batch = np.array([[np.nan, 0.5, np.nan]])
        assay = np.ones((1, 3), dtype=bool)
        extent = (np.array([0]), np.array([0]))
        q, read = _read_sites(
            batch, assay, np.ones(3, bool), span="read", extent=extent
        )
        assert not read.any()
        assert np.isnan(q).all()

    @pytest.mark.parametrize("span", ["full", "calls"])
    def test_gap_sites_not_read(self, span):
        batch = np.array([[0.4, np.nan, np.nan, np.nan, 0.6]])
        assay = np.ones((1, 5), dtype=bool)
        gap = np.array([[False, True, True, False, False]])
        q, read = _read_sites(batch, assay, np.ones(5, bool), span, gap=gap)
        np.testing.assert_array_equal(read, [[True, False, False, True, True]])
        np.testing.assert_array_equal(q[read], [0.4, 0.0, 0.6])

    def test_gap_keeps_calls(self):
        batch = np.array([[np.nan, 0.7, np.nan]])
        assay = np.ones((1, 3), dtype=bool)
        gap = np.array([[False, True, True]])
        q, read = _read_sites(batch, assay, np.ones(3, bool), gap=gap)
        np.testing.assert_array_equal(read, [[True, True, False]])
        assert q[0, 1] == 0.7

    def test_read_span_per_molecule_extents(self):
        batch = np.full((2, 4), np.nan)
        assay = np.ones((2, 4), dtype=bool)
        extent = (np.array([0, 2]), np.array([2, 4]))
        _, read = _read_sites(
            batch, assay, np.ones(4, bool), span="read", extent=extent
        )
        np.testing.assert_array_equal(
            read, [[True, True, False, False], [False, False, True, True]]
        )

    def test_strand_assay_masks_follow_mtase_strand(self):
        exp = _make_footprint_experiment(mtase=("A",))
        seq = exp.raw["chr1"].refseq
        ctx = _reference_contexts(seq)
        masks = _strand_assay_masks(exp, "chr1", ctx)
        bases = np.array(list(seq))
        np.testing.assert_array_equal(masks["+"], bases == "A")
        np.testing.assert_array_equal(masks["-"], bases == "T")
        np.testing.assert_array_equal(
            masks["b"], (bases == "A") | (bases == "T")
        )
        assert not masks["."].any()

    def test_strand_assay_masks_ignore_strand_uses_both(self):
        exp = _make_footprint_experiment(mtase=("A",))
        exp._ignore_strand = True
        seq = exp.raw["chr1"].refseq
        masks = _strand_assay_masks(exp, "chr1", _reference_contexts(seq))
        bases = np.array(list(seq))
        both = (bases == "A") | (bases == "T")
        np.testing.assert_array_equal(masks["+"], both)
        np.testing.assert_array_equal(masks["-"], both)


class TestBothStrandMolecules:
    def _make(self, **kwargs):
        return _make_footprint_experiment(
            with_controls=True,
            nmol=10,
            meth_nmol=20,
            unmeth_nmol=20,
            strand_of=lambda m: "b",
            own_strand_only=True,
            **kwargs,
        )

    def test_labelled_b(self):
        exp = self._make()
        for src in ("test", "meth", "unmeth"):
            assert set(_mol_strand(exp, "chr1", src).tolist()) == {"b"}

    def test_model_prob_norm_by_strand_raises(self):
        with pytest.raises(ValueError, match="both strands"):
            MethPrintAnalysis().model_prob(
                exp=self._make(), lnuc=30, norm_by_strand=True
            )

    def test_empirical_prob_norm_by_strand_raises(self):
        with pytest.raises(ValueError, match="both strands"):
            MethPrintAnalysis().empirical_prob(
                exp=self._make(), lnuc=30, norm_by_strand=True
            )

    def test_model_prob_matches_ignore_strand(self):
        exp_b = self._make()
        exp_i = self._make(mol_strand="+", ignore_strand=True)
        for exp in (exp_b, exp_i):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=7)
        ana_b, ana_i = exp_b.analysis["chr1"], exp_i.analysis["chr1"]
        np.testing.assert_array_equal(
            ana_b["meth_prob"].to_numpy(), ana_i["meth_prob"].to_numpy()
        )
        pd.testing.assert_frame_equal(
            ana_b["meth_prob_theta"], ana_i["meth_prob_theta"]
        )


class TestModelProbMissingCalls:
    _strand_of = staticmethod(lambda m: "+" if m % 2 == 0 else "-")

    def _theta_acc(self, **kwargs):
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=10,
            meth_nmol=80,
            unmeth_nmol=80,
            strand_of=self._strand_of,
            **kwargs,
        )
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=7)
        seq = exp.raw["chr1"].refseq
        site = _reference_contexts(seq) != NONE
        theta = exp.analysis["chr1"]["meth_prob_theta"]["theta_acc"]
        return theta.to_numpy()[site]

    def test_pooled_rates_are_not_diluted_by_other_strand(self):
        both = self._theta_acc()
        own = self._theta_acc(own_strand_only=True)
        assert own.mean() == pytest.approx(both.mean(), abs=0.03)

    def test_dropped_zero_rows_give_same_control_rates(self):
        full = self._theta_acc(own_strand_only=True)
        dropped = self._theta_acc(own_strand_only=True, drop_zero_rows=True)
        np.testing.assert_allclose(dropped, full)

    def _em_calib(self, **kwargs):
        exp = _make_footprint_experiment(
            with_controls=False,
            nmol=120,
            planted_edges=(30, 120, 200),
            lnuc=30,
            strand_of=self._strand_of,
            **kwargs,
        )
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=17)
        calib = exp.global_analysis["meth_prob_calib"]
        cols = [c for c in calib.columns if c.startswith("theta_acc_")]
        return calib[cols].to_numpy(dtype=float)

    def test_dropped_zero_rows_give_same_em_rates(self):
        np.testing.assert_allclose(
            self._em_calib(own_strand_only=True, drop_zero_rows=True),
            self._em_calib(own_strand_only=True),
        )

    def test_em_rates_are_not_diluted_by_other_strand(self):
        np.testing.assert_allclose(
            self._em_calib(own_strand_only=True),
            self._em_calib(),
            atol=0.05,
        )

    def _prob_and_eta(self, with_controls, **kwargs):
        exp = _make_footprint_experiment(
            with_controls=with_controls,
            nmol=60,
            planted_edges=(30, 120, 200),
            lnuc=30,
            strand_of=self._strand_of,
            own_strand_only=True,
            **kwargs,
        )
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, batch_size=11)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        eta = exp.global_analysis["meth_prob_eta"].to_numpy(dtype=float)
        return prob, eta

    def test_dropped_zero_rows_give_same_output_without_controls(self):
        prob_full, eta_full = self._prob_and_eta(False)
        prob_drop, eta_drop = self._prob_and_eta(False, drop_zero_rows=True)
        np.testing.assert_allclose(prob_drop, prob_full, equal_nan=True)
        np.testing.assert_allclose(eta_drop, eta_full)

    def test_dropped_zero_rows_give_close_output_with_controls(self):
        prob_full, eta_full = self._prob_and_eta(True)
        prob_drop, eta_drop = self._prob_and_eta(True, drop_zero_rows=True)
        np.testing.assert_allclose(
            prob_drop, prob_full, atol=0.02, equal_nan=True
        )
        np.testing.assert_allclose(eta_drop, eta_full, rtol=1e-3)

    def test_rejects_unknown_span(self):
        exp = _make_footprint_experiment(with_controls=True, lnuc=30)
        with pytest.raises(ValueError):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30, span="bad")

    def test_calls_span_runs_and_records_span(self):
        exp = _make_footprint_experiment(
            with_controls=True, lnuc=30, own_strand_only=True
        )
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, span="calls")
        params = exp.global_analysis["meth_prob_params"]
        assert params["span"].iloc[0] == "calls"
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isfinite(prob[:, : prob.shape[1] - 29]).all()

    def _with_extents(self, exp, extent_of):
        raw = exp.raw["chr1"]
        kwargs = {}
        for src, source in raw.sources.items():
            kwargs[f"{src}_mol_id"] = source.mol_id
            kwargs[f"{src}_data"] = source.data
            start, end = extent_of(source.nmol, raw.nbp)
            kwargs[f"{src}_mol_start"] = start
            kwargs[f"{src}_mol_end"] = end
        new_raw = MethPrintData._create(
            region="chr1", nbp=raw.nbp, refseq=raw.refseq, **kwargs
        )
        return MethPrintExperiment._create(_raw_data={"chr1": new_raw})

    def _footprint(self):
        return _make_footprint_experiment(
            with_controls=True, lnuc=30, own_strand_only=True
        )

    def test_read_span_without_extents_raises(self):
        with pytest.raises(ValueError, match="requires read extents"):
            MethPrintAnalysis().model_prob(
                exp=self._footprint(), lnuc=30, span="read"
            )

    def test_read_span_with_whole_fiber_extents_matches_full(self):
        def whole(nmol, nbp):
            return np.zeros(nmol, np.int64), np.full(nmol, nbp, np.int64)

        full = self._with_extents(self._footprint(), whole)
        read = self._with_extents(self._footprint(), whole)
        MethPrintAnalysis().model_prob(exp=full, lnuc=30, span="full")
        MethPrintAnalysis().model_prob(exp=read, lnuc=30, span="read")
        params = read.global_analysis["meth_prob_params"]
        assert params["span"].iloc[0] == "read"
        np.testing.assert_allclose(
            read.analysis["chr1"]["meth_prob"].to_numpy(),
            full.analysis["chr1"]["meth_prob"].to_numpy(),
            equal_nan=True,
        )

    def test_read_span_with_short_extents_differs_from_full(self):
        def half(nmol, nbp):
            return np.zeros(nmol, np.int64), np.full(nmol, nbp // 2, np.int64)

        full = self._with_extents(self._footprint(), half)
        read = self._with_extents(self._footprint(), half)
        MethPrintAnalysis().model_prob(exp=full, lnuc=30, span="full")
        MethPrintAnalysis().model_prob(exp=read, lnuc=30, span="read")
        p_full = full.analysis["chr1"]["meth_prob"].to_numpy()
        p_read = read.analysis["chr1"]["meth_prob"].to_numpy()
        assert not np.allclose(p_full, p_read, equal_nan=True)

    def test_read_span_nan_outside_extent(self):
        def half(nmol, nbp):
            return np.zeros(nmol, np.int64), np.full(nmol, nbp // 2, np.int64)

        exp = self._with_extents(self._footprint(), half)
        MethPrintAnalysis().model_prob(
            exp=exp, lnuc=30, span="read", fill_edge=0.5
        )
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        mid = exp.raw["chr1"].nbp // 2
        assert np.isfinite(prob[:, :mid]).all()
        assert np.isnan(prob[:, mid:]).all()

    def _with_test_gap(self, gap):
        exp = self._footprint()
        raw = exp.raw["chr1"]
        nmol = raw.test.nmol
        offset = np.ones(nmol + 1, dtype=np.int64)
        offset[0] = 0
        kwargs = {
            f"{src}_{key}": getattr(source, key)
            for src, source in raw.sources.items()
            for key in ("mol_id", "data")
        }
        new_raw = MethPrintData._create(
            region="chr1",
            nbp=raw.nbp,
            refseq=raw.refseq,
            test_gaps=np.array([gap], dtype=np.int64),
            test_gap_offset=offset,
            **kwargs,
        )
        return MethPrintExperiment._create(_raw_data={"chr1": new_raw})

    def test_window_inside_long_gap_is_nan(self):
        exp = self._with_test_gap((40, 100))
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, fill_edge=0.5)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[0, 40:71]).all()
        assert np.isfinite(prob[0, :40]).all()
        assert np.isfinite(prob[0, 71:]).all()
        assert np.isfinite(prob[1:]).all()

    def test_gap_shorter_than_window_leaves_no_nan(self):
        exp = self._with_test_gap((40, 60))
        MethPrintAnalysis().model_prob(exp=exp, lnuc=30, fill_edge=0.5)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isfinite(prob).all()

    def _with_test_data(self, edit, nmol=4):
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=nmol,
            lnuc=30,
            strand_of=self._strand_of,
            own_strand_only=True,
        )
        raw = exp.raw["chr1"]
        new_raw = MethPrintData._create(
            region="chr1",
            nbp=raw.nbp,
            refseq=raw.refseq,
            test_mol_id=raw.test.mol_id,
            test_data=edit(raw.test.data),
            meth_mol_id=raw.meth.mol_id,
            meth_data=raw.meth.data,
            unmeth_mol_id=raw.unmeth.mol_id,
            unmeth_data=raw.unmeth.data,
        )
        return MethPrintExperiment._create(_raw_data={"chr1": new_raw})

    def test_molecule_with_one_uncalled_row_is_scored(self):
        def edit(df):
            first = df[df["mol_index"] == 0]["pos"].min()
            keep = (df["mol_index"] != 0) | (df["pos"] == first)
            df = df[keep].copy()
            df.loc[df["mol_index"] == 0, "mod_qual"] = 0.0
            return df

        exp = self._with_test_data(edit)
        with pytest.warns(UserWarning, match="fraction of read sites"):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isfinite(prob[0, : prob.shape[1] - 29]).all()
        assert np.nanmax(prob[0]) < 0.5

    def test_molecule_without_rows_is_not_scored(self):
        exp = self._with_test_data(lambda df: df[df["mol_index"] != 0])
        with pytest.warns(UserWarning, match="fraction of read sites"):
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30)
        prob = exp.analysis["chr1"]["meth_prob"].to_numpy()
        assert np.isnan(prob[0]).all()
        assert np.isfinite(prob[1, : prob.shape[1] - 29]).all()

    def test_records_call_fractions(self):
        exp = self._with_test_data(lambda df: df, nmol=20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30)
        calib = exp.global_analysis["meth_prob_calib"].iloc[0]
        for source in ("test", "meth", "unmeth"):
            assert calib[f"call_frac_{source}_A"] == pytest.approx(1.0)

    def test_warns_when_test_misses_explicit_calls(self):
        rng = np.random.default_rng(1)
        exp = self._with_test_data(
            lambda df: df[rng.random(len(df)) > 0.2], nmol=20
        )
        with pytest.warns(UserWarning, match="fraction of read sites") as rec:
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30)
        assert any("channel A " in str(w.message) for w in rec)
        calib = exp.global_analysis["meth_prob_calib"].iloc[0]
        assert calib["call_frac_test_A"] == pytest.approx(0.8, abs=0.03)

    def test_no_warning_for_implicit_channels(self):
        exp = _make_footprint_experiment(
            with_controls=True,
            nmol=20,
            lnuc=30,
            strand_of=self._strand_of,
            own_strand_only=True,
            drop_zero_rows=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MethPrintAnalysis().model_prob(exp=exp, lnuc=30)


class TestWarnCallFracMismatch:
    def _info(self, test, meth, unmeth):
        return {
            "call_frac_test_A": test,
            "call_frac_meth_A": meth,
            "call_frac_unmeth_A": unmeth,
        }

    @pytest.mark.parametrize("test", [0.80, 0.89, 0.97])
    def test_silent_within_control_range(self, test):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _warn_call_frac_mismatch("c", self._info(test, 0.82, 0.93), [A])

    def test_warns_toward_protection_below_range(self):
        with pytest.warns(UserWarning, match="toward protection"):
            _warn_call_frac_mismatch("c", self._info(0.70, 0.82, 0.93), [A])

    def test_warns_toward_accessibility_above_range(self):
        with pytest.warns(UserWarning, match="toward accessibility"):
            _warn_call_frac_mismatch("c", self._info(0.95, 0.82, 0.85), [A])

    def test_skips_implicit_channel(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _warn_call_frac_mismatch("c", self._info(0.3, 0.5, 0.02), [A])

    def test_skips_without_controls(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _warn_call_frac_mismatch("c", {"call_frac_test_A": 0.3}, [A])
