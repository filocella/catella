# test_reads.py

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catella.experiment._contexts import A
from catella.experiment._reads import (
    _dense_batches,
    _iter_read_sites,
    _span_mask,
    _window_spanned,
)
from catella.experiment.methdata import MethPrintData, MethPrintExperiment

_NBP = 6
_NMOL = 5
_ROWS = [
    (3, 5, 0.9),
    (0, 0, 0.1),
    (0, 4, 0.2),
    (1, 1, 0.3),
    (3, 2, 0.4),
    (4, 3, 0.5),
    (1, 5, 0.6),
]


def _table(rows):
    df = pd.DataFrame(rows, columns=["mol_index", "pos", "mod_qual"])
    df["strand"] = "+"
    df["mod_code"] = "a"
    return df


def _experiment(rows=_ROWS, nmol=_NMOL, nbp=_NBP):
    raw = MethPrintData._create(
        region="chr1",
        nbp=nbp,
        test_mol_id=np.array([f"mol{m}" for m in range(nmol)], dtype=object),
        test_data=_table(rows),
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


def _read_args(nbp=_NBP):
    ctx = np.full(nbp, A, dtype=np.int8)
    full = np.ones(nbp, dtype=bool)
    return ctx, {"+": full, "-": full, ".": full, "b": full}


def _collect(batches):
    return np.concatenate([batch for _, _, batch in batches], axis=0)


class TestDenseBatches:
    @pytest.mark.parametrize("batch_size", [1, 2, 100])
    def test_matches_to_dense(self, batch_size):
        exp = _experiment()
        batches = _dense_batches(_table(_ROWS), _NMOL, _NBP, batch_size)
        expected = exp.to_dense("chr1", batch_size=batch_size).to_numpy()
        np.testing.assert_array_equal(_collect(batches), expected)

    @pytest.mark.parametrize("batch_size", [1, 2, 100])
    def test_row_ranges_cover_all_molecules(self, batch_size):
        batches = _dense_batches(_table(_ROWS), _NMOL, _NBP, batch_size)
        spans = [(start, stop) for start, stop, _ in batches]
        assert spans[0][0] == 0
        assert spans[-1][1] == _NMOL
        assert all(a[1] == b[0] for a, b in pairwise(spans))

    def test_molecule_without_rows_is_all_nan(self):
        dense = _collect(_dense_batches(_table(_ROWS), _NMOL, _NBP, 2))
        assert np.isnan(dense[2]).all()

    def test_out_of_range_positions_are_ignored(self):
        rows = _ROWS + [(0, _NBP, 0.7), (0, -1, 0.8)]
        dense = _collect(_dense_batches(_table(rows), _NMOL, _NBP, 2))
        expected = _collect(_dense_batches(_table(_ROWS), _NMOL, _NBP, 2))
        np.testing.assert_array_equal(dense, expected)

    def test_duplicate_rows_raise(self):
        rows = _ROWS + [(0, 0, 0.99)]
        with pytest.raises(ValueError, match="duplicate"):
            list(_dense_batches(_table(rows), _NMOL, _NBP, 2))

    def test_nan_mod_qual_is_not_a_duplicate(self):
        rows = _ROWS + [(2, 2, np.nan)]
        dense = _collect(_dense_batches(_table(rows), _NMOL, _NBP, 2))
        assert np.isnan(dense[2]).all()

    def test_empty_table(self):
        rows = pd.DataFrame(
            {
                "mol_index": np.array([], dtype=np.int64),
                "pos": np.array([], dtype=np.int64),
                "mod_qual": np.array([], dtype=np.float64),
            }
        )
        dense = _collect(_dense_batches(rows, _NMOL, _NBP, 2))
        assert dense.shape == (_NMOL, _NBP)
        assert np.isnan(dense).all()

    def test_does_not_modify_input(self):
        df = _table(_ROWS)
        before = df.copy()
        list(_dense_batches(df, _NMOL, _NBP, 2))
        pd.testing.assert_frame_equal(df, before)


def _gapped_experiment():
    raw = MethPrintData._create(
        region="chr1",
        nbp=_NBP,
        test_mol_id=np.array([f"mol{m}" for m in range(_NMOL)], dtype=object),
        test_data=_table(_ROWS),
        test_gaps=np.array([[1, 3]], dtype=np.int64),
        test_gap_offset=np.array([0, 1, 1, 1, 1, 1], dtype=np.int64),
    )
    return MethPrintExperiment._create(_raw_data={"chr1": raw})


class TestIterReadSitesGaps:
    def _read(self, exp, span="full"):
        ctx, assay = _read_args()
        batches = _iter_read_sites(
            exp, "chr1", "test", ctx, assay,
            batch_size=2, mask_name=None, span=span,
        )
        return np.concatenate([b.read for b in batches], axis=0)

    @pytest.mark.parametrize("span", ["full", "calls"])
    def test_gap_sites_not_read(self, span):
        read = self._read(_gapped_experiment(), span)
        assert not read[0, 1:3].any()
        np.testing.assert_array_equal(
            read[1:], self._read(_experiment(), span)[1:]
        )


class TestIterReadSites:
    def _batches(
        self, exp, *, batch_size=2, mask_name=None, span="full", q_thres=None
    ):
        ctx, assay = _read_args()
        return list(
            _iter_read_sites(
                exp,
                "chr1",
                "test",
                ctx,
                assay,
                batch_size=batch_size,
                mask_name=mask_name,
                span=span,
                q_thres=q_thres,
            )
        )

    def test_q_thres_binarizes_scores(self):
        exp = _experiment()
        dense = exp.to_dense("chr1").to_numpy()
        batches = self._batches(exp, q_thres=0.45)
        q = np.concatenate([b.q for b in batches], axis=0)
        called = ~np.isnan(dense)
        np.testing.assert_array_equal(q[called], dense[called] >= 0.45)

    def test_q_thres_includes_boundary(self):
        exp = _experiment()
        batches = self._batches(exp, q_thres=0.5)
        q = np.concatenate([b.q for b in batches], axis=0)
        assert q[4, 3] == 1.0

    def test_q_thres_keeps_no_call_sites_at_zero(self):
        batches = self._batches(_experiment(), q_thres=0.5)
        q = np.concatenate([b.q for b in batches], axis=0)
        assert q[0, 1] == 0.0

    def test_q_thres_keeps_unread_sites_nan(self):
        exp, keep = self._masked_experiment()
        batches = self._batches(exp, mask_name="dm", q_thres=0.5)
        q = np.concatenate([b.q for b in batches], axis=0)
        assert np.isnan(q[~keep]).all()

    def test_q_thres_leaves_read_and_called(self):
        exp = _experiment()
        plain = self._batches(exp)
        binary = self._batches(exp, q_thres=0.5)
        for p, b in zip(plain, binary):
            np.testing.assert_array_equal(p.read, b.read)
            np.testing.assert_array_equal(p.called, b.called)

    def _masked_experiment(self):
        exp = _experiment()
        keep = np.array([True, False, True, True, False])
        exp.analysis["chr1"]["test_dm"] = pd.DataFrame({"keep": keep})
        return exp, keep

    def test_scores_match_to_dense(self):
        exp = _experiment()
        dense = exp.to_dense("chr1").to_numpy()
        q = np.concatenate([b.q for b in self._batches(exp)], axis=0)
        called = np.concatenate([b.called for b in self._batches(exp)], axis=0)
        np.testing.assert_array_equal(called, ~np.isnan(dense))
        np.testing.assert_array_equal(q[called], dense[called])

    @pytest.mark.parametrize("span", ["full", "calls"])
    def test_masked_molecules_read_no_site(self, span):
        exp, keep = self._masked_experiment()
        batches = self._batches(exp, mask_name="dm", span=span)
        q = np.concatenate([b.q for b in batches], axis=0)
        read = np.concatenate([b.read for b in batches], axis=0)
        called = np.concatenate([b.called for b in batches], axis=0)
        assert np.isnan(q[~keep]).all()
        assert not read[~keep].any()
        assert not called[~keep].any()

    @pytest.mark.parametrize("span", ["full", "calls"])
    def test_kept_molecules_ignore_mask(self, span):
        exp, keep = self._masked_experiment()
        masked = self._batches(exp, mask_name="dm", span=span)
        plain = self._batches(exp, span=span)
        q_masked = np.concatenate([b.q for b in masked], axis=0)
        q_plain = np.concatenate([b.q for b in plain], axis=0)
        np.testing.assert_array_equal(q_masked[keep], q_plain[keep])

    def test_masked_molecules_are_not_blank(self):
        exp, keep = self._masked_experiment()
        batches = self._batches(exp, mask_name="dm")
        blank = np.concatenate([b.blank for b in batches])
        assert not blank[~keep].any()

    def test_missing_mask_raises(self):
        with pytest.raises(KeyError):
            self._batches(_experiment(), mask_name="nonexistent")

    def test_duplicate_rows_raise(self):
        exp = _experiment(rows=_ROWS + [(0, 0, 0.99)])
        with pytest.raises(ValueError, match="duplicate"):
            self._batches(exp)

    def test_creates_no_scratch_files(self):
        exp = _experiment()
        tmp_dir = Path(exp.resolve_tmp_dir())
        before = set(tmp_dir.glob("*.h5"))
        self._batches(exp)
        assert set(tmp_dir.glob("*.h5")) == before

    def _spanned(self, exp, span):
        batches = self._batches(exp, span=span)
        if batches[0].spanned is None:
            return None
        return np.concatenate([b.spanned for b in batches], axis=0)

    def test_full_without_gaps_has_no_span_mask(self):
        assert self._spanned(_experiment(), "full") is None

    def test_full_with_gaps_leaves_gaps_out(self):
        spanned = self._spanned(_gapped_experiment(), "full")
        assert spanned[0].tolist() == [1, 0, 0, 1, 1, 1]
        assert spanned[1:].all()

    def test_calls_spans_first_to_last_call(self):
        spanned = self._spanned(_experiment(), "calls")
        assert spanned[0].tolist() == [1, 1, 1, 1, 1, 0]
        assert spanned[3].tolist() == [0, 0, 1, 1, 1, 1]
        assert not spanned[2].any()


class TestSpanMask:
    def test_full_is_none(self):
        assert _span_mask(np.zeros((1, 3), bool), "full") is None

    def test_calls(self):
        called = np.array([[0, 1, 0, 1, 0], [0, 0, 0, 0, 0]], dtype=bool)
        got = _span_mask(called, "calls")
        assert got.tolist() == [[0, 1, 1, 1, 0], [0, 0, 0, 0, 0]]

    def test_read(self):
        extent = (np.array([1, 0]), np.array([3, 0]))
        got = _span_mask(np.zeros((2, 4), bool), "read", extent)
        assert got.tolist() == [[0, 1, 1, 0], [0, 0, 0, 0]]


class TestWindowSpanned:
    def test_window_with_one_spanned_position(self):
        spanned = np.array([[0, 0, 1, 0, 0, 0]], dtype=bool)
        got = _window_spanned(spanned, 3)
        assert got.tolist() == [[1, 1, 1, 0, 0, 0]]

    def test_trailing_windows_truncated(self):
        spanned = np.array([[0, 0, 0, 0, 1]], dtype=bool)
        got = _window_spanned(spanned, 3)
        assert got.tolist() == [[0, 0, 1, 1, 1]]

    def test_region_shorter_than_window(self):
        spanned = np.array([[0, 1], [0, 0]], dtype=bool)
        assert _window_spanned(spanned, 5).tolist() == [[1, 1], [0, 0]]
