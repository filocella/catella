# test_utils.py

import os
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.cluster.hierarchy as sch
from catella import utils
from catella.h5_array import H5Array
from scipy.spatial.distance import pdist, squareform


def _reference_linkage(data, *, metric="euclidean", method="ward"):
    dist_vec = pdist(data, metric=metric)
    link_mat = sch.linkage(dist_vec, method=method)
    order = sch.leaves_list(link_mat)
    return order, link_mat


def _nan_masked_reference(data, *, method="ward"):
    n = data.shape[0]
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            u, v = data[i], data[j]
            mask = ~np.isnan(u) & ~np.isnan(v)
            n_present = mask.sum()
            if n_present == 0:
                dist[i, j] = np.nan
                continue
            sq = np.sum((u[mask] - v[mask]) ** 2)
            dist[i, j] = np.sqrt(len(u) / n_present * sq)
    dist_vec = squareform(dist, checks=False)
    link_mat = sch.linkage(dist_vec, method=method)
    order = sch.leaves_list(link_mat)
    return order, link_mat


def _pair_nan_euclidean(u, v):
    mask = ~np.isnan(u) & ~np.isnan(v)
    if not mask.any():
        return np.nan
    return np.sqrt(len(u) / mask.sum() * np.sum((u[mask] - v[mask]) ** 2))


def _filled(data, fill_nan):
    if fill_nan == "mean":
        colmeans = np.nanmean(data, axis=0)
        colmeans = np.where(np.isnan(colmeans), 0.0, colmeans)
        return np.where(np.isnan(data), colmeans, data)
    return np.where(np.isnan(data), fill_nan, data)


def _filled_h5array(values):
    arr = H5Array.create(values.shape)
    arr.write_batch(0, values.shape[0], values)
    return arr


class TestComputeLinkage:
    def test_plain_ndarray_matches_reference(self):
        data = np.random.default_rng(0).random((15, 6))
        order, link_mat = utils.compute_linkage(data)
        ref_order, ref_link = _reference_linkage(data)
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)

    @pytest.mark.parametrize("batch_size", [2, 5, 1000])
    def test_h5array_matches_reference_across_batch_sizes(self, batch_size):
        data = np.random.default_rng(1).random((13, 4))
        arr = H5Array.create(data.shape)
        arr.write_batch(0, data.shape[0], data)

        order, link_mat = utils.compute_linkage(arr, batch_size=batch_size)
        ref_order, ref_link = _reference_linkage(data)
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)

    @pytest.mark.usefixtures("isolated_tempdir")
    def test_h5array_scratch_dir_is_cleaned_up(self):
        before = set(os.listdir(tempfile.gettempdir()))

        data = np.random.default_rng(2).random((10, 3))
        arr = H5Array.create(data.shape)
        arr.write_batch(0, data.shape[0], data)
        utils.compute_linkage(arr, batch_size=3)
        arr.close()

        after = set(os.listdir(tempfile.gettempdir()))
        leaked = [d for d in after - before if d.startswith("catella_")]
        assert not leaked

    @pytest.mark.usefixtures("isolated_tempdir")
    def test_h5array_scratch_dir_is_cleaned_up_on_raise(self):
        data = np.random.default_rng(6).random((6, 3))
        data[0, 0] = np.nan

        before = set(os.listdir(tempfile.gettempdir()))
        with pytest.raises(ValueError):
            utils.compute_linkage(data, metric="cityblock", batch_size=2)
        after = set(os.listdir(tempfile.gettempdir()))
        leaked = [d for d in after - before if d.startswith("catella_")]
        assert not leaked

    def test_h5array_respects_explicit_dir(self, tmp_path):
        data = np.random.default_rng(3).random((6, 3))
        arr = H5Array.create(data.shape)
        arr.write_batch(0, data.shape[0], data)

        utils.compute_linkage(arr, batch_size=2, dir=tmp_path)
        # Only files created by the H5Array source/reorder machinery
        # should remain; the scratch distance matrix must be gone.
        assert all(not f.endswith(".h5") for f in os.listdir(tmp_path))

    def test_warns_above_cluster_warn_rows(self, monkeypatch):
        monkeypatch.setattr(utils, "_CLUSTER_WARN_ROWS", 5)
        data = np.random.default_rng(4).random((8, 3))
        with pytest.warns(UserWarning):
            utils.compute_linkage(data)

    def test_no_warning_below_cluster_warn_rows(self, monkeypatch):
        monkeypatch.setattr(utils, "_CLUSTER_WARN_ROWS", 100)
        data = np.random.default_rng(5).random((8, 3))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            utils.compute_linkage(data)
        assert not any(issubclass(w.category, UserWarning) for w in caught)

    @pytest.mark.parametrize("as_h5array", [False, True])
    def test_non_euclidean_metric_with_nan_raises(self, as_h5array):
        data = np.random.default_rng(7).random((6, 3))
        data[0, 0] = np.nan

        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)

        with pytest.raises(ValueError):
            utils.compute_linkage(source, metric="cityblock", batch_size=2)

    def test_non_euclidean_metric_without_nan_still_works(self):
        data = np.random.default_rng(8).random((7, 3))
        order, link_mat = utils.compute_linkage(data, metric="cityblock")
        ref_order, ref_link = _reference_linkage(data, metric="cityblock")
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)


class TestComputeLinkageNan:
    @pytest.mark.parametrize("as_h5array", [False, True])
    def test_nan_masked_distance_matches_reference(self, as_h5array):
        data = np.random.default_rng(6).random((9, 5))
        data[1, 3:] = np.nan
        data[4, 0] = np.nan
        data[6, :] = np.nan
        data[6, 2] = 0.5

        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)

        order, link_mat = utils.compute_linkage(source, batch_size=3)
        ref_order, ref_link = _nan_masked_reference(data)
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)

    @pytest.mark.parametrize("as_h5array", [False, True])
    def test_pairs_without_overlap_get_largest_distance(self, as_h5array):
        data = np.array(
            [
                [0.0, 1.0, np.nan, np.nan],
                [np.nan, np.nan, 0.5, 0.2],
                [0.3, 0.9, 0.4, np.nan],
                [np.nan, np.nan, np.nan, np.nan],
            ]
        )
        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)
        _, link_mat = utils.compute_linkage(
            source, method="single", batch_size=2
        )
        defined = [
            _pair_nan_euclidean(data[i], data[j])
            for i, j in [(0, 2), (1, 2)]
        ]
        assert np.isfinite(link_mat).all()
        assert link_mat[:, 2].max() == pytest.approx(max(defined))

    @pytest.mark.parametrize("batch_size", [1, 2, 3, 100])
    def test_streamed_nan_masked_matches_dense(self, batch_size):
        rng = np.random.default_rng(13)
        data = rng.random((7, 6))
        data[rng.random(data.shape) < 0.4] = np.nan
        data[5] = np.nan
        source = H5Array.create(data.shape)
        source.write_batch(0, data.shape[0], data)
        dense_order, dense_link = utils.compute_linkage(data)
        order, link = utils.compute_linkage(source, batch_size=batch_size)
        np.testing.assert_array_equal(order, dense_order)
        np.testing.assert_allclose(link, dense_link)


class TestNanEuclideanBlock:
    def test_nan_euclidean_block_matches_pairwise(self):
        rng = np.random.default_rng(12)
        a = rng.random((6, 8))
        b = rng.random((5, 8))
        a[rng.random(a.shape) < 0.3] = np.nan
        b[rng.random(b.shape) < 0.3] = np.nan
        a[2] = np.nan
        got = utils._nan_euclidean_block(a, b)
        want = np.array([[_pair_nan_euclidean(u, v) for v in b] for u in a])
        np.testing.assert_allclose(got, want, equal_nan=True)


class TestComputeLinkageFillNan:
    @pytest.mark.parametrize("as_h5array", [False, True])
    @pytest.mark.parametrize("fill_nan", ["mean", 0.0])
    def test_fill_nan_matches_reference(self, as_h5array, fill_nan):
        data = np.random.default_rng(9).random((9, 5))
        data[1, 3:] = np.nan
        data[4, 0] = np.nan
        data[6, :] = np.nan
        data[6, 2] = 0.5

        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)

        order, link_mat = utils.compute_linkage(
            source, batch_size=3, fill_nan=fill_nan
        )
        ref_order, ref_link = _reference_linkage(_filled(data, fill_nan))
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)

    @pytest.mark.parametrize("as_h5array", [False, True])
    @pytest.mark.parametrize("fill_nan", ["mean", 0.0])
    def test_fill_nan_handles_zero_overlap_row(self, as_h5array, fill_nan):
        data = np.array(
            [
                [1.0, 2.0, np.nan],
                [np.nan, np.nan, np.nan],
                [3.0, 4.0, 5.0],
            ]
        )

        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)

        _, no_fill = utils.compute_linkage(source, batch_size=1)
        assert np.isfinite(no_fill).all()

        order, link_mat = utils.compute_linkage(
            source, batch_size=1, fill_nan=fill_nan
        )
        ref_order, ref_link = _reference_linkage(_filled(data, fill_nan))
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)
        assert np.isfinite(link_mat).all()

    @pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")
    @pytest.mark.parametrize("as_h5array", [False, True])
    def test_fill_nan_all_nan_column_falls_back_to_zero(self, as_h5array):
        data = np.random.default_rng(10).random((6, 3))
        data[:, 1] = np.nan

        source = data
        if as_h5array:
            source = H5Array.create(data.shape)
            source.write_batch(0, data.shape[0], data)

        order, link_mat = utils.compute_linkage(
            source, batch_size=2, fill_nan="mean"
        )
        ref_order, ref_link = _reference_linkage(_filled(data, "mean"))
        np.testing.assert_array_equal(order, ref_order)
        np.testing.assert_allclose(link_mat, ref_link)

    def test_invalid_fill_nan_value_raises(self):
        data = np.random.default_rng(11).random((5, 3))
        with pytest.raises(ValueError):
            utils.compute_linkage(data, fill_nan="bogus")


class TestDownsample:
    @pytest.mark.parametrize("how", ["mean", "sum", "min", "max", "stride"])
    def test_downsample_h5array_and_array_paths_agree(self, how):
        values = np.random.default_rng(9).random((23, 3))
        max_rows = 4

        arr = H5Array.create(values.shape)
        arr.write_batch(0, values.shape[0], values)

        h5_matrix = utils.downsample(arr, max_rows, how=how)
        arr_matrix = utils.downsample(values, max_rows, how=how)
        df_matrix = utils.downsample(pd.DataFrame(values), max_rows, how=how)

        np.testing.assert_allclose(h5_matrix, arr_matrix)
        np.testing.assert_allclose(h5_matrix, df_matrix)

    def test_downsample_dispatches_h5array_to_its_own_method(self):
        values = np.random.default_rng(10).random((10, 3))
        arr = H5Array.create(values.shape)
        arr.write_batch(0, values.shape[0], values)

        expected = arr.downsample(3, how="mean")
        result = utils.downsample(arr, 3, how="mean")
        np.testing.assert_allclose(result, expected)

    @pytest.mark.parametrize("kind", ["h5array", "ndarray", "dataframe"])
    @pytest.mark.parametrize(
        ("how", "expected"),
        [
            ("mean", np.float64),
            ("sum", np.int64),
            ("min", np.int8),
            ("max", np.int8),
            ("stride", np.int8),
        ],
    )
    def test_downsample_integer_input_dtype(self, kind, how, expected):
        values = np.arange(20).reshape(10, 2).astype(np.int8)
        if kind == "h5array":
            data = H5Array.create(values.shape, dtype=np.int8)
            data.write_batch(0, 10, values)
        elif kind == "dataframe":
            data = pd.DataFrame(values)
        else:
            data = values
        assert utils.downsample(data, 3, how=how).dtype == expected

    @pytest.mark.parametrize("how", ["mean", "sum", "min", "max"])
    def test_downsample_ndarray_batch_size_does_not_change_result(self, how):
        values = np.random.default_rng(13).random((23, 3))
        values[values < 0.2] = np.nan
        small = utils.downsample(values, 4, how=how, batch_size=1)
        large = utils.downsample(values, 4, how=how, batch_size=1000)
        np.testing.assert_allclose(small, large)

    @pytest.mark.parametrize("kind", ["h5array", "ndarray"])
    @pytest.mark.parametrize(
        ("max_rows", "batch_size", "match"),
        [
            (0, 20000, "max_rows must be positive, got 0"),
            (-1, 20000, "max_rows must be positive, got -1"),
            (3, 0, "batch_size must be positive, got 0"),
            (3, -5, "batch_size must be positive, got -5"),
        ],
    )
    def test_downsample_nonpositive_args_raise(
        self, kind, max_rows, batch_size, match
    ):
        values = np.random.default_rng(14).random((10, 2))
        data = _filled_h5array(values) if kind == "h5array" else values
        with pytest.raises(ValueError, match=match):
            utils.downsample(data, max_rows, batch_size=batch_size)

    def test_downsample_noop_when_nrow_within_max_rows(self):
        values = np.random.default_rng(11).random((5, 2))
        np.testing.assert_array_equal(utils.downsample(values, 10), values)

    @pytest.mark.parametrize("kind", ["h5array", "dataframe", "ndarray"])
    def test_downsample_invalid_how_raises(self, kind):
        values = np.random.default_rng(12).random((5, 3))
        data = {
            "h5array": lambda: _filled_h5array(values),
            "dataframe": lambda: pd.DataFrame(values),
            "ndarray": lambda: values,
        }[kind]()
        with pytest.raises(ValueError):
            utils.downsample(data, 2, how="bogus")
