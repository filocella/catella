# test_plotting.py

from itertools import pairwise

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from catella._plotting import (
    _BP_UNITS,
    _MCS_UNITS,
    _axvlines,
    _draw_vlines,
    _panel_grid,
    _ShiftedLocator,
    _stored_link_mat,
    _unit_axis,
    _UnitFormatter,
    _vline_array,
    _vline_positions,
)


def _labels(locs, start=0, units=_BP_UNITS):
    fmt = _UnitFormatter(units, start)
    fmt.set_locs(np.asarray(locs, dtype=float))
    return [fmt(x) for x in locs]


class TestStoredLinkMat:
    def test_reads_each_region(self):
        analysis = {
            "a": {"lm": np.zeros((1, 4))},
            "b": {"lm": np.ones((2, 4))},
            "c": {"lm": np.full((3, 4), 2.0)},
        }
        out = _stored_link_mat(analysis, "lm", ["b", "a"])
        assert list(out) == ["b", "a"]
        assert out["a"] is analysis["a"]["lm"]
        assert out["b"] is analysis["b"]["lm"]

    def test_missing_key_raises(self):
        analysis = {"a": {"lm": np.zeros((1, 4))}, "b": {}}
        with pytest.raises(ValueError, match="no linkage 'lm'.*'b'"):
            _stored_link_mat(analysis, "lm", ["a", "b"])

    def test_missing_region_raises(self):
        with pytest.raises(ValueError, match="region 'a'"):
            _stored_link_mat({}, "lm", ["a"])


class TestTimeUnits:
    def test_thousands_of_mcs(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 20000)
        _unit_axis(ax.xaxis, _MCS_UNITS, label="Time [{unit}]")
        fig.canvas.draw()
        assert ax.get_xlabel() == "Time [$10^3$ MCS]"
        plt.close(fig)

    def test_labels(self):
        assert _labels([0, 5000, 10000], units=_MCS_UNITS) == [
            "0",
            "5",
            "10",
        ]
        assert _labels([0, 50, 100], units=_MCS_UNITS) == ["0", "50", "100"]


class TestUnitFormatter:
    @pytest.mark.parametrize(
        ("locs", "start", "expected"),
        [
            ([0, 2000, 4000], 3170000, ["3,170", "3,172", "3,174"]),
            ([0, 500, 1000], 3170000, ["3,170.0", "3,170.5", "3,171.0"]),
            ([0, 250, 500], 3170000, ["3,170,000", "3,170,250", "3,170,500"]),
            ([50, 100], 3170000, ["3,170,050", "3,170,100"]),
            ([0, 500000, 1000000], 0, ["0.0", "0.5", "1.0"]),
            ([0, 4, 8], 0, ["0", "4", "8"]),
            ([0, 0.5, 1], 0, ["0.0", "0.5", "1.0"]),
            ([1000], 0, ["1"]),
        ],
    )
    def test_largest_unit_with_one_decimal(self, locs, start, expected):
        assert _labels(locs, start) == expected

    def test_label_unit_set_when_drawn(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 10000)
        _unit_axis(ax.xaxis, _BP_UNITS, label="Position [{unit}]")
        assert ax.get_xlabel() == "Position [bp]"
        fig.canvas.draw()
        assert ax.get_xlabel() == "Position [kb]"
        plt.close(fig)

    def test_label_unit_kept_for_short_range(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 30)
        _unit_axis(ax.xaxis, _BP_UNITS, label="Position [{unit}]")
        fig.canvas.draw()
        assert ax.get_xlabel() == "Position [bp]"
        plt.close(fig)

    def test_no_scientific_notation(self):
        fig, ax = plt.subplots()
        ax.set_xlim(0, 300)
        _unit_axis(ax.xaxis, _BP_UNITS, start=30000000)
        fig.canvas.draw()
        texts = [t.get_text() for t in ax.get_xticklabels() if t.get_text()]
        assert texts
        assert all("e" not in t for t in texts)
        plt.close(fig)


class TestShiftedLocator:
    def test_ticks_round_in_shifted_values(self):
        start = 3171234
        ticks = _ShiftedLocator(start).tick_values(0, 10000)
        assert np.allclose(np.mod(ticks + start, 500), 0)

    def test_no_start_matches_plain_ticks(self):
        ticks = _ShiftedLocator().tick_values(0, 100)
        assert np.allclose(np.mod(ticks, 5), 0)

    @pytest.mark.parametrize("vmax", [3, 20, 25])
    def test_whole_number_ticks(self, vmax):
        ticks = _ShiftedLocator(1000000).tick_values(0, vmax)
        assert np.allclose(ticks, np.round(ticks))


def _drawn_ticks(width=6.4, start=0, vmax=10000, axis="x"):
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(width, 4.8))
        if axis == "x":
            ax.set_xlim(0, vmax)
            _unit_axis(ax.xaxis, _BP_UNITS, start=start, label="[{unit}]")
            ticklabels = ax.get_xticklabels
        else:
            ax.set_ylim(0, vmax)
            _unit_axis(ax.yaxis, _BP_UNITS, start=start, label="[{unit}]")
            ticklabels = ax.get_yticklabels
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        shown = [t for t in ticklabels() if t.get_text()]
        texts = [t.get_text() for t in shown]
        boxes = [t.get_window_extent(renderer) for t in shown]
    plt.close(fig)
    return texts, boxes


class TestTickSpacing:
    def test_genomic_labels_spaced_by_width(self):
        texts, boxes = _drawn_ticks(start=3170000)
        assert texts == ["3,170", "3,175", "3,180"]
        gaps = [b.x0 - a.x1 for a, b in pairwise(boxes)]
        assert min(gaps) >= max(b.width for b in boxes)

    def test_short_labels_keep_default_ticks(self):
        texts, _ = _drawn_ticks()
        assert texts == ["0", "2", "4", "6", "8", "10"]

    def test_narrower_axis_fewer_ticks(self):
        wide, _ = _drawn_ticks(width=12, start=3170000)
        narrow, _ = _drawn_ticks(width=3, start=3170000)
        assert len(narrow) < len(wide)
        assert len(narrow) >= 2

    def test_y_axis_not_thinned(self):
        texts, _ = _drawn_ticks(start=3170000, axis="y")
        assert len(texts) > 3


class TestPanelGridSize:
    @pytest.mark.parametrize(
        ("nregion", "factor"), [(1, 1.5), (2, 4 / 3), (3, 7 / 6), (4, 1.0)]
    )
    def test_default_width_tapers(self, nregion, factor):
        w, h = plt.rcParams["figure.figsize"]
        fig, _ = _panel_grid(nregion, [20, 1], dendrogram=False)
        width, height = fig.get_size_inches()
        assert width == pytest.approx(w * factor * nregion)
        assert height == pytest.approx(h)
        plt.close(fig)

    def test_more_rows_keep_four_column_width(self):
        w, h = plt.rcParams["figure.figsize"]
        fig, _ = _panel_grid(6, [20, 1], dendrogram=False)
        assert tuple(fig.get_size_inches()) == pytest.approx((4 * w, 2 * h))
        plt.close(fig)

    def test_scale_w_multiplies_width(self):
        w, _ = plt.rcParams["figure.figsize"]
        fig, _ = _panel_grid(1, [20, 1], dendrogram=False, scale_w=1.2)
        assert fig.get_size_inches()[0] == pytest.approx(w * 1.5 * 1.2)
        plt.close(fig)

    def test_figsize_overrides_default(self):
        fig, _ = _panel_grid(
            1, [20, 1], dendrogram=False, figsize=(7, 3)
        )
        assert tuple(fig.get_size_inches()) == pytest.approx((7, 3))
        plt.close(fig)


def _dashed_x(ax):
    return sorted(
        float(line.get_xdata()[0])
        for line in ax.get_lines()
        if line.get_linestyle() == "--"
    )


class TestAxvlines:
    def test_draws_dashed_line_at_each_x(self):
        fig, ax = plt.subplots()
        _axvlines(ax, [0.2, 0.5])
        assert _dashed_x(ax) == [0.2, 0.5]
        plt.close(fig)

    def test_empty_draws_nothing(self):
        fig, ax = plt.subplots()
        _axvlines(ax, [])
        assert ax.get_lines() == []
        plt.close(fig)


class TestVlineArray:
    def test_number_becomes_one_element(self):
        np.testing.assert_array_equal(_vline_array(3), [3.0])

    def test_sequence_as_float(self):
        xs = _vline_array([1, 2.5])
        assert xs.dtype == float
        np.testing.assert_array_equal(xs, [1.0, 2.5])

    @pytest.mark.parametrize(
        "bad", [[np.nan], [np.inf], "abc", [[1, 2]], [None]]
    )
    def test_invalid_raises(self, bad):
        with pytest.raises(ValueError, match="finite numbers"):
            _vline_array(bad)


class TestVlinePositions:
    def test_none_gives_empty_per_panel(self):
        out = _vline_positions(None, ["a", "b"])
        assert [len(x) for x in out] == [0, 0]

    def test_sequence_applies_to_every_panel(self):
        out = _vline_positions([1, 2], ["a", "b"])
        for xs in out:
            np.testing.assert_array_equal(xs, [1.0, 2.0])

    def test_sequence_with_data_panel(self):
        out = _vline_positions([4], [None])
        np.testing.assert_array_equal(out[0], [4.0])

    def test_dict_per_region_missing_gets_none(self):
        out = _vline_positions({"b": [5], "zzz": [1]}, ["a", "b"])
        assert len(out[0]) == 0
        np.testing.assert_array_equal(out[1], [5.0])

    def test_dict_without_regions_raises(self):
        with pytest.raises(ValueError, match="requires an experiment"):
            _vline_positions({"a": [1]}, [None])

    def test_dict_invalid_value_raises(self):
        with pytest.raises(ValueError, match="vlines\\['a'\\]"):
            _vline_positions({"a": [np.nan]}, ["a"])


class TestDrawVlines:
    def _panel(self):
        fig, (panel,) = _panel_grid(
            1, [20, 1], dendrogram=False, extra_rows=("mean",)
        )
        return fig, panel

    def test_zero_based_on_every_row_axis(self):
        fig, panel = self._panel()
        _draw_vlines(panel, np.array([2.0, 7.5]), 10)
        assert _dashed_x(panel["hm_ax"]) == [2.0, 7.5]
        assert _dashed_x(panel["mean_ax"]) == [2.0, 7.5]
        plt.close(fig)

    def test_genomic_shifted_by_start(self):
        fig, panel = self._panel()
        _draw_vlines(panel, np.array([105.0]), 10, start=("chr1", 100))
        assert _dashed_x(panel["hm_ax"]) == [5.0]
        plt.close(fig)

    def test_edges_are_inside(self):
        fig, panel = self._panel()
        _draw_vlines(panel, np.array([0.0, 10.0]), 10)
        assert _dashed_x(panel["hm_ax"]) == [0.0, 10.0]
        plt.close(fig)

    def test_outside_skipped_with_warning(self):
        fig, panel = self._panel()
        with pytest.warns(UserWarning, match="region 'r1'.*12"):
            _draw_vlines(
                panel, np.array([-1.0, 3.0, 12.0]), 10, region="r1"
            )
        assert _dashed_x(panel["hm_ax"]) == [3.0]
        plt.close(fig)

    def test_genomic_outside_warning_names_genomic(self):
        fig, panel = self._panel()
        with pytest.warns(UserWarning, match="genomic"):
            _draw_vlines(panel, np.array([5.0]), 10, start=("chr1", 100))
        assert _dashed_x(panel["hm_ax"]) == []
        plt.close(fig)
