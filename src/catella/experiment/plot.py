# plot.py

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from matplotlib.colors import Normalize
from scipy.special import logit

from catella import utils
from catella._plotting import (
    _VLINE_STYLE,
    _axvlines,
    _check_figsize,
    _colorbar,
    _draw_vlines,
    _figsize,
    _finish,
    _kept_ids,
    _leaf_order,
    _left_ylabels,
    _panel_grid,
    _position_xaxis,
    _region_starts,
    _resolve_dendro,
    _share_xlim,
    _stored_link_mat,
    _vline_positions,
    _warn_if_large,
)
from catella._regions import _per_region, _region_list
from catella._warnings import _warn
from catella.experiment._filter import (
    _check_nmad,
    _check_source_rows,
    _check_which,
    _mad_range,
    _parse_bound,
    _pct_cut,
)

# Position of each plot_qc_ecdf split_by field in a mol_qc key.
_ECDF_FIELDS = {"region": 0, "source": 1, "channel": 2}

# x-axis label of plot_qc_ecdf per mol_qc metric.
_ECDF_XLABELS = {
    "dropout": "Dropout rate",
    "mean_score": "Mean methylation score",
}


def _split_qc_vlines(vlines):
    """
    Split `plot_qc_ecdf` `vlines` into fixed lines and per-curve lines.

    Returns
    -------
    fixed : float, sequence of float, dict or None
        Metric values for `_vline_positions`.
    mad : bool
        Whether `vlines` is "mad".
    pcts : list of float
        Percentiles ("q%") to mark on each curve.

    Raises
    ------
    ValueError
        If a str is neither "mad" nor "q%" with q in [0, 100] (so also
        "mad" inside a sequence).
    """
    if isinstance(vlines, str):
        if vlines == "mad":
            return None, True, []
        items = [vlines]
    elif isinstance(vlines, (list, tuple)) and any(
        v is None or isinstance(v, str) for v in vlines
    ):
        items = vlines
    else:
        return vlines, False, []
    fixed, pcts = [], []
    for v in items:
        if isinstance(v, str):
            bound = _parse_bound(v)
            if bound is None:
                raise ValueError(
                    'vlines must be numbers, "q%", a dict or "mad", got '
                    f"{vlines!r}"
                )
            pcts.append(float(bound))
        elif v is not None:
            fixed.append(v)
    return fixed or None, False, pcts


def _close_raw(sources):
    """Close the `to_dense` results among the panel sources."""
    for source in sources:
        if source["raw"]:
            source["data"].close()


def _coord_starts(coords, exp, regions):
    """
    Per plotted region, its `(ref_chrom, ref_start)` from `coords`.

    Parameters
    ----------
    coords : bool, pd.DataFrame, or None
        As in `MethPlot.plot_meth_prob`.
    exp : MethPrintExperiment or None
        The plotted experiment.
    regions : str, iterable of str, or None
        The plotted regions.

    Returns
    -------
    list of (str, int) or None
        In the order of `regions`; None if `coords` is None or False.

    Raises
    ------
    ValueError
        If `coords` is given without `exp` and `regions`, or as in
        `_region_starts`.
    """
    if coords is None or coords is False:
        return None
    if exp is None or regions is None:
        raise ValueError("coords requires an experiment and 'regions'")
    regions = _region_list(regions)
    table = exp.region_coords if coords is True else pd.DataFrame(coords)
    nbp = exp.region_coords["nbp"]
    starts = _region_starts(table, {r: int(nbp[r]) for r in regions})
    return [starts[r] for r in regions]


@dataclass(slots=True, kw_only=True)
class MethPlot:
    """
    A utility class for generating methylation heatmaps from
    experimental data.

    This class manages global matplotlib settings and provides methods
    to visualize dense or raw-derived methylation signal matrices
    without requiring the full array to be materialized in memory.
    """

    # Global plot settings
    linewidth: int = 1.0
    """The border and axis line thickness for all plots."""

    fontsize: float = 14
    """The base font size for labels, ticks, and titles."""

    cmap: str = "OrRd"
    """The Matplotlib colormap name used for heatmaps."""

    nan_color: str = "lightgray"
    """The color used to render NaN cells in heatmaps."""

    _rc: dict = field(init=None)

    def __post_init__(self):
        """Initializes the runtime configuration dictionary for
        matplotlib styling."""
        self._rc = {
            "font.size": self.fontsize,
            "axes.linewidth": self.linewidth,
            "axes.axisbelow": False,
            "axes.unicode_minus": False,
        }

    def _apply_style(func):
        """Decorator to apply the class-defined matplotlib RC context to
        a method."""

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with plt.rc_context(rc=self._rc):
                return func(self, *args, **kwargs)

        return wrapper

    @_apply_style
    def plot_meth_prob(
        self,
        data=None,
        *,
        exp=None,
        regions: str | Iterable[str] | None = None,
        data_name: str | None = None,
        which: str | None = None,
        mols=None,
        subset: str | None = None,
        max_rows: int | None = None,
        downsample_how: str = "mean",
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: str | None = None,
        cbar_label: str = "Methylation prob.",
        out_file: str | Path | None = None,
        link_mat: np.ndarray | dict | str | None = None,
        dendro: bool | None = None,
        sharex: bool = False,
        coords: bool | pd.DataFrame | None = None,
        vlines: float | Sequence[float] | dict | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot a methylation heatmap of one matrix, or of one or more
        regions of an experiment.

        Plots at full resolution -- for large data, pass `max_rows` to
        downsample first, or downsample it yourself (`utils.downsample`,
        works uniformly for `H5Array`, `pd.DataFrame`, or `np.ndarray`)
        and pass the reduced result. Several regions get one panel
        each, laid out side by side (at most 4 per row) in one figure,
        aligned and sharing one colorbar on a common color scale.

        Parameters
        ----------
        data : H5Array, pd.DataFrame, or np.ndarray, optional
            Dense signal matrix to plot (rows=molecules, columns=bp
            position), e.g. `exp.analysis[region]["meth_prob"]` or the
            result of `MethPrintExperiment.to_dense()`. Required unless
            `exp` and `regions` are given instead.
        exp : MethPrintExperiment, optional
            Experiment to read from, together with `regions`. Not
            combined with `data`.
        regions : str or iterable of str, optional
            Region(s) to plot from `exp`, one panel each, in
            reading order.
        data_name : str, optional
            Key of a dense array to plot per region, read from
            `exp.analysis[region][data_name]` (e.g., "meth_prob"). If
            None, the raw table of `which` is plotted, via
            `exp.to_dense(region, which=which, mols=mols)`.
        which : {"test", "unmeth", "meth"}, optional
            Source of the molecules: the raw table to plot, or, with
            `data_name`, the source whose molecules its rows are (e.g.
            "unmeth" for "unmeth_smoothed"). None means "test".
        mols : int, sequence of int, or dict, optional
            Molecule index/indices to include; only without
            `data_name`. See `MethPrintExperiment.to_dense`. With
            several regions, a dict keyed by region (regions not in it
            show all molecules).
        subset : str, optional
            Name of a subset (see `MethPrintExperiment.subsets`) of
            `which`; molecules it drops are left out of the panels,
            after any `link_mat` ordering. With `data_name`, the array
            must have one row per `which` molecule (and is loaded
            whole). Checked on every region before plotting; a region
            whose subset keeps no molecule is skipped with a warning.
        max_rows : int, optional
            If given, each panel is downsampled to at most this many
            rows (via `utils.downsample`) before plotting, and before
            the size check (see Warns).
        downsample_how : {"mean", "sum", "min", "max", "stride"},
            default "mean"
            How to collapse rows when `max_rows` is given. See
            `utils.downsample`.
        vmin : float, optional
            Lower bound for the color scale. If None, inferred from the
            data (over all panels).
        vmax : float, optional
            Upper bound for the color scale. If None, inferred from the
            data (over all panels).
        cmap : str, optional
            Matplotlib colormap name to use for this plot. If None,
            `self.cmap` is used.
        cbar_label : str, default "Methylation prob."
            Label drawn next to the colorbar.
        out_file : str or pathlib.Path, optional
            Path to save the generated figure. Directories are created
            if they do not exist.
        link_mat : np.ndarray, pd.DataFrame, dict, or str, optional
            Linkage matrix of these molecules (as returned or stored by
            `MethPrintAnalysis.sort_by_linkage`). If given, the rows are
            put in its leaf order before `max_rows` downsampling, and its
            dendrogram is drawn alongside. Cannot be combined with
            `mols`. With `data` or `data_name`, the whole array is
            loaded to reorder it. With several regions, a dict keyed by
            region, e.g. the result of `sort_by_linkage` (regions not in
            it are not sorted; extra keys are ignored). A str is the key
            the linkage of each region is stored under in
            `exp.analysis`; it requires `exp` and `regions`.
        dendro : bool, optional
            Whether to draw the dendrogram of `link_mat`. If False, the
            rows are still put in its leaf order. None (default) draws
            it unless `subset` is given.
        sharex : bool, default False
            If True, all panels span the widest region, so they
            share one bp scale. If False, each panel spans its own.
        coords : bool or pd.DataFrame, optional
            Label positions in genomic coordinates: True uses
            `exp.region_coords`; a table like it (e.g., of another
            experiment with the same regions) is used as given. None or
            False labels 0-based region positions.
        vlines : float, sequence of float, or dict, optional
            Positions to mark with dashed vertical lines: genomic if
            `coords` is given, else 0-based. A dict keyed by region
            gives each panel its own. Lines outside a panel are skipped
            with a warning.
        figsize : (float, float), optional
            Size of the whole figure (width, height) in inches. If None,
            each panel gets matplotlib's `figure.figsize`, 1.5 times
            as wide for one panel per row (tapering to 1 for 4).
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None (so that Jupyter
            does not display it twice).

        Raises
        ------
        ValueError
            If `coords` is given without `exp` and `regions`, if a
            plotted region is not in it, if its `nbp` differs from the
            region's, or if the region has no genomic coordinates or is
            folded (`wrap`). If neither `data` nor `exp` and `regions`
            are given, if `data` is combined with any of `exp`/
            `regions`/`data_name`/`which`/`mols`/`subset`, if `which`
            is not a source name, if `mols` is combined with
            `data_name`, if `regions` is empty, if `mols` or `link_mat`
            is not a dict with several regions, if `link_mat` is
            combined with `mols` or does not match the number of
            molecules, if a str `link_mat` is given with `data` or no
            linkage is stored under it for a region, if `figsize` is
            not two positive numbers, if `dendro` is True with `subset`
            and `link_mat`, if `subset` is given with a `data_name` array
            not of one row per `which` molecule, if `subset` leaves no
            molecule of `mols`, or if `vlines` is invalid.
        KeyError
            If `subset` is not found for some region.

        Warns
        -----
        UserWarning
            If rendering is estimated to need more than 1 GB of memory
            (about 80 bytes per row and base pair, over all panels).
            Pass `max_rows`, or downsample first (`utils.downsample`),
            to avoid it. Also if more than 10 regions are plotted, or if
            `vlines` fall outside their panel.

        Notes
        -----
        Positions are labeled in bp, kb or Mb, whichever is the largest
        unit whose tick labels need at most one decimal.
        """
        _check_figsize(figsize)
        dendro = _resolve_dendro(dendro, subset, link_mat)
        starts = _coord_starts(coords, exp, regions)
        sources = self._meth_sources(
            data,
            exp=exp,
            regions=regions,
            data_name=data_name,
            which=which,
            mols=mols,
            subset=subset,
            link_mat=link_mat,
        )
        if starts is not None:
            by_region = dict(zip(_region_list(regions), starts))
            starts = [by_region[s["region"]] for s in sources]
        try:
            return self._plot_panels(
                sources,
                max_rows=max_rows,
                downsample_how=downsample_how,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                cbar_label=cbar_label,
                sharex=sharex,
                starts=starts,
                vlines=vlines,
                figsize=figsize,
                dendro=dendro,
                show=show,
                out_file=out_file,
            )
        finally:
            _close_raw(sources)

    def _meth_sources(
        self,
        data,
        *,
        exp,
        regions,
        data_name,
        which,
        mols,
        subset,
        link_mat,
    ):
        """
        Check the inputs of `plot_meth_prob`/`plot_meth_energy` and read
        the matrix of each panel, in the leaf order of its `link_mat`.

        Returns
        -------
        list of dict
            Per panel: "region" (None for `data`), "title" (the region
            with several regions, else None), "data", "link_mat" (float
            array or None), and "raw" (True if "data" is a `to_dense`
            result to close). Regions skipped by `subset` (see
            `MethPrintExperiment._subset_regions`) get no panel.
        """
        if data is not None:
            given = (exp, regions, data_name, which, mols, subset)
            if any(v is not None for v in given):
                raise ValueError(
                    "an array cannot be combined with an experiment or "
                    "'regions'/'data_name'/'which'/'mols'/'subset'"
                )
            if isinstance(link_mat, str):
                raise ValueError(
                    "a str 'link_mat' requires an experiment and 'regions'"
                )
            if link_mat is not None:
                link_mat, order = _leaf_order(link_mat, data.shape[0])
                data = np.asarray(data)[order]
            return [
                {"region": None, "title": None, "data": data,
                 "link_mat": link_mat, "raw": False}
            ]
        if exp is None or regions is None:
            raise ValueError(
                "provide an array, or an experiment and 'regions'"
            )
        if data_name is not None and mols is not None:
            raise ValueError("'mols' cannot be combined with 'data_name'")
        which = "test" if which is None else _check_which(which)
        raw = data_name is None
        regions = _region_list(regions)
        shown = exp._subset_regions(regions, subset, which=which)
        mols = _per_region(mols, regions, "mols")
        if isinstance(link_mat, str):
            link_mat = _stored_link_mat(exp.analysis, link_mat, shown)
        link_mat = _per_region(link_mat, regions, "link_mat")
        sources = []
        try:
            for region in shown:
                link, sel = link_mat[region], mols[region]
                if raw:
                    source = exp.raw[region].sources.get(which)
                    nmol = 0 if source is None else source.nmol
                    if link is not None:
                        link, sel = _leaf_order(link, nmol, sel)
                    if subset is not None and source is not None:
                        keep = exp.is_kept(region, which=which, subset=subset)
                        sel = _kept_ids(keep, sel, region, subset)
                    matrix = exp.to_dense(region, which=which, mols=sel)
                else:
                    matrix = exp.analysis[region][data_name]
                    order = None
                    if link is not None:
                        link, order = _leaf_order(link, matrix.shape[0])
                    if subset is not None:
                        _check_source_rows(
                            exp, region, data_name, matrix, which
                        )
                        keep = exp.is_kept(region, which=which, subset=subset)
                        order = _kept_ids(keep, order, region, subset)
                    if order is not None:
                        matrix = np.asarray(matrix)[order]
                sources.append(
                    {
                        "region": region,
                        "title": region if len(regions) > 1 else None,
                        "data": matrix,
                        "link_mat": link,
                        "raw": raw,
                    }
                )
        except BaseException:
            _close_raw(sources)
            raise
        return sources

    def _plot_panels(
        self,
        sources,
        *,
        max_rows,
        downsample_how,
        vmin,
        vmax,
        cmap,
        cbar_label,
        sharex,
        show,
        out_file,
        starts=None,
        vlines=None,
        figsize=None,
        dendro=True,
    ):
        """
        Downsample, draw and lay out the panels from `_meth_sources`,
        with one colorbar on a common color scale; `starts` gives each
        panel's `(ref_chrom, ref_start)` (from `_coord_starts`), or is
        None for 0-based positions; `vlines` is as in `plot_meth_prob`;
        `figsize` is the whole figure's size; `dendro` is whether to draw
        the dendrograms of sorted panels.
        """
        if starts is None:
            starts = [None] * len(sources)
        lines = _vline_positions(vlines, [s["region"] for s in sources])
        matrices = []
        for source in sources:
            matrix = source["data"]
            if max_rows is not None:
                matrix = utils.downsample(matrix, max_rows, how=downsample_how)
            matrices.append(matrix)
        _warn_if_large(
            sum(m.shape[0] for m in matrices),
            max(m.shape[1] for m in matrices),
            "consider passing 'max_rows', or downsampling first "
            "(utils.downsample)",
        )
        matrices = [np.asarray(m) for m in matrices]
        if len(matrices) > 1 and (vmin is None or vmax is None):
            finite = np.concatenate(
                [m[np.isfinite(m)].ravel() for m in matrices]
            )
            if finite.size > 0:
                vmin = finite.min() if vmin is None else vmin
                vmax = finite.max() if vmax is None else vmax

        show_dendro = dendro and any(
            s["link_mat"] is not None for s in sources
        )
        fig, panels = _panel_grid(
            len(sources),
            [5, 1, 0.125] if show_dendro else [40, 1],
            dendrogram=show_dendro,
            figsize=figsize,
        )
        for source, matrix, panel, start, xs in zip(
            sources, matrices, panels, starts, lines
        ):
            im = self._draw_meth(
                panel,
                matrix,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                link_mat=source["link_mat"],
                start=start,
            )
            _draw_vlines(
                panel, xs, matrix.shape[1], start=start,
                region=source["region"],
            )
            if source["title"] is not None:
                panel["hm_ax"].set_title(source["title"], pad=12)
        _colorbar(fig, panels, im, cbar_label)
        _left_ylabels(panels)
        if sharex:
            _share_xlim(panels, max(m.shape[1] for m in matrices))
        return _finish(fig, show, out_file)

    def _draw_meth(
        self, panel, matrix, *, vmin, vmax, cmap, link_mat, start=None
    ):
        """
        Draw a methylation heatmap into the axes of `panel` (from
        `_panel_grid`), with a dendrogram if `link_mat` is given (rows
        already in its leaf order) and `panel` has a dendrogram column;
        `start` is `(ref_chrom, ref_start)`
        for genomic position labels, or None.

        Returns
        -------
        matplotlib.image.AxesImage
            The heatmap, for the colorbar drawn by the caller.
        """
        hm_ax = panel["hm_ax"]
        nrow, ncol = matrix.shape
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap_obj = plt.get_cmap(cmap if cmap is not None else self.cmap)
        cmap_obj = cmap_obj.with_extremes(bad=self.nan_color)

        im = hm_ax.imshow(
            matrix,
            cmap=cmap_obj,
            norm=norm,
            aspect="auto",
            origin="lower",
            interpolation="none",
            extent=[0, ncol, 0, nrow],
        )
        if start is None:
            _position_xaxis(panel, hm_ax)
        else:
            _position_xaxis(panel, hm_ax, start=start[1], chrom=start[0])
        sorted_rows = link_mat is not None
        hm_ax.set_ylabel(
            "Row (leaf order)" if sorted_rows else "Molecule index"
        )

        dend_ax = panel["dend_ax"]
        if sorted_rows and dend_ax is not None:
            sch.dendrogram(
                link_mat,
                orientation="right",
                ax=dend_ax,
                no_labels=True,
                link_color_func=lambda x: "black",
            )
        if dend_ax is not None:
            dend_ax.axis("off")
        return im

    @_apply_style
    def plot_meth_energy(
        self,
        data=None,
        *,
        exp=None,
        regions: str | Iterable[str] | None = None,
        data_name: str | None = None,
        which: str | None = None,
        subset: str | None = None,
        emax: float | None = None,
        max_rows: int | None = None,
        downsample_how: str = "mean",
        vmin: float | None = None,
        vmax: float | None = None,
        cmap: str | None = None,
        cbar_label: str = r"Energy [$k_BT$]",
        out_file: str | Path | None = None,
        link_mat: np.ndarray | dict | str | None = None,
        dendro: bool | None = None,
        sharex: bool = False,
        coords: bool | pd.DataFrame | None = None,
        vlines: float | Sequence[float] | dict | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot a methylation heatmap on an energy scale.

        Like `plot_meth_prob`, but showing `logit(data)` instead of the
        raw probability, the same quantity `catella.simulation.engine`
        treats as physical energy, on a color scale centered at zero
        (common to all panels).

        Parameters
        ----------
        data : H5Array, pd.DataFrame, or np.ndarray, optional
            Dense probability matrix in [0, 1], e.g.
            `exp.analysis[region]["meth_prob"]`. Required unless `exp`,
            `regions`, and `data_name` are given instead.
        exp : MethPrintExperiment, optional
            Experiment to read `data_name` from. Not combined with
            `data`.
        regions : str or iterable of str, optional
            Region(s) to plot from `exp`, one panel each.
        data_name : str, optional
            Key of the probability array per region, read from
            `exp.analysis[region][data_name]`.
        which : {"test", "unmeth", "meth"}, optional
            Source whose molecules the rows of `data_name` are. None
            means "test". See `plot_meth_prob`.
        subset : str, optional
            Name of a subset of `which`; molecules it drops are left
            out. See `plot_meth_prob`.
        emax : float, optional
            If given, clamp energy to [-emax, emax] (matching
            `SimSettings.emax`'s clamping in `NucPosMCMC.setEnergy`)
            and use it as the default `vmin`/`vmax`. If None, energy
            is unclamped and the default color-scale range is
            inferred from the finite values in `data`.
        max_rows : int, optional
            If given, downsample to at most this many rows (via
            `utils.downsample`) before plotting.
        downsample_how : {"mean", "sum", "min", "max", "stride"},
            default "mean"
            How to collapse rows when `max_rows` is given.
        vmin : float, optional
            Combined with `vmax` into a symmetric half-range so the
            colormap stays centered at zero.
        vmax : float, optional
            See `vmin`.
        cmap : str, optional
            Matplotlib colormap name. Defaults to "RdBu_r".
        cbar_label : str, default "Energy [$k_BT$]"
            Label drawn next to the colorbar.
        out_file : str or pathlib.Path, optional
            Path to save the generated figure.
        link_mat : np.ndarray, pd.DataFrame, dict, or str, optional
            Linkage matrix of these molecules; the rows are put in its
            leaf order and its dendrogram is drawn alongside. With
            several regions, a dict keyed by region; a str is the key it
            is stored under in `exp.analysis`. See `plot_meth_prob`.
        dendro : bool, optional
            Whether to draw the dendrogram of `link_mat`; None (default)
            draws it unless `subset` is given. See `plot_meth_prob`.
        sharex : bool, default False
            If True, all panels span the widest region.
        coords : bool or pd.DataFrame, optional
            Genomic position labels; see `plot_meth_prob`.
        vlines : float, sequence of float, or dict, optional
            Dashed vertical lines; see `plot_meth_prob`.
        figsize : (float, float), optional
            Size of the whole figure in inches; see `plot_meth_prob`.
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None.

        Raises
        ------
        ValueError
            If neither `data` nor `exp`, `regions`, and `data_name` are
            given, if `data` is combined with any of them, or for an
            invalid `regions`, `which`, `link_mat`, `coords`, `vlines`,
            `figsize`, `dendro` or `subset` (see `plot_meth_prob`).
        KeyError
            If `subset` is not found for some region.
        """
        if data is None and exp is not None and data_name is None:
            raise ValueError(
                "value=\"energy\" with an experiment requires 'data_name'"
            )
        _check_figsize(figsize)
        dendro = _resolve_dendro(dendro, subset, link_mat)
        starts = _coord_starts(coords, exp, regions)
        sources = self._meth_sources(
            data,
            exp=exp,
            regions=regions,
            data_name=data_name,
            which=which,
            mols=None,
            subset=subset,
            link_mat=link_mat,
        )
        if starts is not None:
            by_region = dict(zip(_region_list(regions), starts))
            starts = [by_region[s["region"]] for s in sources]
        for source in sources:
            energy = logit(np.asarray(source["data"]))
            if emax is not None:
                energy = np.clip(energy, -emax, emax)
            source["data"] = energy

        if vmin is not None or vmax is not None:
            halfrange = max(abs(v) for v in (vmin, vmax) if v is not None)
        elif emax is not None:
            halfrange = emax
        else:
            finite = np.concatenate(
                [s["data"][np.isfinite(s["data"])] for s in sources]
            )
            halfrange = np.nanmax(np.abs(finite)) if finite.size > 0 else None

        if halfrange is not None:
            vmin, vmax = -halfrange, halfrange

        return self._plot_panels(
            sources,
            max_rows=max_rows,
            downsample_how=downsample_how,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap if cmap is not None else "RdBu_r",
            cbar_label=cbar_label,
            sharex=sharex,
            starts=starts,
            vlines=vlines,
            figsize=figsize,
            dendro=dendro,
            show=show,
            out_file=out_file,
        )

    @_apply_style
    def plot_qc_ecdf(
        self,
        values,
        regions,
        *,
        metric: str = "dropout",
        which: str | None = None,
        pooled: bool = True,
        split_by: str | None = None,
        sharex: bool = True,
        vlines: float | Sequence[float] | dict | str | None = None,
        nmad: float = 2.0,
        out_file: str | Path | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot the empirical CDF of a per-molecule QC metric per group.

        For each matching `(region, source, channel)` group, at
        threshold `t` the plotted value is `100 * mean(value <= t)`
        over that group's molecules, leaving out NaN values. The
        legend shows only the key fields that differ between lines
        (other than `split_by`); fields shared by all lines go in the
        title.

        Parameters
        ----------
        values : dict of (str, str, str) to np.ndarray
            Output of `MethPrintExperiment.mol_qc`.
        regions : str or list of str
            Region(s) to plot.
        metric : {"dropout", "mean_score"}, default "dropout"
            The `mol_qc` metric in `values`; sets the x-axis label.
        which : {"test", "meth", "unmeth"}, optional
            Restrict the plot to this source. None plots every
            source present.
        pooled : bool, default True
            Whether to plot the pooled `channel="all"` groups.
        split_by : {"region", "source", "channel"} or None, default None
            Key field to split into panels, one per value (at most 4
            per row). None draws a single panel.
        sharex : bool, default True
            If True, all panels share one x range. If False, each panel
            fits its own data and `vlines`.
        vlines : float, str, sequence, dict, or "mad", optional
            Metric values in [0, 1] to mark with dashed vertical lines,
            e.g. the cutoffs of `filter_mols`. A number or sequence
            applies to every panel; a dict maps a `split_by` value
            (e.g. a source) to its values (panels not in it get none;
            extra keys are ignored) and needs `split_by`. "q%" (also in
            a sequence, where None is skipped) marks each curve's q-th
            percentile in its color, and "mad" its median +/- `nmad`
            MAD range (needs `metric="mean_score"`), as in
            `filter_mols`.
        nmad : float, default 2.0
            Half-width of the "mad" range, in scaled MADs.
        out_file : str or pathlib.Path, optional
            Path to save the generated figure. Directories are
            created if they do not exist.
        figsize : (float, float), optional
            Size of the whole figure (width, height) in inches. If None,
            sized from matplotlib's `figure.figsize` and the panels.
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None.

        Raises
        ------
        ValueError
            If `regions` is empty, `metric` or `split_by` is invalid,
            some region in `regions` has no matching entries in
            `values`, `figsize` is not two positive
            numbers, `vlines` holds a value not in [0, 1], `vlines`
            is a dict without `split_by`, holds a str other than "q%"
            (q in [0, 100]), is "mad" with `metric` other than
            "mean_score" or inside a sequence, or `nmad` is
            not a positive finite number.
        """
        if metric not in _ECDF_XLABELS:
            raise ValueError(
                f"metric must be one of {list(_ECDF_XLABELS)}, got "
                f"{metric!r}"
            )
        xlabel = _ECDF_XLABELS[metric]
        _check_figsize(figsize)
        regions = [regions] if isinstance(regions, str) else list(regions)
        if not regions:
            raise ValueError("regions must not be empty")
        if split_by is not None and split_by not in _ECDF_FIELDS:
            raise ValueError(
                f"split_by must be one of {list(_ECDF_FIELDS)} or None, "
                f"got {split_by!r}"
            )
        if isinstance(vlines, dict) and split_by is None:
            raise ValueError("a dict vlines requires split_by")
        fixed, mad, pcts = _split_qc_vlines(vlines)
        if mad:
            if metric != "mean_score":
                raise ValueError(
                    'vlines="mad" requires metric="mean_score", got '
                    f"{metric!r}"
                )
            _check_nmad(nmad)
        keys = sorted(
            (
                key
                for key in values
                if key[0] in regions
                and (which is None or key[1] == which)
                and (pooled or key[2] != "all")
            ),
            key=lambda k: regions.index(k[0]),
        )
        missing = [r for r in regions if not any(k[0] == r for k in keys)]
        if missing:
            raise ValueError(
                f"no entries for regions {missing} with which={which!r} "
                f"and pooled={pooled} in the QC values"
            )
        f = None if split_by is None else _ECDF_FIELDS[split_by]
        varying = [i for i in range(3) if len({k[i] for k in keys}) > 1]
        legend_idx = [i for i in varying if i != f]
        title = "/".join(
            keys[0][i] for i in range(3) if i not in varying and i != f
        )
        if f is None:
            panels = [(title, keys)]
        else:
            split_vals = list(dict.fromkeys(k[f] for k in keys))
            panels = [
                (v, [k for k in keys if k[f] == v]) for v in split_vals
            ]
        panel_xs = _vline_positions(fixed, [p[0] for p in panels])
        for xs in panel_xs:
            if ((xs < 0) | (xs > 1)).any():
                raise ValueError(
                    f"vlines must be in [0, 1], got {vlines!r}"
                )

        ncols = min(len(panels), 4)
        nrows = -(-len(panels) // ncols)
        width, height = plt.rcParams["figure.figsize"]
        scale = 1.0 if f is None else 0.6
        # Room for suptitle and shared x label, so one row is not squashed.
        extra = 0.0 if f is None else 1.2
        fig, axes = plt.subplots(
            nrows,
            ncols,
            sharex=sharex,
            sharey=True,
            squeeze=False,
            figsize=_figsize(
                figsize,
                (width * scale * ncols, height * scale * nrows + extra),
            ),
        )
        labels = list(
            dict.fromkeys("/".join(k[i] for i in legend_idx) for k in keys)
        )
        if len(labels) > 10:
            _warn(
                f"plotting {len(labels)} lines per panel; colors repeat "
                "after 10, so use split_by or fewer regions to keep lines "
                "distinguishable"
            )
        for ax, (panel_title, panel_keys), xs in zip(
            axes.flat, panels, panel_xs
        ):
            for key in panel_keys:
                frac = values[key]
                frac = np.sort(frac[~np.isnan(frac)])
                n = len(frac)
                ecdf_pct = 100 * np.arange(1, n + 1) / n
                label = "/".join(key[i] for i in legend_idx)
                color = f"C{labels.index(label) % 10}"
                ax.step(
                    frac, ecdf_pct, where="post", label=label, color=color
                )
                cuts = [_pct_cut(frac, q) for q in pcts] if n else []
                if mad:
                    cuts += _mad_range(frac, nmad, "/".join(key))[2:]
                for x in cuts:
                    ax.axvline(x, **{**_VLINE_STYLE, "color": color})
            _axvlines(ax, xs)
            ax.set_title(panel_title)
        for idx in range(len(panels), nrows * ncols):
            axes.flat[idx].set_visible(False)
            if sharex:
                axes.flat[idx - ncols].tick_params(labelbottom=True)

        if f is None:
            axes[0, 0].set_xlabel(xlabel)
            axes[0, 0].set_ylabel("ECDF [%]")
        else:
            fig.supxlabel(xlabel)
            fig.supylabel("ECDF [%]")
            if title:
                fig.suptitle(title)
        if legend_idx:
            handles = {}
            for ax in axes.flat[: len(panels)]:
                for h, lab in zip(*ax.get_legend_handles_labels()):
                    handles.setdefault(lab, h)
            axes[0, -1].legend(
                [handles[lab] for lab in labels],
                labels,
                loc="center left",
                bbox_to_anchor=(1, 0.5),
                frameon=False,
            )
        return _finish(fig, show, out_file, bbox_inches="tight")
