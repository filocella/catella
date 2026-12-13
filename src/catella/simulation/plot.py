# plot.py

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import wraps
from numbers import Integral
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from catella import utils
from catella._plotting import (
    _MAX_PANELS,
    _MCS_UNITS,
    _PANELS_PER_ROW,
    _check_figsize,
    _colorbar,
    _draw_mean,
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
    _row_axes,
    _share_xlim,
    _stored_link_mat,
    _unit_axis,
    _vline_positions,
    _warn_if_large,
)
from catella._regions import _per_region, _region_list
from catella._warnings import _warn
from catella.experiment._reads import _window_spanned
from catella.mapping import CoordsTransform
from catella.simulation._exact import _spanned_rows
from catella.simulation.analysis import (
    NucFiberMap,
    SimAnalysis,
    _mask_sites,
    _meth_occup,
    _meth_sites,
    _meth_sums,
)
from catella.simulation.results import SimDataset

_PLOT_DOWNSAMPLE_HOW = ("stride", "mean", "max")

# Colors of the methylation calls: unmethylated, methylated, no call
_METH_COLORS = ("#9e9ac8", "#01665e", "#ffffff")

# Point of the colormap used for the nucleosomes drawn over the calls
_OVERLAY_CMAP_POINT = 0.85


def _check_unit(name, value):
    """Raise ValueError if `value` is not in [0, 1]."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


def _meth_handles(nan_color, missing):
    """Legend entries of the methylation calls (and of no data if
    `missing`)."""
    style = {"edgecolor": "black", "linewidth": 0.5}
    unmeth, methylated, no_call = _METH_COLORS
    handles = [
        Patch(facecolor=methylated, label="Methylated", **style),
        Patch(facecolor=unmeth, label="Unmethylated", **style),
        Patch(facecolor=no_call, label="No call", **style),
    ]
    if missing:
        handles.append(Patch(facecolor=nan_color, label="No data", **style))
    return handles


def _draw_meth_layers(ax, base, opacity, color, nan_color, **image):
    """
    Draw the call categories `base` (from `_meth_layer`) on `ax`, with
    `color` on top at the per-cell `opacity`; `image` holds the extent
    and other `imshow` arguments.

    Returns
    -------
    matplotlib.image.AxesImage
        The top layer.
    """
    ax.imshow(
        base,
        cmap=ListedColormap([*_METH_COLORS, nan_color]),
        norm=Normalize(vmin=-0.5, vmax=3.5),
        **image,
    )
    overlay = np.zeros((*base.shape, 4))
    overlay[..., :3] = color[:3]
    overlay[..., 3] = opacity
    return ax.imshow(overlay, **image)


def _alpha_cmap(color, alpha):
    """Colormap of `color` at opacity 0 to `alpha` over white."""
    weight = np.linspace(0.0, alpha, 256)[:, None]
    return ListedColormap(1.0 - weight + weight * np.asarray(color[:3]))


def _meth_layer(
    exp, region, mol_ids, occ, *, nmol, prob_name, sites, meth_thres
):
    """
    Methylation calls of molecules `mol_ids` of `region`, drawn under
    their occupancy `occ`.

    Parameters
    ----------
    exp : MethPrintExperiment
        The experiment the simulation was run on.
    region : str
        Region identifier.
    mol_ids : sequence of int
        The molecules of the rows of `occ`.
    occ : np.ndarray
        float, (len(mol_ids), nbp): occupancy; nan where no data.
    nmol : int
        The number of molecules of `region` in the simulation.
    prob_name, sites : str
        As in `SimAnalysis.extract_meth_occup`.
    meth_thres : float
        The `mod_qual` from which a call is drawn as methylated.

    Returns
    -------
    base : np.ndarray
        int8, the shape of `occ`: 0 unmethylated, 1 methylated, 2 no
        call, 3 no data.
    ratio : float
        The ratio of `SimAnalysis.extract_meth_occup` over all rows.
    """
    site_info = _meth_sites(
        exp,
        region,
        nmol=nmol,
        nbp=occ.shape[1],
        prob_name=prob_name,
        sites=sites,
    )
    q = exp.to_dense(
        region, which="test", mols=list(mol_ids), as_h5array=False
    ).to_numpy()
    q = _mask_sites(q, site_info, np.asarray(mol_ids, dtype=np.int64))
    base = np.where(np.isnan(q), 2, q >= meth_thres).astype(np.int8)
    base[np.isnan(occ)] = 3
    sums = _meth_sums(occ, q)
    ratio = _meth_occup({k: v.sum() for k, v in sums.items()})["ratio"]
    return base, float(ratio)


def _check_downsample(max_rows, how):
    """Check `max_rows` and `downsample_how`."""
    if how not in _PLOT_DOWNSAMPLE_HOW:
        raise ValueError(
            f"downsample_how must be one of {_PLOT_DOWNSAMPLE_HOW}, "
            f"got {how!r}"
        )
    if max_rows is not None and max_rows < 1:
        raise ValueError(f"max_rows must be positive, got {max_rows}")


def _check_edata(dataset, plot_edata):
    """Check that the energies to plot are stored."""
    if plot_edata and not dataset.has_edata:
        raise ValueError(
            "plot_edata requires stored energies; run with store_edata=True"
        )


def _dataset_keeps(dataset, regions, subset):
    """
    Keep flags of `subset` per region of `dataset`, with empty regions
    left out.

    Parameters
    ----------
    dataset : SimDataset
        The plotted dataset.
    regions : list of str
        The regions to plot.
    subset : str or None
        The subset name; None keeps every molecule.

    Returns
    -------
    dict of str to np.ndarray or None
        Region -> bool flags (None without `subset`), in the order of
        `regions`.

    Raises
    ------
    KeyError
        If some region has no subset named `subset`.
    ValueError
        If `subset` keeps no molecule in any region.

    Warns
    -----
    UserWarning
        If regions are left out for having no kept molecule.
    """
    if subset is None:
        return dict.fromkeys(regions)
    key = f"test_{subset}"
    missing = [r for r in regions if key not in dataset.subsets[r]]
    if missing:
        raise KeyError(
            f"subset '{subset}' not found for regions {missing}; set "
            f"dataset.subsets[region]['{key}'] (e.g. from exp.subsets), "
            "or pass subset=None"
        )
    keeps = {r: dataset.subsets[r][key] for r in regions}
    empty = [r for r in regions if not keeps[r].any()]
    if len(empty) == len(regions):
        raise ValueError(
            f"no molecules kept by '{subset}' in any of regions {empty}"
        )
    if empty:
        _warn(f"no molecules kept by '{subset}' in regions {empty}; skipped")
    return {r: k for r, k in keeps.items() if r not in empty}


def _kept_count(nmol, mols, keep):
    """Number of molecules of `mols` (all `nmol` if None) `keep` flags."""
    ids = np.arange(nmol) if mols is None else np.asarray(mols, dtype=int)
    return len(ids) if keep is None else int(keep[ids].sum())


def _sim_starts(coords, dataset, regions):
    """
    Per region, its `(ref_chrom, ref_start)` from `coords` (checked
    against `dataset.nbp`), or None for all if `coords` is None.
    """
    if coords is None:
        return dict.fromkeys(regions)
    return _region_starts(
        pd.DataFrame(coords), {r: dataset.nbp[r] for r in regions}
    )


def _start_xaxis(panel, start):
    """Position ticks and label on the bottom axis of `panel`, genomic
    if `start` is `(ref_chrom, ref_start)`."""
    label_ax = _row_axes(panel)[-1]
    if start is None:
        _position_xaxis(panel, label_ax)
    else:
        _position_xaxis(panel, label_ax, start=start[1], chrom=start[0])


def _stride_step(nrow, max_rows):
    """Step that keeps at most `max_rows` of `nrow` rows (1 if all fit)."""
    if max_rows is None or nrow <= max_rows:
        return 1
    return -(-nrow // max_rows)


def _shown_rows(nrow, max_rows):
    """Number of rows drawn out of `nrow`, at most `max_rows`."""
    return nrow if max_rows is None else min(nrow, max_rows)


def _rows_label(unit, ntotal, nshown):
    """
    Y-axis label of a heatmap whose rows count `unit`s.

    Rows are the `unit`s themselves ("Molecule"), or, after
    downsampling, rows drawn from `ntotal` of them ("Row (100
    molecules)").
    """
    if nshown == ntotal:
        return unit.capitalize()
    return f"Row ({ntotal} {unit}s)"


def _one_run(runs):
    """Return the single run of `runs` (0 if None)."""
    if runs is None:
        return 0
    if isinstance(runs, Integral):
        return int(runs)
    values = list(runs)
    if len(values) != 1:
        raise ValueError(
            f"over='time' shows one run, got {len(values)} runs; use "
            "over='runs' to compare runs"
        )
    return int(values[0])


def _run_list(runs, nsim):
    """Return `runs` as a list of ints (all of `range(nsim)` if None)."""
    if runs is None:
        values = list(range(nsim))
    elif isinstance(runs, Integral):
        values = [int(runs)]
    else:
        values = [int(r) for r in runs]
    if not values:
        raise ValueError("runs must not be empty")
    return values


def _footprints(configs, nbp, lnuc, spanned_rows=None):
    """
    Stack configurations into an int8 footprint matrix.

    Parameters
    ----------
    configs : list of np.ndarray or None
        Nucleosome start positions per row; None for no data.
    nbp : int
        The number of base pairs.
    lnuc : int
        The nucleosome footprint size.
    spanned_rows : np.ndarray, optional
        bool, (len(configs), nbp) or (nbp,): spanned base pairs; others
        are no data.

    Returns
    -------
    np.ndarray
        int8, (len(configs), nbp): 1 occupied, 0 linker, -1 no data.
    """
    nuc_map = NucFiberMap(nbp=nbp, lnuc=lnuc)
    out = np.full((len(configs), nbp), -1, dtype=np.int8)
    for i, starts in enumerate(configs):
        if starts is not None:
            out[i] = nuc_map.project(np.asarray(starts))
    if spanned_rows is not None:
        out[~np.broadcast_to(spanned_rows, out.shape)] = -1
    return out


def _spanned_edata(dataset, region, mol_ids):
    """
    Return the data energy of molecules `mol_ids`, nan at start
    positions whose footprint holds no spanned base pair.
    """
    mol_ids = list(mol_ids)
    edata = np.array(
        np.asarray(dataset.edata[region])[mol_ids], dtype=np.float64
    )
    rows = _spanned_rows(dataset.spanned[region], mol_ids, edata.shape[1])
    if rows is not None:
        edata[~_window_spanned(rows, dataset.settings["lnuc"])] = np.nan
    return edata


def _merge_rows(matrix, max_rows, how):
    """
    Merge groups of rows of a footprint matrix into at most `max_rows`.

    Parameters
    ----------
    matrix : np.ndarray
        int8 footprints (1 occupied, 0 linker, -1 no data).
    max_rows : int or None
        The maximum number of rows; `matrix` is returned as is if None
        or if it already fits.
    how : {"stride", "mean", "max"}
        "stride" returns `matrix` as is (rows are picked before
        reading). "mean" gives the occupied share of each group among
        rows with data (nan if none); "max" gives 1 if any row of the
        group is occupied (-1 if no row has data).

    Returns
    -------
    np.ndarray
        The merged matrix: int8 for "max", float64 for "mean".
    """
    nrow = matrix.shape[0]
    if how == "stride" or max_rows is None or nrow <= max_rows:
        return matrix
    if how == "max":
        return utils.downsample(matrix, max_rows, how="max")
    occupied = utils.downsample(matrix > 0, max_rows, how="sum")
    count = utils.downsample(matrix >= 0, max_rows, how="sum")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, occupied / count, np.nan)


@dataclass(slots=True, kw_only=True)
class SimPlot:
    """
    A utility class for generating heatmaps and occupancy plots from
    simulation data.

    This class manages global matplotlib settings and provides methods to
    visualize nucleosome positions over time or across different molecules
    within a dataset.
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
        """Initializes the runtime configuration dictionary for matplotlib
        styling."""
        self._rc = {
            "font.size": self.fontsize,
            "axes.linewidth": self.linewidth,
            "axes.axisbelow": False,
            "axes.unicode_minus": False,
        }

    def _apply_style(func):
        """Decorator to apply the class-defined matplotlib RC context to a
        method."""

        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with plt.rc_context(rc=self._rc):
                return func(self, *args, **kwargs)

        return wrapper

    @_apply_style
    def plot_energy(
        self,
        dataset: SimDataset,
        *,
        region: str,
        mol: int,
        run: int,
        tstart: int | None = None,
        tend: int | None = None,
        out_file: str | Path | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot the total energy of the system for a specific simulation run
        of a molecule over time.

        Requires 'energy' (or 'all') in the `out_types` of `run`.

        Parameters
        ----------
        dataset : SimDataset
            The dataset object containing raw simulation results.
        region : str
            Region identifier.
        mol : int
            Molecule index within the dataset.
        run : int
            Simulation run index.
        tstart : int, optional
            Starting time step. If None, defaults to the beginning of the
            simulation.
        tend : int, optional
            Ending time step. If None, defaults to the end of the simulation.
        out_file : str or Path, optional
            Path to save the generated figure. Directories are created if
            they do not exist.
        figsize : (float, float), optional
            Size of the figure (width, height) in inches. If None,
            matplotlib's `figure.figsize`.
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
            If `tend` < `tstart`, or if `figsize` is not two positive
            numbers.

        Notes
        -----
        Time is labeled in MCS, or in $10^3$, $10^6$ or $10^9$ MCS,
        whichever is the largest unit whose tick labels need at most one
        decimal.
        """
        # Check the time values are valid
        if tstart is not None and tend is not None and tend < tstart:
            raise ValueError("'tend' must be greater than 'tstart'")
        _check_figsize(figsize)

        # Retrieve the data
        data = dataset.raw[region, mol, run]

        # Normalize time indices and validate time values
        nframes = len(data.time)
        start_idx = 0 if tstart is None else data.time_index(tstart)
        end_idx = (
            nframes
            if tend is None
            else min(data.time_index(tend) + 1, nframes)
        )
        time = data.time[start_idx:end_idx]
        energy = data.energy[start_idx:end_idx]

        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(time, energy)

        _unit_axis(ax.xaxis, _MCS_UNITS, label="Time $t$ [{unit}]")
        ax.set_ylabel(r"Energy [$k_BT$]")
        return _finish(fig, show, out_file)

    @_apply_style
    def plot_samples(
        self,
        dataset: SimDataset,
        *,
        region: str,
        mol: int,
        over: str | None = None,
        runs: int | Iterable[int] | None = None,
        time: int | None = None,
        tstart: int | None = None,
        tend: int | None = None,
        max_rows: int | None = None,
        downsample_how: str = "stride",
        cmap: str | None = None,
        out_file: str | Path | None = None,
        plot_edata: bool = False,
        coords: pd.DataFrame | None = None,
        vlines: float | Sequence[float] | dict | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot many nucleosome configurations of one molecule.

        Each row is one configuration of molecule `mol`, showing the
        bases occupied by nucleosomes (1) and the linkers (0):

        - `over="time"` (MCMC only): the recorded frames of one run
          between `tstart` and `tend`; with `plot_energy`, a check of the
          convergence of the run.
        - `over="runs"`: one configuration per MCMC run at time `time`,
          or one per exact TM sample; shows how variable the molecule's
          positioning is.

        Missing runs or samples, and molecules without data, are drawn
        in `nan_color`. Use `plot_config` to compare molecules.

        Parameters
        ----------
        dataset : SimDataset
            The dataset holding the raw configurations.
        region : str
            Region identifier.
        mol : int
            Molecule index within `region`.
        over : {"time", "runs"}, optional
            What the rows run over. If None (default), "time" for MCMC
            datasets and "runs" for TM datasets.
        runs : int or iterable of int, optional
            With `over="time"`, the one run to show (0 if None). With
            `over="runs"`, the runs (MCMC) or samples (TM) to show, in
            this order (all if None). The y-axis counts rows, not run
            indices.
        time : int, optional
            MCMC time point of the configurations with `over="runs"`; the
            final frame if None.
        tstart : int, optional
            First time step shown with `over="time"`; the beginning if
            None.
        tend : int, optional
            Last time step shown with `over="time"`; the end if None.
        max_rows : int, optional
            If given, show at most this many rows, merged as
            `downsample_how` says.
        downsample_how : {"stride", "mean", "max"}, default "stride"
            How to reduce the rows to `max_rows`: "stride" keeps every
            k-th row (real configurations), "mean" shows the occupied
            share of each group of rows, and "max" whether any of them
            is occupied.
        cmap : str, optional
            Matplotlib colormap name. If None, `self.cmap` is used.
        out_file : str or Path, optional
            Path to save the figure. Directories are created if they do
            not exist.
        plot_edata : bool, default False
            Whether to plot the data energy of `mol` below the heatmap,
            leaving out unspanned start positions.
        coords : pd.DataFrame, optional
            Genomic coordinates of the regions, e.g. the experiment's
            `MethPrintExperiment.region_coords`, to label positions on
            the reference instead of from 0.
        vlines : float, sequence of float, or dict, optional
            Positions to mark with dashed vertical lines: genomic if
            `coords` is given, else 0-based. A dict keyed by region
            gives each region its own. Lines outside a region are
            skipped with a warning.
        figsize : (float, float), optional
            Size of the whole figure (width, height) in inches. If None,
            each panel gets matplotlib's `figure.figsize`, 1.5 times
            as wide for one panel per row (tapering to 1 for 4) and
            scaled for its extra rows.
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None.

        Raises
        ------
        ValueError
            If `over` is invalid; if `over="time"` is used for a TM
            dataset, with several `runs`, with `time`, or for a molecule
            with no data; if `tstart` or `tend` is used with
            `over="runs"`; if a TM dataset stores no samples; if `tend` <
            `tstart`; if `max_rows` or `downsample_how` is invalid; if
            `plot_edata` is True and the dataset stores no energies; if
            `coords` does not match `region` (missing, other `nbp`, no
            coordinates, or folded with `wrap`); if `vlines` is invalid;
            or if `figsize` is not two positive numbers.

        Warns
        -----
        UserWarning
            If rendering the plot is estimated to need more than 1 GB of
            memory (pass `max_rows` to reduce it), or if `vlines` fall
            outside the region.

        Notes
        -----
        Requires 'position' (or 'all') in the `out_types` of an MCMC
        `run`.
        """
        _check_downsample(max_rows, downsample_how)
        _check_edata(dataset, plot_edata)
        start = _sim_starts(coords, dataset, [region])[region]
        (lines,) = _vline_positions(vlines, [region])
        _check_figsize(figsize)
        if over is None:
            over = "time" if dataset.method == "mcmc" else "runs"
        if over not in ("time", "runs"):
            raise ValueError(f"over must be 'time' or 'runs', got {over!r}")
        nbp = dataset.nbp[region]
        hint = "consider passing 'max_rows'"
        if over == "time":
            if dataset.method != "mcmc":
                raise ValueError(
                    "over='time' requires a method='mcmc' dataset; TM "
                    "samples have no time axis"
                )
            if time is not None:
                raise ValueError(
                    "time is only used with over='runs'; use tstart and "
                    "tend"
                )
            run = _one_run(runs)
            if tstart is not None and tend is not None and tend < tstart:
                raise ValueError("'tend' must be greater than 'tstart'")
            if dataset.no_data[region][mol]:
                raise ValueError(
                    f"molecule {mol} of region '{region}' has no data"
                )
            data = dataset.raw[region, mol, run]
            nframes = len(data.time)
            start_idx = 0 if tstart is None else data.time_index(tstart)
            end_idx = (
                nframes
                if tend is None
                else min(data.time_index(tend) + 1, nframes)
            )
            idx = np.arange(start_idx, end_idx)
            if downsample_how == "stride":
                idx = idx[:: _stride_step(len(idx), max_rows)]
            _warn_if_large(_shown_rows(len(idx), max_rows), nbp, hint)
            matrix = NucFiberMap(nbp=nbp, lnuc=data.lnuc).stack(
                [data.position[i] for i in idx]
            )
            spanned = _spanned_rows(dataset.spanned[region], [mol], nbp)
            if spanned is not None:
                matrix[:, ~spanned[0]] = -1
            matrix = _merge_rows(matrix, max_rows, downsample_how)
            extent_y = (data.time[idx[0]], data.time[idx[-1]])
            ylabel = "Time $t$ [MCS]"
            invert_y = True
        else:
            if tstart is not None or tend is not None:
                raise ValueError(
                    "tstart and tend are only used with over='time'"
                )
            if dataset.method == "tm" and dataset.nsim == 0:
                raise ValueError("no samples stored (nsim is 0)")
            run_ids = _run_list(runs, dataset.nsim)
            ntotal = len(run_ids)
            if downsample_how == "stride":
                run_ids = run_ids[:: _stride_step(len(run_ids), max_rows)]
            _warn_if_large(_shown_rows(len(run_ids), max_rows), nbp, hint)
            ana = SimAnalysis()
            configs = [
                ana.extract_config(
                    dataset, region=region, run=r, time=time, mols=[mol]
                )[0]
                for r in run_ids
            ]
            matrix = _footprints(
                configs,
                nbp,
                dataset.settings["lnuc"],
                _spanned_rows(dataset.spanned[region], [mol], nbp),
            )
            matrix = _merge_rows(matrix, max_rows, downsample_how)
            extent_y = None
            unit = "run" if dataset.method == "mcmc" else "sample"
            ylabel = _rows_label(unit, ntotal, matrix.shape[0])
            invert_y = False

        edata = (
            _spanned_edata(dataset, region, [mol])[0] if plot_edata else None
        )
        fig, (panel,) = self._footprint_grid(
            1,
            binary=matrix.dtype == np.int8,
            dendrogram=False,
            extra_rows=("edata",) if plot_edata else (),
            figsize=figsize,
        )
        im = self._draw_footprints(
            panel,
            dataset,
            matrix,
            extent_y=extent_y,
            ylabel=ylabel,
            invert_y=invert_y,
            cmap=cmap,
            edata=edata,
            edata_label=r"$E^{\text{data}}$ [$k_BT$]",
            start=start,
        )
        _draw_vlines(panel, lines, nbp, start=start, region=region)
        if over == "time":
            _unit_axis(
                panel["hm_ax"].yaxis, _MCS_UNITS, label="Time $t$ [{unit}]"
            )
        self._footprint_side(fig, [panel], im, [matrix], cmap)
        panel["hm_ax"].set_title(region, pad=12)
        return _finish(fig, show, out_file)

    @_apply_style
    def plot_config(
        self,
        dataset: SimDataset,
        *,
        regions: str | Iterable[str],
        name: str | None = None,
        mols: Iterable[int] | dict | None = None,
        subset: str | None = None,
        run: int | None = None,
        time: int | None = None,
        max_rows: int | None = None,
        downsample_how: str = "stride",
        cmap: str | None = None,
        out_file: str | Path | None = None,
        plot_mean: bool = False,
        plot_edata: bool = False,
        link_mat: np.ndarray | dict | str | None = None,
        dendro: bool | None = None,
        sharex: bool = False,
        coords: pd.DataFrame | None = None,
        vlines: float | Sequence[float] | dict | None = None,
        figsize: tuple[float, float] | None = None,
        exp=None,
        prob_name: str = "meth_prob",
        sites: str = "auto",
        meth_thres: float = 0.5,
        overlay_alpha: float = 0.35,
        show: bool = True,
    ):
        """
        Plot one nucleosome configuration per molecule.

        Each row is a molecule, showing the bases occupied by the
        nucleosomes (1) and the linkers (0) of one configuration read with
        `SimAnalysis.extract_config`: the calls stored under `name` (e.g.,
        by `compute_config`), or the raw configuration of run `run` at
        time `time` (MCMC) or of exact sample `run` (TM). Molecules
        without data are drawn in `nan_color`. Use `plot_samples` for
        many configurations of one molecule. Each region gets its
        own panel; several panels are laid out side by side (at most 4
        per row) in one figure, aligned and sharing one legend or
        colorbar.

        Parameters
        ----------
        dataset : SimDataset
            The dataset holding the configurations.
        regions : str or iterable of str
            Region(s) to plot, one panel each, in reading order.
        name : str, optional
            The prefix the calls were stored under. If None (default),
            raw configurations are shown.
        mols : iterable of int or dict, optional
            Molecules to show, in this order (all if None). The y-axis
            counts rows, not molecule indices. With several regions, a
            dict keyed by region (regions not in it show all molecules).
        subset : str, optional
            Name of a subset in `dataset.subsets` (stored as
            `f"test_{subset}"`); molecules it drops are left out, after
            any `link_mat` ordering and before `max_rows`, so the mean,
            energy and `exp` overlay cover the kept molecules only. A
            region whose subset keeps no molecule is skipped with a
            warning.
        run : int, optional
            MCMC run or TM sample to show; 0 if None. Only used if
            `name` is None.
        time : int, optional
            MCMC time point to show; the final frame if None. Only used
            for MCMC datasets with `name` None.
        max_rows : int, optional
            If given, show at most this many rows, merged as
            `downsample_how` says.
        downsample_how : {"stride", "mean", "max"}, default "stride"
            How to reduce the rows to `max_rows`: "stride" keeps every
            k-th molecule (real configurations; only those are read),
            "mean" shows the occupied share of each group of molecules,
            and "max" whether any of them is occupied.
        cmap : str, optional
            Matplotlib colormap name. If None, `self.cmap` is used.
        out_file : str or Path, optional
            Path to save the figure. Directories are created if they do
            not exist.
        plot_mean : bool, default False
            Whether to plot, below the heatmap, the share of the shown
            molecules with a nucleosome at each base (on a 0 to 1
            scale), i.e., the mean of their configurations. Molecules
            without data are ignored. Computed before `max_rows`
            merging, so each shown molecule counts once.
        plot_edata : bool, default False
            Whether to plot the data energy, averaged over the shown
            molecules at their spanned start positions, below the
            heatmap (and below the mean, if both are plotted).
        link_mat : np.ndarray, pd.DataFrame, dict, or str, optional
            Linkage matrix of these molecules (as returned or stored by
            `sort_by_linkage`). If given, the molecules are put in its
            leaf order before `max_rows` downsampling, and its dendrogram
            is drawn alongside. Cannot be combined with `mols`. With
            several regions, a dict keyed by region, e.g. the result of
            `sort_by_linkage` (regions not in it are not sorted; extra
            keys are ignored). A str is the key the linkage of each
            region is stored under in `dataset.analysis`.
        dendro : bool, optional
            Whether to draw the dendrogram of `link_mat`. If False, the
            rows are still put in its leaf order. None (default) draws
            it unless `subset` is given.
        sharex : bool, default False
            If True, all panels span the length of the longest region,
            so they share one bp scale. If False, each panel spans its
            own region.
        coords : pd.DataFrame, optional
            Genomic coordinates of the regions; see `plot_samples`.
        vlines : float, sequence of float, or dict, optional
            Dashed vertical lines; see `plot_samples`.
        figsize : (float, float), optional
            Size of the whole figure in inches; see `plot_samples`.
        exp : MethPrintExperiment, optional
            The experiment the simulation was run on. If given, its raw
            test calls of the shown molecules are drawn under their
            configurations (methylated, unmethylated, or no call), with
            the nucleosomes drawn translucent on top, and each title
            gives the ratio of `SimAnalysis.extract_meth_occup` over
            the shown molecules. Requires unmerged rows: with
            `max_rows`, use `downsample_how="stride"`.
        prob_name : str, default "meth_prob"
            Only used with `exp`; see `SimAnalysis.extract_meth_occup`.
        sites : {"auto", "all"}, default "auto"
            Only used with `exp`; see `SimAnalysis.extract_meth_occup`.
        meth_thres : float, default 0.5
            Only used with `exp`: the `mod_qual` from which a call is
            drawn as methylated. It does not change the ratio.
        overlay_alpha : float, default 0.35
            Only used with `exp`: the opacity, from 0 to 1, of the
            nucleosomes drawn over the calls.
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None.

        Raises
        ------
        ValueError
            If `regions` is empty, if `max_rows` or `downsample_how` is
            invalid, if `plot_edata` is True and the dataset stores no
            energies, if `mols` or
            `link_mat` is not a dict with several regions, if `link_mat`
            is combined with `mols` or does not match the number of
            molecules, if no linkage is stored under a str `link_mat`
            for a region, if `coords` does not match a region (see
            `plot_samples`), if `vlines` is invalid, or for invalid
            arguments of
            `SimAnalysis.extract_config`, if `dendro` is True with
            `subset` and `link_mat`, or if `subset` keeps no molecule in
            any region or none of `mols`. With `exp`, also if
            `meth_thres` or `overlay_alpha` is not in [0, 1], if rows
            would be merged with "mean" or "max", or for invalid
            arguments of `SimAnalysis.extract_meth_occup`.
        KeyError
            If no calls are stored under `name` for a region, if `subset`
            is not found for a region, or, with `exp`, as in
            `SimAnalysis.extract_meth_occup`.
        IndexError
            If a molecule or `run` is out of range.

        Warns
        -----
        UserWarning
            If rendering the plot is estimated to need more than 1 GB of
            memory (pass `max_rows` or `mols` to reduce it), if more
            than 10 regions are plotted in one figure, if `subset`
            skips regions, or if `vlines` fall outside their region.

        Notes
        -----
        The footprints are held as an int8 matrix (1 byte per molecule
        and base pair) before downsampling. With several regions, a
        colorbar of the occupied share is shown if any panel is merged
        with "mean"; 0/1 panels then use its ends.
        """
        dendro = _resolve_dendro(dendro, subset, link_mat)
        regions = _region_list(regions)
        mols = {
            r: None if m is None else [int(i) for i in m]
            for r, m in _per_region(mols, regions, "mols").items()
        }
        keeps = _dataset_keeps(dataset, regions, subset)
        regions = list(keeps)
        if isinstance(link_mat, str):
            link_mat = _stored_link_mat(dataset.analysis, link_mat, regions)
        link_mat = _per_region(link_mat, regions, "link_mat")
        _check_downsample(max_rows, downsample_how)
        _check_edata(dataset, plot_edata)
        starts = _sim_starts(coords, dataset, regions)
        lines = dict(zip(regions, _vline_positions(vlines, regions)))
        _check_figsize(figsize)
        meth = None
        if exp is not None:
            _check_unit("meth_thres", meth_thres)
            _check_unit("overlay_alpha", overlay_alpha)
            meth = {
                "exp": exp,
                "prob_name": prob_name,
                "sites": sites,
                "meth_thres": meth_thres,
            }

        def shown_rows(region):
            nrow = _kept_count(
                dataset.nmol[region], mols[region], keeps[region]
            )
            if downsample_how == "stride":
                nrow = len(range(0, nrow, _stride_step(nrow, max_rows)))
            return _shown_rows(nrow, max_rows)

        _warn_if_large(
            sum(shown_rows(r) for r in regions),
            max(dataset.nbp[r] for r in regions),
            "consider passing 'max_rows' or 'mols'",
        )
        data = [
            self._config_panel(
                dataset,
                region,
                name=name,
                mols=mols[region],
                run=run,
                time=time,
                max_rows=max_rows,
                downsample_how=downsample_how,
                plot_mean=plot_mean,
                plot_edata=plot_edata,
                link_mat=link_mat[region],
                meth=meth,
                keep=keeps[region],
                subset=subset,
            )
            for region in regions
        ]
        matrices = [d["matrix"] for d in data]
        fig, panels = self._footprint_grid(
            len(regions),
            binary=all(m.dtype == np.int8 for m in matrices),
            dendrogram=dendro
            and any(d["link_mat"] is not None for d in data),
            extra_rows=[
                name
                for name, on in (("mean", plot_mean), ("edata", plot_edata))
                if on
            ],
            figsize=figsize,
        )
        for region, d, panel in zip(regions, data, panels):
            im = self._draw_footprints(
                panel,
                dataset,
                d["matrix"],
                extent_y=None,
                ylabel=d["ylabel"],
                invert_y=False,
                cmap=cmap,
                edata=d["edata"],
                edata_label=r"$\langle E^{\text{data}} \rangle$ [$k_BT$]",
                link_mat=d["link_mat"],
                mean=d["mean"],
                start=starts[region],
                meth=d["meth"],
                overlay_alpha=overlay_alpha,
            )
            _draw_vlines(
                panel, lines[region], dataset.nbp[region],
                start=starts[region], region=region,
            )
            title = region
            if d["meth"] is not None:
                title = f"{region} (ratio {d['ratio']:.2f})"
            panel["hm_ax"].set_title(title, pad=12)
        self._footprint_side(
            fig,
            panels,
            im,
            matrices,
            cmap,
            meth=meth is not None,
            overlay_alpha=overlay_alpha,
        )
        _left_ylabels(panels)
        if sharex:
            _share_xlim(panels, max(dataset.nbp[r] for r in regions))
        return _finish(fig, show, out_file)

    def _config_panel(
        self,
        dataset,
        region,
        *,
        name,
        mols,
        run,
        time,
        max_rows,
        downsample_how,
        plot_mean,
        plot_edata,
        link_mat,
        meth=None,
        keep=None,
        subset=None,
    ):
        """
        Read the footprints of one region for `plot_config`.

        `meth` holds the `exp`, `prob_name`, `sites` and `meth_thres` of
        the methylation overlay, or is None for no overlay. `keep` (the
        flags of `subset`, or None) removes molecules after the leaf
        order.

        Returns
        -------
        dict
            "matrix" (footprints, merged to `max_rows`), "mean" (share
            of the shown molecules with a nucleosome at each base,
            before merging and ignoring molecules without data, or
            None), "edata" (mean energy of the shown molecules, or None),
            "ylabel", "link_mat" (as a float array, or None), and, with
            `meth`, "meth" (call categories, see `_meth_layer`, else
            None) and "ratio".
        """
        mol_ids = (
            list(range(dataset.nmol[region]))
            if mols is None
            else [int(m) for m in mols]
        )
        if link_mat is not None:
            link_mat, order = _leaf_order(link_mat, len(mol_ids), mols)
            mol_ids = [int(m) for m in order]
        if keep is not None:
            kept = _kept_ids(keep, mol_ids, region, subset)
            mol_ids = [int(m) for m in kept]
        ntotal = len(mol_ids)
        if (
            meth is not None
            and downsample_how != "stride"
            and max_rows is not None
            and ntotal > max_rows
        ):
            raise ValueError(
                f"exp cannot be drawn with downsample_how="
                f"{downsample_how!r}, which merges molecules; use "
                "downsample_how='stride' or a larger max_rows"
            )
        if downsample_how == "stride":
            mol_ids = mol_ids[:: _stride_step(len(mol_ids), max_rows)]
        nbp = dataset.nbp[region]
        configs = SimAnalysis().extract_config(
            dataset, region=region, name=name, run=run, time=time, mols=mol_ids
        )
        matrix = _footprints(
            configs,
            nbp,
            dataset.settings["lnuc"],
            _spanned_rows(dataset.spanned[region], mol_ids, nbp),
        )
        mean = None
        if plot_mean:
            calls = np.where(matrix < 0, np.nan, matrix.astype(float))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean = np.nanmean(calls, axis=0)
        meth_base, ratio = None, None
        if meth is not None:
            occ = np.where(matrix < 0, np.nan, matrix.astype(np.float64))
            meth_base, ratio = _meth_layer(
                meth["exp"],
                region,
                mol_ids,
                occ,
                nmol=dataset.nmol[region],
                prob_name=meth["prob_name"],
                sites=meth["sites"],
                meth_thres=meth["meth_thres"],
            )
        matrix = _merge_rows(matrix, max_rows, downsample_how)

        edata = None
        if plot_edata:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                edata = np.nanmean(
                    _spanned_edata(dataset, region, mol_ids), 0
                )
        ylabel = (
            _rows_label("molecule", ntotal, matrix.shape[0])
            if link_mat is None
            else "Row (leaf order)"
        )
        return {
            "matrix": matrix,
            "mean": mean,
            "edata": edata,
            "ylabel": ylabel,
            "link_mat": link_mat,
            "meth": meth_base,
            "ratio": ratio,
        }

    def _footprint_grid(
        self, nregion, *, binary, dendrogram, extra_rows, figsize=None
    ):
        """
        Create the figure for footprint panels (see `_panel_grid`).

        Columns: heatmap, [dendrogram], legend (`binary`) or colorbar.
        """
        if not dendrogram:
            width_ratios = [4, 1] if binary else [40, 1]
        else:
            width_ratios = [4, 0.8, 1] if binary else [5, 1, 0.125]
        return _panel_grid(
            nregion,
            width_ratios,
            dendrogram=dendrogram,
            extra_rows=extra_rows,
            scale_w=1.2 if binary else 1.0,
            scale_h=1 + 0.25 * len(extra_rows),
            figsize=figsize,
        )

    def _draw_footprints(
        self,
        panel,
        dataset,
        matrix,
        *,
        extent_y,
        ylabel,
        invert_y,
        cmap,
        edata,
        edata_label,
        link_mat=None,
        mean=None,
        start=None,
        meth=None,
        overlay_alpha=0.35,
    ):
        """
        Draw a footprint matrix (1 occupied, 0 linker, -1 or nan no data)
        into the axes of `panel` (from `_footprint_grid`), with an
        optional dendrogram on the right and mean and energy rows below.
        The legend or colorbar is drawn by `_footprint_side`.

        If `extent_y` is None, the y-axis counts rows: row i is centered
        on y = i, with integer ticks. `link_mat` (rows already in its
        leaf order) is drawn as a dendrogram next to the heatmap if
        `panel` has a dendrogram column.
        `start` is `(ref_chrom, ref_start)` for genomic position labels,
        or None. If `meth` (call categories from `_meth_layer`, rows as
        in `matrix`) is given, it is drawn instead, with the nucleosomes
        on top at opacity `overlay_alpha`.

        Returns
        -------
        matplotlib.image.AxesImage
            The heatmap.
        """
        nbp = matrix.shape[1]
        hm_ax = panel["hm_ax"]
        edata_ax = panel["edata_ax"]
        if link_mat is not None and panel["dend_ax"] is not None:
            sch.dendrogram(
                link_mat,
                orientation="right",
                ax=panel["dend_ax"],
                no_labels=True,
                link_color_func=lambda x: "black",
            )
        if panel["dend_ax"] is not None:
            panel["dend_ax"].axis("off")

        cmap_obj = self._footprint_cmap(cmap)
        rows_axis = extent_y is None
        if rows_axis:
            extent_y = (-0.5, matrix.shape[0] - 0.5)
        image = {
            "aspect": "auto",
            "origin": "lower",
            "interpolation": "none",
            "extent": [0, nbp, *extent_y],
        }
        if meth is None:
            im = hm_ax.imshow(
                matrix,
                cmap=cmap_obj,
                norm=Normalize(vmin=0, vmax=1),
                **image,
            )
        else:
            im = _draw_meth_layers(
                hm_ax,
                meth,
                overlay_alpha * (matrix == 1),
                cmap_obj(_OVERLAY_CMAP_POINT),
                self.nan_color,
                **image,
            )
        if rows_axis:
            hm_ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if invert_y:
            hm_ax.invert_yaxis()
        hm_ax.set_xlim(0, nbp)
        hm_ax.set_ylabel(ylabel)

        if mean is not None:
            hm_ax.get_xaxis().set_visible(False)
            _draw_mean(panel["mean_ax"], mean)
            if edata is not None:
                panel["mean_ax"].get_xaxis().set_visible(False)

        if edata is not None:
            hm_ax.get_xaxis().set_visible(False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                emin = max(np.nanmin(edata), -dataset.settings["emax"])
                emax = min(np.nanmax(edata), dataset.settings["emax"])
            if np.isfinite(emin) and np.isfinite(emax):
                edata_ax.set_ylim(emin, emax)
            lnuc = dataset.settings["lnuc"]
            edata = CoordsTransform(lnuc=lnuc).left_to_center_aligned(edata)
            edata[: lnuc // 2] = np.nan
            edata[len(edata) - lnuc // 2 :] = np.nan
            edata_ax.plot(np.arange(0, nbp), edata)
            edata_ax.set_ylabel(edata_label)
            edata_ax.set_xlim(0, nbp)

        _start_xaxis(panel, start)
        return im

    def _footprint_cmap(self, cmap):
        """Colormap of footprints: -1 (no data) and nan in `nan_color`."""
        cmap_obj = plt.get_cmap(cmap if cmap is not None else self.cmap)
        return cmap_obj.with_extremes(under=self.nan_color, bad=self.nan_color)

    def _footprint_side(
        self, fig, panels, im, matrices, cmap, meth=False, overlay_alpha=0.35
    ):
        """
        Draw the legend or colorbar of footprint panels.

        If all `matrices` are int8 (0/1 calls), a legend of nucleosome,
        linker, and (if any) no-data colors; otherwise a colorbar of the
        occupied share, which also covers 0/1 matrices (plus a no-data
        entry if any data is missing with several panels). With `meth`
        (the methylation overlay), a legend of the call categories and
        of the nucleosomes at opacity `overlay_alpha`. It goes next to
        the top-right heatmap, shared by all panels.
        """
        cmap_obj = self._footprint_cmap(cmap)
        side_ax = panels[0]["side_ax"]
        style = {"edgecolor": "black", "linewidth": 0.5}
        no_data = Patch(facecolor=self.nan_color, label="No data", **style)
        missing = any(
            (m < 0).any() or np.isnan(m).any() for m in matrices
        )
        if meth:
            nuc = (*cmap_obj(_OVERLAY_CMAP_POINT)[:3], overlay_alpha)
            handles = _meth_handles(self.nan_color, missing)
            handles.append(Patch(facecolor=nuc, label="Nucleosome", **style))
            side_ax.axis("off")
            side_ax.legend(handles=handles, loc="center left", frameon=False)
            return
        if all(m.dtype == np.int8 for m in matrices):
            handles = [
                Patch(facecolor=cmap_obj(1.0), label="Nucleosome", **style),
                Patch(facecolor=cmap_obj(0.0), label="Linker", **style),
            ]
            if missing:
                handles.append(no_data)
            side_ax.axis("off")
            side_ax.legend(handles=handles, loc="center left", frameon=False)
            return
        _colorbar(fig, panels, im, "Occupied share")
        if len(panels) > 1 and missing:
            fig.legend(
                handles=[no_data], loc="outside right lower", frameon=False
            )

    @_apply_style
    def plot_occup(
        self,
        dataset: SimDataset,
        *,
        regions: str | Iterable[str],
        time: int | None = None,
        occup_name: str = "occup",
        mols: Iterable[int] | dict | None = None,
        subset: str | None = None,
        cmap: str | None = None,
        out_file: str | Path | None = None,
        plot_mean: bool = False,
        plot_edata: bool = False,
        link_mat: np.ndarray | dict | str | None = None,
        dendro: bool | None = None,
        sharex: bool = False,
        coords: pd.DataFrame | None = None,
        vlines: float | Sequence[float] | dict | None = None,
        figsize: tuple[float, float] | None = None,
        exp=None,
        prob_name: str = "meth_prob",
        sites: str = "auto",
        meth_thres: float = 0.5,
        overlay_alpha: float = 0.35,
        show: bool = True,
    ):
        """
        Plot the nucleosome occupancy across all molecules of one or
        more regions.

        Each region gets its own panel; several panels are laid out
        side by side (at most 4 per row) in one figure, aligned and
        sharing one colorbar. If
        the occupancy data is not found in the dataset analysis, it
        will be computed on-the-fly using `SimAnalysis`.

        Parameters
        ----------
        dataset : SimDataset
            The dataset object containing analysis results or raw data.
        regions : str or iterable of str
            Region(s) to plot, one panel each, in reading order.
        time : int, optional
            The time step of interest if occupancy needs to be computed.
        occup_name : str, default "occup"
            The key used to look up or store the occupancy analysis in the
            dataset.
        mols : iterable of int or dict, optional
            Molecule indices to display, restricting the heatmap (and,
            if `plot_edata` is True, the sequence-energy average) to
            these molecules. If None (default), all molecules are
            shown. The y-axis reflects positions among them (0..n),
            not the original molecule indices. With several regions, a
            dict keyed by region (regions not in it show all molecules).
        subset : str, optional
            Name of a subset in `dataset.subsets` (stored as
            `f"test_{subset}"`); molecules it drops are left out, after
            any `link_mat` ordering, so the mean, energy and `exp`
            overlay cover the kept molecules only. A region whose subset
            keeps no molecule is skipped with a warning.
        cmap : str, optional
            Matplotlib colormap name to use for this plot. If None,
            `self.cmap` is used.
        out_file : str or Path, optional
            Path to save the generated figure. Directories are created if
            they do not exist.
        plot_mean : bool, default False
            Whether to plot the mean occupancy across the shown
            molecules (one value per bp, on a 0 to 1 scale) below the
            heatmap.
        plot_edata : bool, default False
            Whether to plot the data energy, averaged across the shown
            molecules at their spanned start positions, below the
            heatmap (and below the mean, if both are plotted).
        link_mat : np.ndarray, pd.DataFrame, dict, or str, optional
            Linkage matrix of these molecules (as returned or stored by
            `SimAnalysis.sort_by_linkage`). If given, the rows are put in
            its leaf order and its dendrogram is drawn alongside. Cannot
            be combined with `mols`. With several regions, a dict keyed by
            region, e.g. the result of `sort_by_linkage` (regions not in it
            are not sorted; extra keys are ignored). A str is the key the
            linkage of each region is stored under in `dataset.analysis`.
        dendro : bool, optional
            Whether to draw the dendrogram of `link_mat`. If False, the
            rows are still put in its leaf order. None (default) draws
            it unless `subset` is given.
        sharex : bool, default False
            If True, all panels span the length of the longest region,
            so they share one bp scale. If False, each panel spans its
            own region.
        coords : pd.DataFrame, optional
            Genomic coordinates of the regions; see `plot_samples`.
        vlines : float, sequence of float, or dict, optional
            Dashed vertical lines; see `plot_samples`.
        figsize : (float, float), optional
            Size of the whole figure in inches; see `plot_samples`.
        exp : MethPrintExperiment, optional
            The experiment the simulation was run on. If given, its raw
            test calls of the shown molecules are drawn under their
            occupancy (methylated, unmethylated, or no call), with the
            occupancy drawn translucent on top, and each title gives the
            ratio of `SimAnalysis.extract_meth_occup` over the shown
            molecules.
        prob_name : str, default "meth_prob"
            Only used with `exp`; see `SimAnalysis.extract_meth_occup`.
        sites : {"auto", "all"}, default "auto"
            Only used with `exp`; see `SimAnalysis.extract_meth_occup`.
        meth_thres : float, default 0.5
            Only used with `exp`: the `mod_qual` from which a call is
            drawn as methylated. It does not change the ratio.
        overlay_alpha : float, default 0.35
            Only used with `exp`: the opacity, from 0 to 1, of an
            occupancy of 1 drawn over the calls.
        show : bool, default True
            Whether to display the plot using `plt.show()`.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure if `show` is False, else None.

        Raises
        ------
        ValueError
            If `regions` is empty, if the occupancy is missing and no
            `time` is provided for computation, if `mols` or `link_mat`
            is not a dict with several regions, if `link_mat` is
            combined with `mols` or does not match the number of
            molecules, if no linkage is stored under a str `link_mat`
            for a region, if `coords` does not match a region (see
            `plot_samples`), if `vlines` is invalid, if `dendro` is True
            with `subset` and `link_mat`, or if `subset` keeps no
            molecule in any region or none of `mols`. With `exp`, also
            if `meth_thres` or `overlay_alpha` is not in [0, 1], or for
            invalid arguments of `SimAnalysis.extract_meth_occup`.
        KeyError
            If `subset` is not found for a region, or, with `exp`, as in
            `SimAnalysis.extract_meth_occup`.

        Warns
        -----
        UserWarning
            If rendering the plot is estimated to need more than 1 GB of
            memory (pass `mols` to plot fewer molecules), if more than 10
            regions are plotted in one figure, if `subset` skips
            regions, or if `vlines` fall outside their region.
        """
        dendro = _resolve_dendro(dendro, subset, link_mat)
        regions = _region_list(regions)
        mols = {
            r: None if m is None else list(m)
            for r, m in _per_region(mols, regions, "mols").items()
        }
        keeps = _dataset_keeps(dataset, regions, subset)
        regions = list(keeps)
        if isinstance(link_mat, str):
            link_mat = _stored_link_mat(dataset.analysis, link_mat, regions)
        link_mat = _per_region(link_mat, regions, "link_mat")
        starts = _sim_starts(coords, dataset, regions)
        lines = dict(zip(regions, _vline_positions(vlines, regions)))
        _check_figsize(figsize)
        meth = None
        if exp is not None:
            _check_unit("meth_thres", meth_thres)
            _check_unit("overlay_alpha", overlay_alpha)
            meth = {
                "exp": exp,
                "prob_name": prob_name,
                "sites": sites,
                "meth_thres": meth_thres,
            }
        _warn_if_large(
            sum(
                _kept_count(dataset.nmol[r], mols[r], keeps[r])
                for r in regions
            ),
            max(dataset.nbp[r] for r in regions),
            "consider passing 'mols' to plot fewer molecules",
        )
        show_dendro = dendro and any(link_mat[r] is not None for r in regions)
        extra_rows = [
            name
            for name, on in (("mean", plot_mean), ("edata", plot_edata))
            if on
        ]
        # The rightmost column is a dedicated slot for the colorbar (and
        # the call legend with `exp`), right of the dendrogram if shown.
        if meth is None:
            width_ratios = [5, 1, 0.125] if show_dendro else [40, 1]
            scale_w = 1.25 if extra_rows else 1.0
        else:
            width_ratios = [4, 0.8, 1] if show_dendro else [4, 1]
            scale_w = 1.2
        fig, panels = _panel_grid(
            len(regions),
            width_ratios,
            dendrogram=show_dendro,
            extra_rows=extra_rows,
            scale_w=scale_w,
            scale_h=1 + 0.25 * len(extra_rows),
            figsize=figsize,
        )
        missing = False
        for region, panel in zip(regions, panels):
            im, region_missing = self._draw_occup(
                panel,
                dataset,
                region,
                time=time,
                occup_name=occup_name,
                mols=mols[region],
                cmap=cmap,
                plot_edata=plot_edata,
                link_mat=link_mat[region],
                start=starts[region],
                meth=meth,
                overlay_alpha=overlay_alpha,
                keep=keeps[region],
                subset=subset,
            )
            _draw_vlines(
                panel, lines[region], dataset.nbp[region],
                start=starts[region], region=region,
            )
            missing = missing or region_missing
        if meth is None:
            _colorbar(fig, panels, im, "Occupancy")
        else:
            self._meth_occup_side(fig, panels, cmap, overlay_alpha, missing)
        _left_ylabels(panels)
        if sharex:
            _share_xlim(panels, max(dataset.nbp[r] for r in regions))
        return _finish(fig, show, out_file)

    def _draw_occup(
        self,
        panel,
        dataset,
        region,
        *,
        time,
        occup_name,
        mols,
        cmap,
        plot_edata,
        link_mat,
        start=None,
        meth=None,
        overlay_alpha=0.35,
        keep=None,
        subset=None,
    ):
        """
        Draw the occupancy of one region into the axes of `panel`
        (from `_panel_grid`), computing it first if missing, with the
        mean across the shown molecules in "mean_ax" if present.

        `meth` holds the `exp`, `prob_name`, `sites` and `meth_thres` of
        the methylation overlay, or is None for no overlay; with it, the
        calls are drawn under the occupancy, which is drawn at opacity
        `overlay_alpha` times the occupancy. `keep` (the flags of
        `subset`, or None) removes molecules after the leaf order.

        Returns
        -------
        im : matplotlib.image.AxesImage
            The heatmap, for the colorbar drawn by the caller.
        missing : bool
            Whether, with `meth`, any shown base pair has no data.
        """
        hm_ax = panel["hm_ax"]
        dend_ax, edata_ax = panel["dend_ax"], panel["edata_ax"]
        mean_ax = panel["mean_ax"]

        # Retrieve the occupancy data
        if occup_name not in dataset.analysis[region]:
            # Compute occupancy on-the-fly if the analysis cannot be found
            ana = SimAnalysis()
            ana.compute_occup(
                dataset=dataset,
                time=time,
                regions=region,
                name=occup_name,
                mean_nnuc_name=None,
            )
        occup = dataset.analysis[region][occup_name]
        ids = None if mols is None else [int(m) for m in mols]
        if link_mat is not None:
            link_mat, ids = _leaf_order(link_mat, occup.shape[0], ids)
        if keep is not None:
            ids = _kept_ids(keep, ids, region, subset)
        if ids is not None:
            occup = np.asarray(occup)[ids]
        mol_ids = (
            list(range(occup.shape[0]))
            if ids is None
            else [int(m) for m in ids]
        )
        sort_data = link_mat is not None

        # Plot the nucleosome position as a heat map
        nbp = dataset.nbp[region]
        norm = Normalize(vmin=0, vmax=1)
        cmap_obj = plt.get_cmap(cmap if cmap is not None else self.cmap)
        cmap_obj = cmap_obj.with_extremes(bad=self.nan_color)
        image = {
            "aspect": "auto",
            "origin": "lower",
            "interpolation": "none",
            "extent": [0, occup.shape[1], 0, occup.shape[0]],
        }
        missing = False
        title = region
        if meth is None:
            im = hm_ax.imshow(occup, cmap=cmap_obj, norm=norm, **image)
        else:
            occ = np.asarray(occup, dtype=np.float64)
            base, ratio = _meth_layer(
                meth["exp"],
                region,
                mol_ids,
                occ,
                nmol=dataset.nmol[region],
                prob_name=meth["prob_name"],
                sites=meth["sites"],
                meth_thres=meth["meth_thres"],
            )
            im = _draw_meth_layers(
                hm_ax,
                base,
                overlay_alpha * np.nan_to_num(occ),
                cmap_obj(_OVERLAY_CMAP_POINT),
                self.nan_color,
                **image,
            )
            missing = bool((base == 3).any())
            title = f"{region} (ratio {ratio:.2f})"
        hm_ax.set_xlim(0, nbp)
        if plot_edata or mean_ax is not None:
            hm_ax.get_xaxis().set_visible(False)
        if mean_ax is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mean = np.nanmean(np.asarray(occup, dtype=float), axis=0)
            _draw_mean(mean_ax, mean)
            if plot_edata:
                mean_ax.get_xaxis().set_visible(False)
        hm_ax.set_ylabel("Row (leaf order)" if sort_data else "Molecule index")

        # Plot dendrogram on the right panel
        if sort_data and dend_ax is not None:
            sch.dendrogram(
                link_mat,
                orientation="right",
                ax=dend_ax,
                no_labels=True,
                link_color_func=lambda x: "black",
            )
        if dend_ax is not None:
            dend_ax.axis("off")

        # Plot the data energy if needed
        if plot_edata:
            edata_src = _spanned_edata(dataset, region, mol_ids)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                edata = np.nanmean(edata_src, axis=0)
                emin = max(np.nanmin(edata), -dataset.settings["emax"])
                emax = min(np.nanmax(edata), dataset.settings["emax"])
            if np.isfinite(emin) and np.isfinite(emax):
                edata_ax.set_ylim(emin, emax)
            lnuc = dataset.settings["lnuc"]
            trans = CoordsTransform(lnuc=lnuc)
            edata = trans.left_to_center_aligned(edata)
            edata[: lnuc // 2] = np.nan
            edata[len(edata) - lnuc // 2 :] = np.nan
            edata_ax.plot(np.arange(0, nbp), edata)
            edata_ax.set_ylabel(r"$\langle E^{\text{data}} \rangle$ [$k_BT$]")
            edata_ax.set_xlim(0, nbp)

        _start_xaxis(panel, start)

        hm_ax.set_title(title, pad=12)
        return im, missing

    def _meth_occup_side(self, fig, panels, cmap, overlay_alpha, missing):
        """
        Draw the side legend of `plot_occup` with the methylation overlay:
        the call categories (and no data if `missing`) above an occupancy
        colorbar of the overlay color at opacity 0 to `overlay_alpha`
        over white.
        """
        side_ax = panels[0]["side_ax"]
        side_ax.axis("off")
        side_ax.legend(
            handles=_meth_handles(self.nan_color, missing),
            loc="upper left",
            frameon=False,
        )
        cmap_obj = plt.get_cmap(cmap if cmap is not None else self.cmap)
        mappable = ScalarMappable(
            norm=Normalize(vmin=0, vmax=1),
            cmap=_alpha_cmap(cmap_obj(_OVERLAY_CMAP_POINT), overlay_alpha),
        )
        cax = side_ax.inset_axes([0.05, 0.0, 0.05, 0.45])
        cbar = fig.colorbar(mappable, cax=cax)
        cbar.set_label("Occupancy", rotation=270, labelpad=15)

    @_apply_style
    def plot_linker_hist(
        self,
        dataset: SimDataset,
        *,
        regions: str | Iterable[str],
        name: str = "linker_hist",
        mols: Iterable[int] | dict | None = None,
        panels: bool = False,
        sharey: bool = True,
        density: bool = True,
        plot_stats: bool = True,
        logy: bool = False,
        out_file: str | Path | None = None,
        figsize: tuple[float, float] | None = None,
        show: bool = True,
    ):
        """
        Plot the pooled linker-length histogram of one or more regions.

        Uses the histograms stored by `compute_linker_hist`, pooled over
        the selected molecules of each region. Only linkers up to
        `lmax` are shown (the tail bin is left out). By default, all
        regions are drawn as filled steps on one axis, which suits a
        few regions; with `panels`, each gets its own panel, laid
        out side by side (at most 4 per row).

        Parameters
        ----------
        dataset : SimDataset
            The dataset holding the histograms.
        regions : str or iterable of str
            The region(s) to plot, in order.
        name : str, default "linker_hist"
            The key of the histograms, as passed to `compute_linker_hist`.
        mols : iterable of int or dict, optional
            The molecules to pool. If None (default), all molecules. With
            several regions, a dict keyed by region (regions not in it use
            all molecules; extra keys are ignored).
        panels : bool, default False
            If True, one panel per region; otherwise all on one axis.
        sharey : bool, default True
            Whether the panels share the y-axis. Only used if `panels` is
            True.
        density : bool, default True
            If True, plot the fraction of linkers (up to `lmax`) of each
            length, so that regions with different numbers of
            molecules can be compared. If False, plot the expected number
            of linkers of each length per molecule with data.
        plot_stats : bool, default True
            Whether to show the mean and standard deviation of the linker
            lengths (as from `extract_linker_stats` with `pooled=True`),
            in the legend or, with `panels`, in each panel.
        logy : bool, default False
            Whether to use a logarithmic y-axis.
        out_file : str or Path, optional
            Path to save the generated figure. Directories are created if
            they do not exist.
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
        KeyError
            If no histogram is stored under `name` for a region.
        ValueError
            If `regions` is empty, if `mols` is not a dict with several
            regions or is out of range, or if `figsize` is not two
            positive numbers.

        Warns
        -----
        UserWarning
            If more than 10 regions are plotted in one figure, or a
            region has no linkers up to `lmax` (it is then not
            plotted).
        """
        regions = _region_list(regions)
        mols = _per_region(mols, regions, "mols")
        _check_figsize(figsize)
        if len(regions) > _MAX_PANELS:
            _warn(
                f"plotting {len(regions)} regions in one figure; "
                "consider fewer regions, or one figure per region with "
                "out_file"
            )
        ana = SimAnalysis()
        how = "sum" if density else "mean"
        curves = {}
        for region in regions:
            pooled = ana.pool_linker_hist(
                dataset, regions=region, name=name, mols=mols[region], how=how
            )
            values = pooled[region].to_numpy()[:-1]
            total = np.nansum(values)
            if not total > 0:
                _warn(
                    f"no linkers up to lmax for region '{region}'; not plotted"
                )
                continue
            curves[region] = values / total if density else values
        stats = None
        if plot_stats and curves:
            stats = ana.extract_linker_stats(
                dataset,
                regions=list(curves),
                name=name,
                mols={r: mols[r] for r in curves},
                pooled=True,
            )

        ylabel = "Fraction of linkers" if density else "Linkers per molecule"
        if panels:
            fig, axes = self._linker_panels(len(regions), sharey, figsize)
            for ax, region in zip(axes, regions):
                ax.set_title(region)
                if region not in curves:
                    continue
                self._draw_linker_curve(ax, curves[region], "C0", None)
                if stats is not None:
                    ax.text(
                        0.97,
                        0.95,
                        _linker_stats_text(stats.loc[region], "\n"),
                        transform=ax.transAxes,
                        ha="right",
                        va="top",
                    )
            if len(regions) > 1:
                fig.supxlabel("Linker length [bp]")
                fig.supylabel(ylabel)
            else:
                axes[0].set_xlabel("Linker length [bp]")
                axes[0].set_ylabel(ylabel)
        else:
            fig, ax = plt.subplots(figsize=figsize)
            axes = [ax]
            for i, region in enumerate(regions):
                if region not in curves:
                    continue
                label = region
                if stats is not None:
                    text = _linker_stats_text(stats.loc[region], ", ")
                    label = f"{region} ({text})"
                color = f"C{i % 10}"
                self._draw_linker_curve(ax, curves[region], color, label)
            ax.set_xlabel("Linker length [bp]")
            ax.set_ylabel(ylabel)
            if curves:
                ax.legend(frameon=False)
        if logy:
            for ax in axes:
                ax.set_yscale("log")
        return _finish(fig, show, out_file)

    def _linker_panels(self, npanel, sharey, figsize=None):
        """
        Create one panel per region, at most 4 per row.

        Parameters
        ----------
        npanel : int
            The number of panels.
        sharey : bool
            Whether the panels share the y-axis.
        figsize : (float, float), optional
            Size of the whole figure in inches; None for the default.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure.
        axes : list of matplotlib.axes.Axes
            The visible axes, in reading order.
        """
        ncols = min(npanel, _PANELS_PER_ROW)
        nrows = -(-npanel // ncols)
        width, height = plt.rcParams["figure.figsize"]
        scale = 1.0 if npanel == 1 else 0.6
        fig, grid = plt.subplots(
            nrows,
            ncols,
            sharex=True,
            sharey=sharey,
            squeeze=False,
            figsize=_figsize(
                figsize, (width * scale * ncols, height * scale * nrows)
            ),
            layout="constrained",
        )
        for idx in range(npanel, nrows * ncols):
            grid.flat[idx].set_visible(False)
            grid.flat[idx - ncols].tick_params(labelbottom=True)
        return fig, list(grid.flat[:npanel])

    def _draw_linker_curve(self, ax, values, color, label):
        """Draw one linker histogram (bins 0 to lmax) as a filled step."""
        lengths = np.arange(len(values))
        ax.step(lengths, values, where="mid", color=color, label=label)
        ax.fill_between(
            lengths, values, step="mid", color=color, alpha=0.25, lw=0
        )
        ax.set_xlim(0, len(values) - 1)


def _linker_stats_text(row, sep):
    """Format the mean and standard deviation of a linker stats row."""
    return f"mean {row['mean']:.1f} bp{sep}SD {row['sd']:.1f} bp"
