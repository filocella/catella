# cli.py

import json
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

import catella
from catella import _view
from catella.experiment.methdata import MethPrintExperiment
from catella.simulation.results import SimDataset

app = typer.Typer(help="Nucleosome Positioning from Methylation Footprinting")


def _load_source(source_file: Path):
    """Load an experiment or dataset file; its type is read from it."""
    try:
        return catella.load(source_file)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from err


def figsize_parser(value: str | None):
    if value is None:
        return None
    try:
        width, height = (float(v) for v in value.split(","))
    except ValueError:
        raise typer.BadParameter(
            f"figsize must be W,H in inches, got {value!r}"
        )
    return width, height


# Option of the plots: whole-figure size in inches
_Figsize = Annotated[
    str | None,
    typer.Option(
        callback=figsize_parser,
        help="Figure width,height in inches (e.g. 10,3)",
    ),
]


def vlines_parser(value: str | None):
    if value is None:
        return None
    try:
        return [float(v) for v in value.split(",")]
    except ValueError:
        raise typer.BadParameter(
            f"vlines must be comma-separated numbers, got {value!r}"
        )


def _bound_parser(part: str):
    """One side of a range: None if empty, "q%" kept as str, else float."""
    if not part:
        return None
    if part.endswith("%"):
        float(part[:-1])
        return part
    return float(part)


def range_parser(value: str | None):
    if value is None:
        return None
    parts = [p.strip() for p in value.split(",")]
    try:
        if len(parts) != 2:
            raise ValueError
        return tuple(_bound_parser(p) for p in parts)
    except ValueError:
        raise typer.BadParameter(
            f"range must be 'lo,hi' (numbers or 'q%') with an empty side "
            f"for no bound, got {value!r}"
        )


def score_range_parser(value: str | None):
    return "mad" if value == "mad" else range_parser(value)


def qc_vlines_parser(value: str | None):
    if value is None or value == "mad":
        return value
    try:
        bounds = [_bound_parser(p.strip()) for p in value.split(",")]
    except ValueError:
        raise typer.BadParameter(
            f"vlines must be 'mad' or comma-separated numbers and 'q%', "
            f"got {value!r}"
        )
    return [b for b in bounds if b is not None]


# Option of the position plots: dashed vertical lines
_Vlines = Annotated[
    str | None,
    typer.Option(
        callback=vlines_parser,
        help="Positions to mark with dashed lines, e.g. 100,250; "
        "genomic with region coordinates, else 0-based",
    ),
]

_Dendro = Annotated[
    bool | None,
    typer.Option(
        help="Draw the dendrogram of --link-mat; rows stay sorted "
        "either way (default: draw unless --subset)"
    ),
]

# Option of the simulation plots: a subset of the dataset
_SimSubset = Annotated[
    str | None,
    typer.Option(
        help="Subset name in the dataset's subsets; leave out the "
        "molecules it drops"
    ),
]


# Option of the simulation plots: an experiment file for genomic labels
_CoordsFrom = Annotated[
    Path | None,
    typer.Option(
        help="Experiment file whose region coordinates label positions",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
]


def _region_coords(exp_file: Path | None) -> pd.DataFrame | None:
    """The `region_coords` of an experiment file, or None."""
    if exp_file is None:
        return None
    exp = MethPrintExperiment.load(exp_file)
    try:
        return exp.region_coords
    finally:
        exp.close()


# Helper to parse a comma-separated option value into a list. Used as
# a `callback` (not `parser`) so it runs once on the final string
# value; `typer.Option(parser=...)` on a list[T]-typed option instead
# treats each flag occurrence as one parsed item and wraps the results
# in an outer list, which double-wraps a parser that already returns a
# list from a single occurrence.
def csv_parser[T](
    target_type: type[T],
) -> Callable[[str | None], list[T] | None]:
    def parser(value: str | None) -> list[T] | None:
        if value is None:
            return None
        if not value:
            return []
        return [target_type(item.strip()) for item in value.split(",")]

    return parser


def fill_nan_parser(value: str | None):
    if value is None:
        return None
    if value == "mean":
        return value
    try:
        return float(value)
    except ValueError:
        raise typer.BadParameter("fill_nan must be 'mean' or a number")


def eta_parser(value: str | None):
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        raise typer.BadParameter(
            "eta must be a number, or a JSON object of channel name "
            'to number, e.g. \'{"A": 0.9, "HCG": 0.7}\''
        )


@app.command(name="load_raw")
def load_raw(
    chromsize: Annotated[
        Path,
        typer.Argument(
            help="Chromosome sizes file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    test_file: Annotated[
        Path,
        typer.Argument(
            help="Primary methylation file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    out_file: Annotated[
        Path,
        typer.Argument(
            help="Path to save results", file_okay=True, dir_okay=False
        ),
    ],
    unmeth_file: Annotated[
        Path | None,
        typer.Option(
            help="Unmethylated control file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    meth_file: Annotated[
        Path | None,
        typer.Option(
            help="Methylated control file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    fasta_file: Annotated[
        Path | None,
        typer.Option(
            help="Reference FASTA file (required by compute_model_prob)",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ] = None,
    mtase: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Methyltransferase(s): A, CG, GC"
        ),
    ] = None,
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="Chromosomes to load, or a BED file of regions",
        ),
    ] = None,
    wrap: Annotated[
        bool, typer.Option(help="Wrap relative to center")
    ] = False,
    colidx: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(int),
            help="ModKit column indices (6, or 8 with alignment start/end)",
        ),
    ] = None,
    max_nmol: Annotated[
        int | None, typer.Option(help="Max molecules per region")
    ] = None,
    balance_strand: Annotated[
        bool,
        typer.Option(help="Sample +/- strand molecules 50:50 (max-nmol)"),
    ] = False,
    seed: Annotated[
        int | None, typer.Option(help="Seed for molecule sampling")
    ] = None,
    tmp_dir: Annotated[
        Path | None,
        typer.Option(
            help="Scratch directory",
            exists=True,
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
    chunk_size: Annotated[
        int, typer.Option(help="Rows read per streamed chunk")
    ] = 250000,
    max_cached_regions: Annotated[
        int, typer.Option(help="Max regions' raw data kept in memory")
    ] = 1,
    nworker: Annotated[
        int, typer.Option(help="Processes reading each raw data file")
    ] = 1,
    min_gap: Annotated[
        int,
        typer.Option(
            min=0, help="Min deletion (bp) recorded as a read gap; 0 = off"
        ),
    ] = 20,
    gaps_bed: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="BED12 file(s) of read blocks (bamtobed -bed12 -splitD)",
        ),
    ] = None,
    min_overlap: Annotated[
        int,
        typer.Option(min=0, help="Min read overlap (bp) with a region"),
    ] = 0,
    count_5hmc: Annotated[
        bool,
        typer.Option(
            "--count-5hmc",
            help="Count 5hmC calls as modified C for CG/GC (summed)",
        ),
    ] = False,
):
    """
    Load raw methylation footprinting data into a MethPrintExperiment.
    """
    is_bed = regions is not None and len(regions) == 1
    if is_bed and Path(regions[0]).is_file():
        regions = regions[0]
    exp = catella.load_raw(
        chromsize=chromsize,
        test_file=test_file,
        unmeth_file=unmeth_file,
        meth_file=meth_file,
        fasta_file=fasta_file,
        mtase=mtase,
        regions=regions,
        wrap=wrap,
        colidx=colidx,
        max_nmol=max_nmol,
        balance_strand=balance_strand,
        seed=seed,
        chunk_size=chunk_size,
        tmp_dir=tmp_dir,
        max_cached_regions=max_cached_regions,
        nworker=nworker,
        min_gap=min_gap or None,
        gaps_bed=gaps_bed,
        min_overlap=min_overlap,
        count_5hmc=count_5hmc,
    )
    exp.save(out_file)


@app.command(name="filter_mols")
def filter_mols(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    which: Annotated[
        str | None,
        typer.Option(
            help="test, meth, or unmeth; default evaluates every source"
        ),
    ] = None,
    channels: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="Channels as in qc, e.g. A,GC or GCH,GCG",
        ),
    ] = None,
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Regions to evaluate"
        ),
    ] = None,
    dropout: Annotated[
        str | None,
        typer.Option(
            callback=range_parser,
            help="Allowed no-signal fraction 'lo,hi', e.g. 0,0.8 or ,0.8; "
            "'q%' is the q-th percentile, e.g. ,95%",
        ),
    ] = None,
    mean_score: Annotated[
        str | None,
        typer.Option(
            callback=score_range_parser,
            help="Allowed mean mod_qual 'lo,hi', e.g. 0.02,0.06, 0.08, or "
            "5%,95%; or 'mad' for median +/- nmad MADs",
        ),
    ] = None,
    nmad: Annotated[
        float, typer.Option(help="Half-width of the 'mad' range in MADs")
    ] = 2.0,
    missing: Annotated[
        str,
        typer.Option(
            help="Mean score over called sites (skip) or all sites (zero)"
        ),
    ] = "skip",
    unmapped_strand: Annotated[
        str, typer.Option(help="union, drop, +, or -")
    ] = "union",
    method: Annotated[
        str, typer.Option(help="separate or aggregate")
    ] = "separate",
    subset: Annotated[
        str, typer.Option(help="Name for the stored subset")
    ] = "kept",
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    span: Annotated[
        str,
        typer.Option(help="Molecule stretch counted: full, calls or read"),
    ] = "full",
    drop_others: Annotated[
        bool,
        typer.Option(
            help="Drop every molecule of regions not in --regions"
        ),
    ] = False,
    remove: Annotated[
        bool,
        typer.Option(
            help="Write only the kept molecules (of --regions, if "
            "given) to --out-file (a new file, without analysis or "
            "subsets)"
        ),
    ] = False,
):
    """
    Flag molecules by dropout and/or mean methylation score.
    """
    if remove and out_file is None:
        raise typer.BadParameter(
            "--remove requires --out-file; the source file is never "
            "overwritten"
        )
    exp = MethPrintExperiment.load(source_file)
    catella.filter_mols(
        exp,
        which=which,
        channels=channels,
        regions=regions,
        dropout=dropout,
        mean_score=mean_score,
        nmad=nmad,
        missing=missing,
        unmapped_strand=unmapped_strand,
        method=method,
        subset=subset,
        span=span,
        drop_others=drop_others,
    )
    data_driven = mean_score == "mad" or any(
        isinstance(b, str)
        for pair in (dropout, mean_score)
        if isinstance(pair, tuple)
        for b in pair
    )
    if data_driven:
        tables = {
            (r, s): exp.analysis[r][f"{s}_{subset}_filter"]
            for r in exp.regions
            for s in ("test", "unmeth", "meth")
            if f"{s}_{subset}_filter" in exp.analysis[r]
        }
        if tables:
            df = pd.concat(tables, names=["region", "source"])
            df = df.reset_index(level=["region", "source"])
            typer.echo(
                df.to_csv(sep="\t", index=False, float_format="%.4g"),
                nl=False,
            )
    if remove:
        exp.save(out_file, subset=subset, regions=regions)
    else:
        exp.save(out_file)


@app.command(name="qc")
def qc(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    channels: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="Channels as in compute_model_prob, e.g. GCH,GCG or GC",
        ),
    ] = None,
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Regions to check"
        ),
    ] = None,
    percentiles: Annotated[
        str,
        typer.Option(
            callback=csv_parser(float),
            help="Dropout percentiles, e.g. 25,50,75",
        ),
    ] = "50",
    subset: Annotated[
        str | None,
        typer.Option(help="Dropout subset from filter_mols"),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option(min=1, help="Molecules per batch when counting calls"),
    ] = 20000,
    tsv_file: Annotated[
        Path | None,
        typer.Option(
            help="Optional path to also save the table as TSV",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Replace an existing qc table"
        ),
    ] = False,
    span: Annotated[
        str,
        typer.Option(help="Molecule stretch counted: full, calls or read"),
    ] = "full",
):
    """
    Summarize data quality per region and channel (model-free).
    """
    exp = MethPrintExperiment.load(source_file)
    df = catella.qc(
        exp,
        channels=channels,
        regions=regions,
        percentiles=percentiles,
        subset=subset,
        batch_size=batch_size,
        overwrite=overwrite,
        span=span,
    )
    typer.echo(df.to_csv(sep="\t", index=False), nl=False)
    if tsv_file is not None:
        df.to_csv(tsv_file, sep="\t", index=False)
    exp.save(out_file)


@app.command(name="plot_qc_ecdf")
def plot_qc_ecdf(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    regions: Annotated[
        str,
        typer.Argument(
            callback=csv_parser(str),
            help="Region(s) to plot (comma-separated)",
        ),
    ],
    metric: Annotated[
        str, typer.Option(help="QC metric: dropout or mean_score")
    ] = "dropout",
    missing: Annotated[
        str,
        typer.Option(
            help="Mean score over called sites (skip) or all sites (zero)"
        ),
    ] = "skip",
    which: Annotated[
        str | None, typer.Option(help="test, meth, or unmeth")
    ] = None,
    channels: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="Channels as in qc, e.g. A,GC or GCH,GCG",
        ),
    ] = None,
    unmapped_strand: Annotated[
        str, typer.Option(help="union, drop, +, or -")
    ] = "union",
    pooled: Annotated[
        bool, typer.Option(help="Plot the pooled 'all' channel")
    ] = True,
    split_by: Annotated[
        str | None,
        typer.Option(help="Split into panels by region, source, or channel"),
    ] = None,
    sharex: Annotated[
        bool, typer.Option(help="Share one x range across panels")
    ] = True,
    vlines: Annotated[
        str | None,
        typer.Option(
            callback=qc_vlines_parser,
            help="Metric values to mark with dashed lines, e.g. 0.1,0.8; "
            "'q%' for each curve's percentile, e.g. ,95%; or 'mad' for "
            "each curve's median +/- nmad MADs",
        ),
    ] = None,
    nmad: Annotated[
        float, typer.Option(help="Half-width of the 'mad' range in MADs")
    ] = 2.0,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Path to save the figure", file_okay=True, dir_okay=False
        ),
    ] = None,
    figsize: _Figsize = None,
    fontsize: Annotated[
        float | None,
        typer.Option(help="Base font size (points) of labels and ticks"),
    ] = None,
    show: Annotated[bool, typer.Option(help="Display the figure")] = True,
    span: Annotated[
        str,
        typer.Option(help="Molecule stretch counted: full, calls or read"),
    ] = "full",
    subset: Annotated[
        str | None,
        typer.Option(help="Plot only the molecules this subset keeps"),
    ] = None,
):
    """
    Plot the empirical CDF of a per-molecule QC metric per group.
    """
    exp = MethPrintExperiment.load(source_file)
    catella.plot_qc_ecdf(
        exp,
        regions=regions,
        metric=metric,
        missing=missing,
        which=which,
        channels=channels,
        unmapped_strand=unmapped_strand,
        pooled=pooled,
        split_by=split_by,
        sharex=sharex,
        vlines=vlines,
        nmad=nmad,
        out_file=out_file,
        figsize=figsize,
        fontsize=fontsize,
        show=show,
        span=span,
        subset=subset,
    )


@app.command(name="compute_empirical_prob")
def compute_empirical_prob(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    lnuc: Annotated[
        int, typer.Option(help="Nucleosome footprint / window size (bp)")
    ] = 147,
    prob_name: Annotated[
        str, typer.Option(help="Key for storing methylation probabilities")
    ] = "meth_prob",
    clip_low: Annotated[
        float | None, typer.Option(help="Lower clip percentile")
    ] = 0.1,
    clip_high: Annotated[
        float | None, typer.Option(help="Upper clip percentile")
    ] = 99.9,
    norm_by_strand: Annotated[
        bool | None, typer.Option(help="Normalize by strand")
    ] = False,
    fill_edge: Annotated[
        float, typer.Option(help="Probability for the unfilled trailing edge")
    ] = float("nan"),
    batch_size: Annotated[
        int, typer.Option(min=1, help="Molecules processed per batch")
    ] = 20000,
    percentile_sample_size: Annotated[
        int, typer.Option(help="Sample size for percentile estimation")
    ] = 100000,
    seed: Annotated[
        int | None, typer.Option(help="Seed for percentile subsampling")
    ] = None,
    subset: Annotated[
        str | None,
        typer.Option(help="Name of a prior filter_mols subset to apply"),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    span: Annotated[
        str,
        typer.Option(help="Molecule stretch counted: full, calls or read"),
    ] = "full",
):
    """
    Compute methylation probabilities via empirical normalization.
    """
    exp = MethPrintExperiment.load(source_file)
    catella.compute_empirical_prob(
        exp,
        lnuc=lnuc,
        prob_name=prob_name,
        clip_low=clip_low,
        clip_high=clip_high,
        norm_by_strand=norm_by_strand,
        fill_edge=fill_edge,
        batch_size=batch_size,
        percentile_sample_size=percentile_sample_size,
        seed=seed,
        subset=subset,
        span=span,
    )
    exp.save(out_file)


@app.command(name="compute_model_prob")
def compute_model_prob(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    prob_name: Annotated[
        str, typer.Option(help="Key for storing methylation probabilities")
    ] = "meth_prob",
    q_thres: Annotated[
        float | None,
        typer.Option(
            help="Binarize scores: 1 if at least this value, else 0. "
            "Omit to use the scores as they are."
        ),
    ] = None,
    channels: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str),
            help="Channel(s) to use as evidence: A, GCH, HCG, GCG, "
            "or merged GC (GCH+GCG) or CG (HCG+GCG) for in vitro data "
            "with a single C mtase (comma-separated). Omit to use all "
            "assayed channels, unmerged.",
        ),
    ] = None,
    eta: Annotated[
        str | None,
        typer.Option(
            callback=eta_parser,
            help="Log-odds correction for correlated sites. "
            "A number applies to every selected channel; a JSON object "
            "pins only the named channels, e.g. "
            '\'{"A": 0.9, "HCG": 0.7}\'. Omit to '
            "auto-estimate every channel (default).",
        ),
    ] = None,
    eta_max_lag: Annotated[
        int, typer.Option(help="Max lag (bp) for eta auto-estimation")
    ] = 10,
    store_rho: Annotated[
        bool | None,
        typer.Option(
            help="Store the lag-k autocorrelation rho(k) used in eta "
            "estimation"
        ),
    ] = False,
    nu: Annotated[
        float | None,
        typer.Option(
            help="Pseudo-count shrinkage strength; fitted by empirical "
            "Bayes if not given (controls only)"
        ),
    ] = None,
    rho_leak: Annotated[
        float | None,
        typer.Option(
            help="Leak fraction toward accessible-state rate; fitted "
            "if not given (controls only)"
        ),
    ] = None,
    min_rel_contrast: Annotated[
        float,
        typer.Option(
            help="Min relative contrast (kappa - tau) / kappa of a "
            "context after an EM fit to be informative"
        ),
    ] = 0.2,
    lnuc: Annotated[
        int, typer.Option(help="Nucleosome footprint / window size (bp)")
    ] = 147,
    lbin: Annotated[
        int, typer.Option(help="EM bin width (bp) (no-controls fit)")
    ] = 30,
    max_iters: Annotated[
        int, typer.Option(help="Max EM iterations (no-controls fit)")
    ] = 200,
    tol: Annotated[
        float, typer.Option(help="EM log-likelihood convergence tolerance")
    ] = 1e-8,
    fill_edge: Annotated[
        float, typer.Option(help="Probability for the unfilled trailing edge")
    ] = float("nan"),
    norm_by_strand: Annotated[
        bool | None, typer.Option(help="Normalize by strand")
    ] = False,
    span: Annotated[
        str,
        typer.Option(
            help="Molecule extent for reading uncalled sites: 'full' "
            "(whole fiber), 'read' (read extent) or 'calls' (first to "
            "last call)"
        ),
    ] = "full",
    batch_size: Annotated[
        int, typer.Option(min=1, help="Molecules processed per batch")
    ] = 20000,
    subset: Annotated[
        str | None,
        typer.Option(help="Name of a prior filter_mols subset to apply"),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Compute methylation probabilities via a calibrated log-odds model.
    """
    exp = MethPrintExperiment.load(source_file)
    catella.compute_model_prob(
        exp,
        prob_name=prob_name,
        q_thres=q_thres,
        channels=channels,
        eta=eta,
        eta_max_lag=eta_max_lag,
        store_rho=store_rho,
        nu=nu,
        rho_leak=rho_leak,
        min_rel_contrast=min_rel_contrast,
        lnuc=lnuc,
        lbin=lbin,
        max_iters=max_iters,
        tol=tol,
        fill_edge=fill_edge,
        norm_by_strand=norm_by_strand,
        span=span,
        batch_size=batch_size,
        subset=subset,
    )
    exp.save(out_file)


@app.command()
def run(
    regions: Annotated[
        str, typer.Option(callback=csv_parser(str), help="Region names")
    ],
    nsim: Annotated[int, typer.Option(help="Simulations per molecule")],
    settings: Annotated[
        Path,
        typer.Option(
            help="Simulation configuration file directory",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    exp_file: Annotated[
        Path,
        typer.Option(
            help="Experiment HDF5 file directory",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    out_dir: Annotated[
        Path,
        typer.Option(
            help="Output directory",
            exists=False,
            file_okay=False,
            dir_okay=True,
            readable=True,
        ),
    ],
    prob_name: Annotated[
        str, typer.Option(help="Methylation probability name in exp_file")
    ] = "meth_prob",
    dataset_name: Annotated[
        str, typer.Option(help="Dataset file name (no extension)")
    ] = "results",
    method: Annotated[
        str, typer.Option(help="Simulation engine: 'mcmc' or 'tm'")
    ] = "mcmc",
    out_types: Annotated[
        str | None,
        typer.Option(callback=csv_parser(str), help="energy,position..."),
    ] = "all",
    seed: Annotated[int | None, typer.Option(help="Random seed")] = None,
    mols: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(int),
            help="Molecule indices to simulate (all if omitted)",
        ),
    ] = None,
    nworker: Annotated[
        int | None, typer.Option(help="Number of processes")
    ] = 1,
    store_edata: Annotated[
        bool | None,
        typer.Option(help="Store the data energy of each molecule"),
    ] = True,
    fill_nan: Annotated[
        str | None,
        typer.Option(
            callback=fill_nan_parser,
            help="'mean' or a probability in [0, 1]; fills molecules "
            "that are nan at some nucleosome start positions (error "
            "if omitted)",
        ),
    ] = None,
    occupy_read_ends: Annotated[
        bool,
        typer.Option(
            help="Let nucleosomes occupy the unread DNA before and after "
            "each read; disable for reads covering their whole molecule"
        ),
    ] = True,
    verbose: Annotated[
        bool | None, typer.Option(help="Print progress")
    ] = True,
):
    """
    Execute a parallelized methylation simulation.
    """
    exp_data = MethPrintExperiment.load(exp_file)
    return catella.run(
        regions=regions,
        nsim=nsim,
        settings=settings,
        exp=exp_data,
        prob_name=prob_name,
        out_dir=out_dir,
        dataset_name=dataset_name,
        method=method,
        out_types=out_types,
        seed=seed,
        mols=mols if mols is not None else slice(None),
        nworker=nworker,
        store_edata=store_edata,
        fill_nan=fill_nan,
        occupy_read_ends=occupy_read_ends,
        verbose=verbose,
    )


@app.command(name="compute_occup")
def compute_occup(
    dataset_file: Annotated[
        Path,
        typer.Argument(
            help="Simulation dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    time: Annotated[
        int | None, typer.Option(help="Simulation time point")
    ] = None,
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Regions (all if omitted)"
        ),
    ] = None,
    occup_name: Annotated[
        str, typer.Option(help="Key to store occupancy")
    ] = "occup",
    mean_nnuc_name: Annotated[
        str, typer.Option(help="Key to store mean nucleosome count")
    ] = "mean_nnuc",
    compute_var: Annotated[
        bool,
        typer.Option(help="Also compute exact variance (method='tm' only)"),
    ] = False,
    var_nnuc_name: Annotated[
        str, typer.Option(help="Key to store nucleosome count variance")
    ] = "var_nnuc",
    var_occup_name: Annotated[
        str, typer.Option(help="Key to store occupancy variance")
    ] = "var_occup",
    nworker: Annotated[
        int, typer.Option(help="Number of processes (method='tm' only)")
    ] = 1,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite dataset_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Compute the nucleosome occupancy and mean nucleosome count.
    """
    dataset = SimDataset.load(dataset_file)
    catella.compute_occup(
        dataset,
        time=time,
        regions=regions,
        occup_name=occup_name,
        mean_nnuc_name=mean_nnuc_name,
        compute_var=compute_var,
        var_nnuc_name=var_nnuc_name,
        var_occup_name=var_occup_name,
        nworker=nworker,
    )
    dataset.save(out_file)


@app.command(name="compute_config")
def compute_config(
    dataset_file: Annotated[
        Path,
        typer.Argument(
            help="Simulation dataset HDF5 file (method='tm')",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    method: Annotated[
        str, typer.Option(help="'best_match' or 'most_likely'")
    ] = "best_match",
    gamma: Annotated[
        float | None,
        typer.Option(help="best_match weight of occupied sites (default 1)"),
    ] = None,
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Regions (all if omitted)"
        ),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option(help="Key prefix to store the calls (default: method)"),
    ] = None,
    nworker: Annotated[int, typer.Option(help="Number of processes")] = 1,
    tsv_file: Annotated[
        Path | None,
        typer.Option(
            help="Write the calls as TSV: region, mol, starts "
            "(comma-joined; empty if none, NA if no data)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite dataset_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Call one nucleosome configuration per molecule.
    """
    dataset = SimDataset.load(dataset_file)
    catella.compute_config(
        dataset,
        method=method,
        gamma=gamma,
        regions=regions,
        name=name,
        nworker=nworker,
    )
    if tsv_file is not None:
        key = method if name is None else name
        rows = []
        for region in regions or dataset.regions:
            configs = catella.extract_config(
                dataset, region=region, name=key
            )
            for mol, starts in enumerate(configs):
                text = (
                    "NA"
                    if starts is None
                    else ",".join(str(int(s)) for s in starts)
                )
                rows.append({"region": region, "mol": mol, "starts": text})
        pd.DataFrame(rows, columns=["region", "mol", "starts"]).to_csv(
            tsv_file, sep="\t", index=False
        )
    dataset.save(out_file)


@app.command()
def downsample(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment or dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    region: Annotated[str, typer.Argument(help="Region name")],
    key: Annotated[str, typer.Argument(help="Analysis key to downsample")],
    max_rows: Annotated[int, typer.Argument(help="Target number of rows")],
    how: Annotated[
        str, typer.Option(help="mean, sum, min, max, or stride")
    ] = "mean",
    batch_size: Annotated[
        int, typer.Option(min=1, help="Rows read per streamed chunk")
    ] = 20000,
    out_key: Annotated[
        str | None,
        typer.Option(
            help="Key to store the result (default: '<key>_downsampled')"
        ),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Downsample an analysis array and store the result under a new key.
    """
    obj = _load_source(source_file)
    data = obj.analysis[region][key]
    result = catella.downsample(
        data=data, max_rows=max_rows, how=how, batch_size=batch_size
    )
    name = out_key if out_key is not None else f"{key}_downsampled"
    obj.analysis[region][name] = pd.DataFrame(result)
    obj.save(out_file)


@app.command(name="sort_by_linkage")
def sort_by_linkage(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment or dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    regions: Annotated[
        str | None,
        typer.Option(
            callback=csv_parser(str), help="Region(s) to process"
        ),
    ] = None,
    data_name: Annotated[
        str | None, typer.Option(help="Analysis key to cluster")
    ] = None,
    config_name: Annotated[
        str | None,
        typer.Option(
            help="Name of compute_config calls to cluster by their "
            "footprints; dataset files only"
        ),
    ] = None,
    which: Annotated[
        str | None,
        typer.Option(
            help="Source of the molecules ('test', 'unmeth', or 'meth'): "
            "the raw data to cluster if --data-name is omitted, or the "
            "source the rows of --data-name belong to; default 'test', "
            "experiment files only"
        ),
    ] = None,
    subset: Annotated[
        str | None,
        typer.Option(
            help="Subset name of --which; the molecules it drops become "
            "all-NaN rows; experiment files only"
        ),
    ] = None,
    store_link_mat: Annotated[
        bool, typer.Option(help="Persist the linkage matrix")
    ] = True,
    link_mat_name: Annotated[
        str | None, typer.Option(help="Key to store the linkage matrix")
    ] = None,
    metric: Annotated[str, typer.Option(help="Distance metric")] = "euclidean",
    method: Annotated[str, typer.Option(help="Linkage method")] = "ward",
    batch_size: Annotated[
        int, typer.Option(min=1, help="Rows processed per batch")
    ] = 20000,
    fill_nan: Annotated[
        str | None,
        typer.Option(
            callback=fill_nan_parser,
            help="'mean' or a number; how to "
            "handle nan values before "
            "clustering",
        ),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Output file (default: overwrite source_file)",
            file_okay=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Cluster molecules by similarity and store the linkage matrix.

    Plots put their rows in its leaf order via --link-mat.
    """
    obj = _load_source(source_file)
    catella.sort_by_linkage(
        obj,
        regions=regions,
        data_name=data_name,
        config_name=config_name,
        which=which,
        subset=subset,
        store_link_mat=store_link_mat,
        link_mat_name=link_mat_name,
        metric=metric,
        method=method,
        batch_size=batch_size,
        fill_nan=fill_nan,
    )
    obj.save(out_file)


@app.command(name="plot_config")
def plot_config(
    regions: Annotated[
        str,
        typer.Argument(
            callback=csv_parser(str),
            help="Region(s) to plot (comma-separated)",
        ),
    ],
    dataset_file: Annotated[
        Path,
        typer.Argument(
            help="Simulation dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    name: Annotated[
        str | None,
        typer.Option(
            help="Key prefix of stored calls (raw configurations if omitted)"
        ),
    ] = None,
    mols: Annotated[
        list[int] | None,
        typer.Option(help="Molecule index to display (repeatable)"),
    ] = None,
    subset: _SimSubset = None,
    run: Annotated[
        int | None, typer.Option(help="MCMC run or TM sample (default 0)")
    ] = None,
    time: Annotated[
        int | None,
        typer.Option(help="MCMC time point (default: final frame)"),
    ] = None,
    max_rows: Annotated[
        int | None, typer.Option(help="Show at most this many rows")
    ] = None,
    downsample_how: Annotated[
        str, typer.Option(help="'stride', 'mean' or 'max'")
    ] = "stride",
    cmap: Annotated[
        str | None, typer.Option(help="Matplotlib colormap name")
    ] = None,
    plot_mean: Annotated[
        bool,
        typer.Option(help="Plot the share of molecules with a nucleosome"),
    ] = False,
    plot_edata: Annotated[
        bool, typer.Option(help="Plot the mean data energy")
    ] = False,
    link_mat: Annotated[
        str | None,
        typer.Option(
            help="Key of a linkage matrix (from sort_by_linkage) to order "
            "the rows by and draw as a dendrogram"
        ),
    ] = None,
    dendro: _Dendro = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Path to save the figure", file_okay=True, dir_okay=False
        ),
    ] = None,
    sharex: Annotated[
        bool,
        typer.Option(help="Put all panels on the longest region's scale"),
    ] = False,
    coords_from: _CoordsFrom = None,
    vlines: _Vlines = None,
    figsize: _Figsize = None,
    fontsize: Annotated[
        float | None,
        typer.Option(help="Base font size (points) of labels and ticks"),
    ] = None,
    show: Annotated[bool, typer.Option(help="Display the figure")] = True,
):
    """
    Plot one nucleosome configuration per molecule, for one or more
    regions.
    """
    if mols and len(regions) > 1:
        raise typer.BadParameter("--mols requires a single region")
    dataset = SimDataset.load(dataset_file)
    catella.plot_config(
        dataset,
        regions=regions,
        name=name,
        mols=mols,
        subset=subset,
        run=run,
        time=time,
        max_rows=max_rows,
        downsample_how=downsample_how,
        cmap=cmap,
        plot_mean=plot_mean,
        plot_edata=plot_edata,
        link_mat=link_mat,
        dendro=dendro,
        out_file=out_file,
        sharex=sharex,
        coords=_region_coords(coords_from),
        vlines=vlines,
        figsize=figsize,
        fontsize=fontsize,
        show=show,
    )


@app.command(name="plot_occup")
def plot_occup(
    regions: Annotated[
        str,
        typer.Argument(
            callback=csv_parser(str),
            help="Region(s) to plot (comma-separated)",
        ),
    ],
    dataset_file: Annotated[
        Path,
        typer.Argument(
            help="Simulation dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    time: Annotated[
        int | None,
        typer.Option(
            help="Time step to compute occupancy at, if not already present"
        ),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Path to save the figure", file_okay=True, dir_okay=False
        ),
    ] = None,
    occup_name: Annotated[
        str, typer.Option(help="Key of the occupancy data")
    ] = "occup",
    mols: Annotated[
        list[int] | None,
        typer.Option(help="Molecule index to display (repeatable)"),
    ] = None,
    subset: _SimSubset = None,
    cmap: Annotated[
        str | None, typer.Option(help="Matplotlib colormap name")
    ] = None,
    plot_mean: Annotated[
        bool, typer.Option(help="Plot the mean occupancy across molecules")
    ] = False,
    plot_edata: Annotated[
        bool, typer.Option(help="Plot the data energy")
    ] = False,
    link_mat: Annotated[
        str | None,
        typer.Option(
            help="Key of a linkage matrix (from sort_by_linkage) to order "
            "the rows by and draw as a dendrogram"
        ),
    ] = None,
    dendro: _Dendro = None,
    sharex: Annotated[
        bool,
        typer.Option(help="Put all panels on the longest region's scale"),
    ] = False,
    coords_from: _CoordsFrom = None,
    vlines: _Vlines = None,
    figsize: _Figsize = None,
    fontsize: Annotated[
        float | None,
        typer.Option(help="Base font size (points) of labels and ticks"),
    ] = None,
    show: Annotated[bool, typer.Option(help="Display the figure")] = True,
):
    """
    Visualize nucleosome occupancy for one or more regions.
    """
    if mols and len(regions) > 1:
        raise typer.BadParameter("--mols requires a single region")
    dataset = SimDataset.load(dataset_file)
    catella.plot_occup(
        dataset,
        regions=regions,
        time=time,
        out_file=out_file,
        occup_name=occup_name,
        mols=mols,
        subset=subset,
        cmap=cmap,
        plot_mean=plot_mean,
        plot_edata=plot_edata,
        link_mat=link_mat,
        dendro=dendro,
        sharex=sharex,
        coords=_region_coords(coords_from),
        vlines=vlines,
        figsize=figsize,
        fontsize=fontsize,
        show=show,
    )


@app.command(name="plot_meth")
def plot_meth(
    exp_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    regions: Annotated[
        str,
        typer.Argument(
            callback=csv_parser(str),
            help="Region(s) to plot (comma-separated)",
        ),
    ],
    key: Annotated[
        str | None,
        typer.Option(
            help="Analysis key to plot; if omitted, the raw data of "
            "--which is plotted"
        ),
    ] = None,
    value: Annotated[
        str,
        typer.Option(
            help="'prob' to plot values as given, or 'energy' to plot "
            "logit(values) centered at zero (needs --key)"
        ),
    ] = "prob",
    which: Annotated[
        str | None,
        typer.Option(
            help="Source of the molecules ('test', 'unmeth', or 'meth'): "
            "the raw data to plot, or the source the rows of --key "
            "belong to; default 'test'"
        ),
    ] = None,
    subset: Annotated[
        str | None,
        typer.Option(
            help="Subset name of --which; leave out the molecules it drops"
        ),
    ] = None,
    emax: Annotated[
        float | None,
        typer.Option(
            help="With --value energy: clamp energy to [-emax, emax] and "
            "use it as the default color scale range"
        ),
    ] = None,
    max_rows: Annotated[
        int | None,
        typer.Option(
            help="Downsample to at most this many rows before plotting"
        ),
    ] = None,
    downsample_how: Annotated[
        str, typer.Option(help="How to collapse rows when --max-rows is given")
    ] = "mean",
    vmin: Annotated[
        float | None,
        typer.Option(
            help="Lower color scale bound; with --value energy, combined "
            "with --vmax into a symmetric range centered at zero"
        ),
    ] = None,
    vmax: Annotated[
        float | None, typer.Option(help="Upper color scale bound")
    ] = None,
    cmap: Annotated[
        str | None, typer.Option(help="Matplotlib colormap name")
    ] = None,
    cbar_label: Annotated[
        str | None,
        typer.Option(help="Colorbar label; default depends on --value"),
    ] = None,
    out_file: Annotated[
        Path | None,
        typer.Option(
            help="Path to save the figure", file_okay=True, dir_okay=False
        ),
    ] = None,
    link_mat: Annotated[
        str | None,
        typer.Option(
            help="Key of a linkage matrix (from sort_by_linkage) to order "
            "the rows by and draw as a dendrogram"
        ),
    ] = None,
    dendro: _Dendro = None,
    sharex: Annotated[
        bool,
        typer.Option(help="Put all panels on the widest region's scale"),
    ] = False,
    coords: Annotated[
        bool,
        typer.Option(
            "--coords", help="Label positions in genomic coordinates"
        ),
    ] = False,
    vlines: _Vlines = None,
    figsize: _Figsize = None,
    fontsize: Annotated[
        float | None,
        typer.Option(help="Base font size (points) of labels and ticks"),
    ] = None,
    show: Annotated[bool, typer.Option(help="Display the figure")] = True,
):
    """
    Plot a methylation heatmap, as probability or energy, for one or
    more regions.
    """
    if value == "energy" and key is None:
        raise typer.BadParameter("--value energy requires --key")
    exp = MethPrintExperiment.load(exp_file)
    catella.plot_meth(
        exp,
        value=value,
        regions=regions,
        data_name=key,
        which=which,
        subset=subset,
        emax=emax,
        max_rows=max_rows,
        downsample_how=downsample_how,
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        cbar_label=cbar_label,
        out_file=out_file,
        link_mat=link_mat,
        dendro=dendro,
        sharex=sharex,
        coords=coords,
        vlines=vlines,
        figsize=figsize,
        fontsize=fontsize,
        show=show,
    )


def _load_for_view(source_file: Path):
    """Load `source_file`; a dataset without its raw data still loads."""
    try:
        return catella.load(source_file)
    except FileNotFoundError:
        # Only SimDataset.load raises it here, for a missing raw_dir
        typer.echo("raw_dir not found; raw data not needed by view", err=True)
        return catella.load(source_file, new_raw_dir=source_file.parent)


@app.command()
def view(
    source_file: Annotated[
        Path,
        typer.Argument(
            help="Experiment or dataset HDF5 file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    regions: Annotated[
        str | None,
        typer.Option(
            "--region",
            callback=csv_parser(str),
            help="Region names to show (all if omitted)",
        ),
    ] = None,
    key: Annotated[
        str | None,
        typer.Option(help="Analysis key whose first rows to show"),
    ] = None,
    use_global: Annotated[
        bool,
        typer.Option(
            "--global", help="Show --key from global_analysis instead"
        ),
    ] = False,
    head: Annotated[
        int | None,
        typer.Option(help="Rows of --key to show (default: 10)"),
    ] = None,
):
    """
    Show the metadata, regions, analysis and subsets of a file, or the
    first rows of one analysis entry (--key).
    """
    if use_global and key is None:
        raise typer.BadParameter("--global requires --key")
    if head is not None and key is None:
        raise typer.BadParameter("--head requires --key")
    if use_global and regions is not None:
        raise typer.BadParameter(
            "--global and --region are mutually exclusive"
        )
    try:
        with _load_for_view(source_file) as obj:
            if key is None:
                text = _view.describe(obj, source_file, regions=regions)
            else:
                text = _view.preview(
                    obj,
                    key,
                    regions=regions,
                    use_global=use_global,
                    head=10 if head is None else head,
                )
    except ValueError as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(text)


# Click adapter of `app`, used by sphinx-click for the CLI reference docs.
click_app = typer.main.get_command(app)


if __name__ == "__main__":
    app()
