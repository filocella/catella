# _view.py

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from catella._analysis_io import _LazyArray
from catella.experiment.methdata import (
    _SOURCE_NAMES,
    LazyRawDataMap,
    MethPrintExperiment,
)
from catella.h5_array import H5Array
from catella.simulation.results import SimDataset

_MAX_REGIONS = 5
_INDENT = "  "


def detect_kind(path: str | Path) -> str:
    """
    Detect whether an HDF5 file holds an experiment or a dataset.

    Parameters
    ----------
    path : str or pathlib.Path
        The HDF5 file.

    Returns
    -------
    str
        "experiment" for a MethPrintExperiment file, "dataset" for a
        SimDataset file.

    Raises
    ------
    ValueError
        If the file is not HDF5 or has neither layout.
    """
    msg = (
        f"cannot detect file kind of {path}; expected a "
        "MethPrintExperiment or SimDataset file"
    )
    try:
        with h5py.File(str(path), "r") as f:
            if "metadata" in f:
                return "dataset"
            if "raw_data" in f:
                return "experiment"
    except OSError as err:
        raise ValueError(msg) from err
    raise ValueError(msg)


def describe(
    obj: MethPrintExperiment | SimDataset,
    path: str | Path,
    regions: list[str] | None = None,
) -> str:
    """
    Describe the contents of a loaded experiment or dataset.

    Lists the metadata, the regions, the analysis entries and subsets
    of each region, and the global analysis entries. With more than
    `_MAX_REGIONS` selected regions, the per-region sections are
    summarized across regions.

    Parameters
    ----------
    obj : MethPrintExperiment or SimDataset
        The loaded object.
    path : str or pathlib.Path
        The file `obj` was loaded from.
    regions : list of str, optional
        The regions to describe. All regions if None.

    Returns
    -------
    str
        The description.

    Raises
    ------
    ValueError
        If a region in `regions` is not in `obj`.
    """
    regions = _select_regions(obj, regions)
    sizes = _region_sizes(obj)
    is_exp = isinstance(obj, MethPrintExperiment)
    parts = [f"{'EXPERIMENT' if is_exp else 'DATASET'}: {path}"]
    parts.append(_section("METADATA", _kv_block(_metadata(obj, path))))
    if is_exp and (filtered := _filter_section(path, regions)):
        parts.append(filtered)
    if not is_exp:
        parts.append(_section("SETTINGS", _kv_block(_settings(obj))))
    parts.append(_section("REGIONS", _regions_table(obj, regions)))
    if len(regions) <= _MAX_REGIONS:
        for region in regions:
            body = "\n\n".join(
                [
                    _section("ANALYSIS", _analysis_table(obj, region)),
                    _section("SUBSETS", _subsets_table(obj, region)),
                ]
            )
            parts.append(_section(f"REGION {region}", "\n" + body))
    else:
        analysis = _analysis_summary(obj, regions, sizes)
        parts.append(_section("ANALYSIS", analysis))
        parts.append(_section("SUBSETS", _subsets_summary(obj, regions)))
    parts.append(_section("GLOBAL ANALYSIS", _global_table(obj)))
    return "\n\n".join(parts)


def _select_regions(obj, regions):
    """Return `regions` checked against `obj`, or all its regions."""
    available = list(obj.regions)
    if regions is None:
        return available
    for region in regions:
        if region not in available:
            msg = (
                f"region '{region}' not in file; available: "
                f"{_truncate_names(available)}"
            )
            raise ValueError(msg)
    return list(regions)


def _truncate_names(names, n=_MAX_REGIONS):
    """Join `names`, keeping the first `n` and counting the rest."""
    names = list(names)
    text = ", ".join(names[:n])
    if len(names) > n:
        text += f", ... {len(names) - n} more"
    return text


def _section(title, body):
    """Return `body` indented under `title`."""
    lines = body.splitlines() or ["(none)"]
    indented = [_INDENT + line if line else "" for line in lines]
    return "\n".join([title, *indented])


def _kv_block(pairs):
    """Format `(key, value)` pairs as aligned lines."""
    if not pairs:
        return ""
    width = max(len(key) for key, _ in pairs)
    return "\n".join(f"{key:<{width}}  {value}" for key, value in pairs)


def _table(rows, columns):
    """Format `rows` as a table with `columns` headers, or ""."""
    if not rows:
        return ""
    cells = [list(columns)] + [[_cell(v) for v in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(columns))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip()
        for row in cells
    )


def _cell(value):
    """Format one table cell; missing values print as "-"."""
    return "-" if value is None or pd.isna(value) else str(value)


def _file_attrs(path, group):
    """Return the attrs of `group` in the file at `path` ("" is root)."""
    with h5py.File(str(path), "r") as f:
        target = f[group] if group else f
        return dict(target.attrs)


def _metadata(obj, path):
    """Return the file-level metadata of `obj` as `(key, value)` pairs."""
    if isinstance(obj, MethPrintExperiment):
        mtase = None if obj.mtase is None else ",".join(obj.mtase)
        return [
            ("mtase", mtase),
            ("wrap", obj.wrap),
            ("strand_source", obj.strand_source),
        ]
    attrs = _file_attrs(path, "metadata")
    raw_dir = attrs.get("raw_path", attrs.get("raw_dir"))
    return [
        ("method", obj.method),
        ("nsim", obj.nsim),
        ("seed", obj.seed),
        ("nan_fill", obj.nan_fill),
        ("occupy_read_ends", obj.occupy_read_ends),
        ("has_edata", obj.has_edata),
        ("raw_dir", raw_dir),
    ]


def _filter_section(path, regions):
    """Return the FILTER section of a filtered experiment file, or None."""
    attrs = _file_attrs(path, "")
    if not attrs.get("filter_counts"):
        return None
    counts = json.loads(attrs["filter_counts"])
    sources = [
        s
        for s in _SOURCE_NAMES
        if any(s in counts.get(r, {}) for r in regions)
    ]
    shown = regions[:_MAX_REGIONS]
    rows = [
        (r, *(_ratio(counts.get(r, {}).get(s)) for s in sources))
        for r in shown
    ]
    if len(regions) > 1:
        sums = []
        for s in sources:
            pairs = [counts[r][s] for r in regions if s in counts.get(r, {})]
            sums.append(_ratio([sum(p[i] for p in pairs) for i in (0, 1)]))
        rows.append(("(all)", *sums))
    table = _table(rows, ["region", *sources]) + _more_note(regions, shown)
    kv = _kv_block(
        [
            ("filtered_from", attrs.get("filtered_from") or "-"),
            ("filter_subset", attrs.get("filter_subset") or "-"),
        ]
    )
    body = kv + "\n\n" + _section("COUNTS (kept/original)", table)
    return _section("FILTER", body)


def _ratio(pair):
    """Format a `[kept, original]` pair as `kept/original`, or None."""
    return None if pair is None else f"{pair[0]}/{pair[1]}"


def _more_note(regions, shown):
    """Return the note on regions left out of a table, or ""."""
    more = len(regions) - len(shown)
    return f"\n... {more} more (pass --region to select)" if more else ""


def _settings(ds):
    """Return the non-None simulation settings as `(key, value)` pairs."""
    pairs = []
    for key, value in dict(ds.settings).items():
        if value is None:
            continue
        if isinstance(value, dict):
            value = "per region"
        pairs.append((key, value))
    return pairs


def _exp_nmol(exp, region):
    """Return the number of test molecules of `region`, or None."""
    raw = exp._raw_data
    # Count from the file without loading the region's calls
    if isinstance(raw, LazyRawDataMap):
        return raw.nmol(region, "test")
    src = raw[region].sources.get("test")
    return None if src is None else src.nmol


def _region_sizes(obj):
    """Return `{region: (nmol, nbp)}` of `obj`."""
    if isinstance(obj, MethPrintExperiment):
        nbp = obj.region_coords["nbp"]
        return {r: (_exp_nmol(obj, r), int(nbp[r])) for r in obj.regions}
    return {r: (int(obj.nmol[r]), int(obj.nbp[r])) for r in obj.regions}


def _regions_table(obj, regions):
    """Return the regions table, truncated past `_MAX_REGIONS` rows."""
    shown = regions[:_MAX_REGIONS] if len(regions) > _MAX_REGIONS else regions
    if isinstance(obj, MethPrintExperiment):
        coords = obj.region_coords
        rows = [
            (
                r,
                coords.at[r, "ref_chrom"],
                coords.at[r, "ref_start"],
                coords.at[r, "ref_end"],
                coords.at[r, "ref_strand"],
                coords.at[r, "nbp"],
                _exp_nmol(obj, r),
            )
            for r in shown
        ]
        columns = ["region", "chrom", "start", "end", "strand", "nbp"]
        text = _table(rows, [*columns, "nmol (test)"])
    else:
        llink = dict(obj.settings)["llink"]
        per_region = isinstance(llink, dict)
        rows = [
            (r, obj.nbp[r], obj.nmol[r], *([llink[r]] if per_region else []))
            for r in shown
        ]
        columns = ["region", "nbp", "nmol", *(["llink"] if per_region else [])]
        text = _table(rows, columns)
    return text + _more_note(regions, shown)


def _entry_info(entry):
    """Return `(type, shape, dtype)` of an analysis entry."""
    if isinstance(entry, H5Array):
        return "H5Array", tuple(entry.shape), str(entry.dtype)
    if isinstance(entry, (np.ndarray, _LazyArray)):
        return "ndarray", tuple(entry.shape), str(entry.dtype)
    return "DataFrame", tuple(entry.shape), "-"


def _shape_text(shape):
    """Format a shape as `n1 x n2 x ...`."""
    return " x ".join(str(n) for n in shape)


def _entries_table(entries):
    """Format an AnalysisMap as a table, without reading its entries."""
    rows = []
    for key, entry in entries._raw_items():
        kind, shape, dtype = _entry_info(entry)
        rows.append((key, kind, _shape_text(shape), dtype))
    return _table(rows, ["key", "type", "shape", "dtype"])


def _analysis_table(obj, region):
    """Return the analysis table of one region."""
    return _entries_table(obj.analysis[region])


def _global_table(obj):
    """Return the global analysis table."""
    return _entries_table(obj.global_analysis)


def _subsets_table(obj, region):
    """Return the subsets table of one region."""
    rows = [
        (key, int(arr.sum()), arr.size)
        for key, arr in obj.subsets[region].items()
    ]
    return _table(rows, ["name", "kept", "total"])


def _common(values):
    """Return the single value of `values`, or "varies"."""
    values = set(values)
    return values.pop() if len(values) == 1 else "varies"


def _analysis_summary(obj, regions, sizes):
    """Return the analysis table summarized across `regions`."""
    infos = {}
    for region in regions:
        for key, entry in obj.analysis[region]._raw_items():
            infos.setdefault(key, {})[region] = _entry_info(entry)
    rows = []
    for key, by_region in infos.items():
        kinds = [info[0] for info in by_region.values()]
        shapes = {r: info[1] for r, info in by_region.items()}
        dtypes = [info[2] for info in by_region.values()]
        if len(set(shapes.values())) == 1:
            shape = _shape_text(next(iter(shapes.values())))
        elif all(shapes[r] == sizes[r] for r in shapes):
            shape = "nmol x nbp"
        else:
            shape = "varies"
        count = f"{len(by_region)}/{len(regions)}"
        rows.append((key, _common(kinds), count, shape, _common(dtypes)))
    return _table(rows, ["key", "type", "regions", "shape", "dtype"])


def _subsets_summary(obj, regions):
    """Return the subsets table summarized across `regions`."""
    totals = {}
    for region in regions:
        for key, arr in obj.subsets[region].items():
            count, kept, total = totals.get(key, (0, 0, 0))
            totals[key] = (count + 1, kept + int(arr.sum()), total + arr.size)
    rows = [
        (key, f"{count}/{len(regions)}", f"{kept}/{total}")
        for key, (count, kept, total) in totals.items()
    ]
    return _table(rows, ["name", "regions", "kept/total"])


def preview(
    obj: MethPrintExperiment | SimDataset,
    key: str,
    regions: list[str] | None = None,
    use_global: bool = False,
    head: int = 10,
) -> str:
    """
    Show the first rows of one analysis entry.

    Parameters
    ----------
    obj : MethPrintExperiment or SimDataset
        The loaded object.
    key : str
        The analysis key.
    regions : list of str, optional
        The regions whose `analysis[region][key]` to show, up to
        `_MAX_REGIONS` of them; regions without `key` are skipped with
        a note. All regions if None. Ignored if `use_global` is True.
    use_global : bool, default False
        Show `global_analysis[key]` instead.
    head : int, default 10
        The number of rows to show. Only these rows are read from an
        H5Array or a saved NumPy array; a NumPy array with more than 2
        dimensions shows its first `head` entries along the first axis.

    Returns
    -------
    str
        The preview.

    Raises
    ------
    ValueError
        If `head` is not positive, a region is not in `obj`, or `key`
        is not found; the message says where `key` is, if anywhere.
    """
    if head < 1:
        raise ValueError(f"head must be positive, got {head}")
    holders = [r for r in obj.regions if key in obj.analysis[r]]
    if use_global:
        if key in obj.global_analysis:
            entry = obj.global_analysis._raw(key)
            return _preview_entry(f"global_analysis/{key}", entry, head)
        if holders:
            msg = (
                f"key '{key}' not in global_analysis; found in analysis "
                f"of regions {_truncate_names(holders)}; drop --global"
            )
            raise ValueError(msg)
        raise ValueError(_not_found(obj, key))
    selected = _select_regions(obj, regions)
    have = [r for r in selected if r in holders]
    if not have:
        raise ValueError(_missing_message(obj, key, selected, holders))
    parts = [
        _preview_entry(f"analysis/{r}/{key}", obj.analysis[r]._raw(key), head)
        for r in have[:_MAX_REGIONS]
    ]
    if len(have) > _MAX_REGIONS:
        more = len(have) - _MAX_REGIONS
        parts.append(f"... {more} more regions; pass --region")
    missing = [r for r in selected if r not in holders]
    if missing:
        parts.append(f"{key} not in regions: {_truncate_names(missing)}")
    return "\n\n".join(parts)


def _missing_message(obj, key, selected, holders):
    """Return the error message for `key` absent from `selected`."""
    if key in obj.global_analysis:
        return (
            f"key '{key}' not in analysis; found in global_analysis; "
            "pass --global"
        )
    if holders:
        noun = "region" if len(selected) == 1 else "regions"
        return (
            f"key '{key}' not in analysis of {noun} "
            f"{_truncate_names(selected)}"
        )
    return _not_found(obj, key)


def _not_found(obj, key):
    """Return the error message for `key` found nowhere in analysis."""
    if any(key in obj.subsets[r] for r in obj.regions):
        return (
            f"'{key}' is a subset, not an analysis key; subsets are "
            "shown in the listing"
        )
    return f"key '{key}' not found"


def _preview_entry(label, entry, head):
    """Format the first `head` rows of one entry under a header line."""
    kind, shape, dtype = _entry_info(entry)
    nrow = min(head, shape[0])
    if kind == "ndarray":
        body = _ndarray_head(entry, nrow)
    else:
        if kind == "H5Array":
            df = pd.DataFrame(
                entry[:nrow], index=entry.index[:nrow], columns=entry.columns
            )
        else:
            df = entry.head(nrow)
        if kind == "DataFrame" and shape[0] == 1:
            df = df.T
        body = _render(df, max(nrow, 60))
    info = _shape_text(shape) + ("" if dtype == "-" else f", {dtype}")
    rows = f"first {nrow} row" + ("" if nrow == 1 else "s")
    return f"{label}  ({info}; {rows})\n\n{body}"


def _ndarray_head(entry, nrow):
    """Format the first `nrow` rows of an ndarray entry."""
    if isinstance(entry, _LazyArray):
        rows = entry.head(nrow)
    else:
        rows = entry[:nrow]
    if rows.ndim > 2:
        return np.array2string(rows, max_line_width=79)
    return _render(pd.DataFrame(rows), max(nrow, 60))


def _render(df, max_rows, width=79):
    """Render `df` on one block, dropping columns until it fits `width`."""
    for ncol in range(10, 1, -1):
        with pd.option_context(
            "display.expand_frame_repr",
            False,
            "display.max_columns",
            ncol,
            "display.max_rows",
            max_rows,
        ):
            lines = [line.rstrip() for line in str(df).splitlines()]
        if max(len(line) for line in lines) <= width:
            break
    return "\n".join(lines)
