import gzip
import itertools
import multiprocessing
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pytest
from catella import h5_utils
from catella._regions import Region, _RegionMap
from catella.experiment import _rawfile
from catella.experiment._ingest import (
    _RAW_COLUMN_SPEC,
    _CodeStats,
    _finish_scan,
    _GapTracker,
    _keep_regions,
    _merge_scan,
    _mol_strand_label,
    _scan_accepted_mols,
    _scan_chunk,
    _source_maps,
    _stream_in_parts,
    _stream_rows_to_staging,
    _whole_bases,
)
from catella.experiment._rawfile import (
    _bgzf_blocks,
    _decompress_once,
    _iter_csv_chunks,
    _read_ranges,
    _resolve_modkit_schema,
)
from catella.experiment._reference import (
    _ensure_fasta_index,
    _load_refseqs,
    _read_chromsize,
)

from tests._helpers.io import bgzf_block, write_bgzf


def _write(path, text):
    path.write_bytes(text.encode())
    return path


def _bgzf_text(nrow=300):
    rows = [f"r{i // 7}\t{i}\tchr1\t+\t0.{i % 10}\ta\n" for i in range(nrow)]
    return (_HEADER + "".join(rows)).encode()


def _decompress_outcome(path, tmp_path, nworker):
    out_dir = tmp_path / f"out{nworker}"
    out_dir.mkdir(exist_ok=True)
    try:
        scratch = _decompress_once(path, out_dir, nworker)
    except (OSError, ValueError) as err:
        return ("error", type(err), str(err))
    with open(scratch, "rb") as fh:
        return ("ok", fh.read())


class TestDecompressBgzf:
    @pytest.fixture(autouse=True)
    def _small_runs(self):
        with patch.object(_rawfile, "_BGZF_RUN_BYTES", 300):
            yield

    def _check(self, path, tmp_path, fast, nworkers=(3, 8)):
        serial = _decompress_outcome(path, tmp_path, 1)
        spy = patch.object(
            _rawfile, "_decompress_bgzf", wraps=_rawfile._decompress_bgzf
        )
        for nworker in nworkers:
            with spy as wrapped:
                got = _decompress_outcome(path, tmp_path, nworker)
            assert wrapped.called == fast
            assert got == serial
        return serial

    @pytest.mark.parametrize("block_size", [37, 500, 100000])
    def test_matches_serial(self, tmp_path, block_size):
        data = _bgzf_text()
        path = write_bgzf(tmp_path / "d.tsv.gz", data, block_size)
        serial = self._check(path, tmp_path, fast=True)
        assert serial == ("ok", data)

    def test_index_sums_to_file_and_data(self, tmp_path):
        data = _bgzf_text()
        path = write_bgzf(tmp_path / "d.tsv.gz", data, 37)
        offsets, sizes, isizes = _bgzf_blocks(path)
        assert offsets[0] == 0
        assert (offsets[1:] == offsets[:-1] + sizes[:-1]).all()
        assert offsets[-1] + sizes[-1] == path.stat().st_size
        assert isizes.sum() == len(data)
        assert isizes[-1] == 0

    def test_header_only(self, tmp_path):
        data = _HEADER.encode()
        path = write_bgzf(tmp_path / "d.tsv.gz", data)
        assert self._check(path, tmp_path, fast=True) == ("ok", data)

    def test_eof_block_only(self, tmp_path):
        path = write_bgzf(tmp_path / "d.tsv.gz", b"")
        assert self._check(path, tmp_path, fast=True) == ("ok", b"")

    def test_bc_subfield_not_first(self, tmp_path):
        data = _bgzf_text()
        blocks = [
            bgzf_block(data[i : i + 100], extra=b"XY\x02\x00zz")
            for i in range(0, len(data), 100)
        ]
        path = tmp_path / "d.tsv.gz"
        path.write_bytes(b"".join(blocks) + bgzf_block(b""))
        assert self._check(path, tmp_path, fast=True) == ("ok", data)

    def test_plain_gzip_falls_back(self, tmp_path):
        data = _bgzf_text()
        path = tmp_path / "d.tsv.gz"
        path.write_bytes(gzip.compress(data))
        assert _bgzf_blocks(path) is None
        assert self._check(path, tmp_path, fast=False) == ("ok", data)

    def test_plain_gzip_member_inside_falls_back(self, tmp_path):
        data = _bgzf_text()
        path = tmp_path / "d.tsv.gz"
        path.write_bytes(
            bgzf_block(data[:100])
            + gzip.compress(data[100:200])
            + bgzf_block(data[200:])
            + bgzf_block(b"")
        )
        assert _bgzf_blocks(path) is None
        assert self._check(path, tmp_path, fast=False) == ("ok", data)

    def test_trailing_bytes_fall_back(self, tmp_path):
        path = write_bgzf(tmp_path / "d.tsv.gz", _bgzf_text(), 100)
        path.write_bytes(path.read_bytes() + b"junk")
        assert _bgzf_blocks(path) is None
        self._check(path, tmp_path, fast=False)

    def test_truncated_file_falls_back(self, tmp_path):
        path = write_bgzf(tmp_path / "d.tsv.gz", _bgzf_text(), 100)
        path.write_bytes(path.read_bytes()[:-40])
        assert _bgzf_blocks(path) is None
        serial = self._check(path, tmp_path, fast=False)
        assert serial[0] == "error"

    def test_corrupt_block_raises_as_serial(self, tmp_path):
        path = write_bgzf(tmp_path / "d.tsv.gz", _bgzf_text(), 100)
        raw = bytearray(path.read_bytes())
        _, sizes, _ = _bgzf_blocks(path)
        crc_at = int(sizes[0] + sizes[1]) - 8
        raw[crc_at] ^= 0xFF
        path.write_bytes(bytes(raw))
        serial = self._check(path, tmp_path, fast=True)
        assert serial[0] == "error"

    def test_keyboard_interrupt_propagates(self, tmp_path):
        path = write_bgzf(tmp_path / "d.tsv.gz", _bgzf_text(), 100)
        with (
            patch.object(
                _rawfile.zlib, "decompress", side_effect=KeyboardInterrupt
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            _decompress_once(path, tmp_path, 3)


_REQUIRED = ["mol_id", "upos", "chrom", "strand", "mod_qual", "mod_code"]


def _track(chunks, nmol=1, min_gap=20, nbp=1000):
    tracker = _GapTracker(nmol, min_gap)
    for idx, ref, read in chunks:
        tracker.update(
            np.array(idx, dtype=np.int64),
            np.array(ref, dtype=np.int64),
            np.array(read, dtype=np.int64),
        )
    gaps, offset, n_bad = tracker.result(nbp)
    return gaps.tolist(), offset.tolist(), n_bad


class TestWholeBases:
    def _rows(self, keys):
        return pd.DataFrame(
            {
                "mol_id": [k[0] for k in keys],
                "upos": [k[1] for k in keys],
                "row": range(len(keys)),
            }
        )

    @pytest.mark.parametrize("size", [1, 2, 3, 7])
    def test_no_base_split_and_order_kept(self, size):
        keys = [("r0", 1), ("r0", 1), ("r0", 2), ("r1", 2), ("r1", 2),
                ("r1", 2), ("r1", 5)]
        df = self._rows(keys)
        chunks = [df.iloc[i:i + size] for i in range(0, len(df), size)]
        out = list(_whole_bases(chunks))
        assert pd.concat(out)["row"].tolist() == list(range(len(keys)))
        seen = set()
        for chunk in out:
            bases = set(zip(chunk["mol_id"], chunk["upos"]))
            assert not bases & seen
            seen |= bases

    def test_empty_chunks_skipped(self):
        df = self._rows([("r0", 1), ("r0", 2)])
        out = list(_whole_bases([df.iloc[:0], df, df.iloc[:0]]))
        assert pd.concat(out)["row"].tolist() == [0, 1]


class TestGapTracker:
    def test_plus_read_deletion(self):
        gaps, offset, n_bad = _track([([0, 0, 0], [10, 14, 60], [5, 9, 15])])
        assert gaps == [[15, 60]]
        assert offset == [0, 1]
        assert n_bad == 0

    def test_minus_read_deletion(self):
        gaps, _, _ = _track([([0, 0, 0], [10, 14, 60], [90, 86, 80])])
        assert gaps == [[15, 60]]

    def test_below_min_gap_ignored(self):
        gaps, offset, _ = _track([([0, 0], [10, 40], [0, 11])])
        assert gaps == []
        assert offset == [0, 0]

    def test_exactly_min_gap_recorded(self):
        gaps, _, _ = _track([([0, 0], [10, 40], [0, 10])])
        assert gaps == [[11, 40]]

    def test_insertion_offsets_deletion(self):
        gaps, _, _ = _track([([0, 0], [10, 40], [0, 25])])
        assert gaps == []

    def test_gap_across_chunk_boundary(self):
        gaps, _, _ = _track(
            [([0, 0], [10, 14], [5, 9]), ([0, 0], [60, 64], [15, 19])]
        )
        assert gaps == [[15, 60]]

    def test_interleaved_molecules(self):
        gaps, offset, _ = _track(
            [([0, 1, 0, 1], [10, 100, 60, 104], [0, 0, 5, 4])], nmol=2
        )
        assert gaps == [[11, 60]]
        assert offset == [0, 1, 1]

    def test_same_position_rows_ignored(self):
        gaps, _, n_bad = _track([([0, 0, 0], [10, 10, 11], [3, 3, 4])])
        assert gaps == []
        assert n_bad == 0

    def test_unordered_molecule_gets_no_gaps(self):
        gaps, offset, n_bad = _track(
            [([0, 0, 0, 1, 1], [10, 60, 30, 5, 50], [0, 5, 3, 0, 4])],
            nmol=2,
        )
        assert n_bad == 1
        assert gaps == [[6, 50]]
        assert offset == [0, 0, 1]

    def test_direction_change_across_chunks_is_unordered(self):
        _, _, n_bad = _track([([0, 0], [10, 20], [0, 10]), ([0], [5], [15])])
        assert n_bad == 1

    def test_gaps_sorted_per_molecule(self):
        gaps, offset, _ = _track(
            [([0, 0, 0], [10, 60, 200], [0, 5, 10])], min_gap=20
        )
        assert gaps == [[11, 60], [61, 200]]
        assert offset == [0, 2]

    def test_clipped_to_nbp(self):
        gaps, _, _ = _track([([0, 0], [10, 90], [0, 5])], nbp=50)
        assert gaps == [[11, 50]]

    def test_no_rows(self):
        gaps, offset, n_bad = _track([], nmol=3)
        assert gaps == []
        assert offset == [0, 0, 0, 0]
        assert n_bad == 0


_HEADER = "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\n"


def _rows_text(nrows_per_read, mol_col=0):
    lines = []
    for r, n in enumerate(nrows_per_read):
        for i in range(n):
            fields = [f"r{r}", str(10 * r + i), "chr1", "+", "0.5", "a"]
            fields.insert(mol_col, fields.pop(0))
            lines.append("\t".join(fields) + "\n")
    return "".join(lines)


def _line_starts(path):
    data = path.read_bytes()
    starts = {0}
    starts.update(i + 1 for i, b in enumerate(data) if b == ord("\n"))
    return data, starts


def _read_id_at(data, offset, mol_col=0):
    line = data[offset : data.index(b"\n", offset)]
    return line.split(b"\t")[mol_col]


def _read_id_before(data, offset, mol_col=0):
    start = data.rindex(b"\n", 0, offset - 1) + 1 if offset > 1 else 0
    return _read_id_at(data, start, mol_col)


class TestReadRanges:
    def test_ranges_tile_body_after_header(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([3, 2, 4, 1, 5]))
        ranges = _read_ranges(f, "\t", 0, True, 3)
        assert ranges[0][0] == len(_HEADER)
        assert ranges[-1][1] == os.path.getsize(f)
        for (_, end), (start, _) in itertools.pairwise(ranges):
            assert end == start
        assert all(start < end for start, end in ranges)

    def test_each_later_range_starts_a_new_read(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([3, 2, 4, 1, 5]))
        data, starts = _line_starts(f)
        ranges = _read_ranges(f, "\t", 0, True, 4)
        assert len(ranges) > 1
        for start, _ in ranges[1:]:
            assert start in starts
            assert _read_id_at(data, start) != _read_id_before(data, start)

    def test_reads_never_split_across_ranges(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([7, 1, 9, 2, 6]))
        data = f.read_bytes()
        owner = {}
        for i, (start, end) in enumerate(_read_ranges(f, "\t", 0, True, 5)):
            for line in data[start:end].splitlines():
                read = line.split(b"\t")[0]
                assert owner.setdefault(read, i) == i

    def test_more_chunks_than_reads(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([2, 3]))
        ranges = _read_ranges(f, "\t", 0, True, 50)
        assert 1 <= len(ranges) <= 2
        assert ranges[0][0] == len(_HEADER)
        assert ranges[-1][1] == os.path.getsize(f)

    def test_headerless_file_starts_at_zero(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _rows_text([3, 2, 4]))
        ranges = _read_ranges(f, "\t", 0, False, 2)
        assert ranges[0][0] == 0
        assert ranges[-1][1] == os.path.getsize(f)

    def test_read_id_in_later_column(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _rows_text([4, 3, 5, 2], mol_col=2))
        data, starts = _line_starts(f)
        ranges = _read_ranges(f, "\t", 2, False, 3)
        assert len(ranges) > 1
        for start, _ in ranges[1:]:
            assert start in starts
            assert _read_id_at(data, start, 2) != _read_id_before(
                data, start, 2
            )

    def test_single_chunk_is_whole_body(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([3, 2]))
        assert _read_ranges(f, "\t", 0, True, 1) == [
            (len(_HEADER), os.path.getsize(f))
        ]

    def test_empty_body_gives_no_ranges(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER)
        assert _read_ranges(f, "\t", 0, True, 3) == []


class TestIterCsvChunksRanges:
    @pytest.mark.parametrize("nchunk", [1, 2, 5])
    def test_ranges_match_whole_file_with_header(self, tmp_path, nchunk):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([3, 2, 4, 1, 5]))
        header, name_for = _resolve_modkit_schema(f, "\t", None)
        whole = pd.concat(
            _iter_csv_chunks(f, header, name_for, "\t", _REQUIRED, 4, 1 << 20)
        ).reset_index(drop=True)
        ranges = _read_ranges(f, "\t", 0, True, nchunk)
        parts = pd.concat(
            _iter_csv_chunks(
                f, header, name_for, "\t", _REQUIRED, 4, 1 << 20, ranges
            )
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(parts, whole)

    def test_ranges_match_whole_file_headerless(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _rows_text([3, 2, 4, 1, 5]))
        header, name_for = _resolve_modkit_schema(
            f, "\t", [0, 1, 2, 3, 4, 5]
        )
        whole = pd.concat(
            _iter_csv_chunks(f, header, name_for, "\t", _REQUIRED, 4, 1 << 20)
        ).reset_index(drop=True)
        ranges = _read_ranges(f, "\t", 0, False, 3)
        parts = pd.concat(
            _iter_csv_chunks(
                f, header, name_for, "\t", _REQUIRED, 4, 1 << 20, ranges
            )
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(parts, whole)

    def test_chunks_reach_chunk_size_across_ranges(self, tmp_path):
        f = _write(tmp_path / "d.tsv", _HEADER + _rows_text([2] * 10))
        header, name_for = _resolve_modkit_schema(f, "\t", None)
        ranges = _read_ranges(f, "\t", 0, True, 10)
        sizes = [
            len(c)
            for c in _iter_csv_chunks(
                f, header, name_for, "\t", _REQUIRED, 7, 1 << 20, ranges
            )
        ]
        assert sum(sizes) == 20
        assert all(s >= 7 for s in sizes[:-1])


def _scan_text(reads):
    rng = np.random.default_rng(5)
    lines = []
    for read, chrom, strand, positions in reads:
        for pos in positions:
            code = rng.choice(["a", "a", "-", "m"])
            qual = round(float(rng.random()), 3)
            fields = [read, str(pos), chrom, strand, str(qual), code]
            lines.append("\t".join(fields) + "\n")
    return _HEADER + "".join(lines)


_SCAN_READS = [
    ("r0", "chr1", "+", [5, 12, 30]),
    ("r1", "chr1", "-", [48, 52, 70]),
    ("r2", "chr2", "+", [3, 9]),
    ("r3", "chr3", "+", [1, 2]),
    ("r4", "chr1", "+", [60, 61, 62, 95]),
    ("r5", "chr2", "-", [20, 40, 44]),
    ("r6", "chr1", "-", [10, 80]),
    ("r7", "chr1", "+", [15, 16, 17]),
]


def _scan_setup(tmp_path, reads=_SCAN_READS):
    f = _write(tmp_path / "d.tsv", _scan_text(reads))
    header, name_for = _resolve_modkit_schema(f, "\t", None)
    region_map = _RegionMap(
        [
            Region("chr1", 0, 50, "a", "."),
            Region("chr1", 50, 100, "b", "."),
            Region("chr2", 0, 60, "c", "."),
        ]
    )
    labels = {r: [(("a",), None)] for r in ("a", "b", "c")}

    def scan(ranges, track_mols=False):
        return _scan_chunk(
            f,
            header,
            name_for,
            "\t",
            3,
            1 << 20,
            region_map,
            labels_for=labels.get,
            ranges=ranges,
            track_mols=track_mols,
        )

    return f, region_map, scan


def _state_view(state):
    return (
        state.seen,
        {r: list(m.items()) for r, m in state.mol_order.items()},
        state.extent_of,
        vars(state.stats),
    )


class TestCodeStatsMerge:
    def test_merge_equals_one_update(self):
        labels = [(("a",), None), (("m",), None)]
        code = np.array(["a", "m", "h", "a", "h", "m", "a"])
        seen = np.array([1, 1, 1, 1, 1, 0, 1], bool)
        known = np.array([1, 1, 0, 1, 0, 1, 1], bool)
        dropped = np.array([0, 1, 1, 0, 1, 0, 1], bool)
        whole = _CodeStats()
        whole.update(code, seen, known, dropped, labels)
        whole.nrepeat = 3
        parts = []
        for sl in (slice(0, 3), slice(3, 7)):
            part = _CodeStats()
            part.update(code[sl], seen[sl], known[sl], dropped[sl], labels)
            parts.append(part)
        parts[0].nrepeat, parts[1].nrepeat = 1, 2
        merged = _CodeStats()
        for part in parts:
            merged.merge(part)
        assert vars(merged) == vars(whole)


class TestMergeScan:
    @pytest.mark.parametrize("nchunk", [2, 3, 8])
    def test_split_scans_merge_to_whole_scan(self, tmp_path, nchunk):
        f, _, scan = _scan_setup(tmp_path)
        ranges = _read_ranges(f, "\t", 0, True, nchunk)
        assert len(ranges) > 1
        whole = scan(ranges)
        merged, contiguous = _merge_scan(
            [scan([r], track_mols=True) for r in ranges]
        )
        assert contiguous
        assert _state_view(merged) == _state_view(whole)

    def test_sampling_after_merge_matches_whole(self, tmp_path):
        f, region_map, scan = _scan_setup(tmp_path)
        ranges = _read_ranges(f, "\t", 0, True, 4)
        merged, _ = _merge_scan([scan([r], track_mols=True) for r in ranges])
        kwargs = {"max_nmol": 2, "min_overlap": 1}
        with pytest.warns(UserWarning, match="without a kept call"):
            got = _finish_scan(
                merged, f, region_map, rng=np.random.default_rng(3), **kwargs
            )
        with pytest.warns(UserWarning, match="without a kept call"):
            want = _finish_scan(
                scan(ranges),
                f,
                region_map,
                rng=np.random.default_rng(3),
                **kwargs,
            )
        assert got.keys() == want.keys()
        for region in want:
            assert list(got[region]["mol_id"]) == list(want[region]["mol_id"])
            assert list(got[region]["start"]) == list(want[region]["start"])
            assert list(got[region]["strand"]) == list(
                want[region]["strand"]
            )

    def test_read_split_between_parts_is_not_contiguous(self, tmp_path):
        reads = [*_SCAN_READS, ("r0", "chr1", "+", [90, 91])]
        f, _, scan = _scan_setup(tmp_path, reads)
        ranges = _read_ranges(f, "\t", 0, True, 3)
        merged, contiguous = _merge_scan(
            [scan([r], track_mols=True) for r in ranges]
        )
        assert not contiguous
        assert _state_view(merged) == _state_view(scan(ranges))

    def test_read_outside_regions_split_is_not_contiguous(self, tmp_path):
        reads = [*_SCAN_READS, ("r2", "chr2", "+", [500])]
        f, _, scan = _scan_setup(tmp_path, reads)
        ranges = _read_ranges(f, "\t", 0, True, 3)
        _, contiguous = _merge_scan(
            [scan([r], track_mols=True) for r in ranges]
        )
        assert not contiguous

    def test_untracked_parts_are_not_checked(self, tmp_path):
        reads = [*_SCAN_READS, ("r0", "chr1", "+", [90, 91])]
        f, _, scan = _scan_setup(tmp_path, reads)
        ranges = _read_ranges(f, "\t", 0, True, 3)
        _, contiguous = _merge_scan([scan([r]) for r in ranges])
        assert contiguous


class TestGapTrackerMerge:
    def test_disjoint_molecules_merge_to_one_tracker(self):
        rows = [
            ([0, 0, 0], [10, 50, 52], [0, 2, 4]),
            ([1, 1], [100, 60], [0, 2]),
            ([2, 2, 2], [5, 6, 40], [0, 1, 2]),
            ([3, 3, 3], [10, 30, 20], [0, 1, 2]),
        ]
        whole = _GapTracker(4, 20)
        for idx, ref, read in rows:
            whole.update(
                np.array(idx), np.array(ref), np.array(read, dtype=np.int64)
            )
        merged = _GapTracker(4, 20)
        for idx, ref, read in rows:
            part = _GapTracker(4, 20)
            part.update(
                np.array(idx), np.array(ref), np.array(read, dtype=np.int64)
            )
            merged.merge(part)
        got, want = merged.result(1000), whole.result(1000)
        assert got[0].tolist() == want[0].tolist()
        assert got[1].tolist() == want[1].tolist()
        assert got[2] == want[2] == 1


_STREAM_HEADER = (
    "read_id\tforward_read_position\tref_position\tchrom\tref_strand\t"
    "mod_qual\tmod_code\tflag\n"
)


def _stream_text(nread=12, repeat=False):
    rng = np.random.default_rng(11)
    lines = []
    for r in range(nread):
        chrom = "chr1" if r % 3 else "chr2"
        strand = "+" if r % 2 else "-"
        flag = 2048 if r == 4 else 0
        ref, read = 3 + 9 * r, 0
        for i in range(6):
            code = "-" if rng.random() < 0.2 else "a"
            upos = -1 if r in (2, 9) and i == 5 else ref
            qual = round(float(rng.random()), 3)
            fields = [f"m{r:02d}", read, upos, chrom, strand, qual, code, flag]
            lines.append("\t".join(map(str, fields)) + "\n")
            ref += 30 if rng.random() < 0.3 else 2
            read += 2
        if repeat and r == 7:
            lines.append(lines[-1])
    return _STREAM_HEADER + "".join(lines)


class TestStreamInParts:
    def _setup(self, tmp_path, **kwargs):
        f = _write(tmp_path / "d.tsv", _stream_text(**kwargs))
        header, name_for = _resolve_modkit_schema(f, "\t", None)
        region_map = _RegionMap(
            [
                Region("chr1", 0, 100, "a", "."),
                Region("chr1", 100, 200, "b", "."),
                Region("chr2", 0, 200, "c", "."),
            ]
        )
        sizes = {"chr1": 200, "chr2": 200}
        ranges = _read_ranges(f, "\t", 0, True, 6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mol_maps = _scan_accepted_mols(
                f,
                header,
                name_for,
                "\t",
                4,
                1 << 20,
                None,
                None,
                region_map,
                chrom_sizes=sizes,
                ranges=ranges,
            )
        common = {
            "data_file": f,
            "header_names": header,
            "name_for": name_for,
            "sep": "\t",
            "chunk_size": 4,
            "block_size": 1 << 20,
            "wrap": False,
            "mol_maps": mol_maps,
            "region_map": region_map,
            "src_maps": _source_maps(mol_maps, region_map),
            "chrom_sizes": sizes,
            "min_gap": 20,
        }
        return ranges, common

    def _run(self, path, mol_maps, stream):
        with h5py.File(path, "w") as h5, warnings.catch_warnings(
            record=True
        ) as record:
            warnings.simplefilter("always")
            appenders = {
                region: h5_utils.AppendableDF(
                    h5,
                    region,
                    columns=list(_RAW_COLUMN_SPEC),
                    dtypes=_RAW_COLUMN_SPEC,
                )
                for region in mol_maps
            }
            gaps = stream(appenders)
            data = {r: h5_utils.load_df(r, h5) for r in mol_maps}
        messages = [str(w.message) for w in record]
        return data, gaps, messages

    def _serial(self, tmp_path, ranges, common):
        args = dict(common)
        return self._run(
            tmp_path / "serial.h5",
            common["mol_maps"],
            lambda appenders: _stream_rows_to_staging(
                args.pop("data_file"),
                args.pop("header_names"),
                args.pop("name_for"),
                args.pop("sep"),
                args.pop("chunk_size"),
                args.pop("block_size"),
                args.pop("wrap"),
                args.pop("mol_maps"),
                appenders,
                args.pop("region_map"),
                args.pop("src_maps"),
                ranges=ranges,
                **args,
            ),
        )

    def _parts(self, tmp_path, parts, common):
        args = dict(common)
        return self._run(
            tmp_path / "parts.h5",
            common["mol_maps"],
            lambda appenders: _stream_in_parts(
                args.pop("data_file"),
                args.pop("header_names"),
                args.pop("name_for"),
                args.pop("sep"),
                args.pop("chunk_size"),
                args.pop("block_size"),
                args.pop("wrap"),
                args.pop("mol_maps"),
                appenders,
                args.pop("region_map"),
                args.pop("src_maps"),
                parts,
                tmp_path,
                **args,
            ),
        )

    @pytest.mark.parametrize("group", [1, 2, 6])
    def test_parts_match_serial_stream(self, tmp_path, group):
        ranges, common = self._setup(tmp_path)
        assert len(ranges) > 3
        parts = [ranges[i : i + group] for i in range(0, len(ranges), group)]
        want = self._serial(tmp_path, ranges, common)
        got = self._parts(tmp_path, parts, common)
        assert got[0].keys() == want[0].keys()
        for region in want[0]:
            pd.testing.assert_frame_equal(got[0][region], want[0][region])
        assert got[1].keys() == want[1].keys()
        assert any(len(flat) for flat, _ in want[1].values())
        for chrom in want[1]:
            assert got[1][chrom][0].tolist() == want[1][chrom][0].tolist()
            assert got[1][chrom][1].tolist() == want[1][chrom][1].tolist()
        assert got[2] == want[2]
        assert any("supplementary" in m for m in want[2])
        assert any("outside" in m for m in want[2])

    def test_repeated_mod_code_raises_once_for_parts(self, tmp_path):
        ranges, common = self._setup(tmp_path, repeat=True)
        with pytest.raises(ValueError, match=r"1 call\(s\) .* repeat"):
            self._parts(tmp_path, [[r] for r in ranges], common)

    def test_part_files_removed(self, tmp_path):
        ranges, common = self._setup(tmp_path)
        self._parts(tmp_path, [[r] for r in ranges], common)
        assert not list(tmp_path.glob("*.part.h5"))


class TestResolveModkitSchema:
    def test_header_with_alignment_columns(self, tmp_path):
        f = _write(
            tmp_path / "d.tsv",
            "read_id\tref_position\tchrom\tref_strand\tmod_qual\t"
            "mod_code\talignment_start\talignment_end\n",
        )
        header, name_for = _resolve_modkit_schema(f, "\t", None)
        assert header is None
        assert name_for["align_start"] == "alignment_start"
        assert name_for["align_end"] == "alignment_end"

    def test_header_without_alignment_columns(self, tmp_path):
        f = _write(
            tmp_path / "d.tsv",
            "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\n",
        )
        _, name_for = _resolve_modkit_schema(f, "\t", None)
        assert sorted(name_for) == sorted(_REQUIRED)
        assert name_for["strand"] == "ref_strand"

    def test_header_with_ref_mod_strand(self, tmp_path):
        f = _write(
            tmp_path / "d.tsv",
            "read_id\tref_position\tchrom\tref_strand\tref_mod_strand\t"
            "mod_qual\tmod_code\n",
        )
        _, name_for = _resolve_modkit_schema(f, "\t", None)
        assert name_for["strand"] == "ref_mod_strand"
        assert sorted(name_for) == sorted(_REQUIRED)

    def test_colidx_six_entries(self, tmp_path):
        f = _write(tmp_path / "d.tsv", "a\t1\tc\t+\t0.5\ta\t0\t9\n")
        header, name_for = _resolve_modkit_schema(f, "\t", [0, 1, 2, 3, 4, 5])
        assert sorted(name_for) == sorted(_REQUIRED)
        assert header[:6] == _REQUIRED

    def test_colidx_eight_entries(self, tmp_path):
        f = _write(tmp_path / "d.tsv", "a\t1\tc\t+\t0.5\ta\t0\t9\n")
        header, name_for = _resolve_modkit_schema(
            f, "\t", [0, 1, 2, 3, 4, 5, 6, 7]
        )
        assert sorted(name_for) == sorted(
            _REQUIRED + ["align_start", "align_end"]
        )
        assert header[6:] == ["align_start", "align_end"]

    def test_colidx_wrong_length_raises(self, tmp_path):
        f = _write(tmp_path / "d.tsv", "a\t1\tc\t+\t0.5\ta\t0\t9\n")
        with pytest.raises(ValueError, match="6 or 8 entries, got 7"):
            _resolve_modkit_schema(f, "\t", [0, 1, 2, 3, 4, 5, 6])


class TestReadChromsize:
    def test_with_header(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "chrom\tlength\nc1\t100\nc2\t51\n")
        full, sizes = _read_chromsize(f, False, None)
        assert full == {"c1": 100, "c2": 51}
        assert sizes == full

    def test_without_header(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "c1\t100\nc2\t51\n")
        full, _ = _read_chromsize(f, False, None)
        assert full == {"c1": 100, "c2": 51}

    def test_wrap_halves_storage_length_only(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "c1\t100\nc2\t51\n")
        full, sizes = _read_chromsize(f, True, None)
        assert full == {"c1": 100, "c2": 51}
        assert sizes == {"c1": 50, "c2": 25}

    def test_chroms_restricts(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "c1\t100\nc2\t51\n")
        full, sizes = _read_chromsize(f, False, ["c2"])
        assert full == {"c2": 51}
        assert sizes == {"c2": 51}

    def test_unknown_chrom_raises(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "c1\t100\n")
        with pytest.raises(ValueError, match="not found in chromsize"):
            _read_chromsize(f, False, ["c9"])

    @pytest.mark.parametrize("header", ["chrom\tlength\n", ""])
    def test_numeric_names_are_text(self, tmp_path, header):
        f = _write(tmp_path / "s.tsv", f"{header}601\t100\n1\t51\n")
        full, _ = _read_chromsize(f, False, ["601"])
        assert full == {"601": 100}

    def test_duplicate_chrom_raises(self, tmp_path):
        f = _write(tmp_path / "s.tsv", "c1\t100\nc1\t50\n")
        with pytest.raises(ValueError, match="unique"):
            _read_chromsize(f, False, None)


class TestLoadRefseqs:
    def test_none_returns_empty(self):
        assert _load_refseqs(None, {"c1": 4}) == {}

    def test_reads_only_wanted_chroms(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n>c2\nGG\n")
        assert _load_refseqs(f, {"c1": 4}) == {"c1": "ACGT"}

    def test_length_mismatch_raises(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACG\n")
        with pytest.raises(ValueError, match="does not match"):
            _load_refseqs(f, {"c1": 4})

    def test_concurrent_readers(self, tmp_path):
        ctx = multiprocessing.get_context("spawn")
        for i in range(3):
            f = _write(tmp_path / f"r{i}.fa", ">chr1\n" + "ACGT" * 2000 + "\n")
            with ProcessPoolExecutor(max_workers=8, mp_context=ctx) as pool:
                futures = [
                    pool.submit(_load_refseqs, f, {"chr1": 8000})
                    for _ in range(16)
                ]
                results = [fut.result() for fut in futures]
            assert all(r == {"chr1": "ACGT" * 2000} for r in results)


class TestEnsureFastaIndex:
    def test_builds_missing_index(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n>c2\nGG\n")
        _ensure_fasta_index(f)
        lines = (tmp_path / "r.fa.fai").read_text().splitlines()
        assert [line.split("\t")[:2] for line in lines] == [
            ["c1", "4"],
            ["c2", "2"],
        ]
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "r.fa",
            "r.fa.fai",
        ]

    def test_rebuilds_stale_index(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n")
        fai = _write(tmp_path / "r.fa.fai", "stale\n")
        mtime = os.path.getmtime(f)
        os.utime(fai, (mtime - 10, mtime - 10))
        _ensure_fasta_index(f)
        assert fai.read_text().split("\t")[:2] == ["c1", "4"]

    def test_keeps_current_index(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n")
        fai = _write(tmp_path / "r.fa.fai", "current\n")
        mtime = os.path.getmtime(f)
        os.utime(fai, (mtime + 10, mtime + 10))
        _ensure_fasta_index(f)
        assert fai.read_text() == "current\n"

    def test_index_installed_first_by_other_process_kept(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n")
        fai = tmp_path / "r.fa.fai"

        def other_process_wins(src, dst):
            _write(fai, "other\n")
            raise FileExistsError(dst)

        with (
            patch(
                "catella.experiment._reference.os.rename",
                side_effect=other_process_wins,
            ),
            patch("catella.experiment._reference.os.replace") as replace,
        ):
            _ensure_fasta_index(f)

        replace.assert_not_called()
        assert fai.read_text() == "other\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "r.fa",
            "r.fa.fai",
        ]

    def test_missing_index_never_replaced(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n")
        with patch("catella.experiment._reference.os.replace") as replace:
            _ensure_fasta_index(f)
        replace.assert_not_called()
        assert (tmp_path / "r.fa.fai").read_text().split("\t")[:2] == [
            "c1",
            "4",
        ]

    def _stale_index(self, tmp_path):
        f = _write(tmp_path / "r.fa", ">c1\nACGT\n")
        fai = _write(tmp_path / "r.fa.fai", "stale\n")
        mtime = os.path.getmtime(f)
        os.utime(fai, (mtime - 10, mtime - 10))
        return f, fai

    def test_refused_replace_keeps_refreshed_index(self, tmp_path):
        f, fai = self._stale_index(tmp_path)

        def other_process_refreshes(src, dst):
            _write(fai, "other\n")
            raise PermissionError("Access is denied")

        with patch(
            "catella.experiment._reference.os.replace",
            side_effect=other_process_refreshes,
        ):
            _ensure_fasta_index(f)

        assert fai.read_text() == "other\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "r.fa",
            "r.fa.fai",
        ]

    def test_refused_replace_of_stale_index_raises(self, tmp_path):
        f, fai = self._stale_index(tmp_path)

        with (
            patch(
                "catella.experiment._reference.os.replace",
                side_effect=PermissionError("Access is denied"),
            ),
            pytest.raises(PermissionError),
        ):
            _ensure_fasta_index(f)

        assert fai.read_text() == "stale\n"
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "r.fa",
            "r.fa.fai",
        ]


class TestKeepRegions:
    def test_keeps_regions_in_every_file(self, recwarn):
        keep = _keep_regions([{"a", "b"}, {"a", "b", "c"}], ["a", "b"])
        assert keep == {"a", "b"}
        assert not recwarn

    def test_drops_with_warning(self):
        with pytest.warns(UserWarning, match="dropped 1 region.*'b'"):
            keep = _keep_regions([{"a", "b"}, {"a"}], ["a", "b"])
        assert keep == {"a"}

    def test_long_list_truncated(self):
        requested = ["k", *(f"r{i}" for i in range(7))]
        with pytest.warns(UserWarning, match=r"'r4', \.\.\. \(\+2 more\)"):
            _keep_regions([{"k"}], requested)

    def test_none_kept_raises(self):
        with pytest.raises(ValueError, match="no region has molecules"):
            _keep_regions([{"a"}, {"b"}], ["a", "b"])


class TestMolStrandLabel:
    @pytest.mark.parametrize(
        "bits,expected",
        [(1, "+"), (2, "-"), (3, "b"), (0, ".")],
    )
    def test_label(self, bits, expected):
        assert _mol_strand_label(bits) == expected
