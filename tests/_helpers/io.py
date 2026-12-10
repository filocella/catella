# io.py

import zlib

import numpy as np

TSV_HEADER = "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\n"


def bgzf_block(data, extra=b""):
    """Return `data` as one BGZF block, `extra` subfields before BC."""
    comp = zlib.compressobj(6, zlib.DEFLATED, -15)
    cdata = comp.compress(data) + comp.flush()
    xlen = len(extra) + 6
    bsize = 12 + xlen + len(cdata) + 8
    return (
        b"\x1f\x8b\x08\x04\x00\x00\x00\x00\x00\xff"
        + xlen.to_bytes(2, "little")
        + extra
        + b"BC\x02\x00"
        + (bsize - 1).to_bytes(2, "little")
        + cdata
        + zlib.crc32(data).to_bytes(4, "little")
        + len(data).to_bytes(4, "little")
    )


def write_bgzf(path, data, block_size=65280, eof=True):
    """Write bytes `data` as BGZF blocks of `block_size` input bytes."""
    blocks = [
        bgzf_block(data[i : i + block_size])
        for i in range(0, len(data), block_size)
    ]
    if eof:
        blocks.append(bgzf_block(b""))
    path.write_bytes(b"".join(blocks))
    return path


def make_test_rows(nmol, nbp, seed=0, step=5, code="a"):
    """Return chr1 "+" call rows every `step` bp with random quality."""
    rng = np.random.default_rng(seed)
    return [
        (f"m{m}", pos, "chr1", "+", round(float(rng.random()), 3), code)
        for m in range(nmol)
        for pos in range(0, nbp, step)
    ]


def write_tsv(path, rows, header=TSV_HEADER):
    """Write a modkit-style call table; skip the header if it is empty."""
    with open(path, "w") as f:
        if header:
            f.write(header)
        f.writelines("\t".join(str(x) for x in r) + "\n" for r in rows)


def write_chromsize(path, sizes):
    """Write a chrom-size table from a {chrom: length} mapping."""
    with open(path, "w") as f:
        f.write("chrom\tlength\n")
        f.writelines(f"{chrom}\t{length}\n" for chrom, length in sizes.items())


def write_fasta(path, records):
    """Write a FASTA file from a {region: sequence} mapping."""
    with open(path, "w") as f:
        f.writelines(f">{region}\n{seq}\n" for region, seq in records.items())
