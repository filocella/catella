# io.py

import numpy as np

TSV_HEADER = "read_id\tref_position\tchrom\tref_strand\tmod_qual\tmod_code\n"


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
