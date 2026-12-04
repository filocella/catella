# exp.py

import catella
import numpy as np
import pandas as pd
from catella.experiment.methdata import MethPrintData, MethPrintExperiment

from tests._helpers.io import make_test_rows, write_chromsize, write_tsv

CALLS = [
    (0, 2, "+", 0.0),
    (0, 12, "+", 1.0),
    (0, 15, "+", 0.5),
    (1, 1, "-", 0.8),
    (1, 3, "-", 0.2),
]


def make_meth_exp(calls=CALLS, nmol=3, nbp=20, region="chr1"):
    """Return a one-region experiment from (mol, pos, strand, qual) calls."""
    df = pd.DataFrame(
        [(m, p, s, q, 0) for m, p, s, q in calls],
        columns=["mol_index", "pos", "strand", "mod_qual", "mod_code"],
    )
    raw = MethPrintData._create(
        region=region,
        nbp=nbp,
        test_mol_id=np.array([f"m{i}" for i in range(nmol)], dtype=object),
        test_data=df,
        meth_mol_id=None,
        meth_data=None,
        unmeth_mol_id=None,
        unmeth_data=None,
    )
    return MethPrintExperiment._create(_raw_data={region: raw})


def make_empirical_exp(tmp_path):
    """Return a chr1 experiment (3 mols, 20 bp) with lnuc-5 meth_prob."""
    test_file = tmp_path / "test.tsv"
    write_tsv(test_file, make_test_rows(nmol=3, nbp=20))
    chromsize = tmp_path / "sizes.tsv"
    write_chromsize(chromsize, {"chr1": 20})
    exp = catella.load_raw(chromsize=chromsize, test_file=test_file)
    catella.compute_empirical_prob(exp=exp, lnuc=5)
    return exp
