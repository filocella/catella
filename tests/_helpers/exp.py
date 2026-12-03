# exp.py

import numpy as np
import pandas as pd
from catella.experiment.methdata import MethPrintData, MethPrintExperiment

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
