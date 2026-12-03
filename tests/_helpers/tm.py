# tm.py

import math


def erep(gap, lnuc, llink, elink):
    """Return the linker repulsion energy for a start-to-start gap."""
    i = gap - lnuc
    if i >= llink:
        return 0.0
    sr6 = (llink / (i + 1.0)) ** 6 - 1.0
    return elink * sr6 * sr6


def brute_force(lnuc, llink, elink, mu, edata, temp=1.0):
    """
    Enumerate every valid (non-overlapping) nucleosome placement on a
    small fiber by direct summation, using the same Hamiltonian as
    NucPosModel/NucPosTM. Returns (logz, start_prob, occup, mean_n,
    var_n), each computed exactly.
    """
    nbp = len(edata)
    npos = nbp - lnuc + 1
    total_weight = 0.0
    start_weight = [0.0] * npos
    mean_n_num = 0.0
    mean_n2_num = 0.0

    def recurse(idx, placed):
        nonlocal total_weight, mean_n_num, mean_n2_num
        if idx == npos:
            w = 1.0
            for i, x in enumerate(placed):
                w *= math.exp(-(edata[x] - mu) / temp)
                if i > 0:
                    gap = x - placed[i - 1]
                    w *= math.exp(-erep(gap, lnuc, llink, elink) / temp)
            total_weight += w
            for x in placed:
                start_weight[x] += w
            n = len(placed)
            mean_n_num += w * n
            mean_n2_num += w * n * n
            return
        recurse(idx + 1, placed)
        if not placed or idx - placed[-1] >= lnuc:
            recurse(idx + 1, [*placed, idx])

    recurse(0, [])

    start_prob = [w / total_weight for w in start_weight]
    occup = [0.0] * nbp
    for x in range(npos):
        for y in range(x, min(x + lnuc, nbp)):
            occup[y] += start_prob[x]
    mean_n = mean_n_num / total_weight
    var_n = mean_n2_num / total_weight - mean_n * mean_n
    logz = math.log(total_weight)
    return logz, start_prob, occup, mean_n, var_n
