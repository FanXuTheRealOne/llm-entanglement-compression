"""Lean run, stage 1: per-matrix statistics for all 210 linear weights (CPU, parallel).

For each matrix W:
  * Q1  middle-cut Schmidt spectrum entropies (Rényi 0.25, 0.5, 1, 2, inf) for 4 reshapings
        (rows|cols = ordinary SVD, interleaved MSB = the MPO layout, interleaved LSB, one random
        digit order) and for 2 nulls (rows/cols randomly relabeled; i.i.d. Gaussian of equal norm).
  * A2  relative error at stored fractions f for truncated SVD, k=4 MPO and k=2 MPO (Kronecker SVD),
        plus k=4 MPO on the relabeled null.
  * Q3  the k=4 MPO "menu": (stored params, error, chi) for chi hitting f = 0.05 .. 0.95.
Output: results_v2/lean_stats_<model>.pkl
"""
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np

from common import *

NAME = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
ORDERS = ["rows|cols", "inter_msb", "inter_lsb", "random_0"]
VERSIONS = ["trained", "permuted", "gaussian"]
FR_A2 = [0.3, 0.5, 0.75]
FR_MENU = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


def order_for(m, n, oname):
    rd, cd = prime_digits(m), prime_digits(n)
    nr, nc = len(rd), len(cd)
    o = {"rows|cols": rows_then_cols_order, "inter_msb": interleaved_order}.get(oname)
    if oname == "rows|cols":
        o = rows_then_cols_order(nr, nc)
    elif oname == "inter_msb":
        o = interleaved_order(nr, nc)
    elif oname == "inter_lsb":
        o = interleaved_order(nr, nc, reverse=True)
    else:
        o = random_order(nr, nc, seed=0)
    return rd, cd, o


def middle_cut_entropies(M, oname):
    m, n = M.shape
    rd, cd, o = order_for(m, n, oname)
    T, dims = reshape_chain(M, rd, cd, o)
    # the cut whose two sides are closest in size
    best, bc = None, None
    for c in range(1, len(dims)):
        left = int(np.prod(dims[:c]))
        smax = np.log2(min(left, m * n // left))
        if best is None or smax > best:
            best, bc = smax, c
    p = cut_spectrum(T, dims, bc)
    return {**all_entropies(p), "Smax": float(best)}


def chi_for_frac(dims, size, f):
    mb = max(max_bonds(dims))
    lo, hi, best = 1, mb, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if tt_params(dims, tt_bonds_for_chi(dims, mid)) <= f * size:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return best


def mpo_err_at(M, k, fracs):
    m, n = M.shape
    a, b = mpo_site_dims(m, n, k)
    T, dims = mpo_tensor(M, a, b)
    nT = np.linalg.norm(T)
    out = []
    for f in fracs:
        chi = chi_for_frac(dims, m * n, f)
        if chi == 0:
            out.append((0, 1.0, 0))
            continue
        bonds = tt_bonds_for_chi(dims, chi)
        cores = tt_svd(T, dims, bonds)
        out.append((tt_params(dims, [c.shape[2] for c in cores[:-1]]),
                    float(np.linalg.norm(tt_contract(cores) - T) / nT), chi))
    return out


def work(item):
    key, W = item
    li, role = key
    t = time.time()
    m, n = W.shape
    mats = {"trained": W, "permuted": null_permuted(W, matrix_seed(li, role, 1)),
            "gaussian": null_gaussian(W, matrix_seed(li, role, 3))}
    ent = {o: {v: middle_cut_entropies(mats[v], o) for v in VERSIONS} for o in ORDERS}
    s = np.linalg.svd(W, compute_uv=False)
    tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))

    def svd_err(f):
        r = svd_rank_for_fraction(m, n, f)
        return float(tail[r - 1]) if r > 0 else 1.0

    menu = mpo_err_at(W, 4, FR_MENU)
    a2 = {"svd": [svd_err(f) for f in FR_A2],
          "mpo_k4": [e for f, (_, e, _) in zip(FR_MENU, menu) if f in FR_A2],
          "mpo_k2": [e for _, e, _ in mpo_err_at(W, 2, FR_A2)],
          "mpo_k4_permuted": [e for _, e, _ in mpo_err_at(mats["permuted"], 4, FR_A2)]}
    return key, {"shape": [m, n], "ent": ent, "svals": s, "a2": a2, "mpo_menu": menu, "secs": time.time() - t}


def main():
    items = list(weights_npz(NAME).items())
    items.sort(key=lambda kv: -kv[1].size)  # big ones first
    out = {}
    t = time.time()
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        for i, (k, r) in enumerate(ex.map(work, items, chunksize=1)):
            out[k] = r
            print(f"{i + 1}/{len(items)} {k} {r['secs']:.1f}s  elapsed {time.time() - t:.0f}s", flush=True)
    pickle.dump({"orders": ORDERS, "versions": VERSIONS, "fr_a2": FR_A2, "fr_menu": FR_MENU, "stats": out},
                open(os.path.join(RES, f"lean_stats_{NAME}.pkl"), "wb"))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
