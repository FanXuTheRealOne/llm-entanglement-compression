"""Exp 1 (Q1): entanglement of every linear weight matrix, under several reshapings, against three nulls.

For each matrix W we write row and column indices in prime digits and lay the digits out in a chain
under several orders.  At every prefix cut of the chain we compute the Schmidt spectrum and Rényi
entropies (alpha = 0.25, 0.5, 1, 2, inf), for:
    trained   : W itself
    permuted  : W with rows and columns randomly relabeled (same singular values, same entries)
    spectrum  : same singular values as W, Haar-random singular vectors
    gaussian  : i.i.d. Gaussian, same Frobenius norm
Orders:
    rows|cols        r0..rp c0..cq           (its middle cut is the ordinary SVD of W)
    inter_msb        r0 c0 r1 c1 ...          (the operator-MPO layout of the prototype, head digits first)
    inter_lsb        same, least significant digits first
    inter_msb_2first interleaved, but with powers of 2 as the leading digits (3s last)
    random_s         a random order of all digits (3 seeds)
Output: results_v2/exp1_<model>.npz (+ json summary)
"""
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import numpy as np

from common import *

NAME = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
ORDERS = ["rows|cols", "inter_msb", "inter_lsb", "inter_msb_2first", "random_0", "random_1", "random_2"]
VERSIONS = ["trained", "permuted", "spectrum", "gaussian"]


def order_and_digits(m, n, oname):
    if oname == "inter_msb_2first":
        rd, cd = prime_digits(m, "small_first"), prime_digits(n, "small_first")
    else:
        rd, cd = prime_digits(m), prime_digits(n)
    nr, nc = len(rd), len(cd)
    if oname == "rows|cols":
        o = rows_then_cols_order(nr, nc)
    elif oname in ("inter_msb", "inter_msb_2first"):
        o = interleaved_order(nr, nc)
    elif oname == "inter_lsb":
        o = interleaved_order(nr, nc, reverse=True)
    else:
        o = random_order(nr, nc, seed=int(oname.split("_")[1]))
    return rd, cd, o


def work(args):
    key, W = args
    li, role = key
    m, n = W.shape
    mats = {
        "trained": W,
        "permuted": null_permuted(W, matrix_seed(li, role, 1)),
        "spectrum": null_spectrum(W, matrix_seed(li, role, 2)),
        "gaussian": null_gaussian(W, matrix_seed(li, role, 3)),
    }
    L = len(prime_digits(m)) + len(prime_digits(n))
    # ent[order, cut, version, alpha]; smax[order, cut]
    ent = np.full((len(ORDERS), L - 1, len(VERSIONS), len(ALPHAS)), np.nan)
    smax = np.full((len(ORDERS), L - 1), np.nan)
    for oi, oname in enumerate(ORDERS):
        rd, cd, o = order_and_digits(m, n, oname)
        for vi, v in enumerate(VERSIONS):
            T, dims = reshape_chain(mats[v], rd, cd, o)
            for c in range(1, L):
                p = cut_spectrum(T, dims, c)
                left = int(np.prod(dims[:c]))
                smax[oi, c - 1] = np.log2(min(left, m * n // left))
                ent[oi, c - 1, vi] = [renyi(p, a) for a in ALPHAS]
    return key, ent, smax


def main():
    items = list(weights_npz(NAME).items())
    t = time.time()
    with spawn_pool(8) as pool:
        res = list(pool.imap(work, items, chunksize=1))
    print(f"done {len(res)} matrices in {time.time() - t:.0f}s")
    Lmax = max(r[1].shape[1] for r in res)
    E = np.full((len(res), len(ORDERS), Lmax, len(VERSIONS), len(ALPHAS)), np.nan)
    SM = np.full((len(res), len(ORDERS), Lmax), np.nan)
    keys = []
    for i, (k, ent, smax) in enumerate(res):
        E[i, :, : ent.shape[1]] = ent
        SM[i, :, : smax.shape[1]] = smax
        keys.append(k)
    np.savez_compressed(os.path.join(RES, f"exp1_{NAME}.npz"), E=E, SM=SM,
                        layers=np.array([k[0] for k in keys]), roles=np.array([k[1] for k in keys]),
                        orders=np.array(ORDERS), versions=np.array(VERSIONS), alphas=np.array(ALPHAS))


if __name__ == "__main__":
    main()
