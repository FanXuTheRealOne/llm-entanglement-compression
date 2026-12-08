"""Exp 2: reconstruction error vs stored parameters, every matrix, SVD vs several MPO layouts.

For each linear weight matrix W (and for its row/column-permuted null) we record full curves
(stored parameters, relative Frobenius error) for:
    svd                 truncated SVD, params r*(m+n)
    mpo_k{2,3,4,5}_msb   operator MPO, interleaved digits, most significant first, uniform bond cap chi
    mpo_k4_lsb          same with least significant digits first
    mpo_k4_2first       same with powers of two leading
    mpo_k4_adapt        k=4 MSB, bonds chosen per cut by a global error tolerance (TT-SVD with eps)
Then, per matrix, we interpolate each curve at fixed stored fractions f = params/(m*n) and at fixed
errors.  An interleaved k=2 MPO is the Kronecker-product SVD of Van Loan & Pitsianis (1993).
Output: results_v2/exp2_<model>.json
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
FRACS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9]
ERRS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
LAYOUTS = {
    "mpo_k2_msb": (2, "big_first", False),
    "mpo_k3_msb": (3, "big_first", False),
    "mpo_k4_msb": (4, "big_first", False),
    "mpo_k5_msb": (5, "big_first", False),
    "mpo_k4_lsb": (4, "big_first", True),
    "mpo_k4_2first": (4, "small_first", False),
}


def chi_grid(maxb):
    g = sorted(set([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024] + [maxb]))
    return [c for c in g if c <= maxb]


def svd_curve(W):
    m, n = W.shape
    s = np.linalg.svd(W, compute_uv=False)
    tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))
    r = np.arange(0, len(s) + 1)
    err = np.concatenate([[1.0], tail])
    return (r * (m + n)).tolist(), err.tolist()


def chis_for(dims, size):
    """Bond caps that exactly hit each target fraction, plus a small geometric grid."""
    mb = max(max_bonds(dims))
    out = {c for c in [1, 2, 4, 8, 16, 32, 64] if c <= mb}
    for f in FRACS + [0.95, 1.0]:
        best = 0
        lo, hi = 1, mb
        while lo <= hi:  # params are monotone in chi
            mid = (lo + hi) // 2
            if tt_params(dims, tt_bonds_for_chi(dims, mid)) <= f * size:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if best:
            out.add(best)
    return sorted(out)


def mpo_curve(W, k, order, lsb):
    m, n = W.shape
    a, b = mpo_site_dims(m, n, k, order)
    if lsb:
        a, b = a[::-1], b[::-1]
        # least-significant-first: reverse the digit significance by transposing the reshaped index
        Wr = W.reshape(a[::-1] + b[::-1])
        kk = len(a)
        Wr = Wr.transpose(list(range(kk))[::-1] + [kk + t for t in range(kk)][::-1]).reshape(m, n)
    else:
        Wr = W
    T, dims = mpo_tensor(Wr, a, b)
    P, E = [], []
    for chi in chis_for(dims, m * n):
        cores = tt_svd(T, dims, tt_bonds_for_chi(dims, chi))
        R = tt_contract(cores)
        P.append(tt_params(dims, [c.shape[2] for c in cores[:-1]]))
        E.append(float(np.linalg.norm(R - T) / np.linalg.norm(T)))
    return P, E


def tt_svd_eps(T, dims, eps):
    """TT-SVD with per-cut truncation tolerance eps*||T||/sqrt(k-1) (Oseledets 2011)."""
    k = len(dims)
    delta = eps * np.linalg.norm(T) / np.sqrt(k - 1)
    cores, r = [], 1
    C = T.reshape(dims[0], -1)
    for s, d in enumerate(dims[:-1]):
        C = C.reshape(r * d, -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        tail = np.sqrt(np.cumsum((S ** 2)[::-1]))[::-1]  # tail[i] = norm of S[i:]
        rn = int(np.sum(tail > delta)) if delta > 0 else len(S)
        rn = max(1, rn)
        cores.append(U[:, :rn].reshape(r, d, rn))
        C = S[:rn, None] * Vt[:rn]
        r = rn
    cores.append(C.reshape(r, dims[-1], 1))
    return cores


def mpo_adapt_curve(W):
    m, n = W.shape
    a, b = mpo_site_dims(m, n, 4)
    T, dims = mpo_tensor(W, a, b)
    P, E = [], []
    for eps in np.linspace(0.05, 0.99, 25):
        cores = tt_svd_eps(T, dims, eps)
        R = tt_contract(cores)
        P.append(tt_params(dims, [c.shape[2] for c in cores[:-1]]))
        E.append(float(np.linalg.norm(R - T) / np.linalg.norm(T)))
    o = np.argsort(P)
    return [P[i] for i in o], [E[i] for i in o]


def lower_envelope(P, E):
    """Best (lowest) error achievable with at most p params, as a monotone curve."""
    o = np.argsort(P)
    P, E = np.array(P, float)[o], np.array(E, float)[o]
    return P, np.minimum.accumulate(E)


def err_at_frac(P, E, frac, size):
    P, E = lower_envelope(P, E)
    ok = P <= frac * size
    return float(E[ok].min()) if ok.any() else 1.0


def frac_at_err(P, E, eps, size):
    P, E = lower_envelope(P, E)
    ok = E <= eps
    return float(P[ok].min() / size) if ok.any() else np.inf


def curves_for(W, full=True):
    out = {"svd": svd_curve(W)}
    for lname, (k, order, lsb) in LAYOUTS.items():
        if not full and lname not in ("mpo_k2_msb", "mpo_k4_msb"):
            continue
        out[lname] = mpo_curve(W, k, order, lsb)
    if full:
        out["mpo_k4_adapt"] = mpo_adapt_curve(W)
    return out


def work(args):
    key, W = args
    li, role = key
    m, n = W.shape
    res = {"layer": li, "role": role, "shape": [m, n]}
    for tag, M in [("trained", W), ("permuted", null_permuted(W, matrix_seed(li, role, 1)))]:
        cur = curves_for(M, full=(tag == "trained"))
        res[tag] = {
            "curves": cur,
            "err_at_frac": {meth: [err_at_frac(*cur[meth], f, m * n) for f in FRACS] for meth in cur},
            "frac_at_err": {meth: [frac_at_err(*cur[meth], e, m * n) for e in ERRS] for meth in cur},
        }
    return res


def main():
    items = list(weights_npz(NAME).items())
    t = time.time()
    with spawn_pool(8) as pool:
        res = list(pool.imap(work, items, chunksize=1))
    print(f"done in {time.time() - t:.0f}s")
    save_json({"fracs": FRACS, "errs": ERRS, "matrices": res}, os.path.join(RES, f"exp2_{NAME}.json"))


if __name__ == "__main__":
    main()
