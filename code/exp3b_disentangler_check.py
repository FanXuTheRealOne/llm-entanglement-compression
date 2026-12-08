"""Exp 3b: independent check of the paid-disentangler result, on more matrices.

The gates are U (acting on the row digits of sites 0..2) and V (column digits of sites 0..2), both
orthogonal, i.e. the stored operator is  W_hat = (U (x) I) * MPO * (V (x) I)^T.  Here we rebuild W_hat
explicitly in the ORIGINAL basis, measure ||W_hat - W|| / ||W|| directly, and count every stored number
(MPO cores + U and V as full orthogonal matrices, both as d(d-1)/2 angles and, more conservatively,
as d^2 dense entries).  Compared with truncated SVD at the same total stored size.
"""
import os
import sys

import numpy as np
import torch

from common import *
from lean_matrix_stats import chi_for_frac

KEYS = [(10, "k_proj"), (10, "q_proj"), (10, "o_proj"), (10, "down_proj"), (20, "v_proj"), (20, "up_proj")]
FR = [0.3, 0.5, 0.75]


def optimise(W, a, b, s1=3, steps=200, keep_frac=0.15):
    m, n = W.shape
    da, db = int(np.prod(a[:s1])), int(np.prod(b[:s1]))
    pa, pb = m // da, n // db
    Wt = torch.from_numpy(W).double()
    Aa = torch.zeros(da, da, dtype=torch.double, requires_grad=True)
    Ab = torch.zeros(db, db, dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([Aa, Ab], lr=0.02)
    dims = [a[s] * b[s] for s in range(4)]
    keep = max(1, int(keep_frac * min(dims[0] * dims[1], dims[2] * dims[3])))

    def rot(Ua, Ub):
        X = Wt.reshape(da, pa, db, pb)
        return torch.einsum("ji,jbkd,kl->ibld", Ua, X, Ub).reshape(m, n)  # (U^T (x) I) W (V (x) I)

    for _ in range(steps):
        Ua, Ub = torch.linalg.matrix_exp(Aa - Aa.T), torch.linalg.matrix_exp(Ab - Ab.T)
        T = rot(Ua, Ub).reshape(a + b).permute([x for s in range(4) for x in (s, 4 + s)]).reshape(dims[0] * dims[1], -1)
        s = torch.linalg.svdvals(T)
        loss = 1 - (s[:keep] ** 2).sum() / (s ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Ua, Ub = torch.linalg.matrix_exp(Aa - Aa.T), torch.linalg.matrix_exp(Ab - Ab.T)
        return rot(Ua, Ub).numpy(), Ua.numpy(), Ub.numpy(), da, db


def main():
    Ws = weights_npz("smollm2")
    out = {}
    for key in KEYS:
        W = Ws[key]
        m, n = W.shape
        a, b = mpo_site_dims(m, n, 4)
        Wr, U, V, da, db = optimise(W, a, b)
        orth = float(max(np.abs(U.T @ U - np.eye(da)).max(), np.abs(V.T @ V - np.eye(db)).max()))
        s = np.linalg.svd(W, compute_uv=False)
        tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))
        res = {"orthogonality_err": orth, "gate_dims": [da, db]}
        for gate_cost_name, gcost in [("angles", da * (da - 1) // 2 + db * (db - 1) // 2), ("dense", da * da + db * db)]:
            rows = []
            for f in FR:
                avail = f * m * n - gcost
                r_svd = svd_rank_for_fraction(m, n, f)
                e_svd = float(tail[r_svd - 1])
                T, dims = mpo_tensor(Wr, a, b)
                chi = chi_for_frac(dims, m * n, avail / (m * n)) if avail > 0 else 0
                if chi == 0:
                    rows.append({"f": f, "svd": e_svd, "mpo+gates": 1.0, "mpo_plain": None})
                    continue
                cores = tt_svd(T, dims, tt_bonds_for_chi(dims, chi))
                M = mpo_untensor(tt_contract(cores), a, b)  # approximation of the rotated matrix
                # back to the original basis: W_hat = (U (x) I) M (V (x) I)^T
                What = np.einsum("ij,jbkd,lk->ibld", U, M.reshape(da, m // da, db, n // db), V).reshape(m, n)
                stored = tt_params(dims, [c.shape[2] for c in cores[:-1]]) + gcost
                chi0 = chi_for_frac(dims, m * n, f)
                Wp, _, _ = mpo_compress(W, a, b, chi0)
                rows.append({"f": f, "svd": e_svd, "mpo+gates": rel_err(What, W), "stored_frac": stored / (m * n),
                             "mpo_plain": rel_err(Wp, W), "chi": chi})
            res[gate_cost_name] = rows
        out[f"{key[0]}|{key[1]}"] = res
        print(key, "orth", f"{orth:.1e}", [(r["f"], round(r["svd"], 3), round(r["mpo+gates"], 3), r["mpo_plain"] and round(r["mpo_plain"], 3)) for r in res["angles"]],
              "| dense-cost:", [round(r["mpo+gates"], 3) for r in res["dense"]], flush=True)
    save_json(out, os.path.join(RES, "exp3b_disentangler_check.json"))


if __name__ == "__main__":
    main()
