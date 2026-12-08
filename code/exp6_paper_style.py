"""Exp 6: the setting of Aizpurua et al. (arXiv:2410.17397, Table I) on the original SmolLM2-135M.

A weight matrix W is rewritten as  U * MPO * V^T  with full-size orthogonal gates U (m x m) and V (n x n)
(the paper's largest configuration: one gate spanning all qubits on each side).  As in the paper the gates
are NOT counted; only the middle MPO is "classical memory", and it is cut to bond dimension 1.

With full-size gates the best bond-1 middle has a closed form.  Write W = P diag(s) Q^T (SVD).  A bond-1
MPO is a Kronecker product of small matrices, so after any rotation its singular values are products
x_i * y_j * z_k * w_l.  The best choice is therefore: U, V = singular vectors (up to a permutation) and the
middle = the product-form spectrum closest to s.  The reconstruction is  W_hat = P diag(d) Q^T  with d the
fitted product-form values.  (As a check, a 300-step gradient-descent search over U, V on layer-10 k_proj
reached error 0.086; the closed form gives 0.036.)

Part A: each matrix of layer 10 replaced on its own, with and without gates.
Part B: all 210 matrices replaced at once.
Perplexity: WikiText-2 test, first N non-overlapping 1024-token windows; comparisons are paired.

    python exp6_paper_style.py [n_windows]
"""
import os
import sys

import numpy as np

from common import *

NAME = "smollm2"
LAYER = 10


def site_dims(m, n):
    """4-site factorisation.  Same as the rest of the project, except for the 1536 x 576 MLP matrices,
    where the default grouping [6,4,8,8] x [9,4,4,4] can only carry 384 of the 576 singular values in a
    bond-1 operator; [12,4,4,8] x [9,4,4,4] carries all 576."""
    a, b = mpo_site_dims(m, n, 4)
    if (m, n) == (1536, 576):
        a = [12, 4, 4, 8]
    if (m, n) == (576, 1536):
        b = [12, 4, 4, 8]
    assert int(np.prod(a)) == m and int(np.prod(b)) == n
    return a, b


def fit_product_spectrum(s, ranks, iters=200):
    """Best d of the form x (x) y (x) z (x) w (outer product over `ranks`), assigned to the leading
    singular values in matching order.  Returns d aligned with s[:K], K = prod(ranks)."""
    K = int(np.prod(ranks))
    top = np.sort(s[:K])[::-1]
    # start: sorted values laid out in C order, then alternate rank-1 fit <-> re-sorting the assignment
    order = np.arange(K)
    for _ in range(iters):
        S = np.empty(K)
        S[order] = top  # position order[i] holds the i-th largest value
        S = S.reshape(ranks)
        vecs = [np.ones(r) for r in ranks]
        for _ in range(50):  # alternating least squares for a rank-1 tensor
            for ax in range(len(ranks)):
                others = [v for i, v in enumerate(vecs) if i != ax]
                t = S
                for i in reversed(range(len(ranks))):
                    if i != ax:
                        t = np.tensordot(t, vecs[i], axes=([i], [0]))
                vecs[ax] = t / np.prod([o @ o for o in others])
        D = vecs[0]
        for v in vecs[1:]:
            D = np.multiply.outer(D, v)
        D = np.abs(D).reshape(-1)
        new_order = np.argsort(-D, kind="stable")
        if np.array_equal(new_order, order):
            break
        order = new_order
    d = np.empty(K)
    d[np.arange(K)] = np.sort(D)[::-1]  # i-th largest fitted value pairs with i-th largest singular value
    return d


def with_gates(W):
    """Bond-1 middle with free full-size gates.  Returns (W_hat, middle parameter count)."""
    m, n = W.shape
    a, b = site_dims(m, n)
    ranks = [min(x, y) for x, y in zip(a, b)]
    P, s, Qt = np.linalg.svd(W, full_matrices=False)
    d = fit_product_spectrum(s, ranks)
    K = len(d)
    return (P[:, :K] * d) @ Qt[:K], int(sum(x * y for x, y in zip(a, b)))


def without_gates(W):
    """Plain bond-1 MPO truncation of W itself."""
    m, n = W.shape
    a, b = site_dims(m, n)
    What, params, _ = mpo_compress(W, a, b, 1)
    return What, params


def main():
    n_win = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    out_path = os.path.join(RES, "exp6_paper_style.json")
    dev = device_default()
    model, _ = load_model(NAME, device=dev)
    mods = dict(linear_modules(model))
    keys = list(mods.keys())
    orig = {k: get_W(mods[k]) for k in keys}
    hat = {}
    for k in keys:
        g, pg = with_gates(orig[k])
        ng, png = without_gates(orig[k])
        m, n = orig[k].shape
        hat[k] = {"gates": g, "no_gates": ng, "middle_params": pg, "dense_params": m * n,
                  "gate_params_angles": m * (m - 1) // 2 + n * (n - 1) // 2,
                  "err_gates": rel_err(g, orig[k]), "err_no_gates": rel_err(ng, orig[k])}
        assert pg == png
    print("reconstructions ready; mean err gates %.4f, no gates %.4f" % (
        np.mean([h["err_gates"] for h in hat.values()]), np.mean([h["err_no_gates"] for h in hat.values()])), flush=True)

    X = windows(token_stream(NAME, "test"), 1024)[:n_win]
    wn_base = window_nll(model, X, dev)
    base = ppl_from(wn_base)
    res = {"n_windows": n_win, "baseline_ppl": base, "baseline_ci95": list(bootstrap_ppl(wn_base)),
           "per_matrix_err": {f"{k[0]}|{k[1]}": {"gates": h["err_gates"], "no_gates": h["err_no_gates"],
                                                 "middle_params": h["middle_params"], "dense_params": h["dense_params"],
                                                 "gate_params_angles": h["gate_params_angles"]} for k, h in hat.items()},
           "rows": []}
    print("baseline", base, flush=True)

    def measure(label, ks):
        row = {"what": label, "n_matrices": len(ks),
               "dense_params": int(sum(hat[k]["dense_params"] for k in ks)),
               "middle_params": int(sum(hat[k]["middle_params"] for k in ks)),
               "gate_params_angles": int(sum(hat[k]["gate_params_angles"] for k in ks))}
        wns = {}
        for name in ["no_gates", "gates"]:
            for k in ks:
                set_W(mods[k], hat[k][name])
            wns[name] = window_nll(model, X, dev)
            for k in ks:
                set_W(mods[k], orig[k])
            p = ppl_from(wns[name])
            row[name] = {"mean_rel_err": float(np.mean([hat[k]["err_" + name] for k in ks])), "ppl": p,
                         "ci95": list(bootstrap_ppl(wns[name])), "delta_ppl_pct": 100 * (p / base - 1),
                         "vs_base": paired_bootstrap_logratio(wns[name], wn_base)}
        row["gates_vs_no_gates"] = paired_bootstrap_logratio(wns["gates"], wns["no_gates"])
        res["rows"].append(row)
        print(label, "| middle", row["middle_params"], "of", row["dense_params"],
              "| no gates: err %.3f ppl %.4g (%+.2f%%)" % (row["no_gates"]["mean_rel_err"], row["no_gates"]["ppl"], row["no_gates"]["delta_ppl_pct"]),
              "| gates: err %.3f ppl %.4g (%+.2f%%)" % (row["gates"]["mean_rel_err"], row["gates"]["ppl"], row["gates"]["delta_ppl_pct"]), flush=True)
        save_json(res, out_path)

    for role in SMOL_ROLES:
        measure(f"{LAYER}|{role}", [(LAYER, role)])
    measure(f"all 7 matrices of layer {LAYER}", [k for k in keys if k[0] == LAYER])
    measure("all 210 matrices", keys)
    assert np.allclose(window_nll(model, X[:4], dev), wn_base[:4]), "weights were not restored"
    print("done", flush=True)


if __name__ == "__main__":
    main()
