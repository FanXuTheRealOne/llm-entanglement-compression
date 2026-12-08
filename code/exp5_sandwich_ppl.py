"""Exp 5: the gate + MPO + gate "sandwich" with honest accounting, measured by perplexity.

Each matrix W is stored as  W_hat = (U (x) I) * MPO * (V (x) I)^T  with orthogonal gates U, V acting on the
row / column digits of the first three MPO sites.  Gates are counted in the stored size as d(d-1)/2 angles.
Compared at the same total stored size with truncated SVD and with a plain 4-site MPO.

A sample of matrices is used (all 7 matrices of layers 10 and 20), not the whole model.
Part A: all sampled matrices replaced at once, for several stored fractions.
Part B: one matrix replaced at a time (as in Aizpurua et al.), layer 10, stored fraction 0.5.
Perplexity: WikiText-2 test, first N non-overlapping 1024-token windows; comparisons are paired.

    python exp5_sandwich_ppl.py [n_windows] [n_workers]
"""
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import *

NAME = "smollm2"
FR_ALL = [0.9, 0.75, 0.5]
SAMPLE_LAYERS = [10, 20]
SINGLE_LAYERS = [10]
F_SINGLE = 0.5
METHODS = ["svd", "mpo", "mpo+gates"]
GATES_PATH = os.path.join(RES, "exp5_gates.npz")


def train_gates(args):
    """Worker: optimise the two orthogonal gates for one matrix.  Runs in a spawned process."""
    key, W = args
    import torch

    torch.set_num_threads(1)
    from exp3b_disentangler_check import optimise

    a, b = mpo_site_dims(*W.shape, 4)
    _, U, V, _, _ = optimise(W, a, b)
    return key, U, V


def rotate(W, U, V):
    """(U^T (x) I) W (V (x) I)"""
    m, n = W.shape
    da, db = U.shape[0], V.shape[0]
    return np.einsum("ji,jbkd,kl->ibld", U, W.reshape(da, m // da, db, n // db), V, optimize=True).reshape(m, n)


def unrotate(M, U, V):
    """(U (x) I) M (V (x) I)^T"""
    m, n = M.shape
    da, db = U.shape[0], V.shape[0]
    return np.einsum("ij,jbkd,lk->ibld", U, M.reshape(da, m // da, db, n // db), V, optimize=True).reshape(m, n)


def chi_for(dims, size, f):
    from lean_matrix_stats import chi_for_frac

    return chi_for_frac(dims, size, f)


def approx(W, f, method, gate=None):
    """Return (W_hat, stored parameter count) at total stored fraction f."""
    m, n = W.shape
    if method == "svd":
        r = svd_rank_for_fraction(m, n, f)
        return svd_reconstruct(W, r), svd_params(m, n, r)
    a, b = mpo_site_dims(m, n, 4)
    gcost = 0
    Wr = W
    if method == "mpo+gates":
        U, V = gate
        gcost = U.shape[0] * (U.shape[0] - 1) // 2 + V.shape[0] * (V.shape[0] - 1) // 2
        Wr = rotate(W, U, V)
    T, dims = mpo_tensor(Wr, a, b)
    chi = chi_for(dims, m * n, (f * m * n - gcost) / (m * n))
    if chi < 1:
        return np.zeros_like(W), gcost
    cores = tt_svd(T, dims, tt_bonds_for_chi(dims, chi))
    M = mpo_untensor(tt_contract(cores), a, b)
    stored = tt_params(dims, [c.shape[2] for c in cores[:-1]]) + gcost
    return (unrotate(M, *gate) if method == "mpo+gates" else M), stored


def main():
    n_win = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    out_path = os.path.join(RES, "exp5_sandwich_ppl.json")
    dev = device_default()
    model, _ = load_model(NAME, device=dev)
    mods = dict(linear_modules(model))
    keys = [k for k in mods.keys() if k[0] in SAMPLE_LAYERS]
    orig = {k: get_W(mods[k]) for k in keys}

    # ---- gates for all matrices (cached) ----
    gates = {}
    if os.path.exists(GATES_PATH):
        z = np.load(GATES_PATH)
        gates = {k: (z[f"{k[0]}|{k[1]}|U"], z[f"{k[0]}|{k[1]}|V"]) for k in keys if f"{k[0]}|{k[1]}|U" in z}
    todo = sorted([k for k in keys if k not in gates], key=lambda k: -orig[k].size)
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn")) as ex:
            for i, (k, U, V) in enumerate(ex.map(train_gates, [(k, orig[k]) for k in todo])):
                gates[k] = (U, V)
                if (i + 1) % 20 == 0 or i + 1 == len(todo):
                    print(f"gates {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        np.savez(GATES_PATH, **{f"{k[0]}|{k[1]}|{n}": g for k, (U, V) in gates.items() for n, g in (("U", U), ("V", V))})
    orth = max(float(np.abs(U.T @ U - np.eye(len(U))).max()) for U, V in gates.values())

    X = windows(token_stream(NAME, "test"), 1024)[:n_win]
    wn_base = window_nll(model, X, dev)
    res = {"n_windows": n_win, "baseline_ppl": ppl_from(wn_base), "baseline_ci95": list(bootstrap_ppl(wn_base)),
           "gate_orthogonality_err": orth, "all": [], "single": []}
    print("baseline", res["baseline_ppl"], "orth", orth, flush=True)

    def evaluate(ks, f):
        row, wns = {"f": f}, {}
        for meth in METHODS:
            errs, stored = {}, 0
            for k in ks:
                What, st = approx(orig[k], f, meth, gates[k])
                errs[f"{k[0]}|{k[1]}"] = rel_err(What, orig[k])
                stored += st
                set_W(mods[k], What)
            wns[meth] = window_nll(model, X, dev)
            for k in ks:
                set_W(mods[k], orig[k])
            row[meth] = {"ppl": ppl_from(wns[meth]), "ci95": list(bootstrap_ppl(wns[meth])),
                         "stored_frac": stored / sum(orig[k].size for k in ks),
                         "mean_rel_err": float(np.mean(list(errs.values()))), "rel_err": errs}
        row["gates_vs_svd"] = paired_bootstrap_logratio(wns["mpo+gates"], wns["svd"])
        row["gates_vs_mpo"] = paired_bootstrap_logratio(wns["mpo+gates"], wns["mpo"])
        e = {m: row[m]["rel_err"] for m in METHODS}
        row["frac_gates_beat_svd_recon"] = float(np.mean([e["mpo+gates"][k] < e["svd"][k] for k in e["svd"]]))
        row["frac_gates_beat_mpo_recon"] = float(np.mean([e["mpo+gates"][k] < e["mpo"][k] for k in e["svd"]]))
        return row

    # ---- Part A: all sampled matrices at once ----
    for f in FR_ALL:
        row = evaluate(keys, f)
        res["all"].append(row)
        print("ALL", f, {m: (round(row[m]["ppl"], 2), round(row[m]["mean_rel_err"], 4), round(row[m]["stored_frac"], 4)) for m in METHODS},
              "recon wins vs svd", round(row["frac_gates_beat_svd_recon"], 3),
              "gates/svd", round(row["gates_vs_svd"]["log_ratio"], 4), [round(x, 4) for x in row["gates_vs_svd"]["ci95"]], flush=True)
        save_json(res, out_path)

    # ---- Part B: one matrix at a time ----
    for k in [k for k in keys if k[0] in SINGLE_LAYERS]:
        row = evaluate([k], F_SINGLE)
        row["matrix"] = f"{k[0]}|{k[1]}"
        res["single"].append(row)
        print("ONE", row["matrix"], {m: (round(row[m]["ppl"], 4), round(row[m]["mean_rel_err"], 4)) for m in METHODS},
              "gates/svd", round(row["gates_vs_svd"]["log_ratio"], 5), [round(x, 5) for x in row["gates_vs_svd"]["ci95"]], flush=True)
        save_json(res, out_path)

    check = window_nll(model, X[:4], dev)
    assert np.allclose(check, wn_base[:4]), "weights were not restored"
    print("done", flush=True)


if __name__ == "__main__":
    main()
