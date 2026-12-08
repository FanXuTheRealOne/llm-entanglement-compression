"""Lean run, stage 2 (Q3, the core question): budget allocation at a fixed total stored size.

method  in {svd, mpo, svd_w}  (svd_w = activation-aware SVD, a stronger classical reference)
policy  in {uniform, ent_vn, ent_r05, recon}
budget  in {0.90, 0.7467} of the 106.17M linear-layer weights; 0.7467 is exactly "20% fewer stored
        parameters for the whole 134.5M model" (embedding and norms untouched).
Metric: WikiText-2 test perplexity on the first 100 non-overlapping 1024-token windows (102,400
tokens), with 95% bootstrap intervals and paired bootstrap tests between configurations.
Needs results_v2/lean_stats_<model>.pkl from lean_matrix_stats.py.
"""
import os
import pickle
import sys
import time

import numpy as np
import torch

from common import *
from complib import Menu, policy_fraction, policy_greedy, MPO_K

NAME = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
NWIN = 100
OUT = os.path.join(RES, f"lean_q3_{NAME}")
os.makedirs(OUT, exist_ok=True)
CONFIGS = ([("svd", p) for p in ["uniform", "ent_vn", "ent_r05", "recon"]] +
           [("mpo", p) for p in ["uniform", "ent_vn", "ent_r05", "recon"]] +
           [("svd_w", p) for p in ["uniform", "ent_vn", "recon"]])


def svd_menu_from(s, m, n):
    tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))
    lv = [(0, 1.0, ("svd", 0))]
    for r in range(1, len(s) + 1):
        if r * (m + n) >= m * n:
            break
        lv.append((r * (m + n), float(tail[r - 1]), ("svd", r)))
    lv.append((m * n, 0.0, ("dense",)))
    return Menu(lv)


def main():
    dev = device_default()
    model, _ = load_model(NAME, device=dev)
    acc = param_accounting(model, NAME)
    mods = linear_modules(model, NAME)
    keys = [k for k, _ in mods]
    Ws = {k: get_W(m, NAME) for k, m in mods}
    st = pickle.load(open(os.path.join(RES, f"lean_stats_{NAME}.pkl"), "rb"))["stats"]

    # --- calibration second moments (WikiText-2 train) for the activation-aware SVD -------------
    cpath = os.path.join(OUT, "calib.npz")
    if os.path.exists(cpath):
        z = np.load(cpath)
        C = {(int(s.split("|")[0]), s.split("|")[1]): z[s] for s in z.files}
    else:
        Xc = windows(token_stream(NAME, "train"), 1024, n=16, seed=1234)
        C, hooks = {}, []
        for k, m in mods:
            def hook(mod, inp, out, k=k):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                C[k] = C.get(k, 0) + (x.T @ x).cpu().double().numpy()
            hooks.append(m.register_forward_hook(hook))
        with torch.no_grad():
            for i in range(0, 16, 4):
                model(torch.from_numpy(Xc[i:i + 4].astype(np.int64)).to(dev))
        for h in hooks:
            h.remove()
        C = {k: v / Xc.size for k, v in C.items()}
        np.savez(cpath, **{f"{k[0]}|{k[1]}": v for k, v in C.items()})

    # --- menus and entropies --------------------------------------------------------------------
    menus = {"svd": {}, "mpo": {}, "svd_w": {}}
    ent = {"svd": {}, "mpo": {}, "svd_w": {}}
    wfac = {}
    for k in keys:
        W = Ws[k]
        m, n = W.shape
        s = st[k]["svals"]
        menus["svd"][k] = svd_menu_from(s, m, n)
        p = s ** 2 / np.sum(s ** 2)
        ent["svd"][k] = {**all_entropies(p), "Smax": np.log2(min(m, n))}
        lv = [(0, 1.0, ("mpo", 0))] + [(c, e, ("mpo", chi)) for c, e, chi in st[k]["mpo_menu"] if chi > 0]
        lv.append((m * n, 0.0, ("dense",)))
        menus["mpo"][k] = Menu(lv)
        a, b = mpo_site_dims(m, n, MPO_K)
        T, dims = mpo_tensor(W, a, b)
        pm = cut_spectrum(T, dims, MPO_K // 2)
        ent["mpo"][k] = {**all_entropies(pm), "Smax": np.log2(min(np.prod(dims[:2]), np.prod(dims[2:])))}
        w, V = np.linalg.eigh(C[k])
        w = np.maximum(w, w.max() * 1e-6)
        S, Sinv = (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T
        U, sw, Vt = np.linalg.svd(W @ S, full_matrices=False)
        wfac[k] = (U, sw, Vt, Sinv)
        menus["svd_w"][k] = svd_menu_from(sw, m, n)
        pw = sw ** 2 / np.sum(sw ** 2)
        ent["svd_w"][k] = {**all_entropies(pw), "Smax": np.log2(min(m, n))}
    save_json({meth: {f"{k[0]}|{k[1]}": v for k, v in d.items()} for meth, d in ent.items()}, os.path.join(OUT, "entropies.json"))

    def reconstruct(meth, k, spec):
        W = Ws[k]
        if spec[0] == "dense":
            return W
        if spec[1] == 0:
            return np.zeros_like(W)
        if meth == "mpo":
            a, b = mpo_site_dims(*W.shape, MPO_K)
            return mpo_compress(W, a, b, spec[1])[0]
        if meth == "svd":
            return svd_reconstruct(W, spec[1])
        U, sw, Vt, Sinv = wfac[k]
        r = spec[1]
        return ((U[:, :r] * sw[:r]) @ Vt[:r]) @ Sinv

    X = windows(token_stream(NAME, "test"), 1024, n=NWIN)
    base = np.load(os.path.join(RES, f"wn_{NAME}_baseline.npy"))[:NWIN]
    lin, tot = acc["linear_weights"], acc["total_unique"]
    b20 = round(1 - 0.2 * tot / lin, 4)
    summary = {"accounting": acc, "n_windows": NWIN, "n_tokens_scored": int(base[:, 1].sum()),
               "baseline_ppl": ppl_from(base), "baseline_ci95": bootstrap_ppl(base), "results": []}
    for budget in [0.9, b20]:
        for meth, pol in CONFIGS:
            ms = [menus[meth][k] for k in keys]
            sizes = [Ws[k].size for k in keys]
            if pol == "uniform":
                ch = policy_fraction(ms, sizes, np.ones(len(keys)), budget * lin)
            elif pol.startswith("ent"):
                a = "S1" if pol == "ent_vn" else "S0.5"
                ch = policy_fraction(ms, sizes, [2 ** (ent[meth][k][a] - ent[meth][k]["Smax"]) for k in keys], budget * lin)
            else:
                ch = policy_greedy(ms, np.ones(len(keys)), budget * lin)
            ch = dict(zip(keys, ch))
            stored = sum(ch[k][0] for k in keys)
            cfg = f"{meth}_{pol}_{budget}"
            f = os.path.join(OUT, f"wn_{cfg}.npy")
            t = time.time()
            if os.path.exists(f):
                wn = np.load(f)
            else:
                for k, m in mods:
                    set_W(m, reconstruct(meth, k, ch[k][2]), NAME)
                wn = window_nll(model, X, dev)
                for k, m in mods:
                    set_W(m, Ws[k], NAME)
                np.save(f, wn)
            fr = [ch[k][0] / Ws[k].size for k in keys]
            r = {"method": meth, "policy": pol, "budget": budget, "stored_linear": int(stored),
                 "stored_frac_linear": stored / lin, "stored_frac_total": (tot - lin + stored) / tot,
                 "n_dense": sum(1 for k in keys if ch[k][2][0] == "dense"),
                 "frac_min": float(min(fr)), "frac_max": float(max(fr)), "frac_std": float(np.std(fr)),
                 "mean_err2": float(np.mean([ch[k][1] ** 2 for k in keys])),
                 "ppl": ppl_from(wn), "ppl_ci95": bootstrap_ppl(wn),
                 "per_matrix_frac": {f"{k[0]}|{k[1]}": ch[k][0] / Ws[k].size for k in keys}}
            summary["results"].append(r)
            print(f"{cfg:28s} ppl {r['ppl']:10.2f}  stored/linear {r['stored_frac_linear']:.4f}  total {r['stored_frac_total']:.4f}  "
                  f"dense {r['n_dense']:3d}  frac[{r['frac_min']:.2f},{r['frac_max']:.2f}]  ({time.time() - t:.0f}s)", flush=True)
            save_json(summary, os.path.join(OUT, "summary.json"))
    # paired comparisons
    comps = []
    for budget in [0.9, b20]:
        for meth in ["svd", "mpo", "svd_w"]:
            u = np.load(os.path.join(OUT, f"wn_{meth}_uniform_{budget}.npy"))
            for pol in ["ent_vn", "ent_r05", "recon"]:
                f = os.path.join(OUT, f"wn_{meth}_{pol}_{budget}.npy")
                if os.path.exists(f):
                    comps.append({"budget": budget, "a": f"{meth}/{pol}", "b": f"{meth}/uniform",
                                  **paired_bootstrap_logratio(np.load(f), u)})
        for pol in ["uniform", "ent_vn", "ent_r05", "recon"]:
            comps.append({"budget": budget, "a": f"mpo/{pol}", "b": f"svd/{pol}",
                          **paired_bootstrap_logratio(np.load(os.path.join(OUT, f"wn_mpo_{pol}_{budget}.npy")),
                                                      np.load(os.path.join(OUT, f"wn_svd_{pol}_{budget}.npy")))})
    summary["paired"] = comps
    save_json(summary, os.path.join(OUT, "summary.json"))
    for c in comps:
        print(c)


if __name__ == "__main__":
    main()
