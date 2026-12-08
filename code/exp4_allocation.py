"""Exp 4 (Q3, the core question): at a fixed total stored size, does allocating the budget by measured
entanglement beat allocating it uniformly?  Evaluated by WikiText-2 test perplexity.

Design: method {svd, svd_w, mpo} x policy {uniform, ent_vn, ent_r05, recon, data} x budget.
Budget = stored parameters of the 210 compressed linear layers as a fraction of their dense size
(106,168,320).  The embedding (28.3M, tied with the LM head) and norms are never compressed.
"20% fewer parameters for the whole model" corresponds to keeping 74.67% of the linear weights.

Stages (each cached under results_v2/exp4_<model>/):
  calib.npz       input second moments of every linear layer on 32 x 1024 WikiText-2 *train* tokens
  menus_<m>.pkl   per-matrix menu of levels for method m
  ent.json        entropies at the truncation cut of each method
  sens_<m>.json   loss sensitivity of each matrix: Δloss when only that matrix is compressed to ~50%
                  of its size, on 8 x 1024 *train* tokens, divided by its err^2
  wn_<cfg>.npy    per-window test NLL for every configuration
"""
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

from common import *
from complib import *

NAME = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
STAGE = sys.argv[2] if len(sys.argv) > 2 else "all"
OUT = os.path.join(RES, f"exp4_{NAME}")
os.makedirs(OUT, exist_ok=True)
METHODS = ["svd", "svd_w", "mpo"]
POLICIES = ["uniform", "ent_vn", "ent_r05", "recon", "data"]
total_unique = None


def budgets_for(acc):
    lin, tot = acc["linear_weights"], acc["total_unique"]
    b20 = 1 - 0.2 * tot / lin
    return sorted({0.95, 0.9, 0.8, round(b20, 4), 0.6}, reverse=True)


# ----------------------------------------------------------------------------------------------
def collect_calibration(model, mods, dev):
    import torch

    path = os.path.join(OUT, "calib.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {tuple_key(k): z[k] for k in z.files}
    X = windows(token_stream(NAME, "train"), 1024, n=32, seed=1234)
    acc = {}
    hooks = []
    for key, m in mods:
        def hook(mod, inp, out, key=key):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            acc[key] = acc.get(key, 0) + (x.T @ x).cpu().double().numpy()
        hooks.append(m.register_forward_hook(hook))
    with torch.no_grad():
        for i in range(0, len(X), 4):
            model(torch.from_numpy(X[i:i + 4].astype(np.int64)).to(dev))
    for h in hooks:
        h.remove()
    ntok = X.size
    C = {k: v / ntok for k, v in acc.items()}
    np.savez(path, **{f"{k[0]}|{k[1]}": v for k, v in C.items()})
    return C


def whitening(C):
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, w.max() * 1e-6)
    S = (V * np.sqrt(w)) @ V.T
    Sinv = (V / np.sqrt(w)) @ V.T
    return S, Sinv


def _menu_job(args):
    meth, key, W, S = args
    os.environ["OMP_NUM_THREADS"] = "1"
    if meth == "svd":
        return key, svd_menu(W)
    if meth == "svd_w":
        return key, svd_menu(W, S=S)
    return key, mpo_menu(W)


def build_menus(meth, Ws, Ss):
    path = os.path.join(OUT, f"menus_{meth}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    t = time.time()
    with spawn_pool(8) as pool:
        res = pool.map(_menu_job, [(meth, k, Ws[k], Ss.get(k) if meth == "svd_w" else None) for k in Ws], chunksize=1)
    menus = dict(res)
    pickle.dump(menus, open(path, "wb"))
    print(f"menus {meth}: {time.time() - t:.0f}s")
    return menus


def entropies_at_cut(Ws, Ss):
    path = os.path.join(OUT, "ent.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return {meth: {tuple_key(k): v for k, v in dd.items()} for meth, dd in d.items()}
    out = {m: {} for m in METHODS}
    for k, W in Ws.items():
        m, n = W.shape
        for meth, M in [("svd", W), ("svd_w", W @ Ss[k])]:
            s = np.linalg.svd(M, compute_uv=False)
            p = s ** 2 / np.sum(s ** 2)
            out[meth][k] = {**all_entropies(p), "Smax": float(np.log2(min(m, n)))}
        a, b = mpo_site_dims(m, n, MPO_K)
        T, dims = mpo_tensor(W, a, b)
        cut = MPO_K // 2
        p = cut_spectrum(T, dims, cut)
        out["mpo"][k] = {**all_entropies(p), "Smax": float(np.log2(min(np.prod(dims[:cut]), np.prod(dims[cut:]))))}
    save_json({meth: {f"{k[0]}|{k[1]}": v for k, v in d.items()} for meth, d in out.items()}, path)
    return out


def tuple_key(s):
    a, b = s.split("|")
    return int(a), b


# ----------------------------------------------------------------------------------------------
def reconstruct(meth, W, spec, S=None, Sinv=None):
    if meth == "mpo":
        return mpo_apply(W, spec)
    if meth == "svd":
        return svd_apply(W, spec)
    return svd_apply(W, spec, S=S, Sinv=Sinv)


def _rec_job(args):
    meth, key, W, spec, S, Sinv = args
    return key, reconstruct(meth, W, spec, S, Sinv).astype(np.float32)


def apply_config(model, mods, meth, choice, Ws, Ss, Sinvs):
    jobs = [(meth, k, Ws[k], choice[k][2], Ss.get(k), Sinvs.get(k)) for k in Ws if choice[k][2][0] != "dense"]
    with spawn_pool(8) as pool:
        recs = dict(pool.map(_rec_job, jobs, chunksize=1))
    for k, m in mods:
        set_W(m, recs[k] if k in recs else Ws[k], NAME)


def restore(model, mods, Ws):
    for k, m in mods:
        set_W(m, Ws[k], NAME)


def sensitivities(meth, model, mods, menus, Ws, Ss, Sinvs, dev):
    path = os.path.join(OUT, f"sens_{meth}.json")
    if os.path.exists(path):
        d = json.load(open(path))
        return {tuple_key(k): v for k, v in d.items()}
    Xc = windows(token_stream(NAME, "train"), 1024, n=8, seed=999)
    base = window_nll(model, Xc, dev, batch=4)
    L0 = base[:, 0].sum() / base[:, 1].sum()
    out = {}
    t = time.time()
    for idx, (k, m) in enumerate(mods):
        W = Ws[k]
        lvl = menus[k].best_under(0.5 * W.size)
        R = reconstruct(meth, W, lvl[2], Ss.get(k), Sinvs.get(k))
        set_W(m, R, NAME)
        wn = window_nll(model, Xc, dev, batch=4)
        set_W(m, W, NAME)
        dL = wn[:, 0].sum() / wn[:, 1].sum() - L0
        out[k] = {"dloss": float(dL), "err": lvl[1], "cost": lvl[0], "sens": float(max(dL, 1e-6) / max(lvl[1] ** 2, 1e-12))}
        if idx % 20 == 0:
            print(f"  sens {meth} {idx}/{len(mods)} {time.time() - t:.0f}s  {k} dL={dL:.4f} err={lvl[1]:.3f}", flush=True)
    save_json({f"{k[0]}|{k[1]}": v for k, v in out.items()}, path)
    return out


def choose(meth, policy, menus, keys, Ws, ent, sens, budget_total):
    ms = [menus[k] for k in keys]
    sizes = [Ws[k].size for k in keys]
    if policy == "uniform":
        ch = policy_fraction(ms, sizes, np.ones(len(keys)), budget_total)
    elif policy in ("ent_vn", "ent_r05"):
        a = "S1" if policy == "ent_vn" else "S0.5"
        w = [2 ** (ent[meth][k][a] - ent[meth][k]["Smax"]) for k in keys]
        ch = policy_fraction(ms, sizes, w, budget_total)
    elif policy == "recon":
        ch = policy_greedy(ms, np.ones(len(keys)), budget_total)
    elif policy == "data":
        ch = policy_greedy(ms, np.array([sens[meth][k]["sens"] for k in keys]), budget_total)
    return dict(zip(keys, ch))


def main():
    dev = device_default()
    model, _ = load_model(NAME, device=dev)
    acc = param_accounting(model, NAME)
    mods = linear_modules(model, NAME)
    keys = [k for k, _ in mods]
    Ws = {k: get_W(m, NAME) for k, m in mods}
    C = collect_calibration(model, mods, dev)
    Ss, Sinvs = {}, {}
    for k in keys:
        Ss[k], Sinvs[k] = whitening(C[k])
    ent = entropies_at_cut(Ws, Ss)
    menus = {meth: build_menus(meth, Ws, Ss) for meth in METHODS}
    if STAGE == "menus":
        return
    sens = {meth: sensitivities(meth, model, mods, menus[meth], Ws, Ss, Sinvs, dev) for meth in METHODS}
    if STAGE == "sens":
        return
    X = windows(token_stream(NAME, "test"), 1024)
    lin = acc["linear_weights"]
    summary = []
    for budget in budgets_for(acc):
        for meth in METHODS:
            for policy in POLICIES:
                cfg = f"{meth}_{policy}_{budget}"
                fpath = os.path.join(OUT, f"wn_{cfg}.npy")
                ch = choose(meth, policy, menus[meth], keys, Ws, ent, sens, budget * lin)
                stored = sum(ch[k][0] for k in keys)
                ndense = sum(1 for k in keys if ch[k][2][0] == "dense")
                if os.path.exists(fpath):
                    wn = np.load(fpath)
                else:
                    t = time.time()
                    apply_config(model, mods, meth, ch, Ws, Ss, Sinvs)
                    wn = window_nll(model, X, dev)
                    restore(model, mods, Ws)
                    np.save(fpath, wn)
                    print(f"{cfg}: ppl {ppl_from(wn):.2f}  stored {stored / lin:.4f}  dense {ndense}  ({time.time() - t:.0f}s)", flush=True)
                summary.append({"method": meth, "policy": policy, "budget": budget, "stored_linear": int(stored),
                                "stored_frac_linear": stored / lin,
                                "stored_frac_total": (acc["total_unique"] - lin + stored) / acc["total_unique"],
                                "n_dense": ndense, "ppl": ppl_from(wn), "ppl_ci95": bootstrap_ppl(wn),
                                "choice": {f"{k[0]}|{k[1]}": [ch[k][0], ch[k][1], list(ch[k][2])] for k in keys}})
                save_json({"accounting": acc, "results": summary}, os.path.join(OUT, "summary.json"))


if __name__ == "__main__":
    main()
