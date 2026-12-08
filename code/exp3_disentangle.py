"""Exp 3: can any change of basis expose low entanglement?  Free symmetries and a paid disentangler.

Part 1 - free permutations.  Relabeling the MLP's hidden neurons (rows of gate/up, columns of down,
         jointly) leaves the network's function exactly unchanged, and so does relabeling the
         residual-stream coordinates everywhere (RMSNorm is permutation-invariant).  We search for
         orderings that lower the MPO truncation error: spectral (Fiedler) ordering of a similarity
         graph, 1-D PCA ordering, and swap hill-climbing on two layers.
Part 2 - free rotation.  After folding each RMSNorm gain into the following linear layers, one
         orthogonal Q applied to the whole residual stream (embedding, every input-side matrix on the
         right, every output-side matrix on the left) leaves the network exactly unchanged (the
         "computational invariance" of SliceGPT, arXiv:2401.15024).  We try Q = PCA basis of the
         residual activations and a Haar-random Q, and check perplexity is unchanged.
Part 3 - paid disentangler (Aizpurua et al. style).  Orthogonal gates U (output legs) and V (input
         legs) on the sites around the middle cut of a k=4 MPO, optimised to minimise the discarded
         weight at that cut; their parameters count toward the stored size.
Metric everywhere: relative Frobenius error of the k=4 (and k=2) MSB MPO at fixed stored fractions,
compared with truncated SVD at the same stored size.
"""
import os
import sys
import time

import numpy as np

from common import *
from lean_matrix_stats import mpo_err_at

LAYERS = (0, 10, 20, 29)

NAME = "smollm2"
FR = [0.3, 0.5, 0.75]


def errs(W, ks=(4, 2)):
    m, n = W.shape
    s = np.linalg.svd(W, compute_uv=False)
    tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))
    out = {"svd": [float(tail[svd_rank_for_fraction(m, n, f) - 1]) for f in FR]}
    for k in ks:
        out[f"mpo_k{k}"] = [e for _, e, _ in mpo_err_at(W, k, FR)]
    return out


def mpo_err_total(W, extra, k=4):
    """MPO error when `extra` parameters (gates) are also charged to the budget."""
    m, n = W.shape
    out = []
    for f in FR:
        g = f - extra / (m * n)
        out.append(1.0 if g <= 0 else mpo_err_at(W, k, [g])[0][1])
    return out


def fiedler_order(F):
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
    A = np.abs(Fn @ Fn.T)
    np.fill_diagonal(A, 0)
    L = np.diag(A.sum(1)) - A
    w, V = np.linalg.eigh(L)
    return np.argsort(V[:, 1])


def pca_order(F):
    Fc = F - F.mean(0)
    u, s, vt = np.linalg.svd(Fc, full_matrices=False)
    return np.argsort(u[:, 0])


def midcut_tail(W, chi_frac=0.3):
    """Fast proxy: discarded weight at the middle cut of the k=4 MPO, keeping a fixed share of the spectrum."""
    m, n = W.shape
    a, b = mpo_site_dims(m, n, 4)
    T, dims = mpo_tensor(W, a, b)
    p = cut_spectrum(T, dims, 2)
    keep = max(1, int(chi_frac * len(p)))
    return 1 - p[:keep].sum()


def hill_climb(mats_rows, mats_cols, perm, iters, seed=0):
    """Swap two hidden neurons at a time; keep the swap if the summed middle-cut tail drops."""
    rng = np.random.default_rng(seed)

    def cost(pm):
        return sum(midcut_tail(M[pm]) for M in mats_rows) + sum(midcut_tail(M[:, pm]) for M in mats_cols)

    cur = cost(perm)
    hist = [cur]
    for it in range(iters):
        i, j = rng.integers(0, len(perm), 2)
        p2 = perm.copy()
        p2[i], p2[j] = p2[j], p2[i]
        c = cost(p2)
        if c < cur:
            perm, cur = p2, c
        hist.append(cur)
    return perm, hist


def part1(Ws, layers_hc=()):
    res = {"mlp": {}, "residual": {}}
    nl = max(k[0] for k in Ws) + 1
    for li in LAYERS:
        G, U, D = Ws[(li, "gate_proj")], Ws[(li, "up_proj")], Ws[(li, "down_proj")]
        F = np.concatenate([G, U, D.T], axis=1)
        perms = {"identity": np.arange(G.shape[0]), "random": np.random.default_rng(li).permutation(G.shape[0]),
                 "fiedler": fiedler_order(F), "pca": pca_order(F)}
        if li in layers_hc:
            t = time.time()
            p, hist = hill_climb([G, U], [D], perms["fiedler"].copy(), iters=1500, seed=li)
            perms["fiedler+hillclimb"] = p
            res.setdefault("hillclimb_hist", {})[li] = hist[::25]
            print(f"  hill-climb layer {li}: {hist[0]:.4f} -> {hist[-1]:.4f} ({time.time() - t:.0f}s)", flush=True)
        res["mlp"][li] = {}
        for pname, p in perms.items():
            res["mlp"][li][pname] = {"gate_proj": errs(G[p]), "up_proj": errs(U[p]), "down_proj": errs(D[:, p])}
        print(f"layer {li} mlp perms done", flush=True)
    # residual-stream permutation: one ordering of the 576 coordinates used by every matrix
    cols = [Ws[k] for k in Ws if k[1] in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")]
    rows = [Ws[k].T for k in Ws if k[1] in ("o_proj", "down_proj")]
    F = np.concatenate(cols + rows, axis=0).T  # 576 x (many)
    for pname, p in {"identity": np.arange(F.shape[0]), "fiedler": fiedler_order(F), "pca": pca_order(F)}.items():
        e = {}
        for k, W in Ws.items():
            if k[0] not in LAYERS:
                continue
            Wp = W[:, p] if k[1] in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj") else W[p]
            e[f"{k[0]}|{k[1]}"] = errs(Wp)
        res["residual"][pname] = e
        print(f"residual perm {pname} done", flush=True)
    return res


def part2(model, Ws):
    """Fold RMSNorm gains, rotate the residual stream by Q, measure errors; verify ppl unchanged."""
    import torch

    dev = device_default()
    mods = dict(linear_modules(model))
    nl = len(model.model.layers)
    g_attn = [model.model.layers[l].input_layernorm.weight.detach().cpu().double().numpy() for l in range(nl)]
    g_mlp = [model.model.layers[l].post_attention_layernorm.weight.detach().cpu().double().numpy() for l in range(nl)]
    g_fin = model.model.norm.weight.detach().cpu().double().numpy()
    E = model.model.embed_tokens.weight.detach().cpu().double().numpy()
    folded = {}
    for (l, r), W in Ws.items():
        if r in ("q_proj", "k_proj", "v_proj"):
            folded[(l, r)] = W * g_attn[l][None, :]
        elif r in ("gate_proj", "up_proj"):
            folded[(l, r)] = W * g_mlp[l][None, :]
        else:
            folded[(l, r)] = W
    # residual activation covariance (calibration, train split)
    X = windows(token_stream(NAME, "train"), 1024, n=4, seed=4321)
    with torch.no_grad():
        hs = model(torch.from_numpy(X.astype(np.int64)).to(dev), output_hidden_states=True).hidden_states
    C = sum((h.reshape(-1, h.shape[-1]).float().T @ h.reshape(-1, h.shape[-1]).float()).cpu().double().numpy() for h in hs)
    w, V = np.linalg.eigh(C)
    Qs = {"none": np.eye(576), "pca": V[:, ::-1].copy(), "haar": haar_orthogonal(576, np.random.default_rng(7))}
    out = {}
    for qn, Q in Qs.items():
        e = {}
        for (l, r), W in folded.items():
            if l not in LAYERS:
                continue
            Wq = W @ Q if r in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj") else Q.T @ W
            e[f"{l}|{r}"] = errs(Wq)
        out[qn] = e
        print(f"rotation {qn} done", flush=True)
    # exactness check: build the rotated model and compare perplexity on 32 test windows
    Q = Qs["pca"]
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(torch.from_numpy(E @ Q).float())  # tied head sees E Q too
        for l in range(nl):
            model.model.layers[l].input_layernorm.weight.fill_(1.0)
            model.model.layers[l].post_attention_layernorm.weight.fill_(1.0)
        # final norm gain: fold into the (tied) head is impossible without untying, so keep it but rotate:
        # head(x) = E diag(g) x / rms; with residual rotated, use E Q diag? -> untie and set head = (E*g) Q
        model.lm_head.weight = torch.nn.Parameter(torch.from_numpy((E * g_fin[None, :]) @ Q).float().to(dev))
        model.model.norm.weight.fill_(1.0)
    for (l, r), W in folded.items():
        Wq = W @ Q if r in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj") else Q.T @ W
        set_W(mods[(l, r)], Wq)
    Xt = windows(token_stream(NAME, "test"), 1024)[:16]
    wn_rot = window_nll(model, Xt, dev)
    base = np.load(os.path.join(RES, f"wn_{NAME}_baseline.npy"))[:16]
    out["ppl_check"] = {"rotated_16win": ppl_from(wn_rot), "baseline_16win": ppl_from(base)}
    print("ppl check", out["ppl_check"], flush=True)
    model.load_state_dict(orig_state, strict=False)
    return out


def part3(Ws, keys=((10, "k_proj"),), steps=200):
    """Orthogonal gates on output and input legs of a span of sites, optimised for the middle-cut tail."""
    import torch

    torch.manual_seed(0)
    out = {}
    for key in keys:
        W = Ws[key]
        m, n = W.shape
        a, b = mpo_site_dims(m, n, 4)
        res = {"site_out": a, "site_in": b, "base": errs(W, ks=(4,)), "gates": {}}
        for span in [(1, 3), (0, 3), (1, 4), (0, 4)]:  # sites [s0, s1) the gates act on
            s0, s1 = span
            da, db = int(np.prod(a[s0:s1])), int(np.prod(b[s0:s1]))
            n_gate = da * (da - 1) // 2 + db * (db - 1) // 2
            Wt = torch.from_numpy(W).double()
            Aa = torch.zeros(da, da, dtype=torch.double, requires_grad=True)
            Ab = torch.zeros(db, db, dtype=torch.double, requires_grad=True)
            opt = torch.optim.Adam([Aa, Ab], lr=0.02)
            pre_a, pre_b = int(np.prod(a[:s0])), int(np.prod(b[:s0]))
            post_a, post_b = m // (pre_a * da), n // (pre_b * db)

            def rotate(Wt, Ua, Ub):
                X = Wt.reshape(pre_a, da, post_a, pre_b, db, post_b)
                X = torch.einsum("ij,ajbcld->aibcld", Ua.T, X)
                X = torch.einsum("aibcld,lk->aibckd", X, Ub)
                return X.reshape(m, n)

            def tail(Wr, keep):
                T = Wr.reshape(a + b).permute([x for s in range(4) for x in (s, 4 + s)])
                T = T.reshape(a[0] * b[0] * a[1] * b[1], -1)
                s = torch.linalg.svdvals(T)
                p = s ** 2 / (s ** 2).sum()
                return 1 - p[:keep].sum()

            Tm, dims = mpo_tensor(W, a, b)
            keep = max(1, int(0.15 * min(dims[0] * dims[1], dims[2] * dims[3])))
            for it in range(steps):
                Ua = torch.linalg.matrix_exp(Aa - Aa.T)
                Ub = torch.linalg.matrix_exp(Ab - Ab.T)
                loss = tail(rotate(Wt, Ua, Ub), keep)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                Ua = torch.linalg.matrix_exp(Aa - Aa.T)
                Ub = torch.linalg.matrix_exp(Ab - Ab.T)
                Wr = rotate(Wt, Ua, Ub).numpy()
            res["gates"][f"sites{s0}-{s1 - 1}"] = {"gate_params": n_gate, "dims": [da, db],
                                                    "gate_frac_of_matrix": n_gate / (m * n),
                                                    "err_total_size": mpo_err_total(Wr, n_gate),
                                                    "err_ignoring_gates": [e for _, e, _ in mpo_err_at(Wr, 4, FR)],
                                                    "midcut_tail_before": float(midcut_tail(W, 0.15)),
                                                    "midcut_tail_after": float(midcut_tail(Wr, 0.15))}
            print(key, span, n_gate, res["gates"][f"sites{s0}-{s1 - 1}"]["err_total_size"], flush=True)
        out[f"{key[0]}|{key[1]}"] = res
    return out


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    model, _ = load_model(NAME, device=device_default())
    Ws = {k: get_W(m) for k, m in linear_modules(model)}
    res = {}
    path = os.path.join(RES, f"exp3_{NAME}_{part}.json")
    if part in ("all", "1"):
        res["part1_permutations"] = part1(Ws)
    if part in ("all", "2"):
        res["part2_rotation"] = part2(model, Ws)
    if part in ("all", "3"):
        res["part3_paid_disentangler"] = part3(Ws)
    res["fractions"] = FR
    save_json(res, path)


if __name__ == "__main__":
    main()
