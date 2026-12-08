"""Exp 0: parameter accounting, uncompressed perplexity, and the validation gates.

Gates (stated in the proposal):
  1. MPO reconstruction error falls monotonically with bond dimension and is ~0 at full bond.
  2. Truncated SVD error is ~0 at full rank.
  3. Perplexity is unchanged when every linear layer is replaced by its full-bond MPO reconstruction.
  4. Running a layer in factored form (contracting the MPO cores against the input) gives the same
     output as the dense reconstruction, so evaluating perplexity with dense reconstructions is valid.
"""
import sys
import time

import numpy as np
import torch

from common import *

name = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
dev = device_default()
model, tok = load_model(name, device=dev)
acc = param_accounting(model, name)
print(acc)

mods = linear_modules(model, name)
shapes = {}
for (li, role), m in mods:
    W = get_W(m, name)
    shapes.setdefault(role, list(W.shape))
print("shapes by role", shapes)

# --- perplexity of the uncompressed model ------------------------------------------------------
test = token_stream(name, "test")
X = windows(test, 1024)
print(f"test tokens {len(test)}, windows {len(X)}")
t = time.time()
wn = window_nll(model, X, dev)
dt = time.time() - t
ppl = ppl_from(wn)
lo, hi = bootstrap_ppl(wn)
print(f"baseline ppl {ppl:.3f} [{lo:.3f}, {hi:.3f}]  ({dt:.1f}s)")
np.save(os.path.join(RES, f"wn_{name}_baseline.npy"), wn)

# --- gates 1, 2 on every matrix -----------------------------------------------------------------
gate = []
orig = {}
for (li, role), m in mods:
    W = get_W(m, name)
    orig[(li, role)] = W
    a, b = mpo_site_dims(*W.shape, 4)
    T, dims = mpo_tensor(W, a, b)
    full_chi = max(max_bonds(dims))
    errs = []
    for chi in [1, 2, 4, 8, 16, 32, 64, 128, full_chi]:
        R, npar, _ = mpo_compress(W, a, b, chi)
        errs.append(rel_err(R, W))
    mono = all(errs[i + 1] <= errs[i] + 1e-12 for i in range(len(errs) - 1))
    Rs = svd_reconstruct(W, min(W.shape))
    gate.append({"layer": li, "role": role, "site_out": a, "site_in": b, "mpo_err_full": errs[-1],
                 "mpo_monotone": mono, "svd_err_full": rel_err(Rs, W)})
print("gate 1 monotone all:", all(g["mpo_monotone"] for g in gate),
      " max full-bond MPO err:", max(g["mpo_err_full"] for g in gate),
      " max full-rank SVD err:", max(g["svd_err_full"] for g in gate))

# --- gate 3: full-bond MPO everywhere -> same perplexity ----------------------------------------
for (li, role), m in mods:
    W = orig[(li, role)]
    a, b = mpo_site_dims(*W.shape, 4)
    T, dims = mpo_tensor(W, a, b)
    R, _, _ = mpo_compress(W, a, b, max(max_bonds(dims)))
    set_W(m, R, name)
wn_full = window_nll(model, X, dev)
print(f"full-bond MPO ppl {ppl_from(wn_full):.4f}  vs baseline {ppl:.4f}")
for (li, role), m in mods:
    set_W(m, orig[(li, role)], name)

# --- gate 4: factored forward == dense reconstruction -------------------------------------------
W = orig[mods[10 * (7 if name == 'smollm2' else 4) + 1][0]]
a, b = mpo_site_dims(*W.shape, 4)
R, npar, cores = mpo_compress(W, a, b, 8)
x = np.random.default_rng(0).standard_normal((5, W.shape[1]))
# contract: reshape x to (batch, b0..b3), absorb cores one by one
k = len(a)
X4 = x.reshape([5] + list(b))
# build full operator tensor from cores with legs (a_s, b_s) per site, contract with x site by site
G = [c.reshape(c.shape[0], a[s], b[s], c.shape[2]) for s, c in enumerate(cores)]
# Y[batch, a0..a3] = sum_{b} G0[1,a0,b0,r1] G1[r1,a1,b1,r2] ... X[batch,b0..b3]
Y = np.einsum("pabq,qcdr,reft,tghu,zbdfh->zaceg", G[0], G[1], G[2], G[3], X4).reshape(5, -1)
fwd_err = float(np.abs(Y - x @ R.T).max())
print("gate 4: max |factored - dense| =", fwd_err)

save_json({"model": MODELS[name], "accounting": acc, "shapes": shapes,
           "baseline_ppl": ppl, "baseline_ppl_ci95": [lo, hi], "test_windows": len(X), "seqlen": 1024,
           "test_tokens": int(len(test)), "eval_seconds": dt,
           "gate1_all_monotone": all(g["mpo_monotone"] for g in gate),
           "gate1_max_fullbond_err": max(g["mpo_err_full"] for g in gate),
           "gate2_max_fullrank_svd_err": max(g["svd_err_full"] for g in gate),
           "gate3_fullbond_ppl": ppl_from(wn_full), "gate4_factored_vs_dense_maxabs": fwd_err,
           "per_matrix": gate}, os.path.join(RES, f"exp0_{name}.json"))
