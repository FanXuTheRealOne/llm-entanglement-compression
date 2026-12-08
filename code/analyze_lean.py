"""Tables and figures for the lean run: Q1 (map + reshapings), A2 (MPO vs SVD), Q2 (predictors),
A3 (symmetries / disentangler), Q3 (allocation).  Writes results_v2/lean_summary.json and figs/."""
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from common import *

FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)
L = pickle.load(open(os.path.join(RES, "lean_stats_smollm2.pkl"), "rb"))
st, ORD, VER = L["stats"], L["orders"], L["versions"]
keys = sorted(st, key=lambda k: (k[0], SMOL_ROLES.index(k[1])))
S = {}

# For the rows|cols order, use the exact row/column boundary (= the singular values of W itself).
# (The "most balanced" cut chosen in stage 1 differs from that boundary for the non-square MLP
# matrices, so we recompute it here.)  Relabeling rows/cols does not change singular values.
Wall = weights_npz("smollm2")
for k in keys:
    m, n = st[k]["shape"]
    p = st[k]["svals"] ** 2 / np.sum(st[k]["svals"] ** 2)
    g = np.linalg.svd(null_gaussian(Wall[k], matrix_seed(k[0], k[1], 3)), compute_uv=False)
    pg = g ** 2 / np.sum(g ** 2)
    sm = float(np.log2(min(m, n)))
    st[k]["ent"]["rows|cols"] = {"trained": {**all_entropies(p), "Smax": sm}, "permuted": {**all_entropies(p), "Smax": sm},
                                 "gaussian": {**all_entropies(pg), "Smax": sm}}


def nS(k, o, v, a="S1"):
    e = st[k]["ent"][o][v]
    return e[a] / e["Smax"]


# ---------------- Q1 -------------------------------------------------------------------------
q1 = {}
for o in ORD:
    row = {}
    for v in VER:
        x = np.array([nS(k, o, v) for k in keys])
        row[v] = {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max())}
    gap = np.array([nS(k, o, "permuted") - nS(k, o, "trained") for k in keys])
    row["trained_below_permuted_by_>0.01"] = float(np.mean(gap > 0.01))
    row["gap_vs_permuted_mean"] = float(gap.mean())
    row["gap_vs_permuted_max"] = float(gap.max())
    row["by_role_trained"] = {r: float(np.mean([nS(k, o, "trained") for k in keys if k[1] == r])) for r in SMOL_ROLES}
    row["by_role_permuted"] = {r: float(np.mean([nS(k, o, "permuted") for k in keys if k[1] == r])) for r in SMOL_ROLES}
    q1[o] = row
S["Q1"] = q1
lowest = sorted(keys, key=lambda k: nS(k, "rows|cols", "trained"))[:8]
S["Q1_lowest_svdcut"] = [[f"{k[0]}|{k[1]}", nS(k, "rows|cols", "trained")] for k in lowest]

fig, ax = plt.subplots(figsize=(9, 4))
cols = {"trained": "#1f4e79", "permuted": "#c55a11", "gaussian": "#bfbfbf"}
for vi, v in enumerate(VER):
    data = [[nS(k, o, v) for k in keys] for o in ORD]
    bp = ax.boxplot(data, positions=np.arange(len(ORD)) + (vi - 1) * 0.25, widths=0.22, patch_artist=True,
                    flierprops={"markersize": 2})
    for b in bp["boxes"]:
        b.set_facecolor(cols[v])
    ax.plot([], [], color=cols[v], lw=8, label={"trained": "trained weights", "permuted": "same matrix, rows/cols shuffled",
                                                 "gaussian": "Gaussian random"}[v])
ax.set_xticks(range(len(ORD)))
ax.set_xticklabels(["rows | cols\n(= ordinary SVD)", "interleaved, MSB\n(MPO layout)", "interleaved, LSB", "random digit order"])
ax.set_ylabel("S / S_max at the middle cut")
ax.set_title("SmolLM2-135M, all 210 linear weights: entanglement by reshaping")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "lean_q1_orders.png"), dpi=200)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), sharey=True)
for ax, o in zip(axes, ["rows|cols", "inter_msb"]):
    M = np.full((7, 30), np.nan)
    for k in keys:
        M[SMOL_ROLES.index(k[1]), k[0]] = nS(k, o, "trained")
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.6, vmax=1)
    ax.set_title({"rows|cols": "rows | cols cut (ordinary SVD spectrum)", "inter_msb": "MPO middle cut (interleaved digits)"}[o], fontsize=9)
    ax.set_xlabel("layer")
axes[0].set_yticks(range(7))
axes[0].set_yticklabels(SMOL_ROLES, fontsize=8)
fig.colorbar(im, ax=axes, label="S / S_max")
plt.savefig(os.path.join(FIG, "lean_q1_map.png"), dpi=200, bbox_inches="tight")
plt.close()

# ---------------- A2 -------------------------------------------------------------------------
fr = L["fr_a2"]
a2 = {}
for i, f in enumerate(fr):
    e = {m: np.array([st[k]["a2"][m][i] for k in keys]) for m in ["svd", "mpo_k4", "mpo_k2", "mpo_k4_permuted"]}
    a2[str(f)] = {m: float(v.mean()) for m, v in e.items()}
    a2[str(f)]["frac_mpo_k4_beats_svd"] = float(np.mean(e["mpo_k4"] < e["svd"]))
    a2[str(f)]["frac_mpo_k2_beats_svd"] = float(np.mean(e["mpo_k2"] < e["svd"]))
    a2[str(f)]["mean_mpo_k4_minus_permuted"] = float(np.mean(e["mpo_k4"] - e["mpo_k4_permuted"]))
    a2[str(f)]["max_abs_mpo_k4_minus_permuted"] = float(np.max(np.abs(e["mpo_k4"] - e["mpo_k4_permuted"])))
S["A2"] = a2
fig, ax = plt.subplots(figsize=(5.2, 5))
for i, f in enumerate(fr):
    ax.scatter([st[k]["a2"]["svd"][i] for k in keys], [st[k]["a2"]["mpo_k4"][i] for k in keys], s=8, label=f"stored = {int(f * 100)}%")
ax.plot([0, 1], [0, 1], color="gray", lw=1)
ax.set_xlabel("truncated SVD, relative error")
ax.set_ylabel("MPO (k=4), relative error")
ax.set_title("Same stored size, all 210 matrices\n(above the line = MPO worse)", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "lean_a2_mpo_vs_svd.png"), dpi=200)
plt.close()

# ---------------- Q2: which entropy predicts truncation error? -------------------------------
q2 = {}
for target, o, idx in [("svd_err@50%", "rows|cols", "svd"), ("mpo_err@50%", "inter_msb", "mpo_k4")]:
    y = np.array([st[k]["a2"][idx][1] for k in keys])
    q2[target] = {}
    for a in ["S0.25", "S0.5", "S1", "S2", "Sinf"]:
        x = np.array([nS(k, o, "trained", a) for k in keys])
        rho = spearmanr(x, y).statistic
        within = [spearmanr([nS(k, o, "trained", a) for k in keys if k[1] == r],
                            [st[k]["a2"][idx][1] for k in keys if k[1] == r]).statistic for r in SMOL_ROLES]
        q2[target][a] = {"spearman_all": float(rho), "spearman_within_role_median": float(np.median(within))}
S["Q2"] = q2
fig, ax = plt.subplots(figsize=(6.5, 3.6))
al = ["S0.25", "S0.5", "S1", "S2", "Sinf"]
for j, t in enumerate(q2):
    ax.bar(np.arange(5) + (j - 0.5) * 0.38, [q2[t][a]["spearman_within_role_median"] for a in al], width=0.36, label=t)
ax.set_xticks(range(5))
ax.set_xticklabels(["α=1/4", "α=1/2", "α=1 (vN)", "α=2", "α=∞"])
ax.set_ylabel("Spearman ρ (median within role)")
ax.set_title("Which Rényi entropy predicts truncation error at 50% size?", fontsize=10)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "lean_q2_renyi.png"), dpi=200)
plt.close()

# ---------------- A3 -------------------------------------------------------------------------
a3 = {}
for part in ["1", "2", "3"]:
    p = os.path.join(RES, f"exp3_smollm2_{part}.json")
    if os.path.exists(p):
        a3[part] = json.load(open(p))
if "1" in a3:
    P = a3["1"]["part1_permutations"]
    t = {}
    for pname in ["identity", "random", "fiedler", "pca"]:
        v = [P["mlp"][l][pname][r]["mpo_k4"][1] for l in P["mlp"] for r in ["gate_proj", "up_proj", "down_proj"]]
        t[pname] = float(np.mean(v))
    t["svd_same_matrices"] = float(np.mean([P["mlp"][l]["identity"][r]["svd"][1] for l in P["mlp"] for r in ["gate_proj", "up_proj", "down_proj"]]))
    S["A3_mlp_perm_mpo_err@50%"] = t
    S["A3_residual_perm_mpo_err@50%"] = {pn: float(np.mean([v["mpo_k4"][1] for v in d.values()])) for pn, d in P["residual"].items()}
if "2" in a3:
    R = a3["2"]["part2_rotation"]
    S["A3_rotation"] = {q: {"mpo_k4@50%": float(np.mean([v["mpo_k4"][1] for v in R[q].values()])),
                            "svd@50%": float(np.mean([v["svd"][1] for v in R[q].values()]))} for q in ["none", "pca", "haar"]}
    S["A3_rotation"]["ppl_check"] = R["ppl_check"]
p = os.path.join(RES, "exp3b_disentangler_check.json")
if os.path.exists(p):
    S["A3_paid_disentangler"] = json.load(open(p))

# ---------------- Q3 -------------------------------------------------------------------------
p = os.path.join(RES, "lean_q3_smollm2", "summary.json")
if os.path.exists(p):
    Q = json.load(open(p))
    S["Q3"] = {"baseline_ppl": Q["baseline_ppl"], "baseline_ci95": Q["baseline_ci95"], "accounting": Q["accounting"],
               "rows": [{k: r[k] for k in r if k != "per_matrix_frac"} for r in Q["results"]], "paired": Q.get("paired")}
    budgets = sorted({r["budget"] for r in Q["results"]}, reverse=True)
    fig, axes = plt.subplots(1, len(budgets), figsize=(12, 4), sharey=True)
    pols = ["uniform", "ent_vn", "ent_r05", "recon"]
    for ax, bud in zip(np.atleast_1d(axes), budgets):
        for j, meth in enumerate(["svd", "mpo", "svd_w"]):
            vals = []
            for pol in pols:
                r = [x for x in Q["results"] if x["budget"] == bud and x["method"] == meth and x["policy"] == pol]
                vals.append(r[0]["ppl"] if r else np.nan)
            ax.bar(np.arange(4) + (j - 1) * 0.27, vals, width=0.25, label={"svd": "truncated SVD", "mpo": "MPO (k=4)", "svd_w": "activation-aware SVD"}[meth])
        ax.axhline(Q["baseline_ppl"], color="k", lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["uniform", "by vN\nentropy", "by Rényi-½\nentropy", "greedy on\nspectrum"], fontsize=8)
        ax.set_title(f"linear weights kept: {bud:.1%} (whole model {1 - (1 - bud) * Q['accounting']['linear_weights'] / Q['accounting']['total_unique']:.1%})", fontsize=9)
    np.atleast_1d(axes)[0].set_ylabel("WikiText-2 test perplexity (log)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "lean_q3_allocation.png"), dpi=200)
    plt.close()

save_json(S, os.path.join(RES, "lean_summary.json"))
print(json.dumps(S, indent=1, default=str)[:12000])
