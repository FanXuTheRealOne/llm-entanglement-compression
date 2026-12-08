"""Figures and tables for Exp 1 (entanglement map across reshapings and nulls)."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import *

NAME = sys.argv[1] if len(sys.argv) > 1 else "smollm2"
z = np.load(os.path.join(RES, f"exp1_{NAME}.npz"))
E, SM = z["E"], z["SM"]  # E[mat, order, cut, version, alpha]
layers, roles, orders, versions, alphas = z["layers"], z["roles"], list(z["orders"]), list(z["versions"]), list(z["alphas"])
A1 = alphas.index(1.0)
ROLES = SMOL_ROLES if NAME == "smollm2" else GPT2_ROLES
FIG = os.path.join(RES, "figs")
os.makedirs(FIG, exist_ok=True)

norm = E / SM[:, :, :, None, None]  # normalized entropy
mid = np.nanargmax(SM, axis=2)  # cut with the largest possible entropy, per matrix & order

out = {"orders": orders, "versions": versions}
tab = []
for oi, o in enumerate(orders):
    vals = np.array([norm[i, oi, mid[i, oi], :, A1] for i in range(len(layers))])  # (mat, version)
    # largest gap below the permuted null over all cuts, in units of S_max
    gap_perm = np.nanmax(norm[:, oi, :, versions.index("permuted"), A1] - norm[:, oi, :, versions.index("trained"), A1], axis=1)
    gap_gauss = np.nanmax(norm[:, oi, :, versions.index("gaussian"), A1] - norm[:, oi, :, versions.index("trained"), A1], axis=1)
    row = {"order": o}
    for vi, v in enumerate(versions):
        row[f"mid_{v}_mean"] = float(vals[:, vi].mean())
        row[f"mid_{v}_min"] = float(vals[:, vi].min())
    row["max_gap_vs_permuted_median"] = float(np.median(gap_perm))
    row["max_gap_vs_permuted_max"] = float(gap_perm.max())
    row["frac_matrices_gap_perm_gt_0.02"] = float(np.mean(gap_perm > 0.02))
    row["max_gap_vs_gaussian_median"] = float(np.median(gap_gauss))
    tab.append(row)
out["table"] = tab

# by role, SVD cut and interleaved middle cut
byrole = {}
for oi, o in enumerate(orders[:4]):
    byrole[o] = {}
    for r in ROLES:
        idx = np.where(roles == r)[0]
        byrole[o][r] = {v: float(np.mean([norm[i, oi, mid[i, oi], vi, A1] for i in idx])) for vi, v in enumerate(versions)}
out["by_role_mid_vn"] = byrole

# rényi alphas at SVD cut, mean normalized
out["svd_cut_renyi_mean"] = {f"{a:g}": {v: float(np.mean([norm[i, 0, mid[i, 0], vi, ai] for i in range(len(layers))]))
                                       for vi, v in enumerate(versions)} for ai, a in enumerate(alphas)}
save_json(out, os.path.join(RES, f"exp1_{NAME}_summary.json"))

# ---- figure A: middle-cut normalized entropy per order, 4 versions --------------------------
fig, ax = plt.subplots(figsize=(11, 4.5))
w = 0.2
cols = {"trained": "#1f4e79", "permuted": "#c55a11", "spectrum": "#7f7f7f", "gaussian": "#bfbfbf"}
for vi, v in enumerate(versions):
    data = [[norm[i, oi, mid[i, oi], vi, A1] for i in range(len(layers))] for oi in range(len(orders))]
    pos = np.arange(len(orders)) + (vi - 1.5) * w
    bp = ax.boxplot(data, positions=pos, widths=w * 0.9, patch_artist=True, showfliers=True,
                    flierprops={"markersize": 2})
    for b in bp["boxes"]:
        b.set_facecolor(cols[v])
    ax.plot([], [], color=cols[v], lw=8, label=v)
ax.set_xticks(range(len(orders)))
ax.set_xticklabels(orders, rotation=15)
ax.set_ylabel("S / S_max at the middle cut (von Neumann)")
ax.set_title(f"{NAME}: entanglement at the middle cut, 210 matrices, by reshaping")
ax.legend(ncol=4, fontsize=8, loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(FIG, f"exp1_{NAME}_orders.png"), dpi=200)
plt.close()

# ---- figure B: layer x role heatmaps, SVD cut and interleaved MSB middle cut -----------------
nl = layers.max() + 1
fig, axes = plt.subplots(2, 2, figsize=(13, 6), sharex=True)
for row, oi in enumerate([0, 1]):
    for colj, v in enumerate(["trained", "permuted"]):
        vi = versions.index(v)
        M = np.full((len(ROLES), nl), np.nan)
        for i in range(len(layers)):
            M[ROLES.index(roles[i]), layers[i]] = norm[i, oi, mid[i, oi], vi, A1]
        im = axes[row, colj].imshow(M, aspect="auto", vmin=0.6, vmax=1, cmap="viridis")
        axes[row, colj].set_yticks(range(len(ROLES)))
        axes[row, colj].set_yticklabels(ROLES, fontsize=7)
        axes[row, colj].set_title(f"{orders[oi]} middle cut, {v}", fontsize=9)
for a in axes[1]:
    a.set_xlabel("layer")
fig.colorbar(im, ax=axes, label="S / S_max")
plt.savefig(os.path.join(FIG, f"exp1_{NAME}_map.png"), dpi=200)
plt.close()

# ---- figure C: entropy profile along the chain, one matrix per role (layer 10) -----------------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, oi in zip(axes, [0, 1, 2]):
    for r in ["q_proj", "k_proj", "gate_proj", "down_proj"] if NAME == "smollm2" else ROLES:
        i = np.where((layers == 10) & (roles == r))[0][0]
        L = np.sum(~np.isnan(SM[i, oi]))
        ax.plot(range(1, L + 1), norm[i, oi, :L, 0, A1], marker="o", ms=3, label=f"{r} trained")
        ax.plot(range(1, L + 1), norm[i, oi, :L, 1, A1], ls="--", color=ax.lines[-1].get_color(), alpha=0.6)
    ax.set_title(f"{orders[oi]} (dashed: permuted null)", fontsize=9)
    ax.set_xlabel("cut position along the digit chain")
axes[0].set_ylabel("S / S_max")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG, f"exp1_{NAME}_profiles.png"), dpi=200)
plt.close()

for r in tab:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
print(json.dumps(byrole, indent=0)[:3000])
print(out["svd_cut_renyi_mean"])
