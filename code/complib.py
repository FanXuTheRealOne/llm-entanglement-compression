"""Compression methods ("menus" of levels per matrix) and budget-allocation policies.

A *method* turns one matrix into a menu of levels.  Each level has a stored-parameter cost and a
relative error in the method's own metric.  Every menu also contains the level "dense" (cost m*n,
error 0), so an allocation policy may leave a matrix untouched.

Methods
  svd       truncated SVD, cost r(m+n), error ||W - W_r||_F / ||W||_F
  svd_w     activation-aware ("whitened") SVD: truncate W S where S S^T = E[x x^T] on calibration
            data, then map back with S^{-1}.  Same cost r(m+n).  Error measured as
            ||(W - W_r) S||_F / ||W S||_F, i.e. the output error on calibration inputs.
  mpo       operator MPO (interleaved digits, most significant first), uniform bond cap chi,
            cost = sum of core sizes, error = relative Frobenius error.

Policies (all at a fixed total stored size for the compressed linear layers)
  uniform     every matrix keeps the same fraction of its parameters
  ent_vn      kept fraction proportional to 2^(S_1 - S_max): the effective Schmidt rank implied by
              the von Neumann entropy at the cut the method truncates, relative to the maximum
  ent_r05     same with Rényi-1/2 entropy (the quantity Schuch et al. tie to truncation error)
  recon       greedy: minimise sum_i err_i^2 (spectrum-aware, data-free)
  data        greedy: minimise sum_i s_i err_i^2, s_i = measured loss sensitivity of matrix i
"""
from __future__ import annotations

import numpy as np

from common import *


# ----------------------------------------------------------------------------------------------
# per-matrix menus
# ----------------------------------------------------------------------------------------------
class Menu:
    """levels: list of (cost, err, spec) sorted by cost, last one is dense."""

    def __init__(self, levels):
        self.levels = sorted(levels, key=lambda t: t[0])

    def best_under(self, budget):
        ok = [l for l in self.levels if l[0] <= budget]
        return min(ok, key=lambda l: l[1]) if ok else self.levels[0]

    def hull(self):
        """Lower convex hull of (cost, err^2) -- the levels a greedy marginal-gain policy can use."""
        pts = sorted({(l[0], l[1] ** 2, i) for i, l in enumerate(self.levels)})
        # keep Pareto front
        front, best = [], np.inf
        for c, e2, i in pts:
            if e2 < best - 1e-15:
                front.append((c, e2, i))
                best = e2
        hull = []
        for p in front:
            while len(hull) >= 2:
                (c1, e1, _), (c2, e2, _) = hull[-2], hull[-1]
                if (e2 - e1) * (p[0] - c1) >= (p[1] - e1) * (c2 - c1):  # c2 above segment
                    hull.pop()
                else:
                    break
            hull.append(p)
        return [self.levels[i] for _, _, i in hull]


def svd_menu(W, svd=None, S=None):
    """S: whitening factor (n x n) or None."""
    m, n = W.shape
    M = W if S is None else W @ S
    s = np.linalg.svd(M, compute_uv=False) if svd is None else svd[1]
    tail = np.sqrt(np.maximum(0, 1 - np.cumsum(s ** 2) / np.sum(s ** 2)))
    levels = [(0, 1.0, ("svd", 0))]
    for r in range(1, len(s) + 1):
        c = r * (m + n)
        if c >= m * n:
            break
        levels.append((c, float(tail[r - 1]), ("svd", r)))
    levels.append((m * n, 0.0, ("dense",)))
    return Menu(levels)


def svd_apply(W, spec, S=None, Sinv=None, svd=None):
    if spec[0] == "dense":
        return W
    r = spec[1]
    if S is None:
        U, s, Vt = svd if svd is not None else np.linalg.svd(W, full_matrices=False)
        return (U[:, :r] * s[:r]) @ Vt[:r]
    U, s, Vt = svd if svd is not None else np.linalg.svd(W @ S, full_matrices=False)
    return ((U[:, :r] * s[:r]) @ Vt[:r]) @ Sinv


MPO_K = 4


def mpo_menu(W, chis=None):
    m, n = W.shape
    a, b = mpo_site_dims(m, n, MPO_K)
    T, dims = mpo_tensor(W, a, b)
    mb = max(max_bonds(dims))
    if chis is None:
        chis = sorted({c for c in list(range(1, 17)) + [int(round(x)) for x in np.geomspace(17, mb, 40)] if c <= mb})
    levels = [(0, 1.0, ("mpo", 0))]
    nT = np.linalg.norm(T)
    for chi in chis:
        bonds = tt_bonds_for_chi(dims, chi)
        c = tt_params(dims, bonds)
        if c >= m * n:
            break
        cores = tt_svd(T, dims, bonds)
        err = float(np.linalg.norm(tt_contract(cores) - T) / nT)
        levels.append((c, err, ("mpo", chi)))
    levels.append((m * n, 0.0, ("dense",)))
    return Menu(levels)


def mpo_apply(W, spec):
    if spec[0] == "dense":
        return W
    if spec[1] == 0:
        return np.zeros_like(W)
    a, b = mpo_site_dims(*W.shape, MPO_K)
    R, _, _ = mpo_compress(W, a, b, spec[1])
    return R


# ----------------------------------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------------------------------
def policy_fraction(menus, sizes, weights, total_budget):
    """Matrix i gets target fraction min(1, c * w_i); c found by bisection so the realised total cost
    (largest level under each target) is as close as possible to total_budget without exceeding it."""
    weights = np.asarray(weights, float)

    def realise(c):
        choice = [menus[i].best_under(min(1.0, c * weights[i]) * sizes[i]) for i in range(len(menus))]
        return choice, sum(l[0] for l in choice)

    lo, hi = 0.0, 1.0 / max(1e-12, weights.min()) + 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        _, cost = realise(mid)
        if cost <= total_budget:
            lo = mid
        else:
            hi = mid
    return realise(lo)[0]


def policy_greedy(menus, sens, total_budget):
    """Minimise sum_i sens_i * err_i^2 under total cost, by marginal gain on each matrix's convex hull."""
    import heapq

    hulls = [m.hull() for m in menus]
    pos = [0] * len(menus)
    cost = sum(h[0][0] for h in hulls)
    heap = []

    def push(i):
        h = hulls[i]
        if pos[i] + 1 < len(h):
            c0, e0 = h[pos[i]][0], h[pos[i]][1] ** 2
            c1, e1 = h[pos[i] + 1][0], h[pos[i] + 1][1] ** 2
            gain = sens[i] * (e0 - e1) / max(1, c1 - c0)
            heapq.heappush(heap, (-gain, i, pos[i]))

    for i in range(len(menus)):
        push(i)
    while heap:
        g, i, p = heapq.heappop(heap)
        if p != pos[i]:
            continue
        h = hulls[i]
        dc = h[p + 1][0] - h[p][0]
        if cost + dc > total_budget:
            continue  # cannot afford this step; others may still fit
        cost += dc
        pos[i] += 1
        push(i)
    return [hulls[i][pos[i]] for i in range(len(menus))]
