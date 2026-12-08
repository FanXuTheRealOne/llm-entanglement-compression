"""
Shared utilities for the CS 810 project
"Measuring the Entanglement of a Language Model, and Compressing With It".

Everything here is plain linear algebra on pretrained weights; no training.

Conventions
-----------
* A weight matrix W has shape (m, n) = (out_features, in_features), as stored by nn.Linear.
* Row index i and column index j are written in mixed radix ("digits"), most significant first.
  For SmolLM2 attention matrices the row/col factor order puts the head digits first
  (e.g. 576 = 3*3 * 2^6 = 9 heads x 64 dims), so the leading digits mean "which head".
* A *chain order* is a sequence of digit labels such as ['r0','c0','r1','c1',...].
  Reshaping W into that order gives a tensor whose prefix cuts are the bipartitions we measure.
* "Entanglement" at a cut = entropy of the normalized squared singular values of the matrix
  obtained by grouping the digits left of the cut into rows and the rest into columns.
  This is ordinary linear algebra: for the cut rows|cols it is the singular-value entropy of W itself.
"""
from __future__ import annotations

import json
import math
import os
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results_v2")
os.makedirs(RES, exist_ok=True)

MODELS = {
    "smollm2": "HuggingFaceTB/SmolLM2-135M",
    "gpt2": "openai-community/gpt2",
}
SMOL_ROLES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
GPT2_ROLES = ["c_attn", "attn.c_proj", "c_fc", "mlp.c_proj"]


# ----------------------------------------------------------------------------------------------
# digits / reshaping
# ----------------------------------------------------------------------------------------------
def prime_digits(n: int, order: str = "big_first") -> list[int]:
    """Prime factors of n, used as mixed-radix digits (most significant first).

    order='big_first' puts 3s (and larger primes) before 2s, so for 576 = 9*64 the head digits
    lead.  order='small_first' puts 2s first.  Both are valid reshapes of the same index."""
    ps, m, p = [], n, 2
    while p * p <= m:
        while m % p == 0:
            ps.append(p)
            m //= p
        p += 1
    if m > 1:
        ps.append(m)
    return sorted(ps, reverse=(order == "big_first"))


def group_digits(digits: list[int], k: int) -> list[int]:
    """Merge consecutive digits into k groups of roughly equal size (keeps significance order)."""
    from itertools import combinations

    n = len(digits)
    if k >= n:
        return list(digits) + [1] * (k - n)
    logs = np.log(np.array(digits, dtype=float))
    best, best_cost = None, np.inf
    for cuts in combinations(range(1, n), k - 1):  # contiguous partitions
        edges = (0,) + cuts + (n,)
        sizes = [logs[edges[t]:edges[t + 1]].sum() for t in range(k)]
        cost = np.var(sizes)
        if cost < best_cost - 1e-12:
            best, best_cost = edges, cost
    groups = [int(np.prod(digits[best[t]:best[t + 1]])) for t in range(k)]
    assert int(np.prod(groups)) == int(np.prod(digits)), (groups, digits)
    return groups


def reshape_chain(W: np.ndarray, rdig: list[int], cdig: list[int], order: list[str]) -> tuple[np.ndarray, list[int]]:
    """Reshape W (m,n) with row digits rdig and column digits cdig into the chain `order`
    (labels 'r<i>' / 'c<j>'). Returns the tensor and its leg dimensions in chain order."""
    T = W.reshape(list(rdig) + list(cdig))
    pos = {f"r{i}": i for i in range(len(rdig))}
    pos.update({f"c{j}": len(rdig) + j for j in range(len(cdig))})
    perm = [pos[lab] for lab in order]
    T = np.transpose(T, perm)
    dims = [T.shape[a] for a in range(T.ndim)]
    return np.ascontiguousarray(T), dims


def interleaved_order(nr: int, nc: int, reverse: bool = False) -> list[str]:
    """r0 c0 r1 c1 ... (MSB first).  reverse=True gives least-significant digits first."""
    rl = [f"r{i}" for i in range(nr)]
    cl = [f"c{j}" for j in range(nc)]
    if reverse:
        rl, cl = rl[::-1], cl[::-1]
    out = []
    for t in range(max(nr, nc)):
        if t < nr:
            out.append(rl[t])
        if t < nc:
            out.append(cl[t])
    return out


def rows_then_cols_order(nr: int, nc: int) -> list[str]:
    return [f"r{i}" for i in range(nr)] + [f"c{j}" for j in range(nc)]


def random_order(nr: int, nc: int, seed: int) -> list[str]:
    labs = [f"r{i}" for i in range(nr)] + [f"c{j}" for j in range(nc)]
    rng = np.random.default_rng(seed)
    return [labs[i] for i in rng.permutation(len(labs))]


# ----------------------------------------------------------------------------------------------
# spectra and entropies
# ----------------------------------------------------------------------------------------------
def cut_spectrum(T: np.ndarray, dims: list[int], cut: int) -> np.ndarray:
    """Normalized Schmidt weights p_i (descending) for the bipartition dims[:cut] | dims[cut:]."""
    left = int(np.prod(dims[:cut]))
    s = np.linalg.svd(T.reshape(left, -1), compute_uv=False)
    p = s.astype(np.float64) ** 2
    return p / p.sum()


ALPHAS = [0.25, 0.5, 1.0, 2.0, np.inf]


def renyi(p: np.ndarray, alpha: float) -> float:
    """Rényi entropy in bits.  alpha=1 -> von Neumann; alpha=inf -> -log2 p_max."""
    p = p[p > 1e-300]
    if alpha == 1.0:
        return float(-np.sum(p * np.log2(p)))
    if alpha == np.inf:
        return float(-np.log2(p.max()))
    return float(np.log2(np.sum(p ** alpha)) / (1 - alpha))


def all_entropies(p: np.ndarray) -> dict:
    return {f"S{a:g}": renyi(p, a) for a in ALPHAS}


def tail_error(p: np.ndarray, keep: int) -> float:
    """Relative Frobenius error of the best rank-`keep` truncation across this cut."""
    return float(np.sqrt(max(0.0, 1.0 - p[:keep].sum())))


# ----------------------------------------------------------------------------------------------
# nulls
# ----------------------------------------------------------------------------------------------
def null_gaussian(W: np.ndarray, seed: int) -> np.ndarray:
    R = np.random.default_rng(seed).standard_normal(W.shape)
    return R * (np.linalg.norm(W) / np.linalg.norm(R))


def null_permuted(W: np.ndarray, seed: int) -> np.ndarray:
    """Same matrix, rows and columns relabeled at random.  Keeps the singular values and the
    entry distribution exactly; destroys any structure tied to the index order."""
    rng = np.random.default_rng(seed)
    return W[rng.permutation(W.shape[0])][:, rng.permutation(W.shape[1])]


def haar_orthogonal(n: int, rng) -> np.ndarray:
    Z = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(Z)
    return Q * np.sign(np.diag(R))


def null_spectrum(W: np.ndarray, seed: int) -> np.ndarray:
    """Same singular values as W, Haar-random singular vectors."""
    rng = np.random.default_rng(seed)
    m, n = W.shape
    s = np.linalg.svd(W, compute_uv=False)
    k = len(s)
    U = haar_orthogonal(m, rng)[:, :k]
    V = haar_orthogonal(n, rng)[:, :k]
    return (U * s) @ V.T


def matrix_seed(layer: int, role: str, salt: int = 0) -> int:
    """Seed depends on (layer, role, salt), unlike the first prototype (layer only)."""
    return (layer * 1000 + sum(ord(c) * (i + 1) for i, c in enumerate(role)) * 7 + salt * 100003) % (2**31)


# ----------------------------------------------------------------------------------------------
# compression: truncated SVD and MPO (tensor train) with exact parameter accounting
# ----------------------------------------------------------------------------------------------
def svd_params(m: int, n: int, r: int) -> int:
    return r * (m + n)


def svd_rank_for_fraction(m: int, n: int, frac: float) -> int:
    return int(max(0, math.floor(frac * m * n / (m + n))))


def svd_reconstruct(W: np.ndarray, r: int, svd=None) -> np.ndarray:
    U, s, Vt = svd if svd is not None else np.linalg.svd(W, full_matrices=False)
    return (U[:, :r] * s[:r]) @ Vt[:r]


def mpo_site_dims(m: int, n: int, k: int, order: str = "big_first") -> tuple[list[int], list[int]]:
    """Row and column factors for a k-site operator MPO (site s carries out-leg a_s and in-leg b_s)."""
    a = group_digits(prime_digits(m, order), k)
    b = group_digits(prime_digits(n, order), k)
    return a, b


def mpo_tensor(W: np.ndarray, a: list[int], b: list[int]) -> tuple[np.ndarray, list[int]]:
    k = len(a)
    T = W.reshape(list(a) + list(b))
    perm = [x for s in range(k) for x in (s, k + s)]
    T = T.transpose(perm).reshape([a[s] * b[s] for s in range(k)])
    return np.ascontiguousarray(T), [a[s] * b[s] for s in range(k)]


def mpo_untensor(T: np.ndarray, a: list[int], b: list[int]) -> np.ndarray:
    k = len(a)
    T = T.reshape([x for s in range(k) for x in (a[s], b[s])])
    inv = [2 * s for s in range(k)] + [2 * s + 1 for s in range(k)]
    return T.transpose(inv).reshape(int(np.prod(a)), int(np.prod(b)))


def max_bonds(dims: list[int]) -> list[int]:
    k = len(dims)
    return [min(int(np.prod(dims[: c + 1])), int(np.prod(dims[c + 1:]))) for c in range(k - 1)]


def tt_params(dims: list[int], bonds: list[int]) -> int:
    r = [1] + list(bonds) + [1]
    return int(sum(r[s] * dims[s] * r[s + 1] for s in range(len(dims))))


def tt_bonds_for_chi(dims: list[int], chi: int) -> list[int]:
    return [min(chi, mb) for mb in max_bonds(dims)]


def tt_svd(T: np.ndarray, dims: list[int], bonds: list[int]) -> list[np.ndarray]:
    """Left-to-right TT-SVD with prescribed bond dimensions.  Returns cores (r_{s-1}, d_s, r_s)."""
    cores, r = [], 1
    C = T.reshape(dims[0], -1)
    for s, d in enumerate(dims[:-1]):
        C = C.reshape(r * d, -1)
        U, S, Vt = np.linalg.svd(C, full_matrices=False)
        rn = min(bonds[s], len(S))
        cores.append(U[:, :rn].reshape(r, d, rn))
        C = S[:rn, None] * Vt[:rn]
        r = rn
    cores.append(C.reshape(r, dims[-1], 1))
    return cores


def tt_contract(cores: list[np.ndarray]) -> np.ndarray:
    R = cores[0]
    for c in cores[1:]:
        R = np.tensordot(R, c, axes=([-1], [0]))
    return R.reshape([c.shape[1] for c in cores])


def mpo_compress(W: np.ndarray, a, b, chi: int):
    """Returns (reconstructed W, stored parameter count, cores)."""
    T, dims = mpo_tensor(W, a, b)
    bonds = tt_bonds_for_chi(dims, chi)
    cores = tt_svd(T, dims, bonds)
    R = tt_contract(cores)
    actual_bonds = [c.shape[2] for c in cores[:-1]]
    return mpo_untensor(R, a, b), tt_params(dims, actual_bonds), cores


def mpo_chi_for_fraction(m, n, a, b, frac: float) -> int:
    """Largest uniform chi whose MPO stores <= frac * m * n numbers (0 if even chi=1 is too big)."""
    dims = [a[s] * b[s] for s in range(len(a))]
    budget = frac * m * n
    best = 0
    for chi in range(1, max(max_bonds(dims)) + 1):
        if tt_params(dims, tt_bonds_for_chi(dims, chi)) <= budget:
            best = chi
        else:
            break
    return best


def rel_err(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


# ----------------------------------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------------------------------
def load_model(name: str = "smollm2", dtype=None, device: str = "cpu"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mid = MODELS[name]
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype or torch.float32)
    model.eval().to(device)
    return model, tok


def linear_modules(model, name: str = "smollm2"):
    """Ordered dict-like list of ((layer, role), module) for every compressible linear layer.
    For GPT-2 the Conv1D weight is stored (in, out); callers use get_W / set_W which return the
    (out, in) convention."""
    out = []
    if name == "smollm2":
        for li, layer in enumerate(model.model.layers):
            for role in SMOL_ROLES:
                mod = getattr(layer.self_attn, role, None) or getattr(layer.mlp, role)
                out.append(((li, role), mod))
    else:
        for li, blk in enumerate(model.transformer.h):
            out.append(((li, "c_attn"), blk.attn.c_attn))
            out.append(((li, "attn.c_proj"), blk.attn.c_proj))
            out.append(((li, "c_fc"), blk.mlp.c_fc))
            out.append(((li, "mlp.c_proj"), blk.mlp.c_proj))
    return out


def get_W(mod, name: str = "smollm2") -> np.ndarray:
    w = mod.weight.detach().cpu().double().numpy()
    return w if name == "smollm2" else w.T.copy()


def set_W(mod, W: np.ndarray, name: str = "smollm2"):
    import torch

    w = W if name == "smollm2" else W.T
    with torch.no_grad():
        mod.weight.copy_(torch.from_numpy(np.ascontiguousarray(w)).to(mod.weight.dtype).to(mod.weight.device))


def param_accounting(model, name: str = "smollm2") -> dict:
    """Unique stored parameters (tied embeddings counted once)."""
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        total += p.numel()
    lin = sum(m.weight.numel() for _, m in linear_modules(model, name))
    lin_bias = sum((m.bias.numel() if getattr(m, "bias", None) is not None else 0) for _, m in linear_modules(model, name))
    emb = model.get_input_embeddings().weight.numel()
    pos = model.transformer.wpe.weight.numel() if name == "gpt2" else 0
    tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    return {
        "total_unique": int(total),
        "linear_weights": int(lin),
        "linear_biases": int(lin_bias),
        "token_embedding": int(emb),
        "position_embedding": int(pos),
        "lm_head_tied_to_embedding": bool(tied),
        "other (norms etc.)": int(total - lin - lin_bias - emb - pos),
    }


# ----------------------------------------------------------------------------------------------
# data + perplexity
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=4)
def token_stream(name: str, split: str) -> np.ndarray:
    import pandas as pd
    from transformers import AutoTokenizer

    cache = os.path.join(DATA, f"tokens_{name}_{split}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    df = pd.read_parquet(os.path.join(DATA, f"wikitext2_{split}.parquet"))
    text = "\n\n".join(df["text"].tolist())  # same join as the HF perplexity guide
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    ids = np.array(tok(text)["input_ids"], dtype=np.int32)
    np.save(cache, ids)
    return ids


def windows(ids: np.ndarray, seqlen: int, n: int | None = None, seed: int | None = None) -> np.ndarray:
    """Non-overlapping windows.  If seed is given, n windows sampled at random offsets (calibration)."""
    if seed is None:
        k = len(ids) // seqlen
        X = ids[: k * seqlen].reshape(k, seqlen)
        return X if n is None else X[:n]
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - seqlen, size=n)
    return np.stack([ids[s: s + seqlen] for s in starts])


def window_nll(model, X: np.ndarray, device: str, batch: int = 4) -> np.ndarray:
    """Per-window summed NLL (nats) and token counts; returns array (num_windows, 2)."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i: i + batch].astype(np.int64)).to(device)
            logits = model(x).logits[:, :-1].float()
            tgt = x[:, 1:]
            nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
            nll = nll.view(tgt.shape).sum(1)
            out.extend([[float(v), tgt.shape[1]] for v in nll.cpu().numpy()])
    return np.array(out)


def ppl_from(wn: np.ndarray) -> float:
    return float(np.exp(wn[:, 0].sum() / wn[:, 1].sum()))


def bootstrap_ppl(wn: np.ndarray, B: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(wn), size=(B, len(wn)))
    vals = np.exp(wn[idx, 0].sum(1) / wn[idx, 1].sum(1))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap_logratio(wa: np.ndarray, wb: np.ndarray, B: int = 2000, seed: int = 0) -> dict:
    """log(ppl_a / ppl_b) with a paired bootstrap over the same windows."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(wa), size=(B, len(wa)))
    la = wa[idx, 0].sum(1) / wa[idx, 1].sum(1)
    lb = wb[idx, 0].sum(1) / wb[idx, 1].sum(1)
    d = la - lb
    point = wa[:, 0].sum() / wa[:, 1].sum() - wb[:, 0].sum() / wb[:, 1].sum()
    return {"log_ratio": float(point), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_a_not_worse": float(np.mean(d <= 0))}


def device_default() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def weights_npz(name: str = "smollm2") -> dict:
    """All linear weights as float64 (out,in), cached to data/ so worker processes need not load torch."""
    path = os.path.join(DATA, f"weights_{name}.npz")
    if not os.path.exists(path):
        model, _ = load_model(name)
        np.savez(path, **{f"{k[0]}|{k[1]}": get_W(m, name).astype(np.float32) for k, m in linear_modules(model, name)})
    z = np.load(path)
    order = sorted(z.files, key=lambda s: (int(s.split("|")[0]), (SMOL_ROLES + GPT2_ROLES).index(s.split("|")[1])))
    return {(int(s.split("|")[0]), s.split("|")[1]): z[s].astype(np.float64) for s in order}


def spawn_pool(n=8):
    import multiprocessing as mp

    return mp.get_context("spawn").Pool(n)
