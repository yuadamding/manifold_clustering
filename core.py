"""
FR-manifold heteroscedastic k-means clustering (PyTorch) — organized module
===========================================================================
From long-format counts (ref/alt, CN, purity) to Fisher–Rao (FR) pullback on
cellular prevalence c, heteroscedastic k-means in c, FR-aware silhouettes,
exact binomial cluster log-likelihood, and automatic K selection.

Mathematical anchors (per item i, sample j, cluster k):
  • θ_ij = γ_ij c_ij, with γ_ij = ρ_j m^V_ij / [(1−ρ_j) C^N + ρ_j C^T_ij].
  • Jeffreys-smoothed θ̂_ij = (r_ij+1/2)/(n_ij+1).
  • Pullback estimate ĉ_ij = clip(θ̂_ij / γ_ij, ε, 1−ε).
  • FR quadratic weight (negative Hessian at ĉ): w^{(c)}_ij = n_ij γ_ij / [ĉ_ij (1 − γ_ij ĉ_ij)].
  • Heteroscedastic k-means objective: ∑_i ∥ĉ_i − μ_{z_i}∥^2_{W_i}, W_i = diag(w^{(c)}_i·).
  • FR-pooled pairwise distance: D^2(i,l) = ∑_j (w_{ij} w_{lj})/(w_{ij}+w_{lj}) (ĉ_{ij} − ĉ_{lj})^2.
  • Exact binomial pooled MLE per (k,j): maximize ℓ_{kj}(c) = ∑_{i∈C_k}[r_ij log(γ_ij c) + (n_ij−r_ij) log(1−γ_ij c)].

Selection strategy (no K-range tuning by default):
  1) Build an automatic candidate grid K = 1..K_auto where K_auto = min(10, ⌈√S⌉+2).
  2) For each K: multi-start heteroscedastic k-means with warm-start across K.
  3) Score models by 5-fold predictive binomial log-likelihood (1-SE rule). Tie-break
     by center-based silhouette; then BIC using exact pooled MLEs; then elbow.

Public entrypoint: run(df_long, ...): end-to-end preprocessing → auto-K → labels, centers, diagnostics.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
import torch as th

__all__ = [
    "FRPreprocTorch",
    "ModelSelectionResult",
    "ClusterOutputs",
    "preprocess_pullback_torch",
    "kmeans_hetero_torch",
    "pairwise_fr_pooled_dist",
    "silhouette_fr_quadratic",
    "silhouette_center_hetero",
    "auto_select_K_and_cluster_torch",
    "run",
]

# ----------------------------
# Utilities & RNG
# ----------------------------

def _canonize_long_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common synonyms to the expected schema used by the FR pipeline."""
    colmap = {
        # counts
        "var_counts": "alt_counts",
        "alt_count": "alt_counts",
        "mutant_reads": "alt_counts",
        "ref_count": "ref_counts",
        "reference_reads": "ref_counts",
        "ref_reads": "ref_counts",
        # purity
        "tumour_content": "purity",
        "tumor_content": "purity",
        "rho": "purity",
        # ids
        "sample": "sample_id",
        "mutation": "mutation_id",
        # CN
        "major": "major_cn",
        "minor": "minor_cn",
    }
    lower = {c.lower(): c for c in df.columns}
    for src_lower, dst in colmap.items():
        if src_lower in lower and dst not in df.columns:
            df = df.rename(columns={lower[src_lower]: dst})
    return df


def _to_device(x: np.ndarray | th.Tensor, device: th.device, dtype=th.float32) -> th.Tensor:
    if isinstance(x, np.ndarray):
        return th.as_tensor(x, dtype=dtype, device=device)
    return x.to(device=device, dtype=dtype)


def _rng(seed: int) -> th.Generator:
    g = th.Generator()
    g.manual_seed(int(seed))
    return g


# ----------------------------
# 0) Core FR preprocessing (NumPy → Torch)
# ----------------------------

def reorder_labels_by_centers(
    labels: th.Tensor,            # (S,) int64
    centers: th.Tensor,           # (K,M) float
    w_c_items: Optional[th.Tensor] = None,  # (S,M) float; per-item diagonal weights
    method: str = "weighted_mean",          # "weighted_mean" | "mean" | "first_dim"
    ascending: bool = True,
) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """
    Reorder cluster labels by a scalar score of each center, and permute centers accordingly.

    Returns:
      new_labels: (S,) relabeled to 0..K-1 in sorted order
      new_centers: (K,M) permuted centers
      perm_old2new: (K,) where new_idx = perm_old2new[old_idx]
    """
    assert labels.dim() == 1 and centers.dim() == 2
    S = labels.shape[0]
    K, M = centers.shape
    device, dtype = centers.device, centers.dtype

    # --- compute per-cluster weight vectors W_C if needed
    if method == "weighted_mean" and w_c_items is not None:
        W_C = th.zeros((K, M), device=device, dtype=dtype)
        for k in range(K):
            sel = labels == k
            if th.any(sel):
                W_C[k] = th.sum(w_c_items[sel], dim=0)
        Wsum = th.sum(W_C, dim=1)  # (K,)
        num  = th.sum(W_C * centers, dim=1)  # (K,)
        score_w = th.where(Wsum > 0, num / th.clamp(Wsum, min=1e-12), th.mean(centers, dim=1))
        scores = score_w
    elif method == "first_dim":
        scores = centers[:, 0]
    else:
        scores = th.mean(centers, dim=1)

    order = th.argsort(scores, dim=0, descending=not ascending)  # (K,)
    perm_old2new = th.empty(K, dtype=th.long, device=device)
    for new_idx, old_idx in enumerate(order):
        perm_old2new[old_idx] = new_idx

    new_labels  = perm_old2new[labels]
    new_centers = centers[order]
    return new_labels, new_centers, perm_old2new


def _compute_gamma_np(
    major_cn: np.ndarray,
    minor_cn: np.ndarray,
    purity: np.ndarray,
    multiplicity: Optional[np.ndarray] = None,
    cN: float = 2.0,
) -> np.ndarray:
    """
    γ_ij = ρ_j * m^V_ij / ((1-ρ_j)*C^N + ρ_j * C^T_ij), robust to NaNs/±inf (mapped to 0).
    """
    if multiplicity is None:
        multiplicity = np.ones_like(major_cn, dtype=float)
    CT = np.asarray(major_cn, float) + np.asarray(minor_cn, float)
    rho = np.asarray(purity, float)
    mV = np.asarray(multiplicity, float)
    denom = (1.0 - rho) * cN + rho * CT
    gamma = (rho * mV) / denom
    gamma = np.clip(np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0 - 1e-12)
    return gamma


def long_to_arrays(
    df: pd.DataFrame,
    multiplicity_mode: str = "fixed1",  # 'fixed1' | 'major' | 'estimate'(=1 placeholder)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    df = _canonize_long_columns(df)
    req = ["mutation_id", "sample_id", "ref_counts", "alt_counts", "major_cn", "minor_cn", "purity"]
    for c in req:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    muts = df["mutation_id"].astype(str).unique().tolist()
    sams = df["sample_id"].astype(str).unique().tolist()
    S, M = len(muts), len(sams)
    mi = pd.MultiIndex.from_product([muts, sams], names=["mutation_id", "sample_id"])
    wide = df.set_index(["mutation_id", "sample_id"]).reindex(mi)

    # fill counts; n=0 ⇒ weight 0 (uninformative)
    wide["alt_counts"] = wide["alt_counts"].fillna(0)
    wide["ref_counts"] = wide["ref_counts"].fillna(0)

    r = wide["alt_counts"].to_numpy(float).reshape(S, M)
    ref = wide["ref_counts"].to_numpy(float).reshape(S, M)
    n = r + ref

    major = wide["major_cn"].to_numpy(float).reshape(S, M)
    minor = wide["minor_cn"].to_numpy(float).reshape(S, M)
    purity = wide["purity"].to_numpy(float).reshape(S, M)

    if multiplicity_mode == "major":
        mV = major
    else:
        mV = np.ones_like(major)  # 'fixed1' or placeholder 'estimate'

    gamma = _compute_gamma_np(major, minor, purity, multiplicity=mV)
    return r, n, gamma, muts, sams


def jeffreys_theta_np(r: np.ndarray, n: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    theta = (r + 0.5) / (n + 1.0)
    return np.clip(theta, eps, 1.0 - eps)


@dataclass
class FRPreprocTorch:
    n: th.Tensor        # (S, M)
    r: th.Tensor        # (S, M)
    gamma: th.Tensor    # (S, M)
    theta_hat: th.Tensor  # (S, M)
    c_hat: th.Tensor      # (S, M)
    w_c: th.Tensor        # (S, M), diag metric per item
    device: th.device
    mut_ids: List[str]
    samp_ids: List[str]


def preprocess_pullback_torch(
    df: pd.DataFrame,
    multiplicity_mode: str = "fixed1",
    eps_theta: float = 1e-6,
    eps_c: float = 1e-6,
    device: Optional[str | th.device] = None,
    dtype=th.float32,
) -> FRPreprocTorch:
    """
    θ̂ = (r+0.5)/(n+1), ĉ = min(θ̂/γ, 1−ε), w^{(c)} = n·γ / [ ĉ (1 − γ ĉ) ].
    """
    device = th.device(device or ("cuda" if th.cuda.is_available() else "cpu"))
    r_np, n_np, gamma_np, muts, sams = long_to_arrays(df, multiplicity_mode=multiplicity_mode)
    theta_np = jeffreys_theta_np(r_np, n_np, eps=eps_theta)

    # ĉ with γ-guard; when γ=0 ⇒ ĉ=0 and weight 0
    c_hat_np = np.where(gamma_np > 0.0, theta_np / np.maximum(gamma_np, eps_c), 0.0)
    c_hat_np = np.clip(c_hat_np, eps_c, 1.0 - eps_c)

    # To torch
    n = _to_device(n_np, device, dtype)
    r = _to_device(r_np, device, dtype)
    gamma = _to_device(gamma_np, device, dtype)
    theta_hat = _to_device(theta_np, device, dtype)
    c_hat = _to_device(c_hat_np, device, dtype)

    # w^{(c)} = n · γ / [ c (1 − γ c) ]
    eps = th.tensor(1e-12, dtype=dtype, device=device)
    theta = th.clamp(gamma * c_hat, min=eps.item(), max=1.0 - eps.item())
    w_c = n * th.clamp(gamma, min=0.0) / (
        th.clamp(c_hat, min=eps.item()) * th.clamp(1.0 - theta, min=eps.item())
    )

    # zero-out missing counts
    w_c = th.where(n <= 0.0, th.zeros_like(w_c), w_c)

    return FRPreprocTorch(
        n=n, r=r, gamma=gamma, theta_hat=theta_hat, c_hat=c_hat, w_c=w_c,
        device=device, mut_ids=muts, samp_ids=sams
    )


# ----------------------------
# 1) Heteroscedastic k-means in c (Torch, vectorized)
# ----------------------------

def _objective_quadratic(c_hat: th.Tensor, w_c: th.Tensor, labels: th.Tensor, centers: th.Tensor) -> th.Tensor:
    # sum_i ||c_i − c_{label(i)}||^2_{W_i} with diagonal W_i
    diff = c_hat - centers[labels]                      # (S,M)
    return th.sum(w_c * diff * diff)


def _weighted_centers(c_hat: th.Tensor, w_c: th.Tensor, labels: th.Tensor, K: int, eps=1e-12) -> th.Tensor:
    S, M = c_hat.shape
    centers = th.zeros((K, M), dtype=c_hat.dtype, device=c_hat.device)
    for k in range(K):
        sel = labels == k
        if th.any(sel):
            Wsum = th.sum(w_c[sel], dim=0)                  # (M,)
            num  = th.sum(w_c[sel] * c_hat[sel], dim=0)     # (M,)
            centers[k] = th.where(Wsum > 0, num / th.clamp(Wsum, min=eps), centers[k])
    return centers


def _assign_hetero(c_hat: th.Tensor, w_c: th.Tensor, centers: th.Tensor) -> th.Tensor:
    # distances: d2[i,k] = sum_j w_ij (c_ij − center_kj)^2
    diff = c_hat[:, None, :] - centers[None, :, :]       # (S,K,M)
    d2 = th.sum(w_c[:, None, :] * diff * diff, dim=2)    # (S,K)
    return th.argmin(d2, dim=1)                           # (S,)


def _init_kmeanspp_hetero(
    c_hat: th.Tensor, w_c: th.Tensor, K: int, gen: th.Generator, warm_centers: Optional[th.Tensor] = None
) -> th.Tensor:
    """
    Heteroscedastic k-means++ seeding:
      pick first center uniformly; next centers by prob ∝ min_k d2_hetero(i,k)
    Warm-start: if warm_centers provided (shape (K0,M), K0<K), re-use them and add (K-K0) new.
    """
    S, M = c_hat.shape
    device, dtype = c_hat.device, c_hat.dtype
    centers: List[th.Tensor] = []
    if warm_centers is not None:
        centers.append(warm_centers)
    while sum(c.shape[0] for c in centers) < K:
        if len(centers) == 0:
            idx0 = th.randint(0, S, (1,), generator=gen, device=device).item()
            centers.append(c_hat[idx0:idx0+1].clone())
            continue
        C = th.cat(centers, dim=0)                # (Kcur,M)
        diff = c_hat[:, None, :] - C[None, :, :]  # (S,Kcur,M)
        d2 = th.sum(w_c[:, None, :] * diff * diff, dim=2)  # (S,Kcur)
        min_d2, _ = th.min(d2, dim=1)             # (S,)
        probs = th.clamp(min_d2, min=1e-12)
        probs = probs / th.sum(probs)
        idx = th.multinomial(probs, num_samples=1, generator=gen).item()
        centers.append(c_hat[idx:idx+1].clone())
    return th.cat(centers, dim=0)                 # (K,M)


def kmeans_hetero_torch(
    c_hat: th.Tensor,
    w_c: th.Tensor,
    K: int,
    iters: int = 50,
    tol_rel: float = 1e-6,
    seed: int = 123,
    warm_centers: Optional[th.Tensor] = None,
    n_reinit_if_empty: int = 3,
) -> Tuple[th.Tensor, th.Tensor, float]:
    """
    Lloyd k-means for heteroscedastic metric. Warm-start via centers.
    Returns labels (S,), centers (K,M), obj (float).
    """
    gen = _rng(seed)
    S, M = c_hat.shape
    device, dtype = c_hat.device, c_hat.dtype

    centers = _init_kmeanspp_hetero(c_hat, w_c, K, gen, warm_centers=warm_centers)
    labels = _assign_hetero(c_hat, w_c, centers)

    prev_obj: Optional[float] = None

    for _ in range(iters):
        centers = _weighted_centers(c_hat, w_c, labels, K)

        # handle empty clusters by reinit
        empties = [k for k in range(K) if not th.any(labels == k)]
        if len(empties) > 0:
            for k in empties[:n_reinit_if_empty]:
                ridx = th.randint(0, S, (1,), generator=gen, device=device).item()
                centers[k] = c_hat[ridx]

        labels = _assign_hetero(c_hat, w_c, centers)

        obj_tensor = _objective_quadratic(c_hat, w_c, labels, centers)  # scalar tensor
        obj_val = float(obj_tensor.item())

        if prev_obj is not None:
            denom = prev_obj if prev_obj > 1.0 else 1.0
            if (prev_obj - obj_val) / denom < tol_rel:
                prev_obj = obj_val
                break
        prev_obj = obj_val

    return labels, centers, (prev_obj if prev_obj is not None else float(
        _objective_quadratic(c_hat, w_c, labels, centers).item()))


# ----------------------------
# 2) FR-pooled pairwise distance & silhouettes
# ----------------------------

def pairwise_fr_pooled_dist(
    c_hat: th.Tensor,
    w_c: th.Tensor,
    block: int = 512
) -> th.Tensor:
    """
    D[i,l]^2 = ∑_j (w_ij w_lj)/(w_ij + w_lj) · (c_ij − c_lj)^2.
    Blockwise O(S^2 M) to control memory; returns full D (S,S).
    """
    S, M = c_hat.shape
    device, dtype = c_hat.device, c_hat.dtype
    tiny = th.tensor(1e-12, device=device, dtype=dtype)
    D = th.zeros((S, S), device=device, dtype=dtype)
    for i0 in range(0, S, block):
        i1 = min(S, i0 + block)
        ci = c_hat[i0:i1]                  # (B,M)
        wi = w_c[i0:i1]                    # (B,M)
        diff = ci[:, None, :] - c_hat[None, :, :]            # (B,S,M)
        eff = (wi[:, None, :] * w_c[None, :, :]) / (wi[:, None, :] + w_c[None, :, :] + tiny)
        d2 = th.sum(eff * diff * diff, dim=2)                # (B,S)
        di = th.sqrt(th.clamp(d2, min=0.0))
        D[i0:i1] = di
    D = 0.5 * (D + D.t())
    return D


def silhouette_center_hetero(
    labels: th.Tensor,          # (S,)
    c_hat: th.Tensor,           # (S,M)
    w_c: th.Tensor,             # (S,M)
    centers: th.Tensor          # (K,M)
) -> float:
    # a(i) = dist(i, own center); b(i) = min_k≠own dist(i, other center)
    S, M = c_hat.shape
    K = centers.shape[0]
    device, dtype = c_hat.device, c_hat.dtype

    diff = c_hat[:, None, :] - centers[None, :, :]           # (S,K,M)
    d2   = th.sum(w_c[:, None, :] * diff * diff, dim=2)      # (S,K)

    idx = labels.view(-1, 1)
    a   = d2.gather(1, idx).view(-1)
    d2_plus = d2 + th.eye(K, device=device, dtype=dtype)[labels] * 1e20  # mask own
    b   = th.min(d2_plus, dim=1).values

    a = th.sqrt(th.clamp(a, min=0))
    b = th.sqrt(th.clamp(b, min=0))
    denom = th.maximum(a, b) + 1e-12
    s = (b - a) / denom
    return float(th.mean(s).item())


def silhouette_fr_quadratic(
    labels: th.Tensor,
    c_hat: th.Tensor,
    w_c: th.Tensor,
    max_full_S: int = 1200,
    sample_S: int = 1000,
    seed: int = 123,
) -> float:
    device = c_hat.device
    dtype  = c_hat.dtype
    S      = c_hat.shape[0]

    if S <= max_full_S:
        D   = pairwise_fr_pooled_dist(c_hat, w_c)
        idx = th.arange(S, device=device)
        labels_sub = labels
    else:
        gen = _rng(seed)
        idx = th.randperm(S, generator=gen, device=device)[:min(sample_S, S)]
        D   = pairwise_fr_pooled_dist(c_hat[idx], w_c[idx])
        labels_sub = labels[idx]

    unique = th.unique(labels_sub)
    Ssub   = idx.shape[0]
    s_vals = th.zeros(Ssub, device=device, dtype=dtype)

    members: Dict[int, th.Tensor] = {
        int(k.item()): th.nonzero(labels_sub == k, as_tuple=False).view(-1)
        for k in unique
    }

    zero = th.tensor(0.0, device=device, dtype=dtype)
    for i in range(Ssub):
        k    = int(labels_sub[i].item())
        in_k = members[k]

        # a(i): mean intra-cluster distance (exclude self)
        if in_k.numel() <= 1:
            a_i = zero
        else:
            mask = in_k != i
            a_i = th.mean(D[i, in_k[mask]]) if th.any(mask) else zero

        # b(i): min mean distance to other clusters
        b_i = th.full((), float('inf'), device=device, dtype=dtype)
        for k2 in unique:
            kk = int(k2.item())
            if kk == k:
                continue
            idx2 = members[kk]
            if idx2.numel() > 0:
                b_i = th.minimum(b_i, th.mean(D[i, idx2]))

        if (not th.isfinite(b_i).item()) and (a_i.item() == 0.0):
            s_vals[i] = zero
        else:
            denom = th.maximum(a_i, b_i)
            s_vals[i] = (b_i - a_i) / (denom + 1e-12) if denom.item() > 0.0 else zero

    return float(th.mean(s_vals).item())


# ----------------------------
# 3) Exact binomial log-likelihood per cluster and BIC
# ----------------------------

def _llk_cluster_exact(c_hat: th.Tensor,
                       n: th.Tensor,
                       r: th.Tensor,
                       gamma: th.Tensor,
                       labels: th.Tensor,
                       K: int,
                       eps: float = 1e-9,
                       iters: int = 60) -> float:
    """
    Exact binomial log-likelihood at pooled MLEs c*_{kj} per cluster k and sample j,
    using damped Newton with bound projection and backtracking.
    Returns the total log-likelihood (float).
    """
    device, dtype = c_hat.device, c_hat.dtype
    S, M = c_hat.shape
    ll_total = 0.0

    for k in range(K):
        sel = (labels == k)
        if not th.any(sel):
            continue
        r_k = r[sel]
        n_k = n[sel]
        g_k = gamma[sel]

        for j in range(M):
            rj = r_k[:, j]
            nj = n_k[:, j]
            gj = g_k[:, j]

            if float(th.sum(nj).item()) <= 0.0:
                continue
            if bool(th.all(gj <= 0.0).item()):
                continue

            pos = gj > 0
            c_lo = th.tensor(eps, device=device, dtype=dtype)
            c_hi = th.min(1.0 / th.clamp(gj[pos], min=eps)) - eps if th.any(pos) else c_lo
            c_hi = th.clamp(c_hi, min=c_lo)

            # init at FR-weighted mean (fallback to simple mean)
            cj_weights_den = th.clamp(c_hat[sel, j], min=eps)
            theta_hat = th.clamp(gj * c_hat[sel, j], min=eps, max=1.0 - eps)
            wj = (nj * gj) / (cj_weights_den * th.clamp(1.0 - theta_hat, min=eps))
            if th.sum(wj) > 0:
                cj = th.sum(wj * c_hat[sel, j]) / th.sum(wj)
            else:
                cj = th.mean(c_hat[sel, j])
            cj = th.clamp(cj, c_lo, c_hi)

            def ll_at(c: th.Tensor) -> th.Tensor:
                the = th.clamp(gj * c, min=eps, max=1.0 - eps)
                return th.sum(rj * th.log(the) + (nj - rj) * th.log(1.0 - the))

            prev_ll = ll_at(cj)

            # damped Newton with backtracking, projected to [c_lo,c_hi]
            for _ in range(iters):
                the = th.clamp(gj * cj, min=eps, max=1.0 - eps)
                grad = th.sum(rj / th.clamp(cj, min=eps) - (nj - rj) * gj / th.clamp(1.0 - the, min=eps))
                hess = -th.sum(
                    rj / th.clamp(cj, min=eps) ** 2 + (nj - rj) * gj * gj / th.clamp(1.0 - the, min=eps) ** 2
                )
                if th.abs(hess).item() < 1e-12:
                    break
                step = grad / hess  # hess < 0 for concave ℓ
                alpha = 1.0
                improved = False
                for _bt in range(20):
                    cand = th.clamp(cj - alpha * step, c_lo, c_hi)
                    ll_cand = ll_at(cand)
                    if ll_cand >= prev_ll:    # accept ascent step
                        cj = cand
                        prev_ll = ll_cand
                        improved = True
                        break
                    alpha *= 0.5
                if not improved:
                    break
                if th.abs(alpha * step).item() < 1e-10:
                    break

            ll_total += float(prev_ll.item())

    return ll_total


def bic_for_labels(n: th.Tensor,
                   r: th.Tensor,
                   gamma: th.Tensor,
                   c_hat: th.Tensor,
                   labels: th.Tensor) -> float:
    K = int(th.max(labels).item() + 1)
    ll = _llk_cluster_exact(c_hat, n, r, gamma, labels, K)
    Neff = float(th.sum(n).item())
    return -2.0 * ll + (c_hat.shape[1] * K) * 2


# ----------------------------
# 4) Elbow heuristics
# ----------------------------

def knee_from_sse(Ks: List[int], SSE: List[float]) -> Tuple[int, int]:
    K = np.asarray(Ks, float)
    Y = np.asarray(SSE, float)
    Kn = (K - K.min()) / max(K.max() - K.min(), 1e-12)
    Yn = (Y - Y.min()) / max(Y.max() - Y.min(), 1e-12)
    p0 = np.array([0.0, Yn[0]]); p1 = np.array([1.0, Yn[-1]]); v = p1 - p0
    vnorm = np.linalg.norm(v)
    if vnorm < 1e-12:
        kneedle_idx = int(np.argmin(Y))
    else:
        d = []
        for t, y in zip(Kn, Yn):
            p = np.array([t, y])
            dist = np.abs(np.cross(v, p - p0)) / vnorm
            d.append(dist)
        kneedle_idx = int(np.argmax(d))
    secdiff = np.zeros_like(Y)
    for i in range(1, len(Y) - 1):
        secdiff[i] = Y[i - 1] - 2 * Y[i] + Y[i + 1]
    seconddiff_idx = int(np.argmax(secdiff[1:-1]) + 1) if len(Y) > 2 else kneedle_idx
    return int(K[int(kneedle_idx)]), int(K[int(seconddiff_idx)])


# ----------------------------
# 5) Auto-K with warm-start across K + multi-start
# ----------------------------

@dataclass
class ModelSelectionResult:
    Ks: List[int]
    sse: List[float]
    silhouette: List[Optional[float]]  # center-based silhouette per K
    elbow_kneedle: Optional[int]
    elbow_second_diff: Optional[int]
    chosen_K: int
    chosen_by: str
    bic: Optional[List[float]] = None
    cv_mean: Optional[List[float]] = None
    cv_se: Optional[List[float]] = None


def _clip_c_for_items(c_k: th.Tensor, gamma_items: th.Tensor, eps: float = 1e-9) -> th.Tensor:
    """
    Make a per-item feasible c: clamp c_k to (0, 1/γ_i − ε], vectorized.
    c_k: (M,) cluster prevalence; gamma_items: (S,M) item-wise gamma
    Returns: c_clamped: (S,M)
    """
    c_hi = th.where(gamma_items > 0, 1.0 / th.clamp(gamma_items, min=eps) - eps, th.full_like(gamma_items, 1.0))
    c_b = c_k.unsqueeze(0).expand_as(gamma_items)
    return th.minimum(th.clamp(c_b, min=eps), th.clamp(c_hi, min=eps))


@th.no_grad()
def _cv_predictive_loglik_singleK(
    K: int,
    c_hat: th.Tensor, w_c: th.Tensor, n: th.Tensor, r: th.Tensor, gamma: th.Tensor,
    iters: int = 50, n_init: int = 5, seed: int = 123, folds: int = 5,
) -> Tuple[float, float]:
    """K-fold CV predictive binomial log-likelihood with FR-feasible clamping."""
    S, M = c_hat.shape
    device, dtype = c_hat.device, c_hat.dtype
    gen = _rng(seed)

    idx = th.arange(S, device=device)
    perm = idx[th.randperm(S, generator=gen)]
    fold_idx = [perm[i::folds] for i in range(folds)]

    ll_values: List[float] = []
    for f in range(folds):
        test = fold_idx[f]
        train = th.cat([fold_idx[g] for g in range(folds) if g != f], dim=0)

        labels_tr, centers_tr, _ = kmeans_hetero_torch(
            c_hat[train], w_c[train], K=K, iters=iters, seed=seed + 31*f, warm_centers=None
        )

        c_k = centers_tr                                 # (K,M)
        gamma_te = gamma[test]                           # (St,M)
        n_te     = n[test];  r_te = r[test]

        Kt = c_k.shape[0]
        c_k_exp = c_k[:, None, :].expand(Kt, test.shape[0], M)
        gamma_te_exp = gamma_te[None, :, :].expand(Kt, test.shape[0], M)
        c_k_clamped = th.minimum(th.clamp(c_k_exp, min=1e-9),
                                 th.where(gamma_te_exp > 0, 1.0 / th.clamp(gamma_te_exp, min=1e-9) - 1e-9,
                                          th.full_like(gamma_te_exp, 1.0)))
        theta = th.clamp(gamma_te_exp * c_k_clamped, min=1e-12, max=1.0 - 1e-12)

        r_te_exp = r_te[None, :, :].expand_as(theta)
        n_te_exp = n_te[None, :, :].expand_as(theta)
        ll_k_i = th.sum(r_te_exp * th.log(theta) + (n_te_exp - r_te_exp) * th.log(1.0 - theta), dim=2)

        ll_i = th.max(ll_k_i, dim=0).values
        ll_values.append(float(th.sum(ll_i).item()))

    ll_values = np.array(ll_values, dtype=float)
    mean_ll = float(ll_values.mean())
    se_ll   = float(ll_values.std(ddof=1) / np.sqrt(len(ll_values))) if len(ll_values) > 1 else 0.0
    return mean_ll, se_ll


def auto_select_K_and_cluster_torch(
    c_hat: th.Tensor,
    w_c: th.Tensor,
    K_min: int = 1,
    K_max: int = 10,
    iters: int = 50,
    n_init: int = 5,
    seed: int = 123,
    compute_silhouette: bool = True,
    max_full_S: int = 1200,
    sample_S: int = 1000,
    warm_start: bool = True,
    n: Optional[th.Tensor] = None,
    r: Optional[th.Tensor] = None,
    gamma: Optional[th.Tensor] = None,
    use_bic: bool = True,
    use_cv: bool = True,
    folds: int = 5,
    # NEW: make K-range *not* a tuning factor by default
    respect_k_range: bool = False,
    K_candidates: Optional[List[int]] = None,
    auto_K_cap: Optional[int] = None,
) -> Tuple[int, th.Tensor, th.Tensor, ModelSelectionResult]:
    """
    Model selection across K without requiring user-tuned K-range.
    By default (respect_k_range=False and K_candidates=None), we use the automatic grid
      K = 1..K_auto, where K_auto = min(10, ceil(sqrt(S)) + 2, S).
    """
    device = c_hat.device
    S, M = c_hat.shape

    # --- build candidate K grid ---
    if K_candidates is not None and len(K_candidates) > 0:
        K_grid = sorted({int(k) for k in K_candidates if 1 <= int(k) <= S})
    elif respect_k_range:
        K_grid = list(range(max(1, K_min), min(S, max(1, K_max)) + 1))
    else:
        K_auto = int(np.ceil(np.sqrt(max(S, 1)))) + 2
        if auto_K_cap is not None:
            K_auto = min(K_auto, int(auto_K_cap))
        K_auto = min(max(1, K_auto), min(10, S))
        K_grid = list(range(1, K_auto + 1))

    Ks, sse, sil_pair, sil_center, bic_list = [], [], [], [], []
    cv_mean, cv_se = [], []
    best_per_K: Dict[int, Tuple[th.Tensor, th.Tensor, float]] = {}
    gen = _rng(seed)

    warm_centers = None
    for K in K_grid:
        best_obj = float("inf"); best_labels = None; best_centers = None

        # inits
        inits: List[th.Tensor] = []
        if warm_start and warm_centers is not None:
            inits.append(_init_kmeanspp_hetero(c_hat, w_c, K, gen, warm_centers=warm_centers))
        if warm_centers is not None and warm_centers.shape[0] == K - 1:
            labels_tmp, ctrs_tmp, _ = kmeans_hetero_torch(
                c_hat, w_c, K=K-1, iters=max(10, iters//3), seed=seed+111, warm_centers=warm_centers
            )
            Kprev = K-1
            per_k = th.zeros(Kprev, device=device, dtype=c_hat.dtype)
            for kprev in range(Kprev):
                sel = (labels_tmp == kprev)
                if th.any(sel):
                    diff = c_hat[sel] - ctrs_tmp[kprev]
                    per_k[kprev] = th.sum(w_c[sel]*diff*diff)
            k_split = int(th.argmax(per_k).item())
            eps = 1e-6
            jitter = th.randn_like(ctrs_tmp[k_split]) * eps
            split_c = th.cat([ctrs_tmp, (ctrs_tmp[k_split] + jitter).unsqueeze(0)], dim=0)
            inits.append(split_c)

        restarts = max(n_init, 2*K) - len(inits)
        for t in range(max(1, restarts)):
            inits.append(_init_kmeanspp_hetero(c_hat, w_c, K, gen, warm_centers=None))

        for t, c0 in enumerate(inits):
            labels, centers, obj = kmeans_hetero_torch(
                c_hat, w_c, K=K, iters=iters, seed=seed + 997 * (t + 13 * K), warm_centers=c0
            )
            if obj < best_obj:
                best_obj, best_labels, best_centers = obj, labels, centers

        # metrics
        Ks.append(K); sse.append(best_obj)
        if compute_silhouette and K >= 2:
            sil_pair.append(silhouette_fr_quadratic(best_labels, c_hat, w_c,
                                                    max_full_S=max_full_S, sample_S=sample_S, seed=seed))
            sil_center.append(silhouette_center_hetero(best_labels, c_hat, w_c, best_centers))
        else:
            sil_pair.append(None); sil_center.append(None)

        if use_bic and (n is not None) and (r is not None) and (gamma is not None):
            bic_list.append(bic_for_labels(n, r, gamma, c_hat, best_labels))
        else:
            bic_list.append(np.inf)

        if use_cv and (n is not None) and (r is not None) and (gamma is not None):
            mll, sell = _cv_predictive_loglik_singleK(
                K, c_hat, w_c, n, r, gamma, iters=max(30, iters//2), n_init=max(3, n_init//2),
                seed=seed, folds=folds
            )
            cv_mean.append(mll); cv_se.append(sell)
        else:
            cv_mean.append(-np.inf); cv_se.append(np.inf)

        best_per_K[K] = (best_labels, best_centers, best_obj)
        warm_centers = best_centers

    # --- choose K ---
    chosen_by = ""
    chosen_K = Ks[0]
    if any(m > -np.inf for m in cv_mean):
        # 1-SE rule on CV log-likelihood
        arr_m = np.array(cv_mean); arr_se = np.array(cv_se)
        k_max = int(Ks[int(np.argmax(arr_m))])
        thresh = arr_m.max() - arr_se[int(np.argmax(arr_m))]
        cands = [K for K, m in zip(Ks, arr_m) if m >= thresh]
        chosen_K = min(cands)
        chosen_by = "cv_ll_1se"
        idxs = [Ks.index(K) for K in cands]
        sc_vals = [(-1e9 if sil_center[i] is None else sil_center[i]) for i in idxs]
        best_sc = np.argmax(sc_vals)
        chosen_K = cands[best_sc]
        equal = [k for k, s in zip(cands, sc_vals) if s == sc_vals[best_sc]]
        if len(equal) > 1 and np.isfinite(np.array(bic_list)).any():
            chosen_K = min(equal, key=lambda k: bic_list[Ks.index(k)])
    elif any(s is not None for s in sil_center):
        pairs = [(K, s) for K, s in zip(Ks, sil_center) if s is not None]
        smax = max(s for _, s in pairs)
        tol = 0.02
        cands = [K for K, s in pairs if smax - s <= tol]
        idx = np.argmin([bic_list[Ks.index(K)] for K in cands])
        chosen_K = cands[idx]; chosen_by = "silhouette_center+BIC"
    else:
        if all((s is None) or (s < 0.05) for s in sil_pair) and np.isfinite(np.array(bic_list)).any():
            chosen_K = Ks[int(np.nanargmin(bic_list))]; chosen_by = "BIC"
        else:
            kneedle, ksecond = knee_from_sse(Ks, sse)
            chosen_K = kneedle if kneedle in Ks else (ksecond if ksecond in Ks else Ks[int(np.argmin(sse))])
            chosen_by = "elbow" if chosen_K in (kneedle, ksecond) else "argmin_sse"

    labels, centers, obj = best_per_K[chosen_K]
    kneedle, ksecond = knee_from_sse(Ks, sse)
    ms = ModelSelectionResult(
        Ks=Ks, sse=sse, silhouette=sil_center, elbow_kneedle=kneedle, elbow_second_diff=ksecond,
        chosen_K=chosen_K, chosen_by=chosen_by, bic=bic_list, cv_mean=cv_mean, cv_se=cv_se
    )
    return chosen_K, labels, centers, ms


# ----------------------------
# 6) Public entrypoint
# ----------------------------

@dataclass
class ClusterOutputs:
    chosen_K: int
    labels_kmeans: np.ndarray
    centers_c_kmeans: np.ndarray
    obj_kmeans: float
    preproc: FRPreprocTorch
    model_select: ModelSelectionResult


def run(
    df_long: pd.DataFrame,
    multiplicity_mode: str = "fixed1",
    iters: int = 50,
    n_init: int = 5,
    seed: int = 123,
    # Kept for backward-compatibility; ignored by default (see respect_k_range)
    K_min: int = 1,
    K_max: int = 10,
    compute_silhouette: bool = True,
    max_full_S: int = 1200,
    sample_S: int = 1000,
    device: Optional[str | th.device] = None,
    dtype=th.float32,
    warm_start: bool = True,
    respect_k_range: bool = False,
    K_candidates: Optional[List[int]] = None,
    auto_K_cap: Optional[int] = None,
) -> ClusterOutputs:
    """
    Full pipeline:
      1) preprocess → ĉ, w^{(c)} (Torch tensors on CPU/GPU)
      2) auto-K (no K-range tuning by default) with warm-start & multi-start
      3) select K by CV 1-SE → silhouette → BIC → elbow; relabel clusters
      4) return labels/centers/objective + diagnostics
    """
    pre = preprocess_pullback_torch(
        df_long, multiplicity_mode=multiplicity_mode, device=device, dtype=dtype
    )
    # Drop near-uninformative samples (tiny total weight)
    Wtot = th.sum(pre.w_c, dim=0)
    keep = Wtot > (1e-6 * th.mean(Wtot))
    if th.any(~keep):
        pre.c_hat = pre.c_hat[:, keep]
        pre.w_c   = pre.w_c[:, keep]
        pre.n     = pre.n[:, keep]
        pre.r     = pre.r[:, keep]
        pre.gamma = pre.gamma[:, keep]

    chosen_K, labels_t, centers_t, ms = auto_select_K_and_cluster_torch(
        pre.c_hat, pre.w_c,
        K_min=K_min, K_max=K_max,
        iters=iters, n_init=n_init, seed=seed,
        compute_silhouette=compute_silhouette,
        max_full_S=max_full_S, sample_S=sample_S,
        warm_start=warm_start,
        n=pre.n, r=pre.r, gamma=pre.gamma, use_bic=True, use_cv=True,
        respect_k_range=respect_k_range, K_candidates=K_candidates, auto_K_cap=auto_K_cap,
    )
    labels_t, centers_t, _ = reorder_labels_by_centers(
        labels_t, centers_t, w_c_items=pre.w_c, method="weighted_mean", ascending=True
    )
    obj = float(_objective_quadratic(pre.c_hat, pre.w_c, labels_t, centers_t).item())
    return ClusterOutputs(
        chosen_K=chosen_K,
        labels_kmeans=labels_t.detach().cpu().numpy(),
        centers_c_kmeans=centers_t.detach().cpu().numpy(),
        obj_kmeans=obj,
        preproc=pre,
        model_select=ms,
    )
