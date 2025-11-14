from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

import os
import numpy as np
import pandas as pd
import torch as th
from othp_config import load_config

# ---- SciPy (optional) for robust Beta CDF/ICDF ----
try:
    from scipy.special import betaincinv as _scipy_betaincinv  # type: ignore
    from scipy.special import betainc as _scipy_betainc        # type: ignore
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False

__all__ = [
    "FRPreprocTorch",
    "ModelSelectionResult",
    "ClusterOutputs",
    "preprocess_pullback_torch",
    "kmeans_hetero_torch",
    "pairwise_fr_pooled_dist",     # kept name for compatibility; computes c–W2
    "silhouette_fr_quadratic",     # alias to silhouette_center_hetero
    "silhouette_center_hetero",
    "auto_select_K_and_cluster_torch",
    "run",
]

# =========================
# Small utils
# =========================

def _canonize_long_columns(df: pd.DataFrame) -> pd.DataFrame:
    colmap = {
        "var_counts": "alt_counts",
        "alt_count": "alt_counts",
        "mutant_reads": "alt_counts",
        "ref_count": "ref_counts",
        "reference_reads": "ref_counts",
        "ref_reads": "ref_counts",
        "tumour_content": "purity",
        "t umor_content": "purity",
        "rho": "purity",
        "sample": "sample_id",
        "mutation": "mutation_id",
        "major": "major_cn",
        "minor": "minor_cn",
    }
    lower = {c.lower(): c for c in df.columns}
    for src_lower, dst in colmap.items():
        if src_lower in lower and dst not in df.columns:
            df = df.rename(columns={lower[src_lower]: dst})
    return df


def _to_device(x, device: th.device, dtype=th.float32) -> th.Tensor:
    return th.as_tensor(x, dtype=dtype, device=device) if isinstance(x, np.ndarray) else x.to(device=device, dtype=dtype)


def _rng(seed: int) -> th.Generator:
    g = th.Generator()
    g.manual_seed(int(seed))
    return g


# =========================
# OTHP globals (c–W2)
# =========================
_OTHP_ENABLED = True
_OTHP_L = 64
_OTHP_Q_C: Optional[th.Tensor] = None          # (S x M x L) c-quantiles
_OTHP_T_GRID: Optional[th.Tensor] = None       # (L,)
_OTHP_W_ITEM: Optional[th.Tensor] = None       # (S,)
_OTHP_OMEGA_SAMPLE: Optional[th.Tensor] = None # (M,)
_OTHP_GAMMA: Optional[th.Tensor] = None
_OTHP_LAST_QC_CENTERS: Optional[th.Tensor] = None  # (K x M x L) unscaled c-quantile centers
_OTHP_DEV: Optional[th.device] = None
_OTHP_DTYPE: Optional[th.dtype] = None
_OTHP_ROWKEY_TO_IDX: Optional[Dict[tuple, int]] = None
_OTHP_C_HAT_FULL: Optional[th.Tensor] = None
_OTHP_N_FULL: Optional[th.Tensor] = None
_OTHP_R_FULL: Optional[th.Tensor] = None


def _clear_c_space_center_cache():
    """Prevent cross-file (M,L) leaks: clear cached quantile centers."""
    global _OTHP_LAST_QC_CENTERS
    _OTHP_LAST_QC_CENTERS = None


# =========================
# Keys for subset-matching
# =========================

def _row_key(row: th.Tensor) -> tuple:
    r64 = row.to(th.float64)
    M = r64.shape[0]
    w = th.linspace(1.0, 2.0, steps=M, dtype=th.float64, device=r64.device) / (M + 1.0)
    q = lambda x: np.round(x, 12)
    return (q(float(th.sum(r64))), q(float(th.sum(r64 * r64))), q(float(th.sum(r64 * w))))


# =========================
# Data transforms
# =========================

def _compute_gamma_np(major, minor, purity, multiplicity=None, cN=2.0) -> np.ndarray:
    """
    gamma = (rho * m) / ((1-rho)*cN + rho*(major+minor)), clipped to [0, 1 - 1e-12].
    """
    if multiplicity is None:
        multiplicity = np.ones_like(major, dtype=float)
    CT = np.asarray(major, float) + np.asarray(minor, float)
    rho = np.asarray(purity, float)
    mV = np.asarray(multiplicity, float)
    denom = (1.0 - rho) * cN + rho * CT
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = (rho * mV) / denom
    return np.clip(np.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0 - 1e-12)


def long_to_arrays(
    df: pd.DataFrame,
    multiplicity_mode: str = "estimate",
    *,
    purity_floor_one: bool = True,      # enforce m >= 1
    use_raw_vaf: bool = False           # raw VAF or Jeffreys smoothing for f
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Returns r, n, gamma, mutation IDs, sample IDs.

    Multiplicity estimation (when multiplicity_mode='estimate'):
        m_ij = min( round_pos( f_ij/ρ_j * (ρ_j * C^T_ij + cN*(1-ρ_j)) ), round(major_ij) ),
    then max with 1.
    """
    df = _canonize_long_columns(df)
    req = ["mutation_id","sample_id","ref_counts","alt_counts","major_cn","minor_cn","purity"]
    for c in req:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    muts = df["mutation_id"].astype(str).unique().tolist()
    sams = df["sample_id"].astype(str).unique().tolist()
    S, M = len(muts), len(sams)
    mi = pd.MultiIndex.from_product([muts, sams], names=["mutation_id","sample_id"])
    wide = df.set_index(["mutation_id","sample_id"]).reindex(mi)

    wide["alt_counts"] = wide["alt_counts"].fillna(0)
    wide["ref_counts"] = wide["ref_counts"].fillna(0)
    r = wide["alt_counts"].to_numpy(float).reshape(S, M)
    n = (wide["ref_counts"].to_numpy(float).reshape(S, M)) + r
    major = wide["major_cn"].to_numpy(float).reshape(S, M)
    minor = wide["minor_cn"].to_numpy(float).reshape(S, M)
    purity = wide["purity"].to_numpy(float).reshape(S, M)
    CT = major + minor
    cN = 2.0

    maj_int = np.maximum(1.0, np.rint(major))  # integerized major, at least 1

    if multiplicity_mode == "major":
        mV = maj_int
    elif multiplicity_mode in ("estimate","from_vaf","vaf"):
        # VAF: raw or Jeffreys
        if use_raw_vaf:
            f = np.where(n > 0, r / n, np.nan)
        else:
            f = (r + 0.5) / (n + 1.0)
        rho = np.clip(purity, 1e-12, None)
        S_term = rho * CT + cN * (1.0 - rho)
        m_star = (f / rho) * S_term
        m_round = np.rint(m_star)
        if purity_floor_one:
            m_round = np.maximum(1.0, m_round)
        # cap by integerized major
        mV = np.minimum(m_round, maj_int)
    else:
        mV = np.ones_like(major, dtype=float)

    gamma = _compute_gamma_np(major, minor, purity, multiplicity=mV, cN=cN)
    return r, n, gamma, muts, sams


def jeffreys_theta_np(r: np.ndarray, n: np.ndarray, eps=1e-6) -> np.ndarray:
    return np.clip((r + 0.5) / (n + 1.0), eps, 1.0 - eps)


# =========================
# Beta CDF / ICDF helpers for c-quantiles
# =========================

def _beta_cdf_at(alpha64: th.Tensor, beta64: th.Tensor, x64: th.Tensor) -> th.Tensor:
    """
    Regularized incomplete Beta CDF at x for per-cell parameters.
    Shapes: alpha64,beta64,x64: (S x M) or broadcastable to that.
    Returns (S x M) tensor in float64.
    """
    # Try PyTorch distributions (vectorized)
    try:
        dist = th.distributions.Beta(th.clamp(alpha64, 1e-12), th.clamp(beta64, 1e-12))
        p = dist.cdf(th.clamp(x64, 1e-12, 1.0 - 1e-12))
        return th.clamp(p, 1e-16, 1.0 - 1e-16).to(th.float64)
    except Exception:
        pass
    # Try SciPy
    if _HAVE_SCIPY:
        try:
            a = alpha64.detach().cpu().numpy()
            b = beta64.detach().cpu().numpy()
            x = x64.detach().cpu().numpy()
            p = _scipy_betainc(a, b, x)
            p = np.clip(p, 1e-16, 1.0 - 1e-16)
            return th.as_tensor(p, device=alpha64.device, dtype=th.float64)
        except Exception:
            pass
    # Last resort: crude normal approximation (rare)
    a = alpha64
    b = beta64
    ab = a + b
    mu = a / th.clamp(ab, 1e-12)
    var = (a * b) / th.clamp(ab * ab * (ab + 1.0), 1e-12)
    sigma = th.sqrt(th.clamp(var, 1e-16))
    z = (th.clamp(x64, 1e-12, 1.0 - 1.0) - mu) / th.clamp(sigma, 1e-8)
    p = 0.5 * (1.0 + th.erf(z / th.sqrt(th.tensor(2.0, dtype=z.dtype, device=z.device))))
    return th.clamp(p, 1e-8, 1.0 - 1e-8).to(th.float64)


def _beta_icdf_percell(alpha64: th.Tensor, beta64: th.Tensor, t_scaled64: th.Tensor, out_dtype: th.dtype) -> th.Tensor:
    """
    Inverse regularized incomplete Beta at per-cell probabilities.
    Shapes: alpha64,beta64: (S x M), t_scaled64: (S x M x L) probabilities in (0,1).
    Returns (S x M x L) in out_dtype.
    """
    S, M, L = t_scaled64.shape
    # Try PyTorch distributions
    try:
        dist = th.distributions.Beta(th.clamp(alpha64, 1e-12), th.clamp(beta64, 1e-12))
        q = dist.icdf(th.clamp(t_scaled64, 1e-12, 1.0 - 1.0e-12))
        return th.clamp(q, 1e-12, 1.0 - 1.0e-12).to(out_dtype)
    except Exception:
        pass
    # Try SciPy
    if _HAVE_SCIPY:
        try:
            a = alpha64.detach().cpu().numpy()[..., None]  # (S x M x 1)
            b = beta64.detach().cpu().numpy()[..., None]
            u = t_scaled64.detach().cpu().numpy()          # (S x M x L)
            x = _scipy_betaincinv(a, b, u)                 # (S x M x L)
            x = np.clip(x, 1e-12, 1.0 - 1.0e-12)
            return th.as_tensor(x, device=alpha64.device, dtype=out_dtype)
        except Exception:
            pass
    # Cornish–Fisher fallback using per-cell t
    a = alpha64
    b = beta64
    ab = a + b
    mu = a / th.clamp(ab, 1e-12)
    var = (a * b) / th.clamp(ab * ab * (ab + 1.0), 1e-12)
    sigma = th.sqrt(th.clamp(var, 1e-16))

    def _ndtri(p: th.Tensor) -> th.Tensor:
        return th.sqrt(th.tensor(2.0, dtype=p.dtype, device=p.device)) * th.erfinv(th.clamp(2 * p - 1, -0.999999, 0.999999))

    z = _ndtri(t_scaled64)
    sk = (2 * b - 2 * a) / th.clamp(th.sqrt(a * b * (ab + 1.0)), 1e-12)
    ku = 6 * ((a - b) ** 2 * (ab + 1.0) - a * b * (ab + 2.0)) / th.clamp(a * b * (ab + 2.0) * (ab + 3.0), 1e-12)
    sk = sk.view(S, M, 1)
    ku = ku.view(S, M, 1)
    z_adj = z + (sk / 6.0) * (z * z - 1.0) + (ku / 24.0) * (z**3 - 3.0 * z) - (sk * sk / 36.0) * (2.0 * z**3 - 5.0 * z)
    x = mu.view(S, M, 1) + sigma.view(S, M, 1) * z_adj
    x = th.sigmoid(th.atanh(th.clamp(2.0 * x - 1.0, -0.999999, 0.999999)))
    return th.clamp(x.to(out_dtype), 1e-12, 1.0 - 1.0e-12)


def _c_quantiles_from_rngamma(
    r: th.Tensor, n: th.Tensor, gamma: th.Tensor, t_grid: th.Tensor, out_dtype: th.dtype,
    eps_gamma: float = 1e-10
) -> th.Tensor:
    """
    Compute c-quantiles Q_c for each cell (i,j):
        u ~ Beta(a,b) truncated to [0, γ], a=r+0.5, b=n-r+0.5
        u_q(t) = qbeta(t * pbeta(γ; a,b), a,b)
        Q_c(t) = u_q(t) / γ
    Shapes:
        r,n,gamma: (S x M)
        t_grid: (L,)
    Returns:
        q_c: (S x M x L) in out_dtype
    """
    device = r.device
    dtype64 = th.float64
    S, M = r.shape
    L = int(t_grid.numel())
    a = (r.to(dtype64) + 0.5)
    b = (n.to(dtype64) - r.to(dtype64) + 0.5)
    g = th.clamp(gamma.to(dtype64), min=eps_gamma, max=1.0 - 1e-12)

    # p_gamma = CDF_Beta(γ; a,b)
    p_gamma = _beta_cdf_at(a, b, g)   # (S x M), float64
    # scaled probabilities per cell
    t_scaled = th.clamp(t_grid.to(dtype64).view(1, 1, L) * p_gamma.view(S, M, 1), 1e-12, 1.0 - 1e-12)  # (S x M x L)

    # u-quantiles
    u_q = _beta_icdf_percell(a, b, t_scaled, out_dtype=out_dtype)  # (S x M x L) in out_dtype

    # c-quantiles: divide by γ (broadcast along L)
    c_q = u_q / th.clamp(gamma.to(u_q.dtype).view(S, M, 1), min=eps_gamma)
    c_q = th.clamp(c_q, 1e-9, 1.0 - 1e-9)
    return c_q


# =========================
# Preprocessing (c-focused)
# =========================

@dataclass
class FRPreprocTorch:
    n: th.Tensor
    r: th.Tensor
    gamma: th.Tensor
    theta_hat: th.Tensor
    c_hat: th.Tensor
    w_c: th.Tensor
    device: th.device
    mut_ids: List[str]
    samp_ids: List[str]

@th.no_grad()
def preprocess_pullback_torch(
    df: pd.DataFrame,
    multiplicity_mode: str = "estimate",
    eps_theta: float = 1e-6,          # overridden by cfg if present
    eps_c: float = 1e-6,              # overridden by cfg if present
    device: Optional[str | th.device] = None,
    dtype: th.dtype = th.float32,
) -> FRPreprocTorch:
    """
    Build per-mutation/per-sample tensors and c-quantile curves.

    - Computes γ from CN/purity/multiplicity (via long_to_arrays).
    - Computes θ̂ (VAF) using either Jeffreys smoothing or raw VAF (cfg: preprocess.vaf_smoothing).
    - Computes c_hat = θ̂ / γ with safe guards and cap to (0,1).
    - Builds information-like weights w_c.
    - Precomputes c-quantile tensors for 1D W2 in c (k-means in c–Hilbert space).
    """
    global _OTHP_Q_C, _OTHP_T_GRID, _OTHP_W_ITEM, _OTHP_OMEGA_SAMPLE
    global _OTHP_GAMMA, _OTHP_DEV, _OTHP_DTYPE, _OTHP_ROWKEY_TO_IDX, _OTHP_C_HAT_FULL, _OTHP_N_FULL, _OTHP_R_FULL

    # clear stale centers whenever a new dataset is preprocessed
    _clear_c_space_center_cache()

    # -------- device / dtype --------
    dev = th.device(device or ("cuda" if th.cuda.is_available() else "cpu"))
    _OTHP_DEV = dev
    _OTHP_DTYPE = dtype

    # -------- load preprocess switches from cfg --------
    cfg = load_config(os.environ.get("OTHP_CONFIG", "othp_config.json"))
    pp = cfg.get("preprocess", {}) if isinstance(cfg, dict) else {}
    use_raw_vaf = str(pp.get("vaf_smoothing", "jeffreys")).lower() == "raw"
    cap_ccf_01  = bool(pp.get("cap_ccf_01", True))
    purity_floor_one = bool(pp.get("multiplicity_min_one", True))
    # eps overrides (fallback to function args)
    eps_theta_cfg = float(pp.get("eps_theta", eps_theta))
    eps_c_cfg     = float(pp.get("eps_ccf",   eps_c))

    # -------- arrays from long df (γ via CN/purity/multiplicity) --------
    r_np, n_np, gamma_np, muts, sams = long_to_arrays(
        df,
        multiplicity_mode=multiplicity_mode,
        purity_floor_one=purity_floor_one,
        use_raw_vaf=use_raw_vaf
    )

    # -------- θ̂ (VAF) and c_hat (prevalence plug-in) --------
    if use_raw_vaf:
        theta_np = np.where(n_np > 0, r_np / n_np, 0.0)
    else:
        theta_np = (r_np + 0.5) / (n_np + 1.0)  # Jeffreys smoothing
    theta_np = np.clip(theta_np, eps_theta_cfg, 1.0 - eps_theta_cfg)

    # c_hat = θ̂ / γ, then cap to (0,1) and ensure γ c_hat < 1
    gamma_safe = np.maximum(gamma_np, eps_c_cfg)
    c_hat_np = np.where(gamma_np > 0.0, theta_np / gamma_safe, 0.0)
    if cap_ccf_01:
        c_hat_np = np.clip(c_hat_np, eps_c_cfg, 1.0 - eps_c_cfg)
    # also nudge theta to avoid (1 - γ c) = 0
    theta_np = np.clip(gamma_np * c_hat_np, eps_theta_cfg, 1.0 - eps_theta_cfg)

    # -------- move to tensors --------
    n      = _to_device(n_np, dev, dtype)
    r      = _to_device(r_np, dev, dtype)
    gamma  = _to_device(gamma_np, dev, dtype)
    theta_hat = _to_device(theta_np, dev, dtype)
    c_hat  = _to_device(c_hat_np, dev, dtype)

    # -------- weights (information-like), w_ij ~ n * γ / (c * (1 - γ c)) --------
    eps_t = th.tensor(eps_theta_cfg, dtype=dtype, device=dev)
    eps_c_t = th.tensor(eps_c_cfg, dtype=dtype, device=dev)
    theta = th.clamp(gamma * c_hat, min=eps_t.item(), max=1.0 - eps_t.item())
    num   = n * th.clamp(gamma, min=0.0)
    denom = th.clamp(c_hat, min=eps_c_t) * th.clamp(1.0 - theta, min=eps_t)
    w_c   = th.where(n > 0.0, num / denom, th.zeros_like(num))

    # -------- c-quantiles for 1D W2 in c --------
    L = int(_OTHP_L)
    _OTHP_T_GRID = th.linspace(1e-6, 1.0 - 1e-6, L, device=dev, dtype=th.float64)
    q_c = _c_quantiles_from_rngamma(r, n, gamma, _OTHP_T_GRID, out_dtype=dtype)  # (S x M x L)

    # -------- globals for reuse (k-means, silhouette, CV) --------
    _OTHP_Q_C    = q_c
    _OTHP_W_ITEM = th.sum(w_c, dim=1).to(dtype)
    _OTHP_OMEGA_SAMPLE = th.clamp(th.sum(w_c, dim=0), min=1e-12).to(dtype)
    _OTHP_GAMMA  = gamma
    _OTHP_C_HAT_FULL = c_hat.detach()
    _OTHP_N_FULL  = n.detach()
    _OTHP_R_FULL  = r.detach()
    _OTHP_ROWKEY_TO_IDX = { _row_key(_OTHP_C_HAT_FULL[i]): i for i in range(_OTHP_C_HAT_FULL.shape[0]) }

    return FRPreprocTorch(
        n=n, r=r, gamma=gamma, theta_hat=theta_hat, c_hat=c_hat, w_c=w_c,
        device=dev, mut_ids=muts, samp_ids=sams
    )


# =========================
# k-means helpers in c–Hilbert space
# =========================

def _centers_from_assignments_weighted(Y: th.Tensor, labels: th.Tensor, w_item: th.Tensor, K: int):
    S, D = Y.shape
    device, dtype = Y.device, Y.dtype
    centers = th.zeros((K, D), device=device, dtype=dtype)
    wsum = th.zeros((K,), device=device, dtype=dtype)
    centers.index_add_(0, labels, Y * w_item.view(-1, 1))
    wsum.index_add_(0, labels, w_item)
    empty_k = (wsum <= 0)
    safe_wsum = th.where(wsum > 0, wsum, th.ones_like(wsum))
    centers = centers / safe_wsum.view(-1, 1)
    return centers, wsum, empty_k


def _reseed_empty_centers(Y: th.Tensor, centers: th.Tensor, labels: th.Tensor, empty_k: th.Tensor, gen: th.Generator):
    if not th.any(empty_k):
        return centers
    mask = (~empty_k)
    if th.any(mask):
        C = centers[mask]
        y2 = (Y * Y).sum(1, keepdim=True)
        c2 = (C * C).sum(1).view(1, -1)
        yc = Y @ C.t()
        d2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0).min(dim=1).values
        far_idx = th.argmax(d2).item()
    else:
        far_idx = th.randint(0, Y.shape[0], (1,), generator=gen, device=Y.device).item()
    centers[empty_k] = Y[far_idx]
    return centers


def _init_kmeanspp_dense_weighted(Y: th.Tensor, w_item: th.Tensor, K: int, gen: th.Generator) -> th.Tensor:
    S, _ = Y.shape
    w = th.clamp(w_item, min=1e-12)
    w = w / th.sum(w)
    idx0 = th.multinomial(w, 1, generator=gen).item()
    centers = [Y[idx0:idx0 + 1].clone()]
    for _ in range(1, K):
        C = th.cat(centers, dim=0)
        y2 = th.sum(Y * Y, dim=1, keepdim=True)
        c2 = th.sum(C * C, dim=1).view(1, -1)
        yc = Y @ C.t()
        d2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0).min(dim=1).values
        probs = th.clamp(w * d2, min=1e-18)
        probs = probs / th.sum(probs)
        idx = th.multinomial(probs, 1, generator=gen).item()
        centers.append(Y[idx:idx + 1].clone())
    return th.cat(centers, dim=0)


def _flatten_c_quantiles(q_c: th.Tensor, omega_sample: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
    """
    q_c: (S x M x L), omega_sample: (M,)
    Returns:
       Y: (S x M*L) with per-sample scaling sqrt(ω_j/L)
       scale: (M*L,) vector of scales for possible unscaling
    """
    S, M, L = q_c.shape
    assert omega_sample.numel() == M, f"omega_sample has {omega_sample.numel()} entries, expected M={M}"
    wj = (omega_sample / float(L)).view(M, 1)
    scale = th.sqrt(th.repeat_interleave(wj, L, dim=1)).reshape(-1)  # (M*L,)
    return q_c.reshape(S, M * L) * scale, scale


def _subset_indices_from_c_hat(c_hat_sub: th.Tensor) -> List[int]:
    assert _OTHP_ROWKEY_TO_IDX is not None and _OTHP_C_HAT_FULL is not None
    if _OTHP_C_HAT_FULL.shape[1] != c_hat_sub.shape[1]:
        raise RuntimeError(f"OTHP shape mismatch: full M={_OTHP_C_HAT_FULL.shape[1]} vs subset M={c_hat_sub.shape[1]}")
    idxs: List[int] = []
    for i in range(c_hat_sub.shape[0]):
        key = _row_key(c_hat_sub[i])
        if key in _OTHP_ROWKEY_TO_IDX:
            idxs.append(_OTHP_ROWKEY_TO_IDX[key])
        else:
            j = int(th.argmin(th.norm(_OTHP_C_HAT_FULL - c_hat_sub[i].to(_OTHP_C_HAT_FULL.dtype), dim=1)).item())
            idxs.append(j)
    return idxs


@th.no_grad()
def _build_c_hilbert_data_from_c_hat(c_hat: th.Tensor, w_c: th.Tensor):
    assert _OTHP_Q_C is not None and _OTHP_OMEGA_SAMPLE is not None and _OTHP_C_HAT_FULL is not None
    idxs = _subset_indices_from_c_hat(c_hat)
    q_c_sub = _OTHP_Q_C[idxs]
    omega_sub = th.clamp(th.sum(w_c, dim=0), min=1e-12).to(q_c_sub.dtype)
    Y, scale = _flatten_c_quantiles(q_c_sub, omega_sub)
    w_item = th.sum(w_c, dim=1).to(q_c_sub.dtype)
    S, D = Y.shape
    M = q_c_sub.shape[1]
    L = q_c_sub.shape[2]
    w_item = th.clamp(w_item, min=1e-12)
    return Y, w_item, scale, th.as_tensor(idxs, device=Y.device, dtype=th.long), M, L


# =========================
# k-means in c-quantile Hilbert space
# =========================

def _objective_quadratic(c_hat, w_c, labels, centers):
    diff = c_hat - centers[labels]
    return th.sum(w_c * diff * diff)


@th.no_grad()
def kmeans_hetero_torch(
    c_hat: th.Tensor,
    w_c: th.Tensor,
    K: int,
    iters: int = 50,
    tol_rel: float = 1e-6,
    seed: int = 123,
    warm_centers: Optional[th.Tensor] = None,
    n_reinit_if_empty: int = 3,
    warm_centers_qfr: Optional[th.Tensor] = None,  # kept for backward API; ignored
) -> Tuple[th.Tensor, th.Tensor, float]:
    global _OTHP_LAST_QC_CENTERS

    if _OTHP_ENABLED and _OTHP_Q_C is not None:
        Y, w_item, scale, idxs, M, L = _build_c_hilbert_data_from_c_hat(c_hat, w_c)
        gen = _rng(seed)

        use_half = (Y.device.type == "cuda") and (Y.shape[1] >= 1024)
        Yd = Y.half() if use_half else Y
        w_item_d = w_item.half() if use_half else w_item
        y2 = (Yd * Yd).sum(1, keepdim=True)

        best_labels = None
        best_SSE = float("inf")
        best_centers_flat = None

        n_restarts = max(5, 2 * K)
        for _ in range(n_restarts):
            probs = (w_item_d / th.clamp(w_item_d.sum(), min=1e-12)).float()
            c_idx = th.multinomial(probs, 1, generator=gen).item()
            centers = Yd[c_idx:c_idx + 1].clone()
            for _k in range(1, K):
                c2 = (centers * centers).sum(1).view(1, -1)
                yc = Yd @ centers.t()
                d2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0).min(dim=1).values
                p = (w_item_d * d2).clamp(min=1e-18)
                p = (p / th.clamp(p.sum(), min=1e-12)).float()
                nxt = th.multinomial(p, 1, generator=gen).item()
                centers = th.cat([centers, Yd[nxt:nxt + 1].clone()], dim=0)

            prev_SSE = None
            for _iter in range(iters):
                c2 = (centers * centers).sum(1).view(1, -1)
                yc = Yd @ centers.t()
                D2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0)
                labels = th.argmin(D2, dim=1)
                sse_vec = D2.gather(1, labels.view(-1, 1)).view(-1) * w_item_d
                SSE = float(sse_vec.sum().item()) if not use_half else float(sse_vec.float().sum().item())

                new_centers, wsum, empty_k = _centers_from_assignments_weighted(Yd, labels, w_item_d, K)
                if th.any(empty_k):
                    new_centers = _reseed_empty_centers(Yd, new_centers, labels, empty_k, gen)
                centers = new_centers

                if prev_SSE is not None:
                    denom = prev_SSE if prev_SSE > 1.0 else 1.0
                    if (prev_SSE - SSE) / denom < tol_rel:
                        prev_SSE = SSE
                        break
                prev_SSE = SSE

            if prev_SSE is not None and prev_SSE < best_SSE:
                best_SSE = prev_SSE
                best_labels = labels.clone()
                best_centers_flat = centers.clone()

        # Unscale c-quantile centers for silhouette/CV
        Kcur, D = best_centers_flat.shape
        inv_scale = (1.0 / th.clamp(scale, min=1e-12)).to(best_centers_flat.dtype).view(1, -1)
        C_flat_unscaled = best_centers_flat * inv_scale
        _OTHP_LAST_QC_CENTERS = C_flat_unscaled.reshape(Kcur, M, L).to(_OTHP_Q_C.dtype)

        # Pooled MLE centers in c-space (constraint c∈(0,1])
        n_sub = _OTHP_N_FULL[idxs]
        r_sub = _OTHP_R_FULL[idxs]
        gamma_sub = _OTHP_GAMMA[idxs]
        centers_c = _pooled_mle_centers_from_labels(best_labels, n_sub, r_sub, gamma_sub, K=K)

        return best_labels, centers_c, float(best_SSE)

    # Fallback: weighted k-means in c-space using quadratic proxy
    gen = _rng(seed)
    S, M = c_hat.shape
    centers = c_hat[th.randint(0, S, (K,), generator=gen, device=c_hat.device)].clone()
    prev_obj = None
    for _ in range(iters):
        diff = c_hat[:, None, :] - centers[None, :, :]
        d2 = th.sum(w_c[:, None, :] * diff * diff, dim=2)
        labels = th.argmin(d2, dim=1)
        C = th.zeros((K, M), device=c_hat.device, dtype=c_hat.dtype)
        for k in range(K):
            sel = labels == k
            if th.any(sel):
                Wsum = th.sum(w_c[sel], dim=0)
                num = th.sum(w_c[sel] * c_hat[sel], dim=0)
                C[k] = th.where(Wsum > 0, num / th.clamp(Wsum, 1e-12), C[k])
        centers = C
        obj = float(_objective_quadratic(c_hat, w_c, labels, centers).item())
        if prev_obj is not None and (prev_obj - obj) / (prev_obj if prev_obj > 1.0 else 1.0) < tol_rel:
            prev_obj = obj
            break
        prev_obj = obj
    return labels, centers, (prev_obj if prev_obj is not None else float(_objective_quadratic(c_hat, w_c, labels, centers).item()))


# =========================
# Distances & Silhouette (c–W2 + safe fallback)
# =========================

@th.no_grad()
def pairwise_fr_pooled_dist(c_hat: th.Tensor, w_c: th.Tensor, block: int = 512) -> th.Tensor:
    """
    Kept name for backward compatibility.
    Computes pairwise (weighted) W2 distances in c by flattening c-quantiles.
    """
    if _OTHP_ENABLED and _OTHP_Q_C is not None:
        idxs = _subset_indices_from_c_hat(c_hat)
        q = _OTHP_Q_C[idxs]
        S, M, L = q.shape
        wj = th.clamp(th.sum(w_c, dim=0), min=1e-12).to(q.dtype)
        Y, scale = _flatten_c_quantiles(q, wj)
        D = th.zeros((S, S), device=q.device, dtype=q.dtype)
        for i0 in range(0, S, block):
            i1 = min(S, i0 + block)
            A = Y[i0:i1]
            a2 = th.sum(A * A, dim=1, keepdim=True)
            b2 = th.sum(Y * Y, dim=1).view(1, -1)
            ab = A @ Y.t()
            D[i0:i1] = th.sqrt(th.clamp(a2 + b2 - 2.0 * ab, min=0.0))
        return 0.5 * (D + D.t())

    # Fallback: quadratic proxy in c (pooled precision)
    S, _ = c_hat.shape
    tiny = th.tensor(1e-12, device=c_hat.device, dtype=c_hat.dtype)
    D = th.zeros((S, S), device=c_hat.device, dtype=c_hat.dtype)
    for i0 in range(0, S, block):
        i1 = min(S, i0 + block)
        ci = c_hat[i0:i1]
        wi = w_c[i0:i1]
        diff = ci[:, None, :] - c_hat[None, :, :]
        eff = (wi[:, None, :] * w_c[None, :, :]) / (wi[:, None, :] + w_c[None, :, :] + tiny)
        d2 = th.sum(eff * diff * diff, dim=2)
        D[i0:i1] = th.sqrt(th.clamp(d2, 0.0))
    return 0.5 * (D + D.t())


def silhouette_fr_quadratic(*args, **kwargs) -> float:
    return silhouette_center_hetero(*args, **kwargs)


@th.no_grad()
def silhouette_center_hetero(labels, c_hat, w_c, centers) -> float:
    # Preferred: c-quantile Hilbert embedding
    if _OTHP_ENABLED and _OTHP_Q_C is not None and _OTHP_LAST_QC_CENTERS is not None:
        idxs = _subset_indices_from_c_hat(c_hat)
        q = _OTHP_Q_C[idxs]   # (S x M x L)
        Kc, Mc, Lc = _OTHP_LAST_QC_CENTERS.shape
        Mt, Lt = q.shape[1], q.shape[2]
        # Guard: if centers (Mc,Lc) don't match current (M,L), fallback
        if (Mc == Mt) and (Lc == Lt):
            omega = th.clamp(th.sum(w_c, dim=0), min=1e-12).to(q.dtype)
            Y, scale = _flatten_c_quantiles(q, omega)                # (S x ML), (ML,)
            C_Y = (_OTHP_LAST_QC_CENTERS.reshape(Kc, Mt * Lt) * scale)  # (K x ML)
            y2 = th.sum(Y * Y, dim=1, keepdim=True)
            c2 = th.sum(C_Y * C_Y, dim=1).view(1, -1)
            yc = Y @ C_Y.t()
            D2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0)
            idx = labels.view(-1, 1)
            a = th.sqrt(D2.gather(1, idx).view(-1))
            mask = th.nn.functional.one_hot(labels, num_classes=Kc).to(dtype=Y.dtype)
            b = th.sqrt(th.min(D2 + 1e20 * mask, dim=1).values)
            denom = th.maximum(a, b) + 1e-12
            return float(th.mean((b - a) / denom).item())
        # else: fall through to quadratic fallback

    # Fallback: quadratic precision-weighted distances in c (always safe)
    diff = c_hat[:, None, :] - centers[None, :, :]
    d2 = th.sum(w_c[:, None, :] * diff * diff, dim=2)
    idx = labels.view(-1, 1)
    a = th.sqrt(th.clamp(d2.gather(1, idx).view(-1), 0.0))
    b = th.sqrt(th.min(d2 + 1e20 * th.nn.functional.one_hot(labels, num_classes=centers.shape[0]).to(dtype=c_hat.dtype), dim=1).values)
    denom = th.maximum(a, b) + 1e-12
    return float(th.mean((b - a) / denom).item())


# =========================
# Likelihood, BIC, CV
# =========================

@th.no_grad()
def _pooled_mle_centers_from_labels(
    labels: th.Tensor, n_full: th.Tensor, r_full: th.Tensor, gamma_full: th.Tensor, K: int, iters: int = 60, eps: float = 1e-9
) -> th.Tensor:
    """
    Constrained MLE per (k,j):
      maximize sum_i r_ij log(γ_ij c) + (n_ij - r_ij) log(1 - γ_ij c)
      subject to c in (eps, 1].
    """
    device, dtype = n_full.device, n_full.dtype
    S, M = n_full.shape
    centers = th.zeros((K, M), device=device, dtype=dtype)
    for k in range(K):
        sel = (labels == k)
        if not th.any(sel):
            continue
        r_k, n_k, g_k = r_full[sel], n_full[sel], gamma_full[sel]
        for j in range(M):
            rj, nj, gj = r_k[:, j], n_k[:, j], g_k[:, j]
            if float(th.sum(nj)) <= 0.0 or bool(th.all(gj <= 0.0)):
                centers[k, j] = 0.0
                continue
            c_lo = th.tensor(eps, device=device, dtype=dtype)
            c_hi = th.tensor(1.0 - eps, device=device, dtype=dtype)  # CORRECTED: cap at 1

            # initializer from weighted average
            theta_hat = th.clamp((rj + 0.5) / (nj + 1.0), min=eps, max=1.0 - eps)
            denom_g = th.clamp(gj, min=eps)
            c0 = th.clamp(th.mean(theta_hat / denom_g), c_lo, c_hi)

            def ll_at(c):
                the = th.clamp(gj * c, min=eps, max=1.0 - eps)
                return th.sum(rj * th.log(the) + (nj - rj) * th.log(1.0 - the))

            cj = c0
            prev_ll = ll_at(cj)
            for _ in range(iters):
                the = th.clamp(gj * cj, min=eps, max=1.0 - eps)
                grad = th.sum(rj / th.clamp(cj, eps) - (nj - rj) * gj / th.clamp(1.0 - the, eps))
                hess = -th.sum(rj / th.clamp(cj, eps) ** 2 + (nj - rj) * gj * gj / th.clamp(1.0 - the, eps) ** 2)
                if th.abs(hess).item() < 1e-12:
                    break
                step = grad / hess
                alpha = 1.0
                improved = False
                for _bt in range(20):
                    cand = th.clamp(cj - alpha * step, c_lo, c_hi)
                    ll_cand = ll_at(cand)
                    if ll_cand >= prev_ll:
                        cj = cand
                        prev_ll = ll_cand
                        improved = True
                        break
                    alpha *= 0.5
                if not improved or th.abs(alpha * step).item() < 1e-10:
                    break
            centers[k, j] = cj
    return centers


def _llk_cluster_exact(c_hat, n, r, gamma, labels, K, eps=1e-9, iters=60) -> float:
    """
    Computes log-likelihood at pooled-MLE centers (same objective as above), for BIC/CV support.
    """
    device, dtype = c_hat.device, c_hat.dtype
    S, M = c_hat.shape
    ll_total = 0.0
    for k in range(K):
        sel = (labels == k)
        if not th.any(sel):
            continue
        r_k, n_k, g_k = r[sel], n[sel], gamma[sel]
        for j in range(M):
            rj, nj, gj = r_k[:, j], n_k[:, j], g_k[:, j]
            if float(th.sum(nj)) <= 0.0 or bool(th.all(gj <= 0.0)):
                continue
            c_lo = th.tensor(eps, device=device, dtype=dtype)
            c_hi = th.tensor(1.0 - eps, device=device, dtype=dtype)  # CORRECTED: cap at 1

            # weighted initializer
            theta_hat = th.clamp(gj * c_hat[sel, j], min=eps, max=1.0 - eps)
            wj = (nj * gj) / (th.clamp(c_hat[sel, j], eps) * th.clamp(1.0 - theta_hat, eps))
            cj = (th.sum(wj * c_hat[sel, j]) / th.sum(wj)) if th.sum(wj) > 0 else th.mean(c_hat[sel, j])
            cj = th.clamp(cj, c_lo, c_hi)

            def ll_at(c):
                the = th.clamp(gj * c, min=eps, max=1.0 - eps)
                return th.sum(rj * th.log(the) + (nj - rj) * th.log(1.0 - the))

            prev_ll = ll_at(cj)
            for _ in range(iters):
                the = th.clamp(gj * cj, min=eps, max=1.0 - eps)
                grad = th.sum(rj / th.clamp(cj, eps) - (nj - rj) * gj / th.clamp(1.0 - the, eps))
                hess = -th.sum(rj / th.clamp(cj, eps) ** 2 + (nj - rj) * gj * gj / th.clamp(1.0 - the, eps) ** 2)
                if th.abs(hess).item() < 1e-12:
                    break
                step = grad / hess
                alpha = 1.0
                improved = False
                for _bt in range(20):
                    cand = th.clamp(cj - alpha * step, c_lo, c_hi)
                    ll_cand = ll_at(cand)
                    if ll_cand >= prev_ll:
                        cj = cand
                        prev_ll = ll_cand
                        improved = True
                        break
                    alpha *= 0.5
                if not improved or th.abs(alpha * step).item() < 1e-10:
                    break
            ll_total += float(prev_ll.item())
    return ll_total


def bic_for_labels(n: th.Tensor, r: th.Tensor, gamma: th.Tensor, c_hat: th.Tensor, labels: th.Tensor) -> float:
    K = int(th.max(labels).item() + 1)
    ll = _llk_cluster_exact(c_hat, n, r, gamma, labels, K)
    N_eff = float(th.sum(n).item())
    p = K * c_hat.shape[1]
    penalty = (np.log(max(N_eff, 1.0)) if N_eff > 0.0 else 0.0) * p
    return -2.0 * ll + penalty


def knee_from_sse(Ks: List[int], SSE: List[float]) -> Tuple[int, int]:
    K = np.asarray(Ks, float)
    Y = np.asarray(SSE, float)
    if len(K) == 1:
        return int(K[0]), int(K[0])
    Kn = (K - K.min()) / max(K.max() - K.min(), 1e-12)
    Yn = (Y - Y.min()) / max(Y.max() - Y.min(), 1e-12)
    p0 = np.array([0.0, Yn[0]])
    p1 = np.array([1.0, Yn[-1]])
    v = p1 - p0
    vnorm = np.linalg.norm(v)
    if vnorm < 1e-12:
        kneedle_idx = int(np.argmin(Y))
    else:
        kneedle_idx = int(
            np.argmax([np.abs(np.cross(v, np.array([t, y]) - p0)) / vnorm for t, y in zip(Kn, Yn)])
        )
    secdiff = np.zeros_like(Y)
    for i in range(1, len(Y) - 1):
        secdiff[i] = Y[i - 1] - 2 * Y[i] + Y[i + 1]
    seconddiff_idx = int(np.argmax(secdiff[1:-1]) + 1) if len(Y) > 2 else kneedle_idx
    return int(K[int(kneedle_idx)]), int(K[int(seconddiff_idx)])


@dataclass
class ModelSelectionResult:
    Ks: List[int]
    sse: List[float]
    silhouette: List[Optional[float]]
    elbow_kneedle: Optional[int]
    elbow_second_diff: Optional[int]
    chosen_K: int
    chosen_by: str
    bic: Optional[List[float]] = None
    cv_mean: Optional[List[float]] = None
    cv_se: Optional[List[float]] = None
    per_K: Optional[Dict[int, Dict[str, Any]]] = None


def _pred_smf_from_labels(labels: th.Tensor) -> float:
    S = int(labels.numel())
    if S == 0:
        return 0.0
    counts = th.bincount(labels.detach().cpu().to(th.long))
    largest = int(th.max(counts).item()) if counts.numel() > 0 else 0
    return float(1.0 - largest / max(S, 1))


@th.no_grad()
def _cv_predictive_loglik_singleK(
    K: int,
    c_hat: th.Tensor,
    w_c: th.Tensor,
    n: th.Tensor,
    r: th.Tensor,
    gamma: th.Tensor,
    iters=50,
    n_init=5,
    seed=123,
    folds=5,
    cv_rule: str = "assign",
) -> Tuple[float, float]:
    """
    CV assignment in c–Hilbert space (c-quantiles), scoring exact Binomial predictive log-likelihood.
    Includes shape guard; falls back to quadratic c‑space assignment if needed.
    """
    S, _ = c_hat.shape
    gen = _rng(seed)
    idx = th.arange(S, device=c_hat.device)
    perm = idx[th.randperm(S, generator=gen)]
    fold_idx = [perm[i::folds] for i in range(folds)]
    vals: List[float] = []
    for f in range(folds):
        test = fold_idx[f]
        train = th.cat([fold_idx[g] for g in range(folds) if g != f], dim=0)
        labels_tr, centers_tr, _ = kmeans_hetero_torch(
            c_hat[train], w_c[train], K=K, iters=iters, seed=seed + 31 * f
        )

        idxs_te = _subset_indices_from_c_hat(c_hat[test])
        q_te = _OTHP_Q_C[idxs_te]   # (S_te x M x L)

        use_q = (_OTHP_LAST_QC_CENTERS is not None
                 and _OTHP_LAST_QC_CENTERS.shape[1] == q_te.shape[1]
                 and _OTHP_LAST_QC_CENTERS.shape[2] == q_te.shape[2])

        if use_q:
            omega_te = th.clamp(th.sum(w_c[test], dim=0), min=1e-12).to(q_te.dtype)
            Y_te, scale = _flatten_c_quantiles(q_te, omega_te)                  # (S_te x ML), (ML,)
            C_Y = (_OTHP_LAST_QC_CENTERS.reshape(K, q_te.shape[1] * q_te.shape[2]) * scale)  # (K x ML)
            y2 = th.sum(Y_te * Y_te, dim=1, keepdim=True)
            c2 = th.sum(C_Y * C_Y, dim=1).view(1, -1)
            yc = Y_te @ C_Y.t()
            D2 = th.clamp(y2 + c2 - 2.0 * yc, min=0.0)
            lab_te = th.argmin(D2, dim=1)
        else:
            # Safe fallback: assign by quadratic precision-weighted c-distance
            diff = c_hat[test][:, None, :] - centers_tr[None, :, :]
            d2 = th.sum(w_c[test][:, None, :] * diff * diff, dim=2)   # (S_te x K)
            lab_te = th.argmin(d2, dim=1)

        theta = th.clamp(gamma[test] * centers_tr[lab_te], 1e-12, 1.0 - 1.0e-12)
        ll = th.sum(r[test] * th.log(theta) + (n[test] - r[test]) * th.log(1.0 - theta))
        vals.append(float(ll.item()))

    arr = np.array(vals, dtype=float)
    if arr.size == 0:
        return float("-inf"), float("inf")
    finite = np.isfinite(arr)
    if not np.any(finite):
        return float("-inf"), float("inf")
    arr_f = arr[finite]
    mean = float(arr_f.mean())
    se = float(arr_f.std(ddof=1) / np.sqrt(arr_f.size)) if arr_f.size > 1 else 0.0
    return mean, se


# =========================
# Auto K selection & run
# =========================

def auto_select_K_and_cluster_torch(
    c_hat,
    w_c,
    K_min=1,
    K_max=10,
    iters=50,
    n_init=5,
    seed=123,
    compute_silhouette=True,
    max_full_S=1200,
    sample_S=1000,
    warm_start=True,
    n=None,
    r=None,
    gamma=None,
    use_bic=True,
    use_cv=True,
    folds=5,
    respect_k_range=False,
    K_candidates=None,
    auto_K_cap=None,
    target_smf: Optional[float] = None,
):
    cfg = load_config(os.environ.get("OTHP_CONFIG", "othp_config.json"))
    smf_tol = float(cfg["selection"]["smf_tolerance"])
    sil_band = float(cfg["selection"]["silhouette_band"])

    Ks: List[int] = []
    sse: List[float] = []
    sil_center: List[Optional[float]] = []
    bic_list: List[float] = []
    cv_mean: List[float] = []
    cv_se: List[float] = []
    smf_pred_list: List[float] = []

    warm_q: Optional[th.Tensor] = None  # no-op placeholder

    K_grid = (K_candidates if K_candidates else list(range(max(1, K_min), min(K_max, c_hat.shape[0]) + 1)))
    best_per_K: Dict[int, Tuple[th.Tensor, th.Tensor, float]] = {}

    for K in K_grid:
        labels, centers, obj = kmeans_hetero_torch(
            c_hat, w_c, K=K, iters=iters, seed=seed + 997 * (13 * K + 1),
            warm_centers_qfr=warm_q if warm_start else None
        )
        best_obj, best_labels, best_centers = obj, labels, centers
        for t in range(max(n_init - 1, K)):
            l2, c2, o2 = kmeans_hetero_torch(c_hat, w_c, K=K, iters=iters, seed=seed + 997 * (t + 2 + 13 * K))
            if o2 < best_obj:
                best_obj, best_labels, best_centers = o2, l2, c2

        Ks.append(K)
        sse.append(best_obj)
        smf_pred_list.append(_pred_smf_from_labels(best_labels))

        try:
            if compute_silhouette and K >= 2:
                sil_center.append(silhouette_center_hetero(best_labels, c_hat, w_c, best_centers))
            else:
                sil_center.append(None)
        except Exception:
            sil_center.append(None)

        if use_bic and (n is not None) and (r is not None) and (gamma is not None):
            try:
                bic_list.append(bic_for_labels(n, r, gamma, c_hat, best_labels))
            except Exception:
                bic_list.append(np.inf)
        else:
            bic_list.append(np.inf)

        if use_cv and (n is not None) and (r is not None) and (gamma is not None):
            try:
                mll, sell = _cv_predictive_loglik_singleK(K, c_hat, w_c, n, r, gamma,
                                                          iters=max(30, iters // 2), n_init=max(3, n_init // 2),
                                                          seed=seed, folds=folds, cv_rule=cfg["selection"]["cv_rule"])
                cv_mean.append(mll)
                cv_se.append(sell)
            except Exception:
                cv_mean.append(-np.inf)
                cv_se.append(np.inf)
        else:
            cv_mean.append(-np.inf)
            cv_se.append(np.inf)

        best_per_K[K] = (best_labels, best_centers, best_obj)

    # choose K
    chosen_by = ""
    chosen_K = Ks[0]

    if any(m > -np.inf for m in cv_mean):
        arr_m = np.array(cv_mean)
        arr_se = np.array(cv_se)
        best_idx = int(np.argmax(arr_m))
        thresh = arr_m[best_idx] - arr_se[best_idx]
        cands = [K for K, m in zip(Ks, arr_m) if m >= thresh]
        if target_smf is not None:
            idxs = [Ks.index(K) for K in cands]
            diffs = [abs(smf_pred_list[i] - target_smf) for i in idxs]
            tol_idxs = [i for i, d in zip(idxs, diffs) if d <= smf_tol]
            chosen_idx = (min(tol_idxs, key=lambda i: abs(smf_pred_list[i] - target_smf)) if tol_idxs else idxs[int(np.argmin(diffs))])
            chosen_K = Ks[chosen_idx]
            chosen_by = "cv_ll_1se+smf"
        else:
            chosen_K = min(cands)
            chosen_by = "cv_ll_1se"

    elif any(s is not None for s in sil_center):
        pairs = [(K, s) for K, s in zip(Ks, sil_center) if s is not None]
        smax = max(s for _, s in pairs)
        cands = [K for K, s in pairs if smax - s <= sil_band]
        if target_smf is not None:
            idxs = [Ks.index(K) for K in cands]
            diffs = [abs(smf_pred_list[i] - target_smf) for i in idxs]
            tol_idxs = [i for i, d in zip(idxs, diffs) if d <= smf_tol]
            chosen_idx = (min(tol_idxs, key=lambda i: abs(smf_pred_list[i] - target_smf)) if tol_idxs else idxs[int(np.argmin(diffs))])
            chosen_K = Ks[chosen_idx]
            chosen_by = "silhouette+smf"
        else:
            chosen_K = min(cands, key=lambda K_: bic_list[Ks.index(K_)])
            chosen_by = "silhouette_center+BIC"

    else:
        if np.isfinite(np.array(bic_list)).any():
            if target_smf is not None:
                order = np.argsort(bic_list)[: min(3, len(bic_list))]
                chosen_idx = int(min(order, key=lambda i: abs(smf_pred_list[i] - target_smf)))
                chosen_K = Ks[chosen_idx]
                chosen_by = "BIC+smf"
            else:
                chosen_K = Ks[int(np.nanargmin(bic_list))]
                chosen_by = "BIC"
        else:
            kneedle, ksecond = knee_from_sse(Ks, sse)
            maybe = [k for k in (kneedle, ksecond) if k in Ks]
            chosen_K = (maybe[0] if maybe else Ks[int(np.argmin(sse))])
            chosen_by = "elbow"

    # Build per-K outputs dictionary with numpy copies for I/O/serialization
    per_K: Dict[int, Dict[str, Any]] = {}
    for K in Ks:
        lbl_k, ctr_k, obj_k = best_per_K[K]
        lbl_k_ord, ctr_k_ord, _ = reorder_labels_by_centers(
            lbl_k, ctr_k, w_c_items=w_c, method="weighted_mean", ascending=True
        )

        idx_k = Ks.index(K)
        per_K[K] = {
            "labels": lbl_k_ord.detach().cpu().numpy(),
            "centers_c": ctr_k_ord.detach().cpu().numpy(),
            "sse": sse[idx_k],
            "silhouette": (float(sil_center[idx_k]) if sil_center[idx_k] is not None else None),
            "bic": (float(bic_list[idx_k]) if np.isfinite(bic_list[idx_k]) else None),
            "cv_mean": (float(cv_mean[idx_k]) if cv_mean[idx_k] != -np.inf else None),
            "cv_se": (float(cv_se[idx_k]) if np.isfinite(cv_se[idx_k]) else None),
        }

    lbl, ctr, obj = best_per_K[chosen_K]
    kneedle, ksecond = knee_from_sse(Ks, sse)
    ms = ModelSelectionResult(
        Ks=Ks,
        sse=sse,
        silhouette=sil_center,
        elbow_kneedle=kneedle,
        elbow_second_diff=ksecond,
        chosen_K=chosen_K,
        chosen_by=chosen_by,
        bic=bic_list,
        cv_mean=cv_mean,
        cv_se=cv_se,
        per_K=per_K,
    )
    return chosen_K, lbl, ctr, ms


# =========================
# Public API
# =========================

@dataclass
class ClusterOutputs:
    chosen_K: int
    labels_kmeans: np.ndarray
    centers_c_kmeans: np.ndarray
    obj_kmeans: float
    preproc: FRPreprocTorch
    model_select: ModelSelectionResult


def reorder_labels_by_centers(labels, centers, w_c_items=None, method="weighted_mean", ascending=True):
    K, M = centers.shape
    device, dtype = centers.device, centers.dtype
    if method == "weighted_mean" and w_c_items is not None:
        W_C = th.zeros((K, M), device=device, dtype=dtype)
        for k in range(K):
            sel = labels == k
            if th.any(sel):
                W_C[k] = th.sum(w_c_items[sel], dim=0)
        Wsum = th.sum(W_C, dim=1)
        num = th.sum(W_C * centers, dim=1)
        scores = th.where(Wsum > 0, num / th.clamp(Wsum, 1e-12), th.mean(centers, dim=1))
    elif method == "first_dim":
        scores = centers[:, 0]
    else:
        scores = th.mean(centers, dim=1)
    order = th.argsort(scores, dim=0, descending=not ascending)
    perm_old2new = th.empty(K, dtype=th.long, device=device)
    for new_idx, old_idx in enumerate(order):
        perm_old2new[old_idx] = new_idx
    return perm_old2new[labels], centers[order], perm_old2new


@th.no_grad()
def run(
    df_long: pd.DataFrame,
    multiplicity_mode: str = "estimate",
    iters: Optional[int] = None,
    n_init: Optional[int] = None,
    seed: int = 123,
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
    target_smf: Optional[float] = None,
    config_path: Optional[str] = "othp_config.json",
) -> ClusterOutputs:
    global _OTHP_Q_C, _OTHP_OMEGA_SAMPLE, _OTHP_GAMMA, _OTHP_C_HAT_FULL, _OTHP_ROWKEY_TO_IDX
    global _OTHP_L, _OTHP_LAST_QC_CENTERS

    # start a new dataset: clear cached centers to avoid cross-file shape leaks
    _clear_c_space_center_cache()

    cfg = load_config(config_path)
    df = _canonize_long_columns(df_long.copy())

    # depth-based L rule
    try:
        alt = df["alt_counts"] if "alt_counts" in df.columns else df["alt_count"]
        ref = df["ref_counts"] if "ref_counts" in df.columns else df["ref_count"]
        mean_depth = float(np.nanmean(alt.values.astype(float) + ref.values.astype(float)))
    except Exception:
        mean_depth = np.nan
    chosen_L = None
    for rule in cfg["quantiles"]["L_rules"]:
        if not np.isnan(mean_depth) and mean_depth < float(rule["depth_upper"]):
            chosen_L = int(rule["L"])
            break
    _OTHP_L = int(chosen_L or cfg["quantiles"]["L_rules"][-1]["L"])

    if iters is None:
        iters = int(cfg["kmeans"]["iters_default"])
    if n_init is None:
        n_init = int(cfg["kmeans"]["n_init_default"])

    pre = preprocess_pullback_torch(df_long, multiplicity_mode=multiplicity_mode, device=device, dtype=dtype)

    # Drop nearly-uninformative samples by ω_j
    Wtot = th.sum(pre.w_c, dim=0)
    keep = Wtot > (1e-6 * th.mean(Wtot))
    if th.any(~keep):
        pre.c_hat = pre.c_hat[:, keep]
        pre.w_c = pre.w_c[:, keep]
        pre.n = pre.n[:, keep]
        pre.r = pre.r[:, keep]
        pre.gamma = pre.gamma[:, keep]
        if _OTHP_ENABLED and _OTHP_Q_C is not None:
            _OTHP_Q_C = _OTHP_Q_C[:, keep, :]
            _OTHP_OMEGA_SAMPLE = _OTHP_OMEGA_SAMPLE[keep]
            _OTHP_GAMMA = pre.gamma
            _OTHP_C_HAT_FULL = pre.c_hat
            _OTHP_ROWKEY_TO_IDX = {_row_key(_OTHP_C_HAT_FULL[i]): i for i in range(_OTHP_C_HAT_FULL.shape[0])}
            _clear_c_space_center_cache()  # invalidate old centers; M changed

    chosen_K, labels_t, centers_t, ms = auto_select_K_and_cluster_torch(
        pre.c_hat, pre.w_c, K_min=K_min, K_max=K_max, iters=iters, n_init=n_init, seed=seed,
        compute_silhouette=compute_silhouette, max_full_S=max_full_S, sample_S=sample_S,
        warm_start=warm_start, n=pre.n, r=pre.r, gamma=pre.gamma, use_bic=True, use_cv=True,
        respect_k_range=respect_k_range, K_candidates=K_candidates, auto_K_cap=auto_K_cap, target_smf=target_smf
    )

    labels_t, centers_t, _ = reorder_labels_by_centers(labels_t, centers_t, w_c_items=pre.w_c,
                                                       method="weighted_mean", ascending=True)
    obj = float(_objective_quadratic(pre.c_hat, pre.w_c, labels_t, centers_t).item())
    return ClusterOutputs(
        chosen_K=chosen_K,
        labels_kmeans=labels_t.detach().cpu().numpy(),
        centers_c_kmeans=centers_t.detach().cpu().numpy(),
        obj_kmeans=obj,
        preproc=pre,
        model_select=ms,
    )
