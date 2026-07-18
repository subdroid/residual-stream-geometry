"""Procrustes rotation analysis: inter-layer rigid-body decomposition.

Decomposes each layer transition into an optimal rigid rotation and a
non-rigid residual, then characterises the rotation via principal angles
and the cross-covariance singular-value spectrum.
"""

import os

import numpy as np
import torch
from tqdm import tqdm

from analysis import get_device, as_float_tensor
from analysis.aggregation import aggregate_scalar_per_layer, aggregate_list_per_layer

# ---------------------------------------------------------------------------
# Fast SVD via scipy (uses Apple Accelerate on macOS, faster than torch on CPU)
# ---------------------------------------------------------------------------

import scipy.linalg as _sla


def _svd_full(H: torch.Tensor):
    """Full SVD returning (U, S, Vt) via scipy's divide-and-conquer driver."""
    H_np = H.detach().cpu().numpy()
    U_np, S_np, Vt_np = _sla.svd(
        H_np, full_matrices=False, overwrite_a=True, check_finite=False,
        lapack_driver="gesdd",
    )
    device = H.device
    return (
        torch.from_numpy(U_np).to(device),
        torch.from_numpy(S_np).to(device),
        torch.from_numpy(Vt_np).to(device),
    )


def _svdvals(H: torch.Tensor) -> torch.Tensor:
    """Singular values only via scipy — returns CPU tensor (callers only need scalars)."""
    H_np = H.detach().cpu().numpy()
    S_np = _sla.svdvals(H_np, overwrite_a=True, check_finite=False)
    return torch.from_numpy(S_np.copy())


# ---------------------------------------------------------------------------
# Per-token Procrustes residual (matches displacement metric interface)
# ---------------------------------------------------------------------------

def get_procrustes_residual(activation_data, device=None):
    """Per-token Procrustes residual per layer transition.

    For each transition l -> l+1, centers both token clouds, computes the
    optimal orthogonal alignment R*, and returns the per-token distance
    between the aligned source and target: ||A_c[t] @ R*.T - B_c[t]||.

    Parameters
    ----------
    activation_data : array-like, shape (L, T, d)
        Raw activation tensor.

    Returns
    -------
    torch.Tensor, shape (L-1, T)
        Per-token residual magnitude at each layer transition.
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)

    L, T, d = points.shape
    residuals = []

    for ell in range(L - 1):
        A = points[ell]
        B = points[ell + 1]

        if T == 1:
            residuals.append((A - B).norm(dim=-1))
            continue

        Ac = A - A.mean(dim=0)
        Bc = B - B.mean(dim=0)
        R, _ = compute_procrustes_rotation(Ac, Bc, device)
        aligned = Ac @ R.T
        residuals.append((aligned - Bc).norm(dim=-1))

    return torch.stack(residuals)


# ---------------------------------------------------------------------------
# Per-transition scalar metrics (matches displacement metric interface)
# ---------------------------------------------------------------------------

def get_rotation_magnitude_per_layer(activation_data, device=None):
    """Rotation magnitude ||R* - I||_F per layer transition.

    One scalar per transition measuring the overall strength of the global
    rotation that best aligns the centered token cloud at layer l to layer l+1.

    Parameters
    ----------
    activation_data : array-like, shape (L, T, d)

    Returns
    -------
    list[float], length L-1
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)

    L, T, d = points.shape
    magnitudes = []

    for ell in range(L - 1):
        A = points[ell]
        B = points[ell + 1]

        if T == 1:
            magnitudes.append(0.0)
            continue

        Ac = A - A.mean(dim=0)
        Bc = B - B.mean(dim=0)
        R, _ = compute_procrustes_rotation(Ac, Bc, device)
        magnitudes.append(rotation_magnitude(R))

    return magnitudes


def get_principal_angles_per_layer(activation_data, device=None):
    """Principal rotation angles per layer transition.

    For each transition, decomposes R* into its constituent planar rotations
    and returns the sorted angles in [0, pi].

    Parameters
    ----------
    activation_data : array-like, shape (L, T, d)

    Returns
    -------
    list[list[float]], length L-1
        Each element is a sorted list of angles (length floor(d/2)).
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)

    L, T, d = points.shape
    all_angles = []

    for ell in range(L - 1):
        A = points[ell]
        B = points[ell + 1]

        if T == 1:
            all_angles.append([])
            continue

        Ac = A - A.mean(dim=0)
        Bc = B - B.mean(dim=0)
        R, _ = compute_procrustes_rotation(Ac, Bc, device)
        all_angles.append(principal_rotation_angles(R))

    return all_angles


def get_sv_spectrum_per_layer(activation_data, device=None):
    """Singular-value spectrum metrics per layer transition.

    Returns effective rank and top-5 SV ratio from the cross-covariance
    matrix H = Ac.T @ Bc at each layer transition.

    Parameters
    ----------
    activation_data : array-like, shape (L, T, d)

    Returns
    -------
    dict with keys:
        "effective_rank": list[float], length L-1
        "sv_top5_ratio": list[float], length L-1
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)

    L, T, d = points.shape
    eff_ranks = []
    top5_ratios = []

    for ell in range(L - 1):
        A = points[ell]
        B = points[ell + 1]

        if T == 1:
            eff_ranks.append(0.0)
            top5_ratios.append(0.0)
            continue

        Ac = A - A.mean(dim=0)
        Bc = B - B.mean(dim=0)
        H = Ac.T @ Bc
        sv = _svdvals(H)

        total = sv.sum().item()
        top5 = sv[:5].sum().item()
        top5_ratios.append(top5 / total if total > 0 else 0.0)
        eff_ranks.append(effective_rank(sv))

    return {"effective_rank": eff_ranks, "sv_top5_ratio": top5_ratios}


# ---------------------------------------------------------------------------
# Low-level rotation primitives
# ---------------------------------------------------------------------------

def _orthogonal_polar_factor(M: torch.Tensor, n_iter: int = 10) -> torch.Tensor:
    """Orthogonal polar factor of M via Newton-Schulz iteration (MPS-safe, no sync)."""
    X = M / M.norm()
    I_3 = 3.0 * torch.eye(M.shape[0], device=M.device, dtype=M.dtype)
    for _ in range(n_iter):
        X = 0.5 * X @ (I_3 - X.T @ X)
    return X


def compute_procrustes_rotation(Ac, Bc, device=None):
    """Optimal rotation R* and cross-covariance SVD from centered clouds.

    Returns
    -------
    R : (d, d) proper orthogonal matrix
    sv : (d,) singular values of H = Ac.T @ Bc
    """
    if device is None:
        device = Ac.device
    d = Ac.shape[1]
    if Ac.shape[0] == 1:
        return torch.eye(d, device=device, dtype=Ac.dtype), None
    H = Ac.T @ Bc
    if device.type == "mps":
        R = _orthogonal_polar_factor(H.T)
        sv = _svdvals(H)
        return R, sv
    U, S, Vt = _svd_full(H)
    V = Vt.T
    det_sign = torch.det(V @ U.T)
    sign_matrix = torch.eye(d, device=device, dtype=H.dtype)
    sign_matrix[-1, -1] = torch.sign(det_sign)
    R = V @ sign_matrix @ U.T
    return R, S


# ---------------------------------------------------------------------------
# Scalar metrics derived from rotation
# ---------------------------------------------------------------------------

def rotation_magnitude(R: torch.Tensor) -> float:
    """Frobenius norm ||R - I||_F — overall rotation strength."""
    I = torch.eye(R.shape[0], device=R.device, dtype=R.dtype)
    return torch.linalg.norm(R - I).item()


def principal_rotation_angles(R: torch.Tensor) -> list[float]:
    """Rotation angles in each invariant 2-plane of R*.

    A proper rotation in d dimensions decomposes into floor(d/2) planar
    rotations with angles theta_k.  The eigenvalues of R come in conjugate
    pairs exp(±i*theta_k); we extract the theta_k from the arguments.

    Returns a sorted list of angles in [0, pi], length floor(d/2).
    """
    R_np = R.detach().cpu().numpy() if R.device.type != "cpu" else R.detach().numpy()
    eigvals_np = _sla.eigvals(R_np, check_finite=False)
    phases = np.abs(np.angle(eigvals_np))
    mask = np.abs(eigvals_np.imag) > 1e-6
    angles = phases[mask]
    seen = []
    for a in sorted(angles.tolist()):
        if not seen or abs(a - seen[-1]) > 1e-4:
            seen.append(a)
    return seen


def effective_rank(singular_values: torch.Tensor) -> float:
    """Exponential of the entropy of the normalised singular value distribution.

    A single dominant direction gives eff_rank ~ 1; uniform spread gives ~ d.
    """
    sv = singular_values[singular_values > 1e-10]
    if len(sv) == 0:
        return 0.0
    p = sv / sv.sum()
    entropy = -(p * p.log()).sum()
    return entropy.exp().item()


# ---------------------------------------------------------------------------
# Cheap O(d²) replacement metrics (no eigenvalue / SVD decompositions)
# ---------------------------------------------------------------------------

def _spectral_norm_power(M: torch.Tensor, n_iter: int = 20) -> float:
    """Estimate ||M||_2 (largest singular value) via power iteration."""
    d = M.shape[1]
    v = torch.randn(d, device=M.device, dtype=M.dtype)
    v = v / v.norm()
    for _ in range(n_iter):
        u = M @ v
        u_norm = u.norm()
        if u_norm < 1e-12:
            return 0.0
        u = u / u_norm
        v = M.T @ u
        v_norm = v.norm()
        if v_norm < 1e-12:
            return 0.0
        v = v / v_norm
    return (M @ v).norm().item()


def _cheap_angle_metrics(R_minus_I: torch.Tensor, d: int) -> dict:
    """Derive rotation angle statistics from (R - I) without eigendecomposition.

    All O(d) or O(d² × 20 iters) — no O(d³) calls.
    """
    frob_sq = R_minus_I.square().sum().item()
    trace_R = d - frob_sq / 2.0

    cos_arg = (trace_R - (d % 2)) / max(d - (d % 2), 1)
    mean_angle = float(np.arccos(np.clip(cos_arg, -1.0, 1.0)))

    spec_norm = _spectral_norm_power(R_minus_I)
    sin_half = min(spec_norm / 2.0, 1.0)
    max_angle = 2.0 * float(np.arcsin(sin_half))

    n_planes = d // 2
    denom = n_planes * spec_norm * spec_norm
    concentration = frob_sq / denom if denom > 1e-12 else 1.0

    return {
        "mean_angle": mean_angle,
        "max_angle": max_angle,
        "angle_concentration": concentration,
    }


def _cheap_sv_metrics(H: torch.Tensor) -> dict:
    """Derive cross-covariance spectrum statistics from H without SVD.

    Uses Frobenius norm (O(d²)) and power-iteration spectral norm (O(d²×20)).
    The "stable_rank" is ||H||²_F / ||H||²_2 (Rudelson & Vershynin, 2007),
    not to be confused with the entropy-based effective rank of Roy & Vetterli (2007).
    """
    frob = torch.linalg.norm(H).item()
    spec = _spectral_norm_power(H)
    stable_rank = (frob * frob) / (spec * spec) if spec > 1e-12 else 0.0

    return {
        "spectral_norm": spec,
        "frobenius_norm": frob,
        "stable_rank": stable_rank,
        "effective_rank_proxy": stable_rank,  # backward compat alias
    }


# ---------------------------------------------------------------------------
# Combined single-pass computation (all O(d²) — no eigvals / SVD)
# ---------------------------------------------------------------------------

def _orthogonal_polar_factor_batched(M_batch: torch.Tensor, n_iter: int = 6) -> torch.Tensor:
    """Batched Newton-Schulz iteration (no GPU sync, fixed iterations)."""
    norms = M_batch.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
    X = M_batch / norms
    d = M_batch.shape[-1]
    I_3 = 3.0 * torch.eye(d, device=M_batch.device, dtype=M_batch.dtype).unsqueeze(0)
    for _ in range(n_iter):
        X = 0.5 * torch.bmm(X, I_3 - torch.bmm(X.transpose(-2, -1), X))
    return X


def _qr_polar_batched(M_batch: torch.Tensor, n_iter: int = 2) -> torch.Tensor:
    """Polar factor via iterated QR decomposition (batched).

    Much cheaper than Newton-Schulz on CPU: O(n_iter * 2d³/3) vs O(n_NS * 2d³).
    Two iterations suffice for well-conditioned cross-covariance matrices.
    """
    X = M_batch
    for _ in range(n_iter):
        Q, _ = torch.linalg.qr(X)
        X = Q
    dets = torch.det(Q)
    neg = dets < 0
    if neg.any():
        Q = Q.clone()
        Q[neg, :, -1] *= -1
    return Q


def get_all_rotation_metrics_per_layer(activation_data, device=None):
    """Compute all rotation metrics in a single pass — fully O(d²) per layer.

    No eigenvalue decompositions or SVDs.  The expensive O(d³) step is the
    polar-factor computation (Newton-Schulz on GPU/MPS, QR on CPU); all
    remaining metrics are O(d²) or cheaper via power iteration / norms.

    Parameters
    ----------
    activation_data : array-like, shape (L, T, d)

    Returns
    -------
    dict with keys:
        "procrustes_residual" : list[list[float]]  — (L-1) × T
        "rotation_magnitude"  : list[float]         — length L-1
        "angle_stats"         : dict with per-layer mean_angle, max_angle,
                                angle_concentration lists
        "sv_stats"            : dict with per-layer spectral_norm,
                                frobenius_norm, effective_rank_proxy lists
    """
    if device is None:
        device = get_device()
    points = torch.from_numpy(np.asarray(activation_data)).float().to(device)
    if points.ndim == 2:
        points = points.unsqueeze(1)

    L, T, d = points.shape
    n_trans = L - 1

    _zero_angle = {"mean_angle": 0.0, "max_angle": 0.0, "angle_concentration": 1.0}
    _zero_sv = {"spectral_norm": 0.0, "frobenius_norm": 0.0, "effective_rank_proxy": 0.0}

    if T == 1:
        residuals = (points[:-1] - points[1:]).norm(dim=-1).cpu().tolist()
        return {
            "procrustes_residual": residuals,
            "rotation_magnitude": [0.0] * n_trans,
            "angle_stats": {k: [v] * n_trans for k, v in _zero_angle.items()},
            "sv_stats": {k: [v] * n_trans for k, v in _zero_sv.items()},
        }

    Ac = points[:-1] - points[:-1].mean(dim=1, keepdim=True)
    Bc = points[1:] - points[1:].mean(dim=1, keepdim=True)

    H_batch = torch.bmm(Ac.transpose(1, 2), Bc)

    # --- Polar factor: QR on CPU, Newton-Schulz (6 iters) on GPU/MPS ---
    if device.type in ("cuda", "mps"):
        R_batch = _orthogonal_polar_factor_batched(H_batch.transpose(-2, -1))
    else:
        R_batch = _qr_polar_batched(H_batch.transpose(-2, -1))

    # --- Procrustes residual (batched on device) ---
    aligned = torch.bmm(Ac, R_batch.transpose(-2, -1))
    residuals = (aligned - Bc).norm(dim=-1)

    # --- R - I (reused for magnitude + angle stats) ---
    I_eye = torch.eye(d, device=R_batch.device, dtype=R_batch.dtype).unsqueeze(0)
    R_minus_I = R_batch - I_eye
    magnitudes = R_minus_I.norm(dim=(-2, -1))

    # --- Cheap per-layer metrics (all O(d²), no decompositions) ---
    angle_lists = {k: [] for k in _zero_angle}
    sv_lists = {k: [] for k in _zero_sv}

    for ell in range(n_trans):
        a = _cheap_angle_metrics(R_minus_I[ell], d)
        for k in angle_lists:
            angle_lists[k].append(a[k])

        s = _cheap_sv_metrics(H_batch[ell])
        for k in sv_lists:
            sv_lists[k].append(s[k])

    return {
        "procrustes_residual": residuals.cpu().tolist(),
        "rotation_magnitude": magnitudes.cpu().tolist(),
        "angle_stats": angle_lists,
        "sv_stats": sv_lists,
    }


# ---------------------------------------------------------------------------
# Per-layer-transition analysis
# ---------------------------------------------------------------------------

def _analyze_layer_transition(X1, X2, device):
    """Core per-transition metrics: Procrustes distance, rotation strength,
    principal angles, and singular-value spectrum."""
    A = as_float_tensor(X1, device)
    B = as_float_tensor(X2, device)
    T, d = A.shape

    if T == 1:
        sq_dist = (A - B).square().sum(dim=-1)
        return {
            "procrustes_distance": sq_dist.mean().sqrt().item(),
            "rotation_magnitude": 0.0,
            "principal_angles": [],
            "sv_top5_ratio": 0.0,
            "effective_rank": 0.0,
        }

    Ac = A - A.mean(dim=0)
    Bc = B - B.mean(dim=0)
    R, sv = compute_procrustes_rotation(Ac, Bc, device)

    aligned = Ac @ R.T
    per_point_sq = (aligned - Bc).square().sum(dim=-1)

    result = {
        "procrustes_distance": per_point_sq.mean().sqrt().item(),
        "rotation_magnitude": rotation_magnitude(R),
        "principal_angles": principal_rotation_angles(R),
    }

    if sv is not None:
        total = sv.sum().item()
        top5 = sv[:5].sum().item()
        result["sv_top5_ratio"] = top5 / total if total > 0 else 0.0
        result["effective_rank"] = effective_rank(sv)
    else:
        result["sv_top5_ratio"] = 0.0
        result["effective_rank"] = 0.0

    return result


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def analyze_interlayer_rotation(activation_data, path_prefix, **_kwargs):
    """Run the full rotation analysis pipeline on a set of activation files."""
    print(len(activation_data))
    dict_activations = {}
    device = get_device()

    for file_hash, activation_filename in tqdm(
        activation_data.items(), desc="Rotation analysis"
    ):
        path = os.path.join(path_prefix, activation_filename)
        try:
            np_data = np.load(path)
        except Exception as e:
            print(f"\nSkipping {path}: {e}")
            continue

        full_data_tensor = torch.from_numpy(np.asarray(np_data["data"])).to(
            device=device, dtype=torch.float32
        )
        num_layers = full_data_tensor.shape[0]
        procrustes_distances = []
        rotation_magnitudes = []
        principal_angles_per_layer = []
        sv_top5_ratios = []
        effective_ranks = []

        for layer_idx in range(num_layers - 1):
            metrics = _analyze_layer_transition(
                full_data_tensor[layer_idx],
                full_data_tensor[layer_idx + 1],
                device,
            )
            procrustes_distances.append(metrics["procrustes_distance"])
            rotation_magnitudes.append(metrics["rotation_magnitude"])
            principal_angles_per_layer.append(metrics["principal_angles"])
            sv_top5_ratios.append(metrics["sv_top5_ratio"])
            effective_ranks.append(metrics["effective_rank"])

        dict_activations[file_hash] = {
            "procrustes_distance": procrustes_distances,
            "rotation_magnitude": rotation_magnitudes,
            "principal_angles": principal_angles_per_layer,
            "sv_top5_ratio": sv_top5_ratios,
            "effective_rank": effective_ranks,
        }

    entries = {
        fh: dd for fh, dd in dict_activations.items()
        if isinstance(dd, dict) and "procrustes_distance" in dd
    }

    dict_activations["per_layer_data_violin_plot"] = aggregate_scalar_per_layer(
        entries, "procrustes_distance"
    )
    dict_activations["rotation_magnitude_violin"] = aggregate_scalar_per_layer(
        entries, "rotation_magnitude"
    )
    dict_activations["sv_top5_ratio_violin"] = aggregate_scalar_per_layer(
        entries, "sv_top5_ratio"
    )
    dict_activations["effective_rank_violin"] = aggregate_scalar_per_layer(
        entries, "effective_rank"
    )
    dict_activations["principal_angles_violin"] = aggregate_list_per_layer(
        entries, "principal_angles"
    )
    return dict_activations
