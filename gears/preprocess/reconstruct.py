import numpy as np
from typing import Tuple


def smooth_trajectories(x: np.ndarray, win: int = 3) -> np.ndarray:
    """
    Apply moving-average smoothing along the time axis (axis=1).

    Uses reflect-padding at boundaries to avoid edge effects.
    Ensures odd window size for symmetric filtering.

    Args:
        x: (S, N) array of S trajectories with N time points.
        win: Window size for moving average (will be made odd).

    Returns:
        Smoothed array of same shape as input.
    """
    if win <= 1:
        return x.copy()
    win = int(win)
    if win % 2 == 0:
        win += 1
    pad = win // 2
    kernel = np.ones(win) / win
    out = np.zeros_like(x)
    for i in range(x.shape[0]):
        row = x[i]
        padded = np.pad(row, (pad, pad), mode='reflect')
        out[i] = np.convolve(padded, kernel, mode='valid')
    return out


def reconstruct_internal_variables(
    time_arr: np.ndarray,
    strain: np.ndarray,
    stress_meas: np.ndarray,
    E_inf: float,
    E1: float,
    smooth_win: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct internal variable z, driving force A, and ż from measured stress.

    Uses the constitutive relation σ = E∞ε + E₁(ε - z) to invert for z:
        z = ε - (σ - E∞ε) / E₁
        A = E₁(ε - z) = σ - E∞ε
        ż via central finite differences after smoothing

    This provides the training targets for symbolic regression.

    Args:
        time_arr: (N,) time array.
        strain: (S, N) strain trajectories.
        stress_meas: (S, N) measured stress trajectories.
        E_inf: Equilibrium modulus.
        E1: Branch modulus.
        smooth_win: Window size for smoothing z before differentiation.

    Returns:
        Tuple of:
            - z_recon: (S, N) reconstructed internal variable
            - A_recon: (S, N) reconstructed driving force
            - z_dot: (S, N) estimated ż for training targets
    """
    # Convert inputs to numpy arrays if they aren't already
    strain = np.asarray(strain, dtype=float)
    stress_meas = np.asarray(stress_meas, dtype=float)
    time_arr = np.asarray(time_arr, dtype=float)
    
    dt = time_arr[1] - time_arr[0]
    
    # Check inputs for NaN before reconstruction
    if np.any(~np.isfinite(strain)):
        nan_count = np.sum(~np.isfinite(strain))
        print(f"[WARNING] reconstruct_internal_variables: Found {nan_count} NaN/Inf in input strain", flush=True)
    if np.any(~np.isfinite(stress_meas)):
        nan_count = np.sum(~np.isfinite(stress_meas))
        print(f"[WARNING] reconstruct_internal_variables: Found {nan_count} NaN/Inf in input stress_meas", flush=True)
    
    z_recon = strain - (stress_meas - E_inf * strain) / E1
    A_recon = stress_meas - E_inf * strain
    
    # Check outputs for NaN after reconstruction
    if np.any(~np.isfinite(z_recon)):
        nan_count = np.sum(~np.isfinite(z_recon))
        print(f"[WARNING] reconstruct_internal_variables: Found {nan_count} NaN/Inf in z_recon after computation", flush=True)
    if np.any(~np.isfinite(A_recon)):
        nan_count = np.sum(~np.isfinite(A_recon))
        print(f"[WARNING] reconstruct_internal_variables: Found {nan_count} NaN/Inf in A_recon after computation", flush=True)
    
    z_smooth = smooth_trajectories(z_recon, win=smooth_win)
    
    # Check after smoothing
    if np.any(~np.isfinite(z_smooth)):
        nan_count = np.sum(~np.isfinite(z_smooth))
        print(f"[WARNING] reconstruct_internal_variables: Found {nan_count} NaN/Inf in z_smooth after smoothing", flush=True)
    z_dot = np.zeros_like(z_smooth)
    if z_smooth.shape[1] >= 3:
        z_dot[:, 1:-1] = (z_smooth[:, 2:] - z_smooth[:, :-2]) / (2.0 * dt)
        z_dot[:, 0] = (z_smooth[:, 1] - z_smooth[:, 0]) / dt
        z_dot[:, -1] = (z_smooth[:, -1] - z_smooth[:, -2]) / dt
    elif z_smooth.shape[1] == 2:
        z_dot[:, 0] = (z_smooth[:, 1] - z_smooth[:, 0]) / dt
        z_dot[:, 1] = z_dot[:, 0]
    else:
        z_dot[:] = 0.0
    return z_recon, A_recon, z_dot


# NOTE: compute_potential_targets is NOT USED in the current pipeline.
# We use rollout-based fitness (simulate ż = dφ*/dA, compare predicted stress)
# instead of derivative matching (integrate φ* from reconstructed ż).
# Kept commented for reference as an alternative approach.
#
# def compute_potential_targets(
#     time_arr: np.ndarray,
#     A_recon: np.ndarray,
#     z_dot: np.ndarray
# ) -> np.ndarray:
#     """
#     Reconstruct dissipation potential φ*(A) by path integration.
#
#     Uses the thermodynamic relation dφ* = ż dA to integrate:
#         φ*(t_{k+1}) - φ*(t_k) ≈ 0.5(ż_k + ż_{k+1}) * (A_{k+1} - A_k)
#
#     After integration, shifts each trajectory so φ*(0) = 0.
#     """
#     n_samp, n_time = A_recon.shape
#     phi = np.zeros_like(A_recon, dtype=float)
#     for i in range(n_samp):
#         A_i = A_recon[i]
#         z_i = z_dot[i]
#         for k in range(n_time - 1):
#             dA = A_i[k + 1] - A_i[k]
#             phi[i, k + 1] = phi[i, k] + 0.5 * (z_i[k] + z_i[k + 1]) * dA
#         idx0 = int(np.argmin(np.abs(A_i)))
#         phi[i] -= phi[i, idx0]
#     return phi


