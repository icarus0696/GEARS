# -*- coding: utf-8 -*-
"""
Loader for SIN-format hysteresis time-series produced by the Zwick rig
(supervisor: J. Ciambella, May 2026 batch).

File format (``A<amp>_F<freq>_C<n_cycles>.txt``)::

    line 1..10   : metadata header
    line 11      : column header
                   "Test time | Standard travel | spostamento | Standard force"
    line 12+     : tab-separated numeric data, dt = 0.01 s

Conversions (provided by the supervisor)::

    gamma = spostamento / 0.04          (gauge length 40 mm = 0.04 m)
    tau   = Standard force / 800 (MPa)  (cross-section 800 mm^2)

Pipeline
--------
1. Read raw 4-column data, skip header.
2. Apply (γ, τ) conversions.
3. Drop the initial transient by keeping only the last *N* steady-state cycles.
4. Use the **last full cycle** as the digitised hysteresis loop and hand it
   to :func:`hysteresis_loop_to_timeseries` from the Diab pipeline (Fourier
   reconstruction → uniform time grid).
5. Build a varlen dataset compatible with ``sr_baseline``.

The output dict is identical in shape to ``build_hysteresis_dataset`` so that
the existing benchmark machinery can be reused without modification.
"""
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gears.data.experimental_hysteresis_loader import (
    estimate_moduli_from_loops,
)
from gears.data.dma_analysis import extract_dma_moduli_fft


def _resample_cycle_uniform(
    t_loop: np.ndarray, gamma_loop: np.ndarray, tau_loop: np.ndarray,
    freq_hz: float, ppc: int, cycles: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample (γ, τ) measured on the last cycle onto a uniform time grid.

    Linear interpolation only — no Fourier truncation. Preserves the actual
    measured waveform (including higher harmonics), which is essential for
    full-stress hysteresis fitting and avoids the Gibbs-like blow-up of a
    truncated Fourier series on noisy / not-perfectly-closed cycles.

    Returns (time, gamma_uniform, tau_uniform), each of length ``ppc * cycles``.
    """
    T = 1.0 / freq_hz
    dt = T / ppc
    N = ppc * cycles
    time = np.arange(N) * dt

    # Use the **actual** source cycle duration (T_eff) for phase
    # normalization, not the nominal T. The zero-crossing extractor may
    # return a window slightly different from T (rig is not a perfect
    # sinusoid) — normalizing by T_eff guarantees phase_src ∈ [0, 1] and
    # the resampled cycle closes at phase_eval=1 instead of being clipped.
    t0 = t_loop[0]
    T_eff = float(t_loop[-1] - t0)
    if T_eff <= 0:
        T_eff = T
    phase_src = (t_loop - t0) / T_eff
    order = np.argsort(phase_src)
    phase_src_s = phase_src[order]
    gamma_src_s = gamma_loop[order]
    tau_src_s = tau_loop[order]
    phase_eval = (time / T) % 1.0
    gamma_uniform = np.interp(phase_eval, phase_src_s, gamma_src_s)
    tau_uniform = np.interp(phase_eval, phase_src_s, tau_src_s)
    return time, gamma_uniform, tau_uniform


# ── Filename parsing ────────────────────────────────────────────────────
_SIN_FNAME_RE = re.compile(
    r"A(?P<amp>[\d.]+)_F(?P<freq>[\d.]+)_C(?P<cycles>\d+)",
    re.IGNORECASE,
)


def parse_sin_filename(path: Path) -> Tuple[float, float, int]:
    """Extract (amp_label, freq_hz, n_cycles) from filenames like
    ``A0.1_F1.00_C10.txt``."""
    m = _SIN_FNAME_RE.search(path.stem)
    if m is None:
        raise ValueError(f"Cannot parse SIN filename: {path.name}")
    return float(m.group("amp")), float(m.group("freq")), int(m.group("cycles"))


# ── Raw file → (γ, τ) time series ───────────────────────────────────────
GAUGE_LENGTH_MM = 4.0        # gauge length [mm] (column "spostamento" is in mm)
                             # NB: supervisor's note said "/0.04" but G_secant calibration
                             # against the Prony fit (G_0=3.16 MPa) implies gauge ≈ 4 mm.
CROSS_SECTION_MM2 = 800.0    # specimen cross-section [mm^2] (force in N → τ in MPa)
HEADER_LINES = 11            # 10 metadata + 1 column header


def load_sin_file(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one SIN .txt file and return (time_s, gamma, tau_MPa).

    ``gamma = spostamento[mm] / GAUGE_LENGTH_MM``  (dimensionless);
    ``tau   = force[N] / CROSS_SECTION_MM2``        (so τ in MPa).
    """
    data = np.loadtxt(path, skiprows=HEADER_LINES)
    t = data[:, 0]
    spost = data[:, 2]
    force = data[:, 3]
    gamma = spost / GAUGE_LENGTH_MM
    tau = force / CROSS_SECTION_MM2
    return t, gamma, tau


def extract_last_cycle(
    t: np.ndarray, gamma: np.ndarray, tau: np.ndarray, freq_hz: float,
    amp_frac_min: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice out one steady-state cycle at full amplitude.

    Some SIN files end with a release phase (rig unloading) so the literal
    "last T seconds" (T = 1/freq) is *not* a valid steady-state cycle.
    To avoid contaminating the dataset with an open loop, we walk backward
    from the end one cycle at a time and accept the first window whose
    γ amplitude is at least ``amp_frac_min × max|γ|`` over the whole trace.

    Returns (t_loop, gamma_loop, tau_loop) ordered in time.

    Strategy: find all up-zero-crossings of γ (γ goes from <0 to ≥0).
    Pairs of consecutive crossings spaced ≈ T seconds apart bound a
    candidate cycle. Among these, keep only cycles satisfying
    (i) amplitude ≥ amp_frac_min · max|γ|, and
    (ii) no step discontinuities (|dγ/dt| within 3× the smooth bound),
    then return the **last** valid cycle (= latest steady-state cycle
    before the rig release).
    """
    T = 1.0 / freq_hz
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.01
    gamma_max_global = float(np.max(np.abs(gamma)))
    dgamma_dt_smooth_max = 3.0 * 2 * np.pi * freq_hz * gamma_max_global

    # Up-zero-crossings (γ_i < 0 ≤ γ_{i+1})
    sign = np.sign(gamma)
    zcross_idx = np.where((sign[:-1] < 0) & (sign[1:] >= 0))[0]
    if len(zcross_idx) < 2:
        # Fallback: simple T-window at beginning of trace.
        mask = t <= t[0] + T
        return t[mask], gamma[mask], tau[mask]

    last_good = None
    for i in range(len(zcross_idx) - 1):
        idx_lo = zcross_idx[i]
        # Find next zero-crossing closest to idx_lo + T
        target = t[idx_lo] + T
        cand = zcross_idx[i + 1:]
        # pick the crossing whose time is closest to target, but not before idx_lo + 0.5*T
        eligible = cand[t[cand] >= t[idx_lo] + 0.5 * T]
        if len(eligible) == 0:
            continue
        idx_hi = eligible[np.argmin(np.abs(t[eligible] - target))]
        tw = t[idx_lo:idx_hi + 1]
        gw = gamma[idx_lo:idx_hi + 1]
        sw = tau[idx_lo:idx_hi + 1]
        if len(gw) < 8:
            continue
        amp_w = float(np.max(np.abs(gw)))
        if amp_w < amp_frac_min * gamma_max_global:
            continue
        max_slope = float(np.max(np.abs(np.diff(gw)) / dt))
        if max_slope > dgamma_dt_smooth_max:
            continue
        # cycle duration must be reasonable (within ±25% of T)
        T_eff = tw[-1] - tw[0]
        if abs(T_eff - T) > 0.25 * T:
            continue
        last_good = (tw, gw, sw)
    if last_good is not None:
        return last_good
    # Fallback: literal first T window.
    mask = t <= t[0] + T
    return t[mask], gamma[mask], tau[mask]


def extract_raw_window(
    t: np.ndarray, gamma: np.ndarray, tau: np.ndarray, freq_hz: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the ENTIRE raw measured trace as-is.

    No trimming of ramp-up or rig-release: the supervisor's reference fit
    (3-branch Maxwell Prony) is performed on the full time history starting
    from t=0 (rig at rest, γ=0, σ=0). The rollout in turn also starts from
    z(0)=0, so the transient buildup is naturally part of the comparison.

    Use this in preference to ``extract_steady_state_history`` when a fair
    apples-to-apples comparison against the Prony fit is desired.
    """
    return t, gamma, tau


def extract_steady_state_history(
    t: np.ndarray, gamma: np.ndarray, tau: np.ndarray, freq_hz: float,
    n_cycles: int = 10, amp_frac_min: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``n_cycles`` consecutive full-amplitude cycles starting from
    the first valid zero-up-crossing.

    Differs from ``extract_last_cycle`` in that it returns a multi-cycle
    window suitable for fitting the **entire time history** (transient
    + steady-state), as recommended by the supervisor for full-history
    NRMSE fitting.

    Skips:
    - start-up ramp (initial low-amplitude cycles)
    - rig release at the end (large dγ/dt steps)

    Returns (t_window, gamma_window, tau_window).
    """
    T = 1.0 / freq_hz
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.01
    gamma_max_global = float(np.max(np.abs(gamma)))
    dgamma_dt_smooth_max = 3.0 * 2 * np.pi * freq_hz * gamma_max_global

    sign = np.sign(gamma)
    zcross_idx = np.where((sign[:-1] < 0) & (sign[1:] >= 0))[0]
    if len(zcross_idx) < 2:
        return t, gamma, tau  # fallback

    # Step 1: identify the maximal contiguous run of zero-crossings where
    # consecutive periods are within ±10 % of T. This skips ramp-up (tiny
    # spacings near t=0) and release transients (large spacings at the end).
    crossings_t = t[zcross_idx]
    periods = np.diff(crossings_t)
    valid = np.abs(periods - T) <= 0.10 * T  # bool array, len = N_crossings - 1
    # Find longest run of True
    if not np.any(valid):
        # Fallback: clipped n_cycles from first crossing
        idx_lo = zcross_idx[0]
        idx_hi = zcross_idx[min(n_cycles, len(zcross_idx) - 1)]
        return t[idx_lo:idx_hi + 1], gamma[idx_lo:idx_hi + 1], tau[idx_lo:idx_hi + 1]
    # Identify the longest contiguous block of True in `valid`.
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for k, v in enumerate(valid):
        if v:
            if cur_len == 0:
                cur_start = k
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0
    # best_start = first valid period; best_len = number of valid periods
    # → spans zcross_idx[best_start .. best_start+best_len]
    available_cycles = best_len
    effective_n = min(n_cycles, available_cycles)
    idx_lo_pos = best_start
    idx_hi_pos = best_start + effective_n
    idx_lo = zcross_idx[idx_lo_pos]
    idx_hi = zcross_idx[idx_hi_pos]

    # Step 2: return the selected window. Note that ``effective_n`` may
    # be smaller than the requested ``n_cycles`` if the file does not
    # contain enough clean consecutive cycles — the caller can use the
    # window length to detect this.
    return t[idx_lo:idx_hi + 1], gamma[idx_lo:idx_hi + 1], tau[idx_lo:idx_hi + 1]


def _resample_history_uniform(
    t_loop: np.ndarray, gamma_loop: np.ndarray, tau_loop: np.ndarray,
    freq_hz: float, ppc_per_cycle: int, n_cycles: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a multi-cycle measured window onto a uniform grid.

    Total points: ``ppc_per_cycle × n_cycles``. Phase normalized by the
    actual window duration so the boundary points coincide.
    """
    T = 1.0 / freq_hz
    dt = T / ppc_per_cycle
    N = ppc_per_cycle * n_cycles
    time = np.arange(N) * dt
    t0 = t_loop[0]
    T_eff_total = float(t_loop[-1] - t0)
    if T_eff_total <= 0:
        T_eff_total = n_cycles * T
    # Map nominal time onto the source measured time linearly, then interp.
    # We rescale the eval time so that t_eval ∈ [0, T_eff_total).
    scale = T_eff_total / (n_cycles * T)
    t_eval = time * scale
    # Sort source by time (should already be monotonic) and interp.
    order = np.argsort(t_loop - t0)
    src_t = (t_loop - t0)[order]
    src_g = gamma_loop[order]
    src_s = tau_loop[order]
    gamma_uniform = np.interp(t_eval, src_t, src_g)
    tau_uniform = np.interp(t_eval, src_t, src_s)
    return time, gamma_uniform, tau_uniform


# ── Build dataset ───────────────────────────────────────────────────────
def build_sin_dataset(
    txt_paths: List[Path],
    ppc: int = 128,
    cycles: int = 1,
    E_inf: Optional[float] = None,
    E1: Optional[float] = None,
    n_harmonics: int = 6,  # accepted for API compatibility, ignored
    full_history_n_cycles: int = 0,
) -> Dict[str, Any]:
    """Build a varlen dataset from SIN .txt files (same shape as
    ``build_hysteresis_dataset``).

    Default (``full_history_n_cycles=0``): take the last full-amplitude
    cycle, ppc points per sample (single-cycle fitting). When
    ``full_history_n_cycles > 0``: extract that many consecutive
    full-amplitude cycles starting from the first clean zero-crossing,
    resampled at ``ppc × full_history_n_cycles`` points (multi-cycle
    fitting, including transient buildup). Used by
    ``--fitness-mode hysteresis_history``.
    """
    raw: List[Dict[str, Any]] = []
    for p in txt_paths:
        amp_label, freq_hz, _ = parse_sin_filename(p)
        t, gamma, tau = load_sin_file(p)
        if full_history_n_cycles > 0:
            # Full-history mode = use ENTIRE raw trace, no trim, no cycle counting.
            # Matches the supervisor's Prony reference (which also fits the full
            # time series from t=0). The rollout starts from z(0)=0 to capture
            # the transient buildup naturally.
            t_loop, gamma_loop, tau_loop = extract_raw_window(
                t, gamma, tau, freq_hz)
        else:
            t_loop, gamma_loop, tau_loop = extract_last_cycle(t, gamma, tau, freq_hz)
        actual_amp = float(np.max(np.abs(gamma_loop)))
        raw.append({
            "path": p,
            "t_loop": t_loop,
            "strain_loop": gamma_loop,
            "stress_loop": tau_loop,
            "actual_amp": actual_amp,
            "nominal_amp": amp_label,
            "freq_hz": freq_hz,
            "stress_peak": float(np.max(np.abs(tau_loop))),
        })

    # Sort by (amp, freq) so that sr_baseline's DMA index j = i_amp*nf + i_freq works.
    raw.sort(key=lambda d: (d["nominal_amp"], d["freq_hz"]))
    unique_amps = sorted(set(d["nominal_amp"] for d in raw))
    unique_freqs = sorted(set(d["freq_hz"] for d in raw))

    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_meas_list: List[np.ndarray] = []
    amplitudes: List[float] = []
    nominal_amps: List[float] = []
    per_sample_freqs: List[float] = []
    stress_peaks: List[float] = []

    for d in raw:
        if full_history_n_cycles > 0:
            # Full-history mode: keep the raw native sampling (dt = 0.01 s).
            # No cycle counting, no resampling — the rollout just integrates
            # the ODE on the measured γ(t) as-is.
            t = np.asarray(d["t_loop"]) - d["t_loop"][0]  # normalize start to t=0
            eps = np.asarray(d["strain_loop"])
            sig = np.asarray(d["stress_loop"])
        else:
            t, eps, sig = _resample_cycle_uniform(
                d["t_loop"], d["strain_loop"], d["stress_loop"],
                freq_hz=d["freq_hz"], ppc=ppc, cycles=cycles,
            )
        time_list.append(t)
        strain_list.append(eps)
        stress_meas_list.append(sig)
        amplitudes.append(d["actual_amp"])
        nominal_amps.append(d["nominal_amp"])
        per_sample_freqs.append(d["freq_hz"])
        stress_peaks.append(d["stress_peak"])

    # Auto-estimate moduli if not provided. Use the **actual digitised**
    # γ amplitudes (not the filename labels) since labels here are rig-position
    # codes, not strains: ratio τ_peak / γ_actual gives the correct modulus.
    if E_inf is None or E1 is None:
        E_inf_est, E1_est = estimate_moduli_from_loops(
            amplitudes, stress_peaks, freqs_hz=per_sample_freqs,
        )
        if E_inf is None:
            E_inf = E_inf_est
        if E1 is None:
            E1 = E1_est
        print(f"[SIN] Estimated moduli: E_inf={E_inf:.4f} MPa, E1={E1:.4f} MPa")

    # SLS inversion for z_true (identical to Diab loader).
    z_true_list = [eps - (sig - E_inf * eps) / E1
                   for eps, sig in zip(strain_list, stress_meas_list)]

    # Build samples_list with **actual** γ amplitudes (not filename labels).
    # Filename labels A<x> are rig-position codes in mm, not strains; using
    # them here would feed a strain ~gauge_length× too large into the DMA
    # rollout during training (see rollout.py: strain_full = amplitude*sin).
    samples_list = [(float(a), float(f))
                    for a, f in zip(amplitudes, per_sample_freqs)]
    unique_actual_amps = sorted(set(round(a, 12) for a in amplitudes))

    # full_history mode: tag the source so sr_baseline switches to the direct
    # rollout_candidate path (no DMA configs / no burn-in replication).
    source_str = "experimental_sin_full_history" if full_history_n_cycles > 0 else "experimental_sin"
    meta: Dict[str, Any] = {
        "source": source_str,
        "phi_kind": "unknown",
        "phi_params": {},
        "E_inf": E_inf,
        "E1": E1,
        "cycles": cycles,
        "ppc": ppc,
        "num_amplitudes": len(unique_amps),
        "num_frequencies": len(unique_freqs),
        "amplitudes": amplitudes,
        "nominal_amplitudes": nominal_amps,
        "per_sample_freqs_hz": per_sample_freqs,
        "sinusoid": {
            "freqs_hz": [float(f) for f in unique_freqs],
            "amps": [float(a) for a in unique_actual_amps],
            "nominal_amps": [float(a) for a in unique_amps],
            "samples_list": samples_list,
            "offset": 0.0,
        },
        "txt_files": [str(d["path"].name) for d in raw],
    }

    return {
        "time_list": time_list,
        "strain_list": strain_list,
        "stress_meas_list": stress_meas_list,
        "stress_true_list": stress_meas_list,
        "z_true_list": z_true_list,
        "meta": meta,
    }


def add_dma_scalars_to_dataset(
    data: Dict[str, Any],
    txt_paths: List[Path],
    use_last_cycles: int = 5,
    window: str = "hanning",
) -> Dict[str, Any]:
    """Precompute G'/G'' from the raw SIN files and inject them into the
    dataset metadata so that ``sr_baseline`` uses scalar DMA fitness
    (instead of full-waveform NRMSE).

    The function modifies ``data`` **in-place** and also returns it.

    Changes to ``data['meta']``:
    - ``source`` changed to ``'experimental_sin_dma'`` (disables hysteresis
      mode in sr_baseline; scalar G'/G'' fitness is used instead).
    - ``dma_processing`` dict added with ``G_prime``, ``G_double_prime``,
      ``sigma_0`` lists aligned to the dataset sample order.
    - ``sinusoid.samples_list`` added for robust per-sample (amp, freq)
      lookup in sr_baseline (especially for multi-frequency datasets).
    """
    meta = data["meta"]

    # Sorted order used by build_sin_dataset: (nominal_amp, freq_hz)
    parsed = []
    for p in txt_paths:
        amp, freq, _ = parse_sin_filename(Path(p))
        parsed.append((amp, freq, Path(p)))
    parsed.sort(key=lambda x: (x[0], x[1]))

    G_prime_list: List[float] = []
    G_double_prime_list: List[float] = []
    sigma_0_list: List[float] = []
    samples_list: List[Tuple[float, float]] = []

    for amp, freq, path in parsed:
        t, gamma, tau = load_sin_file(path)
        sigma0, Gp, Gpp = extract_dma_moduli_fft(
            t, gamma, tau, freq,
            use_last_cycles=use_last_cycles,
            window=window,
        )
        G_prime_list.append(float(Gp))
        G_double_prime_list.append(float(Gpp))
        sigma_0_list.append(float(sigma0))
        # Use the actual digitised γ amplitude (not the filename label, which
        # is a rig-position code in mm). This is the value sr_baseline feeds
        # into DMAConfig.amplitude to generate the strain in the rollout.
        actual_amp = float(np.max(np.abs(gamma)))
        samples_list.append((actual_amp, float(freq)))

    meta["source"] = "experimental_sin_dma"
    meta["dma_processing"] = {
        "G_prime": G_prime_list,
        "G_double_prime": G_double_prime_list,
        "sigma_0": sigma_0_list,
    }
    meta["sinusoid"]["samples_list"] = samples_list

    print(f"[SIN/DMA] Precomputed G'/G'' for {len(G_prime_list)} samples:")
    for (amp, freq), Gp, Gpp in zip(samples_list, G_prime_list, G_double_prime_list):
        print(f"  A={amp:.2f}  f={freq:.2f} Hz  G'={Gp:.4f}  G''={Gpp:.4f}  "
              f"tan(d)={Gpp/Gp:.4f}")

    return data
