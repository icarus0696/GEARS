# -*- coding: utf-8 -*-
"""
Loader and utilities for digitised stress–strain hysteresis loops.

A hysteresis loop is a closed curve in the (strain, stress) plane obtained
from one steady-state cycle of a sinusoidal oscillatory shear experiment.
The digitised data is expected as a CSV with columns ``stretch_pct,stress_Pa``
(or ``strain,stress_MPa``) tracing the loop **in temporal order**.

The key utility is :func:`hysteresis_loop_to_timeseries`, which maps the
digitised loop onto a uniform time grid (PPC points per cycle, sinusoidal
strain) so that it can be compared with an ODE rollout.

High-level entry point
----------------------
`build_hysteresis_dataset(...)` loads one or more loop CSVs (typically different
strain amplitudes), converts each loop to a time series, and returns a varlen
dataset dict compatible with `sr_baseline`:

    - time_list, strain_list, stress_meas_list, stress_true_list, z_true_list, meta

Notes
-----
- The digitised points may be in temporal order, but branch separation is done
    geometrically (ordering points around the loop), then interpolating stress as
    a function of strain for loading/unloading.

- Stress is normalized to MPa in `load_hysteresis_csv`, to match the rest of the
    experimental benchmark pipeline.
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List


# ── Filename parsing ────────────────────────────────────────────────────
_FNAME_RE = re.compile(
    r"(?P<amp>[\d.]+)per[^\d]*(?P<freq>[\d.]+)hz",
    re.IGNORECASE,
)


def parse_filename_conditions(path: Path) -> Tuple[float, float]:
    """Extract (stretch_amplitude_pct, freq_hz) from a filename.

    Supports names like ``hysteresis-loops-unaged-binder-0.25per-1hz.csv``.
    Returns (amplitude_pct, freq_hz) or raises ValueError.
    """
    m = _FNAME_RE.search(path.stem)
    if m is None:
        raise ValueError(
            f"Cannot parse amplitude/frequency from filename: {path.name}. "
            f"Expected pattern like '5per-10hz'."
        )
    amp_pct = float(m.group("amp"))
    freq_hz = float(m.group("freq"))
    return amp_pct, freq_hz


# ── CSV loading ─────────────────────────────────────────────────────────
def _parse_european_float(s: str) -> float:
    """Parse a number that may use comma as decimal separator."""
    return float(s.strip().replace(",", "."))


def load_hysteresis_csv(
    csv_path: Path,
    units: str = "Pa",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Read a two-column semicolon-separated file and return (strain, stress_MPa).

    Expected format (no header, European decimals OK)::

        0,06742; 9202,89855
        0,11060; 9637,68115
        ...

    Column 1 = stretch (%), Column 2 = stress (Pa or MPa depending on *units*).
    Accepted unit labels: ``"Pa"`` (default) or ``"MPa"``.
    """
    stretch_vals: List[float] = []
    stress_vals: List[float] = []

    with open(csv_path, newline="") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) < 2:
                continue
            stretch_vals.append(_parse_european_float(parts[0]))
            stress_vals.append(_parse_european_float(parts[1]))

    strain = np.array(stretch_vals) / 100.0
    stress = np.array(stress_vals)
    if units.upper() == "PA":
        stress = stress / 1e6
    return strain, stress


# ── Loop → time-series conversion ──────────────────────────────────────
def _split_loop_branches(
    strain: np.ndarray,
    stress: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a closed hysteresis loop into **loading** (dε/dt > 0) and
    **unloading** (dε/dt < 0) branches, each sorted by ascending strain.

    The algorithm orders the digitised points around the loop by their
    angle from the centroid, finds the strain extremes, and separates the
    two arcs.

    Returns
    -------
    strain_load, stress_load : sorted by ascending ε (loading branch)
    strain_unload, stress_unload : sorted by ascending ε (unloading branch)
    """
    centroid_eps = np.mean(strain)
    centroid_sig = np.mean(stress)
    angles = np.arctan2(stress - centroid_sig, strain - centroid_eps)
    order = np.argsort(angles)
    eps_o = strain[order]
    sig_o = stress[order]

    idx_max = int(np.argmax(eps_o))
    idx_min = int(np.argmin(eps_o))

    n = len(eps_o)
    if idx_max < idx_min:
        # max → min going forward = unloading (strain decreasing)
        unload_idx = list(range(idx_max, idx_min + 1))
        load_idx = list(range(idx_min, n)) + list(range(0, idx_max + 1))
    else:
        unload_idx = list(range(idx_max, n)) + list(range(0, idx_min + 1))
        load_idx = list(range(idx_min, idx_max + 1))

    eps_load = eps_o[load_idx]
    sig_load = sig_o[load_idx]
    eps_unload = eps_o[unload_idx]
    sig_unload = sig_o[unload_idx]

    # Sort each branch by ascending strain for interpolation
    sort_l = np.argsort(eps_load)
    sort_u = np.argsort(eps_unload)
    return eps_load[sort_l], sig_load[sort_l], eps_unload[sort_u], sig_unload[sort_u]


def hysteresis_loop_to_timeseries(
    strain_loop: np.ndarray,
    stress_loop_MPa: np.ndarray,
    freq_hz: float,
    ppc: int = 128,
    cycles: int = 1,
    n_harmonics: int = 6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map a digitised hysteresis loop to a time-domain signal.

    Parameters
    ----------
    strain_loop : (N,) digitised strain values (dimensionless, e.g. 0.25 for 25 %).
    stress_loop_MPa : (N,) digitised stress in MPa (same order as *strain_loop*).
    freq_hz : excitation frequency (Hz).
    ppc : points per cycle for the output time grid.
    cycles : number of repeated cycles in the output.
    n_harmonics : number of Fourier harmonics to fit (default 6).

    Returns
    -------
    time, strain_sin, stress_target : arrays of length ``ppc * cycles``.
        *strain_sin* is purely sinusoidal; *stress_target* is reconstructed
        from a truncated Fourier series fitted to the digitised loop.

    Notes
    -----
    The digitised loop is split into loading (dε > 0) and unloading
    (dε < 0) branches.  Each point is assigned a physical phase
    θ = arcsin(ε/A) (loading) or θ = π − arcsin(ε/A) (unloading).
    A truncated Fourier series σ(θ) = a₀ + Σₖ[aₖcos(kθ) + bₖsin(kθ)]
    is fitted by least-squares to all digitised points, then evaluated on
    the uniform time grid θ = ωt.  This guarantees a smooth, periodic
    stress signal without branch-switch discontinuities.
    """
    amplitude = float(np.max(np.abs(strain_loop)))
    if amplitude < 1e-30:
        # degenerate loop – return flat signal
        T = 1.0 / freq_hz
        N_total = ppc * cycles
        time = np.arange(N_total) * (T / ppc)
        return time, np.zeros(N_total), np.zeros(N_total)

    # ------------------------------------------------------------------
    # 1) Split into loading / unloading and assign physical phase
    # ------------------------------------------------------------------
    eps_load, sig_load, eps_unload, sig_unload = _split_loop_branches(
        strain_loop, stress_loop_MPa
    )

    # Phase convention aligned with ε(t)=A sin(ωt), t=0 at ε=0 with dε/dt>0:
    #   loading   θ = π − arcsin(ε/A)
    #   unloading θ = arcsin(ε/A)
    # This convention yields physically consistent first-harmonic signs
    # (G' > 0 and G'' > 0) on the Diab loops.
    theta_load = np.pi - np.arcsin(np.clip(eps_load / amplitude, -1.0, 1.0))
    theta_unload = np.arcsin(np.clip(eps_unload / amplitude, -1.0, 1.0))

    theta_data = np.concatenate([theta_load, theta_unload])
    sig_data = np.concatenate([sig_load, sig_unload])

    # ------------------------------------------------------------------
    # 2) Fit truncated Fourier series by least-squares
    # ------------------------------------------------------------------
    n_pts = len(theta_data)
    cols = [np.ones(n_pts)]
    for k in range(1, n_harmonics + 1):
        cols.append(np.cos(k * theta_data))
        cols.append(np.sin(k * theta_data))
    basis = np.column_stack(cols)

    coeffs, _, _, _ = np.linalg.lstsq(basis, sig_data, rcond=None)

    # ------------------------------------------------------------------
    # 3) Evaluate on uniform time grid
    # ------------------------------------------------------------------
    T = 1.0 / freq_hz
    dt = T / ppc
    N_total = ppc * cycles
    time = np.arange(N_total) * dt

    omega = 2.0 * np.pi * freq_hz
    strain_sin = amplitude * np.sin(omega * time)

    theta_eval = omega * time
    stress_target = np.full(N_total, coeffs[0])
    for k in range(1, n_harmonics + 1):
        stress_target += coeffs[2 * k - 1] * np.cos(k * theta_eval)
        stress_target += coeffs[2 * k] * np.sin(k * theta_eval)

    return time, strain_sin, stress_target


# ── Moduli estimation from hysteresis loops ─────────────────────────────
def estimate_moduli_from_loops(
    amplitudes: List[float],
    stress_peaks_MPa: List[float],
    freqs_hz: Optional[List[float]] = None,
) -> Tuple[float, float]:
    """Estimate E_inf and E1 from peak-stress / amplitude ratios.

    Physical reasoning (standard-linear-solid):

    * At **low frequency AND low amplitude** the dashpot has time to relax
      fully, so the material responds with only the equilibrium spring:
      σ_peak / ε_peak ≈ E_inf.
    * At **high frequency AND high amplitude** the dashpot is essentially
      locked and both springs act: σ_peak / ε_peak ≈ E_inf + E1.

    When *freqs_hz* is provided the function picks the concrete samples
    that match those extreme conditions; otherwise it falls back to the
    global min/max of the ratios.

    Returns (E_inf, E1).
    """
    valid = [(a, s, f) for a, s, f in
             zip(amplitudes, stress_peaks_MPa,
                 freqs_hz if freqs_hz else [1.0] * len(amplitudes))
             if a > 0]
    if not valid:
        raise ValueError("No valid (amplitude > 0) samples for moduli estimation.")

    ratios = [(s / a, a, f) for a, s, f in valid]

    if freqs_hz is not None:
        # E_inf from lowest-freq, lowest-amp sample
        min_freq = min(f for _, _, f in ratios)
        min_amp = min(a for _, a, f in ratios if f == min_freq)
        E_inf_candidates = [r for r, a, f in ratios if f == min_freq and a == min_amp]
        E_inf = float(np.mean(E_inf_candidates))

        # E_inf + E1 from highest-freq, highest-amp sample
        max_freq = max(f for _, _, f in ratios)
        max_amp = max(a for _, a, f in ratios if f == max_freq)
        E_sum_candidates = [r for r, a, f in ratios if f == max_freq and a == max_amp]
        E_sum = float(np.mean(E_sum_candidates))
    else:
        E_inf = float(min(r for r, _, _ in ratios))
        E_sum = float(max(r for r, _, _ in ratios))

    E1 = max(E_sum - E_inf, 0.1 * E_inf)
    return E_inf, E1


# ── Build full dataset (multiple amplitudes & frequencies) ──────────────
def build_hysteresis_dataset(
    csv_paths: List[Path],
    freq_hz: Optional[float] = None,
    freqs_hz_per_file: Optional[List[float]] = None,
    ppc: int = 128,
    cycles: int = 1,
    E_inf: Optional[float] = None,
    E1: Optional[float] = None,
    units: str = "Pa",
) -> Dict[str, Any]:
    """Build a varlen dataset from multiple digitised hysteresis CSVs.

    Each CSV corresponds to one (amplitude, frequency) condition.

    Parameters
    ----------
    csv_paths : list of Path
        Hysteresis CSV files.
    freq_hz : float, optional
        Global frequency override (applied to every file).  Ignored when
        *freqs_hz_per_file* is provided.
    freqs_hz_per_file : list of float, optional
        Per-file excitation frequencies (same length as *csv_paths*).
        If ``None``, frequencies are parsed from filenames via
        :func:`parse_filename_conditions`; if parsing fails, *freq_hz*
        (default 1.0) is used as fallback.
    E_inf, E1 : float, optional
        Moduli.  Auto-estimated when omitted.
    units : str
        ``"Pa"`` or ``"MPa"``.

    Returns
    -------
    dict
        Keys: ``time_list``, ``strain_list``, ``stress_meas_list``,
        ``stress_true_list``, ``z_true_list``, ``meta``.

    Notes
    -----
    Samples are sorted as ``(amp_0, freq_0), (amp_0, freq_1), …,
    (amp_1, freq_0), …`` so that the ``sr_baseline`` DMA indexing
    ``j = amp_idx * num_freqs + freq_idx`` works correctly.
    """
    # ------------------------------------------------------------------
    # 1) Resolve per-file frequencies and nominal amplitudes from filenames
    # ------------------------------------------------------------------
    if freqs_hz_per_file is not None:
        assert len(freqs_hz_per_file) == len(csv_paths)
        file_freqs = list(freqs_hz_per_file)
    else:
        file_freqs: List[float] = []
        for p in csv_paths:
            try:
                _, fq = parse_filename_conditions(p)
                file_freqs.append(fq)
            except ValueError:
                file_freqs.append(freq_hz if freq_hz is not None else 1.0)

    # Parse nominal amplitudes from filenames (used for grouping / metadata).
    # Actual digitised amplitudes (from max|strain|) are used for the sinusoid.
    file_nominal_amps: List[Optional[float]] = []
    for p in csv_paths:
        try:
            amp_pct, _ = parse_filename_conditions(p)
            file_nominal_amps.append(amp_pct / 100.0)  # → dimensionless
        except ValueError:
            file_nominal_amps.append(None)

    # ------------------------------------------------------------------
    # 2) Load all loops and collect conditions
    # ------------------------------------------------------------------
    raw: List[Dict[str, Any]] = []
    for csv_path, fq, nom_amp in zip(csv_paths, file_freqs, file_nominal_amps):
        strain_loop, stress_loop = load_hysteresis_csv(csv_path, units=units)
        actual_amp = float(np.max(np.abs(strain_loop)))
        raw.append({
            "path": csv_path,
            "strain_loop": strain_loop,
            "stress_loop": stress_loop,
            "actual_amp": actual_amp,
            "nominal_amp": nom_amp if nom_amp is not None else actual_amp,
            "freq_hz": fq,
            "stress_peak": float(np.max(np.abs(stress_loop))),
        })

    # ------------------------------------------------------------------
    # 3) Sort samples: primary key = nominal amplitude, secondary = frequency
    #    This gives the (amp, freq) grid order expected by sr_baseline.
    # ------------------------------------------------------------------
    raw.sort(key=lambda d: (d["nominal_amp"], d["freq_hz"]))

    unique_amps = sorted(set(d["nominal_amp"] for d in raw))
    unique_freqs = sorted(set(d["freq_hz"] for d in raw))

    # ------------------------------------------------------------------
    # 4) Convert each loop to a time series
    # ------------------------------------------------------------------
    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_meas_list: List[np.ndarray] = []
    amplitudes: List[float] = []        # actual digitised amplitudes per sample
    nominal_amps: List[float] = []      # nominal amplitudes per sample (for meta)
    per_sample_freqs: List[float] = []
    stress_peaks: List[float] = []

    for d in raw:
        t, eps, sig = hysteresis_loop_to_timeseries(
            d["strain_loop"], d["stress_loop"],
            freq_hz=d["freq_hz"], ppc=ppc, cycles=cycles,
        )
        time_list.append(t)
        strain_list.append(eps)
        stress_meas_list.append(sig)
        amplitudes.append(d["actual_amp"])
        nominal_amps.append(d["nominal_amp"])
        per_sample_freqs.append(d["freq_hz"])
        stress_peaks.append(d["stress_peak"])

    # ------------------------------------------------------------------
    # 5) Estimate moduli (using nominal amplitudes for grouping)
    # ------------------------------------------------------------------
    if E_inf is None or E1 is None:
        E_inf_est, E1_est = estimate_moduli_from_loops(
            nominal_amps, stress_peaks, freqs_hz=per_sample_freqs,
        )
        if E_inf is None:
            E_inf = E_inf_est
        if E1 is None:
            E1 = E1_est
        print(f"[HYSTERESIS] Estimated moduli: E_inf={E_inf:.4f} MPa, E1={E1:.4f} MPa")

    # ------------------------------------------------------------------
    # 6) Compute z_true from SLS inversion: z = ε − (σ − E_inf·ε) / E1
    # ------------------------------------------------------------------
    z_true_list: List[np.ndarray] = []
    for eps, sig in zip(strain_list, stress_meas_list):
        z = eps - (sig - E_inf * eps) / E1
        z_true_list.append(z)

    # ------------------------------------------------------------------
    # 7) Build metadata (compatible with sr_baseline DMA indexing)
    # ------------------------------------------------------------------
    meta: Dict[str, Any] = {
        "source": "experimental_hysteresis",
        "phi_kind": "unknown",
        "phi_params": {},
        "E_inf": E_inf,
        "E1": E1,
        "cycles": cycles,
        "ppc": ppc,
        "num_amplitudes": len(unique_amps),
        "num_frequencies": len(unique_freqs),
        "amplitudes": amplitudes,              # actual per-sample (digitised)
        "nominal_amplitudes": nominal_amps,    # nominal per-sample (from filename)
        "per_sample_freqs_hz": per_sample_freqs,
        "sinusoid": {
            "freqs_hz": [float(f) for f in unique_freqs],
            "amps": [float(a) for a in unique_amps],  # nominal unique
            "offset": 0.0,
        },
        "csv_files": [str(d["path"].name) for d in raw],
    }

    return {
        "time_list": time_list,
        "strain_list": strain_list,
        "stress_meas_list": stress_meas_list,
        "stress_true_list": stress_meas_list,
        "z_true_list": z_true_list,
        "meta": meta,
    }


# ── Plotting utilities ──────────────────────────────────────────────────
def plot_experimental_loops(
    csv_paths: List[Path],
    out_dir: Path,
    freqs_hz_per_file: Optional[List[float]] = None,
    units: str = "Pa",
    ppc: int = 128,
    cycles: int = 1,
) -> None:
    """Plot raw and interpolated hysteresis loops before any fitting.

    For each CSV two subplots are created:
      (a) raw digitised loop (strain vs stress) in the (ε, σ) plane;
      (b) the interpolated sinusoidal time-series ε(t), σ(t).

    An additional summary figure overlays all loops on a single axis.

    Parameters
    ----------
    csv_paths : list of Path
    out_dir : directory where PNGs are saved
    freqs_hz_per_file : per-file frequencies (parsed from names if None)
    units : ``"Pa"`` or ``"MPa"``
    ppc, cycles : passed to :func:`hysteresis_loop_to_timeseries`
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # resolve frequencies
    if freqs_hz_per_file is None:
        freqs_hz_per_file = []
        for p in csv_paths:
            try:
                _, fq = parse_filename_conditions(p)
                freqs_hz_per_file.append(fq)
            except ValueError:
                freqs_hz_per_file.append(1.0)

    stress_unit = "MPa"  # loader always converts to MPa

    # ---- per-file plots ------------------------------------------------
    for csv_path, fq in zip(csv_paths, freqs_hz_per_file):
        strain_loop, stress_loop = load_hysteresis_csv(csv_path, units=units)
        amp_pct = float(np.max(np.abs(strain_loop))) * 100.0
        tag = f"{amp_pct:.2f}pct_{fq:.0f}Hz"

        t, eps_sin, sig_interp = hysteresis_loop_to_timeseries(
            strain_loop, stress_loop, freq_hz=fq, ppc=ppc, cycles=cycles,
        )

        fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

        # (a) raw loop + interpolated overlay
        ax = axes[0]
        ax.plot(eps_sin * 100, sig_interp, "-", lw=1.5, color="tab:orange",
                label="interpolated", zorder=3)
        ax.plot(strain_loop * 100, stress_loop, "o", ms=3, color="tab:blue",
                alpha=0.7, label="digitised", zorder=2)
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel(f"Stress ({stress_unit})")
        ax.set_title(f"Loop – {amp_pct:.2f}%, {fq:.0f} Hz")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # (b) interpolated loop on uniform sinusoidal grid
        ax = axes[1]
        ax.plot(eps_sin * 100, sig_interp, "-", lw=1.5, color="tab:orange",
                label="interpolated (uniform grid)")
        ax.plot(strain_loop * 100, stress_loop, "o", ms=2, alpha=0.4,
                color="tab:blue", label="digitised")
        ax.set_xlabel("Strain (%)")
        ax.set_ylabel(f"Stress ({stress_unit})")
        ax.set_title("Interpolated on sinusoidal grid")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # (c) time-series
        ax = axes[2]
        ax2 = ax.twinx()
        ax.plot(t, eps_sin * 100, "b-", lw=1.0, label="ε(t)")
        ax2.plot(t, sig_interp, "r-", lw=1.0, label="σ(t)")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Strain (%)", color="b")
        ax2.set_ylabel(f"Stress ({stress_unit})", color="r")
        ax.set_title("Time-series")
        ax.grid(True, alpha=0.3)

        fig.suptitle(f"Experimental loop: {csv_path.name}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"exp_loop_{tag}.png", dpi=150)
        plt.close(fig)

    # ---- summary overlay -----------------------------------------------
    fig, axes_sum = plt.subplots(1, 2, figsize=(14, 6))

    for csv_path, fq in zip(csv_paths, freqs_hz_per_file):
        strain_loop, stress_loop = load_hysteresis_csv(csv_path, units=units)
        amp_pct = float(np.max(np.abs(strain_loop))) * 100.0
        t_s, eps_s, sig_s = hysteresis_loop_to_timeseries(
            strain_loop, stress_loop, freq_hz=fq, ppc=ppc, cycles=cycles,
        )
        lbl = f"{amp_pct:.2f}% · {fq:.0f} Hz"

        # left: raw digitised
        axes_sum[0].plot(strain_loop * 100, stress_loop, "o-", ms=2, lw=0.8, label=lbl)

        # right: interpolated on uniform sinusoidal grid
        axes_sum[1].plot(eps_s * 100, sig_s, "-", lw=1.2, label=lbl)

    for _ax, _title in zip(axes_sum,
                            ["Raw digitised loops", "Interpolated (sinusoidal grid)"]):
        _ax.set_xlabel("Strain (%)")
        _ax.set_ylabel(f"Stress ({stress_unit})")
        _ax.set_title(_title)
        _ax.legend(fontsize=7)
        _ax.grid(True, alpha=0.3)

    fig.suptitle("All experimental hysteresis loops", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "exp_loops_summary.png", dpi=150)
    plt.close(fig)
