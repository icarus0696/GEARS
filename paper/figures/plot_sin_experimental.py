#!/usr/bin/env python3
"""Figures 12-13: experimental validation (Section 5).

Generates:
  1. Hysteresis loops (3 x 3): rows = amplitudes, cols = frequencies.
     Each panel: experimental tau-gamma loop, the linear Zener baseline and the
     identified potential.
  2. DMA moduli (G', G'') vs frequency, one curve per amplitude.

The models are those of Table 13, both fitted with the final step of the
method (paper/results/rebuttal_polish_20261006 for the Zener,
paper/results/rebuttal_polish_prescreen_20261009_141742 for the potential):
    Zener   phi*(A) = 3.9812 A^2, G_inf = 2.635 MPa, G_1 = 1.137 MPa, nRMSE 0.1064
    GP      phi*(A) = log(cosh(13.998 A))^2.1805 (run F, trial 1),
            G_inf = 2.558 MPa, G_1 = 1.346 MPa, nRMSE 0.0740
The SLS relaxation time is tau = eta / G_1. The data are read from
data/experimental_sin.

Usage (from the repository root)
--------------------------------
    python paper/figures/plot_sin_experimental.py
    python paper/figures/plot_sin_experimental.py --no-latex --fmt png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np

# Local imports: data loader
ROOT = Path(__file__).resolve().parents[2]   # repository root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
from gears.data.experimental_sin_loader import load_sin_file, extract_last_cycle

parser = argparse.ArgumentParser()
parser.add_argument("--latex", action="store_true", default=True)
parser.add_argument("--no-latex", dest="latex", action="store_false")
parser.add_argument("--dpi", type=int, default=300)
parser.add_argument("--fmt", default="pdf", choices=["png", "pdf", "svg", "eps"])
parser.add_argument("--data-dir", default=str(_paths.EXPERIMENTAL))
args = parser.parse_args()

OUTDIR = _paths.PDF
OUTDIR.mkdir(parents=True, exist_ok=True)

# ─── Matplotlib RC (consistent with other paper figures) ────────────────
_RC = {
    "figure.facecolor":   "white",
    "figure.dpi":         args.dpi,
    "axes.linewidth":     1.0,
    "axes.labelsize":     16,
    "axes.titlesize":     15,
    "axes.titleweight":   "normal",
    "axes.grid":          False,
    "xtick.labelsize":    12,
    "ytick.labelsize":    12,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "legend.fontsize":    12,
    "legend.framealpha":  0.95,
    "legend.edgecolor":   "0.6",
    "savefig.dpi":        args.dpi,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.08,
}
if args.latex:
    _RC.update({"text.usetex": True, "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
                "text.latex.preamble": r"\usepackage{amsmath}"})
else:
    _RC.update({"font.family": "DejaVu Serif"})
plt.rcParams.update(_RC)

# ─── Zener / SLS parameters (fitted with the final step, revision) ──────
ZENER_G_INF = 2.6349
ZENER_G_1   = 1.1374
ZENER_K     = 3.9812                   # phi* = k A^2
ZENER_ETA   = 1.0 / (2 * ZENER_K)       # 0.126 MPa s
ZENER_TAU   = ZENER_ETA / ZENER_G_1     # 0.110 s

# ─── GP-discovered (revision: run F, trial 1, after the final step) ─────
#     phi*(A) = log(cosh(b A))^q
# Jointly identified elastic moduli:
GP_G_INF = 2.5579
GP_G_1   = 1.3458
GP_B     = 13.998     # inner scale b
GP_Q     = 2.1805     # outer exponent q


def gp_dphi_dA(A: np.ndarray) -> np.ndarray:
    """Flow rule dphi*/dA = q (log cosh bA)^(q-1) b tanh(bA)."""
    x = GP_B * A
    return GP_Q * np.log(np.cosh(x)) ** (GP_Q - 1) * GP_B * np.tanh(x)


def gp_rollout(time: np.ndarray, gamma: np.ndarray,
               warmup_cycles: int = 20) -> np.ndarray:
    """Integrate the GP-discovered dynamics on the given gamma history.

    Internal-variable evolution:   dz/dt = dphi*/dA, with A = G_1*(gamma - z).
    Stress:                        tau   = G_inf*gamma + A = G_inf*gamma + G_1*(gamma - z).
    Explicit Euler is sufficient here: the timestep dt=0.01 s is well below the
    fastest GP-induced time scale and 20 cycles of warmup are run to reach the
    periodic regime (analogous to ``zener_rollout``).
    """
    n = len(time)
    z = 0.0
    for _ in range(warmup_cycles - 1):
        for i in range(n):
            dt = (time[i] - time[i-1]) if i > 0 else (time[1] - time[0])
            A = GP_G_1 * (gamma[i] - z)
            z = z + dt * gp_dphi_dA(A)
    z_arr = np.empty(n)
    for i in range(n):
        dt = (time[i] - time[i-1]) if i > 0 else (time[1] - time[0])
        A = GP_G_1 * (gamma[i] - z)
        z = z + dt * gp_dphi_dA(A)
        z_arr[i] = z
    A_arr = GP_G_1 * (gamma - z_arr)
    return GP_G_INF * gamma + A_arr


def zener_rollout(time: np.ndarray, gamma: np.ndarray,
                  warmup_cycles: int = 20) -> np.ndarray:
    """Integrate SLS dynamics for the given (closed) cycle, returning the
    steady-state tau_pred over the same time window.

    The experimental loop is already in steady state; the SLS, however, would
    show a transient if integrated from rest. We repeat the input cycle
    ``warmup_cycles`` times to reach the periodic regime, then keep only the
    last cycle as the prediction.

    Internal variable z: dot z = (G_1 / eta) * (gamma - z).
    Stress:  tau = G_inf * gamma + G_1 * (gamma - z).
    """
    n = len(time)
    dt_cycle = time[-1] - time[0] + (time[1] - time[0])
    inv_tau = ZENER_G_1 / ZENER_ETA      # = 1/tau_SLS
    z = 0.0
    # warmup_cycles - 1 full repetitions of the cycle, then the final cycle
    # that we actually return.
    for _ in range(warmup_cycles - 1):
        for i in range(n):
            dt = (time[i] - time[i-1]) if i > 0 else (time[1] - time[0])
            z = (z + dt * inv_tau * gamma[i]) / (1 + dt * inv_tau)
    # Final cycle: record stress at every step.
    z_arr = np.empty(n)
    for i in range(n):
        dt = (time[i] - time[i-1]) if i > 0 else (time[1] - time[0])
        z = (z + dt * inv_tau * gamma[i]) / (1 + dt * inv_tau)
        z_arr[i] = z
    return ZENER_G_INF * gamma + ZENER_G_1 * (gamma - z_arr)


# ─── Load and prepare data ──────────────────────────────────────────────
AMPS  = [0.1, 0.2, 0.4]                # nominal labels (gamma_0 ~ 0.02, 0.04, 0.08)
FREQS = [0.10, 0.50, 1.00]
data_dir = Path(args.data_dir)


def load_one(amp_label: float, freq_hz: float):
    p = data_dir / f"A{amp_label:.1f}_F{freq_hz:.2f}_C10.txt"
    t_raw, g_raw, tau_raw = load_sin_file(p)
    t, g, tau = extract_last_cycle(t_raw, g_raw, tau_raw, freq_hz)
    # Shift time to start at 0 for the cycle, used only for ODE integration
    t = t - t[0]
    return t, g, tau


# ─── Figure 1: full 4x5 hysteresis grid ─────────────────────────────────
def plot_full_grid():
    nrow, ncol = len(AMPS), len(FREQS)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4*ncol, 2.4*nrow),
                             sharex=False, sharey=False, squeeze=False)
    for i, amp in enumerate(AMPS):
        for j, f in enumerate(FREQS):
            t, g, tau = load_one(amp, f)
            tau_zen = zener_rollout(t, g)
            tau_gp  = gp_rollout(t, g)
            ax = axes[i][j]
            ax.plot(g, tau, "-", color="0.2", lw=1.6, label="Experiment", zorder=3)
            ax.plot(g, tau_zen, "--", color="#c0392b", lw=1.4,
                    label="Zener", zorder=4)
            ax.plot(g, tau_gp, "-.", color="#27ae60", lw=1.6,
                    label="GP-discovered", zorder=5)
            ax.axhline(0, color="0.7", lw=0.4); ax.axvline(0, color="0.7", lw=0.4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            for ax_ in (ax.xaxis, ax.yaxis):
                fmt = ScalarFormatter(useMathText=True); fmt.set_powerlimits((-2, 2))
                ax_.set_major_formatter(fmt); ax_.get_offset_text().set_fontsize(10)
            if i == 0:
                ax.set_title(rf"$f={f:g}\,$Hz")
            if i == nrow - 1:
                ax.set_xlabel(r"Strain $\gamma$")
            if j == 0:
                ax.set_ylabel(r"Stress $\tau$ [MPa]")
        # Row label: amplitude (left side, rotated)
        axes[i][0].annotate(rf"$\gamma_0 \approx {0.02*int(AMPS[i]*10):.2f}$",
                            xy=(0, 0.5), xycoords="axes fraction",
                            xytext=(-65, 0), textcoords="offset points",
                            fontsize=12, va="center", rotation=90)
    # Single legend at top
    handles, labels = axes[0][-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.04), frameon=True)
    fig.tight_layout(w_pad=1.5, h_pad=1.5, rect=[0.04, 0, 1, 0.94])
    out = OUTDIR / f"hysteresis_grid_sin_experimental.{args.fmt}"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


# ─── Figure 2: DMA moduli G' and G'' vs frequency, by amplitude ─────────
def compute_dma(t, g, tau):
    """First-harmonic G' and G'' via sin/cos projection on one cycle."""
    T = t[-1] - t[0]
    om = 2 * np.pi / T
    ph = om * (t - t[0])
    gs = 2 * (getattr(np, "trapezoid", None) or np.trapz)(g * np.sin(ph), t) / T
    gc = 2 * (getattr(np, "trapezoid", None) or np.trapz)(g * np.cos(ph), t) / T
    ts = 2 * (getattr(np, "trapezoid", None) or np.trapz)(tau * np.sin(ph), t) / T
    tc = 2 * (getattr(np, "trapezoid", None) or np.trapz)(tau * np.cos(ph), t) / T
    g_pk = np.hypot(gs, gc); g_ph = np.arctan2(gc, gs)
    t_pk = np.hypot(ts, tc); t_ph = np.arctan2(tc, ts)
    delta = t_ph - g_ph
    return (t_pk / g_pk) * np.cos(delta), (t_pk / g_pk) * np.sin(delta)


def plot_dma():
    om = np.array([2*np.pi*f for f in FREQS])
    # Zener analytical moduli on a dense grid for the model curve
    om_d = np.logspace(np.log10(om.min())-0.2, np.log10(om.max())+0.2, 200)
    GpZ = ZENER_G_INF + ZENER_G_1 * (om_d*ZENER_TAU)**2 / (1 + (om_d*ZENER_TAU)**2)
    GppZ = ZENER_G_1 * (om_d*ZENER_TAU) / (1 + (om_d*ZENER_TAU)**2)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), squeeze=False)
    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(AMPS)))
    # Storage for GP moduli: amplitude-dependent (the model is non-linear),
    # so we rollout GP on a sine input gamma(t)=gam0 sin(omega t) and project.
    for amp, color in zip(AMPS, cmap):
        Gps_exp, Gpps_exp = [], []
        Gps_gp,  Gpps_gp  = [], []
        gam0_actual = None
        for f in FREQS:
            t, g, tau = load_one(amp, f)
            Gp_e, Gpp_e = compute_dma(t, g, tau)
            Gps_exp.append(Gp_e); Gpps_exp.append(Gpp_e)
            # Use the experimental actual amplitude and a synthetic sine
            if gam0_actual is None:
                gam0_actual = float(np.max(np.abs(g)))
            t_s = np.arange(0, 1.0/f, 1.0/(f*128))
            g_s = gam0_actual * np.sin(2*np.pi*f*t_s)
            tau_gp = gp_rollout(t_s, g_s, warmup_cycles=20)
            Gp_g, Gpp_g = compute_dma(t_s, g_s, tau_gp)
            Gps_gp.append(Gp_g); Gpps_gp.append(Gpp_g)
        axes[0][0].plot(FREQS, Gps_exp, "o", color=color, ms=6,
                        label=rf"Exp $\gamma_0\!\approx\!{gam0_actual:.2f}$")
        axes[0][0].plot(FREQS, Gps_gp, "-", color=color, lw=1.4)
        axes[0][1].plot(FREQS, Gpps_exp, "o", color=color, ms=6,
                        label=rf"Exp $\gamma_0\!\approx\!{gam0_actual:.2f}$")
        axes[0][1].plot(FREQS, Gpps_gp, "-", color=color, lw=1.4)
    # Zener overlay (analytical, amplitude-independent)
    axes[0][0].plot(om_d/(2*np.pi), GpZ, "--", color="0.35", lw=1.2,
                    label="Zener")
    axes[0][1].plot(om_d/(2*np.pi), GppZ, "--", color="0.35", lw=1.2,
                    label="Zener")
    # Add a single legend entry for the GP solid line
    axes[0][0].plot([], [], "-", color="0.35", lw=1.4, label="GP-discovered")
    axes[0][1].plot([], [], "-", color="0.35", lw=1.4, label="GP-discovered")
    for k, lbl in zip([0, 1], [r"Storage modulus $G'$ [MPa]",
                               r"Loss modulus $G''$ [MPa]"]):
        ax = axes[0][k]
        ax.set_xscale("log")
        ax.set_xlabel(r"Frequency $f$ [Hz]")
        ax.set_ylabel(lbl)
        ax.grid(True, alpha=0.25)
        if k == 1:   # headroom so the legend does not cover the gamma_0 ~ 0.02 curve (revision)
            lo, hi = ax.get_ylim(); ax.set_ylim(lo, hi + 0.25 * (hi - lo))
        ax.legend(loc="best", fontsize=10, ncol=2)
    fig.tight_layout(w_pad=2.5)
    out = OUTDIR / f"dma_moduli_sin_experimental.{args.fmt}"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == "__main__":
    plot_full_grid()
    plot_dma()
