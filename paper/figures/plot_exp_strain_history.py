#!/usr/bin/env python3
"""
Generate a representative-strain-history figure for the experimental section.
Shows: (left) the prescribed sinusoidal strain γ(t) for one acquisition,
(right) the corresponding shear stress–strain hysteresis loop.

Default acquisition: A0.2_F0.50_C10.txt (γ_0 ≈ 0.04, f = 0.5 Hz, 10 cycles).
"""

from __future__ import annotations
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
DATA = _paths.EXPERIMENTAL                                      # data/experimental_sin
OUT  = _paths.PDF
OUT.mkdir(parents=True, exist_ok=True)

GAUGE_LENGTH_MM    = 4.0
CROSS_SECTION_MM2  = 800.0
HEADER_LINES       = 11

# ── Publication RC ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":     "white",
    "figure.dpi":           300,
    "axes.linewidth":       1.0,
    "axes.labelsize":       18,
    "axes.titlesize":       18,
    "xtick.labelsize":      14,
    "ytick.labelsize":      14,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "legend.fontsize":      14,
    "axes.prop_cycle":      matplotlib.cycler("color",
                            ['#4878D0','#EE854A','#6ACC64','#D65F5F','#956CB4']),
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.08,
    "text.usetex":          False,
    "font.family":          "serif",
    "mathtext.fontset":     "cm",
})

# ── Load one representative acquisition ─────────────────────────────────────
FILE   = DATA / "A0.2_F0.50_C10.txt"
data   = np.loadtxt(FILE, skiprows=HEADER_LINES)
t      = data[:, 0]                                              # s
spost  = data[:, 2]                                              # mm
force  = data[:, 3]                                              # N
gamma  = spost / GAUGE_LENGTH_MM                                 # dimensionless
tau    = force / CROSS_SECTION_MM2                               # MPa

# Use the full acquisition (all cycles, including ramp-up).
t_plot, gamma_plot, tau_plot = t, gamma, tau

# ── Figure: stacked γ(t) and τ(t) ───────────────────────────────────────────
fig, (axT, axB) = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True)

axT.plot(t_plot, gamma_plot, color='#4878D0', lw=1.2)
axT.set_ylabel(r"Shear strain $\gamma$")
axT.grid(True, alpha=0.3)

axB.plot(t_plot, tau_plot, color='#D65F5F', lw=1.2)
axB.set_xlabel(r"Time $t$ [s]")
axB.set_ylabel(r"Shear stress $\tau$ [MPa]")
axB.grid(True, alpha=0.3)

fig.suptitle(rf"Representative acquisition: $\gamma_0 \approx 0.04$,  $f = 0.5\,$Hz",
             fontsize=16, y=0.995)
fig.tight_layout()
out = OUT / "exp_strain_history.pdf"
fig.savefig(out)
print(f"Saved: {out}")
