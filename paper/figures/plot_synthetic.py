#!/usr/bin/env python3
"""Figures 3-8: synthetic benchmarks E1 (quadratic) and E2 (abs_power).

Generates, per benchmark:
  1. Hysteresis grid (2x3): noise-free vs high-noise, 3 (amp, freq) combos
  2. Heatmaps (1x2): mean DMA relative error e_{G'} and e_{G''} across noise grid
  3. DMA moduli (2x2): G', G'' of the data and of the identified potential

The data are read from paper/figures/data/<benchmark>/, written by
paper/figures/export_data.sh from the final steps of E1 and E2 (trial 1,
noise-free and sigma_m = 0.010, sigma_OU = 0.005). The heatmap table is built
from paper/results if absent.

Usage (from the repository root)
--------------------------------
    python paper/figures/plot_synthetic.py                         # all figures, quadratic
    python paper/figures/plot_synthetic.py --benchmark abs_power
    python paper/figures/plot_synthetic.py --only heatmap
    python paper/figures/plot_synthetic.py --no-latex --fmt png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np
import pandas as pd

# ======================================================================
# 0.  CLI
# ======================================================================
parser = argparse.ArgumentParser(
    description="Paper-quality figures for synthetic benchmarks.",
)
parser.add_argument("--benchmark", type=str, default="quadratic",
                    choices=["quadratic", "abs_power"])
parser.add_argument("--latex", action="store_true", default=True)
parser.add_argument("--no-latex", dest="latex", action="store_false")
parser.add_argument("--dpi", type=int, default=300)
parser.add_argument("--fmt", type=str, default="pdf",
                    choices=["png", "pdf", "svg", "eps"])
parser.add_argument("--cols", type=str, default=None,
                    help="Hysteresis columns as 'amp:freq,...'  e.g. '0.01:1.0,0.03:10.0,0.05:50.0'.")
parser.add_argument("--only", type=str, default=None,
                    choices=["hysteresis", "heatmap", "dma_moduli"],
                    help="Generate only one figure type.")
args = parser.parse_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: E402
# Data exported from the final steps of E1 and E2 (export_data.sh), as for the
# revised manuscript.
DATADIR = _paths.DATA / args.benchmark
OUTDIR = _paths.PDF
OUTDIR.mkdir(parents=True, exist_ok=True)

# ======================================================================
# 1.  MATPLOTLIB RC — publication style
# ======================================================================
_BASE_RC = {
    "figure.facecolor":     "white",
    "figure.dpi":           args.dpi,
    "axes.linewidth":       1.0,
    "axes.labelsize":       22,
    "axes.titlesize":       22,
    "axes.titleweight":     "normal",
    "axes.grid":            False,
    "grid.alpha":           0.25,
    "grid.linewidth":       0.5,
    "xtick.labelsize":      18,
    "ytick.labelsize":      18,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "xtick.minor.width":    0.5,
    "ytick.minor.width":    0.5,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "legend.fontsize":      18,
    "axes.prop_cycle":      __import__("matplotlib").cycler("color", ['#4878D0','#EE854A','#6ACC64','#D65F5F','#956CB4','#8C613C','#DC7EC0','#797979','#D5BB67','#82C6E2']),
    "legend.framealpha":    0.95,
    "legend.edgecolor":     "0.6",
    "savefig.dpi":          args.dpi,
    "savefig.bbox":         "tight",
    "savefig.pad_inches":   0.08,
}
if args.latex:
    _BASE_RC.update({
        "text.usetex":          True,
        "font.family":          "serif",
        "font.serif":           ["Computer Modern Roman"],
        "text.latex.preamble":  r"\usepackage{amsmath}\usepackage{siunitx}",
    })
else:
    _BASE_RC.update({
        "text.usetex":          False,
        "font.family":          "serif",
        "mathtext.fontset":     "cm",
    })
plt.rcParams.update(_BASE_RC)

# ======================================================================
# 2.  COLOUR PALETTE
# ======================================================================
C = dict(
    target  = "#2980B9",
    pred    = "#C0392B",
)

BENCH_LABEL = {
    "quadratic": r"Newtonian viscosity (N)",
    "abs_power": r"Abs-power (P)",
}


# ######################################################################
#  FIGURE 1 — HYSTERESIS GRID (2×3)
# ######################################################################

def plot_hysteresis(benchmark: str, col_pairs: List[Tuple[float, float]]) -> None:
    NOISE_TAGS = ["noisefree", "highnoise"]
    NOISE_LABELS = [
        r"Noise-free ($\sigma_m=0,\;\sigma_{\mathrm{OU}}=0$)",
        r"High noise ($\sigma_m=0.01,\;\sigma_{\mathrm{OU}}=0.005$)",
    ]

    for tag in NOISE_TAGS:
        tag_dir = DATADIR / tag
        if not tag_dir.is_dir():
            sys.exit(
                f"Directory not found: {tag_dir}\n"
                f"Run replot_from_results.py --export-data first."
            )

    N_ROWS = len(NOISE_TAGS)
    N_COLS = len(col_pairs)

    # Enable grid for hysteresis plots
    with plt.rc_context({"axes.grid": True, "axes.grid.which": "both"}):
        fig, axes = plt.subplots(
            N_ROWS, N_COLS,
            figsize=(5.5 * N_COLS, 4.5 * N_ROWS),
            squeeze=False,
        )

        for row, tag in enumerate(NOISE_TAGS):
            for col, (amp, freq) in enumerate(col_pairs):
                ax = axes[row][col]
                npz_path = DATADIR / tag / f"hysteresis_A{amp}_f{freq}Hz.npz"
                if not npz_path.exists():
                    sys.exit(f"Missing: {npz_path}")
                d = np.load(npz_path)

                ax.plot(d["strain"], d["stress_target"], "-",
                        color=C["target"], lw=1.6, label="Target", zorder=3)
                ax.plot(d["strain"], d["stress_pred"], "--",
                        color=C["pred"], lw=1.8, label="GP-discovered", zorder=4)

                ax.set_xlabel(r"Strain $\gamma$")
                if col == 0:
                    ax.set_ylabel(r"Stress $\tau$")

                ax.set_title(rf"$\mathcal{{A}}={amp},\; f={freq:g}\,$Hz")

                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
                for axis in [ax.xaxis, ax.yaxis]:
                    fmt = ScalarFormatter(useMathText=True)
                    fmt.set_powerlimits((-2, 2))
                    axis.set_major_formatter(fmt)
                    axis.get_offset_text().set_fontsize(16)

                if row == 0 and col == N_COLS - 1:
                    ax.legend(loc="best", fontsize=18)

            # Move the rotated row label further left so it does NOT collide
            # with the per-axis y-label ("Stress σ") on the leftmost column.
            # The previous offset of -65 pt was tight in benchmarks whose
            # stress range needs 4-digit ticks (e.g. abs_power high-amplitude).
            axes[row][0].annotate(
                NOISE_LABELS[row],
                xy=(0, 0.5), xycoords="axes fraction",
                xytext=(-95, 0), textcoords="offset points",
                fontsize=20, va="center", rotation=90,
            )

        # Reserve extra left margin for the rotated row labels so they have
        # room without clipping on tight publication layouts.
        fig.tight_layout(w_pad=4.0, h_pad=4.0, rect=[0.05, 0, 1, 1])
        out_path = OUTDIR / f"hysteresis_grid_{benchmark}.{args.fmt}"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Saved: {out_path}")


# ######################################################################
#  FIGURE 2 — HEATMAPS e_{G'} and e_{G''} (1×2, shared colour scale)
# ######################################################################

def _generate_heatmap_csv(csv_path: Path, benchmark: str) -> None:
    """Build heatmap CSV by aggregating all trial JSONs for *benchmark*."""
    import csv as csv_mod, json, glob

    ts_map = {"quadratic": "E1regen_polish_20261008_081118", "abs_power": "E2regen_polish_20261008_081118"}
    ts = ts_map.get(benchmark)
    if ts is None:
        sys.exit(f"No known timestamp for benchmark '{benchmark}'")
    pattern = str(_paths.RESULTS / f"montecarlo_{benchmark}_{ts}/results_json/*.json")
    jsons = sorted(glob.glob(pattern))
    if not jsons:
        sys.exit(
            f"No JSON files found at:\n  {pattern}\n"
            f"Run the Monte Carlo benchmark first (see README step 1)."
        )

    rows: dict = {}
    for fpath in jsons:
        d = json.load(open(fpath))
        tc, res = d["train_config"], d["results"]
        key = (tc["meas_stress_std"], tc["ou_sigma"])
        rows.setdefault(key, []).append(
            (res["dma_Gp_rel_err"], res["dma_Gpp_rel_err"])
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv_mod.writer(fh)
        w.writerow(["meas_noise", "ou_sigma", "Gp_mean", "Gp_std",
                     "Gpp_mean", "Gpp_std", "n_trials"])
        for (m, o), vals in sorted(rows.items()):
            gp = np.array([v[0] for v in vals])
            gpp = np.array([v[1] for v in vals])
            w.writerow([m, o, gp.mean(), gp.std(), gpp.mean(), gpp.std(), len(vals)])
    print(f"Generated: {csv_path}  ({len(jsons)} JSONs, {len(rows)} noise configs)")


def plot_heatmaps(benchmark: str) -> None:
    csv_path = DATADIR / "heatmap_data.csv"
    if not csv_path.exists():
        print(f"heatmap_data.csv not found — generating from result JSONs...")
        _generate_heatmap_csv(csv_path, benchmark)

    df = pd.read_csv(csv_path)
    meas_vals = sorted(df["meas_noise"].unique())
    ou_vals = sorted(df["ou_sigma"].unique())
    n_m, n_o = len(meas_vals), len(ou_vals)

    # Build 2D matrices
    Gp_heat = np.full((n_m, n_o), np.nan)
    Gpp_heat = np.full((n_m, n_o), np.nan)
    for i, m in enumerate(meas_vals):
        for j, o in enumerate(ou_vals):
            row = df[(df["meas_noise"] == m) & (df["ou_sigma"] == o)]
            if len(row):
                Gp_heat[i, j] = row["Gp_mean"].values[0]
                Gpp_heat[i, j] = row["Gpp_mean"].values[0]

    # Shared colour scale
    vmin = 0.0
    vmax = max(np.nanmax(Gp_heat), np.nanmax(Gpp_heat))
    # Round up to nice number
    vmax = float(np.ceil(vmax * 20) / 20)  # round to nearest 0.05

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0))

    ou_labels = [f"${o:g}$" for o in ou_vals]
    meas_labels = [f"${m:g}$" for m in meas_vals]

    for ax, heat, title_metric in [
        (ax1, Gp_heat, r"$e_{G'}$"),
        (ax2, Gpp_heat, r"$e_{G''}$"),
    ]:
        im = ax.imshow(heat, origin="lower", aspect="auto",
                       cmap="YlOrRd", vmin=vmin, vmax=vmax)

        # Tick labels
        ax.set_xticks(range(n_o))
        ax.set_xticklabels(ou_labels)
        ax.set_yticks(range(n_m))
        ax.set_yticklabels(meas_labels)

        ax.set_xlabel(r"Process noise $\sigma_{\mathrm{OU}}$")
        ax.set_ylabel(r"Measurement noise $\sigma_m$")
        ax.set_title(title_metric)

        # Annotate cells with values
        for i in range(n_m):
            for j in range(n_o):
                val = heat[i, j]
                if np.isfinite(val):
                    text_color = "white" if val > 0.6 * vmax else "black"
                    ax.text(j, i, f"{val:.3f}",
                            ha="center", va="center",
                            fontsize=16,
                            color=text_color)

    # Single shared colorbar
    fig.subplots_adjust(right=0.88, left=0.08, bottom=0.16, wspace=0.35)
    cbar_ax = fig.add_axes([0.90, 0.15, 0.025, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label(r"Mean relative error", fontsize=20)
    cbar.ax.tick_params(labelsize=12)

    out_path = OUTDIR / f"heatmap_dma_errors_{benchmark}.{args.fmt}"
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ######################################################################
#  FIGURE 3 — DMA MODULI COMPARISON (2×2: G'/G'' vs amp/freq)
# ######################################################################

def plot_dma_moduli(benchmark: str) -> None:
    csv_path = DATADIR / "dma_moduli_noisefree.csv"
    if not csv_path.exists():
        sys.exit(
            f"Missing: {csv_path}\n"
            f"Run: paper/figures/export_data.sh"
        )

    df = pd.read_csv(csv_path)
    freqs = df["freq_hz"].values
    amps = df["amplitude"].values
    unique_freqs = np.unique(freqs)
    unique_amps = np.unique(amps)

    # Colour maps for curves
    cmap_freq = plt.cm.viridis(np.linspace(0.15, 0.85, len(unique_freqs)))
    cmap_amp = plt.cm.magma(np.linspace(0.15, 0.85, len(unique_amps)))

    with plt.rc_context({"axes.grid": True, "axes.grid.which": "both"}):
        fig, axes = plt.subplots(2, 2, figsize=(15, 11))
        (ax_gp_amp, ax_gpp_amp), (ax_gp_freq, ax_gpp_freq) = axes

        # ── Top row: vs Amplitude (curves by frequency) ──
        for k, f in enumerate(unique_freqs):
            mask = freqs == f
            a_sorted = np.argsort(amps[mask])
            a_vals = amps[mask][a_sorted]
            # G'
            ax_gp_amp.plot(a_vals, df["Gp_true"].values[mask][a_sorted],
                           "o-", color=cmap_freq[k], lw=1.8, ms=7, mfc="white", mew=1.8,
                           label=rf"$f={f:g}$ Hz" if k == 0 or True else None, zorder=5)
            ax_gp_amp.plot(a_vals, df["Gp_pred"].values[mask][a_sorted],
                           "s--", color=cmap_freq[k], lw=1.8, ms=6, alpha=0.8, zorder=4)
            # G''
            ax_gpp_amp.plot(a_vals, df["Gpp_true"].values[mask][a_sorted],
                            "o-", color=cmap_freq[k], lw=1.8, ms=7, mfc="white", mew=1.8, zorder=5)
            ax_gpp_amp.plot(a_vals, df["Gpp_pred"].values[mask][a_sorted],
                            "s--", color=cmap_freq[k], lw=1.8, ms=6, alpha=0.8, zorder=4)

        ax_gp_amp.set_xlabel(r"Amplitude $\mathcal{A}$")
        ax_gp_amp.set_ylabel(r"Storage modulus $G'$")
        # ax_gp_amp.set_title(r"$G'$ vs Amplitude")  # redundant with axis labels
        ax_gp_amp.legend(fontsize=16, title=r"\textbf{Frequency}" if args.latex else "Frequency",
                         title_fontsize=16)

        ax_gpp_amp.set_xlabel(r"Amplitude $\mathcal{A}$")
        ax_gpp_amp.set_ylabel(r"Loss modulus $G''$")
        # ax_gpp_amp.set_title(r"$G''$ vs Amplitude")  # redundant with axis labels

        # ── Bottom row: vs Frequency (curves by amplitude), LOG scale ──
        for k, A in enumerate(unique_amps):
            mask = amps == A
            f_sorted = np.argsort(freqs[mask])
            f_vals = freqs[mask][f_sorted]
            # G'
            ax_gp_freq.plot(f_vals, df["Gp_true"].values[mask][f_sorted],
                            "o-", color=cmap_amp[k], lw=1.8, ms=7, mfc="white", mew=1.8,
                            label=rf"$\mathcal{{A}}={A}$", zorder=5)
            ax_gp_freq.plot(f_vals, df["Gp_pred"].values[mask][f_sorted],
                            "s--", color=cmap_amp[k], lw=1.8, ms=6, alpha=0.8, zorder=4)
            # G''
            ax_gpp_freq.plot(f_vals, df["Gpp_true"].values[mask][f_sorted],
                             "o-", color=cmap_amp[k], lw=1.8, ms=7, mfc="white", mew=1.8, zorder=5)
            ax_gpp_freq.plot(f_vals, df["Gpp_pred"].values[mask][f_sorted],
                             "s--", color=cmap_amp[k], lw=1.8, ms=6, alpha=0.8, zorder=4)

        ax_gp_freq.set_xscale("log")
        ax_gp_freq.set_xlabel(r"Frequency $f$ [Hz]")
        ax_gp_freq.set_ylabel(r"Storage modulus $G'$")
        # ax_gp_freq.set_title(r"$G'$ vs Frequency")  # redundant with axis labels
        ax_gp_freq.legend(fontsize=16, title=r"\textbf{Amplitude}" if args.latex else "Amplitude",
                          title_fontsize=16)

        ax_gpp_freq.set_xscale("log")
        ax_gpp_freq.set_xlabel(r"Frequency $f$ [Hz]")
        ax_gpp_freq.set_ylabel(r"Loss modulus $G''$")
        # ax_gpp_freq.set_title(r"$G''$ vs Frequency")  # redundant with axis labels

        # Legend note: solid ○ = ground truth, dashed □ = predicted
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color="gray", marker="o", lw=1.5, ms=7,
                   mfc="white", mew=1.8, label="Ground truth"),
            Line2D([0], [0], color="gray", marker="s", lw=1.5, ms=6,
                   linestyle="--", alpha=0.8, label="GP-discovered"),
        ]
        fig.legend(handles=legend_elements, loc="lower center", ncol=2,
                   fontsize=18, frameon=True, bbox_to_anchor=(0.5, -0.02))

        fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=3.0, h_pad=3.0)
        out_path = OUTDIR / f"dma_moduli_comparison_{benchmark}.{args.fmt}"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Saved: {out_path}")


# ######################################################################
#  MAIN
# ######################################################################

if __name__ == "__main__":
    print(f"Benchmark: {args.benchmark}")
    print()

    do_all = args.only is None

    if do_all or args.only == "hysteresis":
        if args.cols:
            col_pairs = []
            for s in args.cols.split(","):
                a, f = s.split(":")
                col_pairs.append((float(a), float(f)))
        else:
            col_pairs = [
                (0.01, 1.0),
                (0.03, 10.0),
                (0.05, 50.0),
            ]
        plot_hysteresis(args.benchmark, col_pairs)

    if do_all or args.only == "heatmap":
        plot_heatmaps(args.benchmark)

    if do_all or args.only == "dma_moduli":
        plot_dma_moduli(args.benchmark)
