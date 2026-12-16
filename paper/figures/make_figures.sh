#!/usr/bin/env bash
# Draws the figures of the paper into paper/figures/pdf/ from paper/figures/data,
# paper/results and data/experimental_sin (seconds; LaTeX is used for the text,
# pass --no-latex to draw without it). With the versions of
# requirements-paper.txt (matplotlib 3.7.5) the figures are identical to those
# of the paper; with a recent matplotlib only the drawing of lines differs.
#   Figs 3-5  E1   heatmap_dma_errors_quadratic, hysteresis_grid_quadratic, dma_moduli_comparison_quadratic
#   Figs 6-8  E2   the same for abs_power
#   Fig  9    E3   timeseries_sigmay_sweep
#   Fig 10         exp_strain_history
#   Figs 12-13     hysteresis_grid_sin_experimental, dma_moduli_sin_experimental
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON="${PYTHON:-python}"
export MPLBACKEND=Agg
for bm in quadratic abs_power; do
    "$PYTHON" paper/figures/plot_synthetic.py --benchmark "$bm" "$@"
done
"$PYTHON" paper/figures/plot_sigmay_sweep.py "$@"
"$PYTHON" paper/figures/plot_exp_strain_history.py
"$PYTHON" paper/figures/plot_sin_experimental.py "$@"
