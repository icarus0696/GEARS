#!/usr/bin/env bash
# Table 7, Figures 3-5. E1, linear viscosity, phi*(A) = A^2/2, DMA objective,
# 3 x 3 noise grid x 5 trials = 45 trials.
#   search  published run of 2026-08-28 (about 3.6 h per trial, 15 workers)
#   final   the final step on its saved final populations (2026-10-08)
source "$(dirname "$0")/common.sh"
CLI=(-m gears.cli.trivial.run_quadratic_benchmark "${SYNTHETIC[@]}" --dma)
has search && run "$PYTHON" "${CLI[@]}" "${LEGACY_INIT[@]}" "${LATCH[@]}" --timestamp "E1_$TAG"
has final && run "$PYTHON" "${CLI[@]}" --polish-from "results/montecarlo_quadratic_E1_$TAG" --timestamp "E1_polish_$TAG"
true
