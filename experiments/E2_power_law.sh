#!/usr/bin/env bash
# Table 8, Figures 6-8. E2, power law phi*(A) = (2/3)|A|^3, DMA objective,
# 3 x 3 noise grid x 5 trials = 45 trials.
#   search  published run of 2026-08-28 (about 3.4 h per trial, 15 workers)
#   final   the final step on its saved final populations (2026-10-08)
source "$(dirname "$0")/common.sh"
CLI=(-m gears.cli.trivial.run_abs_power_benchmark "${SYNTHETIC[@]}" --dma)
has search && run "$PYTHON" "${CLI[@]}" "${LEGACY_INIT[@]}" "${LATCH[@]}" --timestamp "E2_$TAG"
has final && run "$PYTHON" "${CLI[@]}" --polish-from "results/montecarlo_abs_power_E2_$TAG" --timestamp "E2_polish_$TAG"
true
