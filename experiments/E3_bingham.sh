#!/usr/bin/env bash
# Table 10, Figure 9. E3, Bingham phi*(A) = <|A| - sigma_Y>_+^2 / 2, sigma_Y in
# {1, 2.5, 5}, hysteresis objective, triangular ramp, noise-free, 5 trials each.
#   search  published runs of 2026-08-28 (about 5.7, 11.8 and 19 h per trial, 5 workers)
#   final   the final step on their saved final populations (2026-10-07/08)
# The sigma_Y = 2.5 run is also the full-library control of the severe
# out-of-library case (Table 12).
source "$(dirname "$0")/common.sh"
for sy in 1.0 2.5 5.0; do
    CLI=(-m gears.cli.trivial.run_bingham_benchmark "${SYNTHETIC[@]}" --hysteresis --sigma-y "$sy")
    has search && run "$PYTHON" "${CLI[@]}" "${LEGACY_INIT[@]}" "${LATCH[@]}" --timestamp "E3sy${sy}_$TAG"
    has final && run "$PYTHON" "${CLI[@]}" --polish-from "results/montecarlo_bingham_sy${sy}_E3sy${sy}_$TAG" \
        --timestamp "E3sy${sy}_polish_$TAG"
done
true
