#!/usr/bin/env bash
# Table 11. E4, same threshold, different post-yield kinetics:
# phi*(A) = <|A| - 2.5>_+^q / q, q in {1, 2, 3}, hysteresis objective, 5 trials each.
# For this benchmark only, the Macaulay exponent is drawn from {1, 2, 3} and the
# population is 75.
#   search  published runs of 2026-09-02 (about 15-23 h per trial, 5 workers)
#   final   the final step on their saved final populations (2026-10-08)
source "$(dirname "$0")/common.sh"
for q in 1.0 2.0 3.0; do
    CLI=(-m gears.cli.trivial.run_bingham_benchmark "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5
         --overstress-exponent "$q" --population-size 75 --macaulay-p-set 1,2,3)
    has search && run "$PYTHON" "${CLI[@]}" "${LEGACY_INIT[@]}" "${LATCH[@]}" --timestamp "E4q${q}_$TAG"
    has final && run "$PYTHON" "${CLI[@]}" --polish-from "results/montecarlo_perzyna_sy2.5_q${q}_E4q${q}_$TAG" \
        --timestamp "E4q${q}_polish_$TAG"
done
true
