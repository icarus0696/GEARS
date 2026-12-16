#!/usr/bin/env bash
# The final step of the synthetic benchmarks exactly as applied for the paper:
# no search, the step is applied to the saved final population of each trial
# of the published searches (paper/results/montecarlo_*_2026MMDD_HHMMSS).
# Each command is the recorded command of the search plus --polish-from, as
# launched on 2026-10-07/08; outputs go to results/ with the published name.
#
#   Table 7   E1                       search 2026-08-28  ->  E1regen_polish
#   Table 8   E2                       search 2026-08-28  ->  E2regen_polish
#   Table 10  E3, sigma_Y = 1.0, 5.0   search 2026-08-28  ->  E3sy{1,5}regen_polish
#   Table 10  E3, sigma_Y = 2.5        search 2026-08-28  ->  5eSev_ctrl_polish
#             (also the control row of the severe arm of Table 12)
#   Table 11  E4, q = 1, 2, 3          search 2026-09-02  ->  C8a_q{q}_polish
#   Table 12  severe arm               search 2026-10-04  ->  5eSev_{comp,nocomp}_polish
#
# Table 9 and the benign arm of Table 12 ran search and final step in one
# command; they are repeated by E2_exponent_sweep.sh and out_of_library.sh.
source "$(dirname "$0")/common.sh"

R=paper/results
BINGHAM=(-m gears.cli.trivial.run_bingham_benchmark)

run "$PYTHON" -m gears.cli.trivial.run_quadratic_benchmark "${SYNTHETIC[@]}" --dma \
    --polish-from "$R/montecarlo_quadratic_20260828_001902" --timestamp "E1regen_polish_$TAG"
run "$PYTHON" -m gears.cli.trivial.run_abs_power_benchmark "${SYNTHETIC[@]}" --dma \
    --polish-from "$R/montecarlo_abs_power_20260828_001908" --timestamp "E2regen_polish_$TAG"

run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 1.0 \
    --polish-from "$R/montecarlo_bingham_sy1.0_20260828_001914" --timestamp "E3sy1regen_polish_$TAG"
run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5 \
    --polish-from "$R/montecarlo_bingham_sy2.5_20260828_001917" --timestamp "5eSev_ctrl_polish_$TAG"
run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 5.0 \
    --polish-from "$R/montecarlo_bingham_sy5.0_20260828_001920" --timestamp "E3sy5regen_polish_$TAG"

for q in 1.0 2.0 3.0; do
    case $q in 1.0) s=20260902_235735 ;; 2.0) s=20260902_235738 ;; 3.0) s=20260902_235741 ;; esac
    run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5 --overstress-exponent $q \
        --population-size 75 --macaulay-p-set 1,2,3 \
        --polish-from "$R/montecarlo_perzyna_sy2.5_q${q}_$s" --timestamp "C8a_q${q}_polish_$TAG"
done

run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5 --exclude-primitive macaulay_softplus \
    --polish-from "$R/montecarlo_bingham_sy2.5_5eSev_comp_20261004_222621" --timestamp "5eSev_comp_polish_$TAG"
run "$PYTHON" "${BINGHAM[@]}" "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5 --exclude-primitive macaulay_softplus \
    --no-composition \
    --polish-from "$R/montecarlo_bingham_sy2.5_5eSev_nocomp_20261004_222621" --timestamp "5eSev_nocomp_polish_$TAG"
