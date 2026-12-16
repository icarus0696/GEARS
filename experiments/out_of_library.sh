#!/usr/bin/env bash
# Table 12. Out-of-library benchmarks: the primitive a ground truth needs is
# removed, everything else unchanged; with and without compositions.
#   severe: E3 with sigma_Y = 2.5 without the Macaulay bracket. Published:
#           searches of 2026-10-04 (tracker 'copy', Macaulay threshold init
#           'measured', which does not matter without the bracket), final step
#           on their saved final populations (2026-10-07).
#   benign: E2 with q* = 3 without |A|^p. Published: 2026-10-09, search and
#           final step in one command, Macaulay threshold init 'legacy'.
# Full-library controls: E3_bingham.sh (sigma_Y = 2.5), E2_exponent_sweep.sh (q* = 3).
# STAGES applies to the severe arm; the benign arm runs with the search.
source "$(dirname "$0")/common.sh"
for comp in "" "--no-composition"; do
    arm=$([ -z "$comp" ] && echo comp || echo nocomp)
    CLI=(-m gears.cli.trivial.run_bingham_benchmark "${SYNTHETIC[@]}" --hysteresis --sigma-y 2.5
         --exclude-primitive macaulay_softplus $comp)
    has search && run "$PYTHON" "${CLI[@]}" --macaulay-c-init-mode measured "${COPY[@]}" --timestamp "severe_${arm}_$TAG"
    has final && run "$PYTHON" "${CLI[@]}" --polish-from "results/montecarlo_bingham_sy2.5_severe_${arm}_$TAG" \
        --timestamp "severe_${arm}_polish_$TAG"
    has search && run "$PYTHON" -m gears.cli.trivial.run_abs_power_benchmark "${SYNTHETIC[@]}" "${LEGACY_INIT[@]}" \
        "${COPY[@]}" "${POLISH_FINAL[@]}" --dma --phi-q 3.0 --noise-free --exclude-primitive abs_p $comp \
        --timestamp "benign_${arm}_$TAG"
done
true
