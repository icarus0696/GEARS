#!/usr/bin/env bash
# Section 5.2, identifiability of the moduli. The experimental identification
# of arm F repeated with both moduli frozen, G_inf = 1.2 MPa and
# G_1 in {1.6, 2.0, 2.4} MPa, 10 trials each.
#
# Two stages, as in the paper:
#   search  published run of 2026-08-28 (about 6 h per trial). One command:
#           with --no-tune-e1 the command line runs G_1 = 0.8, 1.0 and 1.2
#           times --E1, i.e. 1.6, 2.0 and 2.4 for --E1 2.0, in one folder.
#   final   the final step with the moduli kept frozen, from the saved best and
#           the final population of each trial (scripts/final_step_frozen_moduli.py;
#           3 h wall-clock limit per optimization). Unlike F and R-20, the best
#           states were not recovered from the logs first; experiments/README.md,
#           "Frozen moduli", lists the trials where this matters.
#
# STAGES selects stages (default both); the final stage reads the search
# through TAG, which must then be set explicitly.
# Differences from the published command, none of which changes the search:
# --best-tracker latch and --macaulay-c-init-mode legacy, the behaviour of the
# code of the published run, no longer the default.
source "$(dirname "$0")/common.sh"
STAGES="${STAGES:-search final}"
has() { [[ " $STAGES " == *" $1 "* ]]; }

if has search; then
    run "$PYTHON" -m gears.cli.trivial.run_experimental_sin_benchmark --variant all_amp --max-freq-hz 1.0 \
        --n-cycles 1 --fitness-mode hysteresis_history --preset trivial_lite_nm_restart --generations 5 \
        --gp-tune-bound-abs 30 --adaptive-substep --macaulay-k-bound 10 --E-inf 1.2 --E1 2.0 \
        --no-tune-e1 --no-tune-einf --num-trials 10 --base-seed 42 \
        --training-integrator euler --plotting-integrator euler --fitness-timeout 540 \
        --macaulay-c-init-mode legacy "${LATCH[@]}" --num-workers "$NUM_WORKERS" --timestamp "frozen_$TAG"
fi
if has final; then
    run "$PYTHON" scripts/final_step_frozen_moduli.py --workers="$NUM_WORKERS" --out="final_step_frozen_moduli_$TAG" \
        --runs="results/experimental_sin_all_amp_montecarlo_frozen_$TAG"
fi
