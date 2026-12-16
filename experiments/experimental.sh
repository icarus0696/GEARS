#!/usr/bin/env bash
# Table 13, Figures 12-13. Experimental identification on the 20 oscillatory
# shear tests with f <= 1 Hz (data/experimental_sin): full measured histories
# from z(0) = 0, moduli identified together with the potential.
#
# The four stages of the paper, in the order in which they were run:
#   zener    the linear Zener baseline: fit of the prescribed form k A^2 with
#            both moduli (published run of 2026-05-16, 35 min)
#   search   the searches, 10 trials each, best-state tracker 'latch' as
#            published:
#              F    full grammar                       (2026-05-21, ~16 h per trial)
#              R-20 compositions disabled, N_max = 20  (2026-07-31, ~19 h per trial)
#   recover  the best state of each trial, recovered from the trial logs
#            (scripts/recover_best_states.py; see there why)
#   final    the final step of F, R-20 and the Zener baseline
#            (scripts/final_step_experimental.py; 3 h wall-clock limit per
#            optimization)
#
# STAGES selects stages (default: all four, in order); a later stage reads the
# outputs of the earlier ones through TAG, which must then be set explicitly,
# e.g.  TAG=run1 STAGES="recover final" experiments/experimental.sh
#
# Differences from the published commands, none of which changes the search:
#   --log-every 1   prints the best state every generation (the published runs
#                   printed every second one, and one trial had to be rerun)
#   --fitness-timeout 7200 for the Zener fit: its recorded limit, 60 s, was not
#                   enforced by the code of 2026-05-16 (fixed on 2026-05-18)
#   --best-tracker latch, --macaulay-c-init-mode legacy: the behaviour of the
#                   code of the published runs, no longer the default
# The searches have a wall-clock limit of 540 s per candidate evaluation, so on
# another machine, or under another load, different candidates may time out:
# the searches are not reproducible bit for bit.
source "$(dirname "$0")/common.sh"
STAGES="${STAGES:-zener search recover final}"
has() { [[ " $STAGES " == *" $1 "* ]]; }

SIN=(-m gears.cli.trivial.run_experimental_sin_benchmark --variant all_amp --max-freq-hz 1.0 --n-cycles 1
     --fitness-mode hysteresis_history --preset trivial_lite_nm_restart --generations 5 --gp-tune-bound-abs 30
     --E-inf 1.2 --E1 2.0 --training-integrator euler --plotting-integrator euler
     --tune-e1-min-factor 0.01 --tune-e1-max-factor 4 --tune-einf-min-factor 0.1 --tune-einf-max-factor 4
     "${LATCH[@]}")
SEARCH=(--num-trials 10 --base-seed 42 --adaptive-substep --macaulay-k-bound 10 --fitness-timeout 540
        --macaulay-c-init-mode legacy --log-every 1 --num-workers "$NUM_WORKERS")
RES=results/experimental_sin_all_amp_montecarlo
LOGS=logs/benchmark_sin_all_amp_montecarlo

if has zener; then
    run "$PYTHON" "${SIN[@]}" --debug-fix-expr '1.0*A**2' --num-trials 1 --fitness-timeout 7200 \
        --num-workers 1 --timestamp "Zener_$TAG"
fi
if has search; then
    run "$PYTHON" "${SIN[@]}" "${SEARCH[@]}" --timestamp "F_$TAG"
    run "$PYTHON" "${SIN[@]}" "${SEARCH[@]}" --gp-max-nodes 20 --no-composition --timestamp "R20_$TAG"
fi
if has recover; then
    for arm in F R20; do
        run "$PYTHON" scripts/recover_best_states.py --run="${RES}_${arm}_$TAG" --logs="${LOGS}_${arm}_$TAG" \
            --workers="$NUM_WORKERS"
    done
fi
if has final; then
    run "$PYTHON" scripts/final_step_experimental.py --workers="$NUM_WORKERS" --out="final_step_experimental_$TAG" \
        --searches="F=${RES}_F_$TAG,R-20=${RES}_R20_$TAG" \
        --zener-from="results/experimental_sin_all_amp_advanced_Zener_$TAG"
fi
