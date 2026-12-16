#!/usr/bin/env bash
# The experiments of the paper run anew, in one pass each, with the settings
# recommended today. This is NOT a replication: experiments/ repeats the
# published runs in their stages and with the code behaviour of their time;
# this script runs the method as it stands. It has been checked only by a
# reduced test (two trials, one generation), not run at full scale, so how its
# results compare with the published ones is not known.
# docs/choices.md explains every difference.
#
# What changes with respect to experiments/:
#   - search and final step in one run (--polish-final), instead of a search
#     followed by --polish-from on its saved populations;
#   - tracker of the best state: the current default (rescore), so the saved
#     best is the best state reached and no recovery from the logs is needed;
#   - Macaulay threshold initialised from the measured force range (the
#     current default) instead of the elastic bound;
#   - experimental final step inside the run, without the 3 h wall-clock limit
#     per optimization of scripts/final_step_*.py: it stops after its budget of
#     evaluations, which makes it independent of the machine but long (about a
#     day per trial in one process; --polish-workers splits a trial's
#     structures over several processes).
# Unchanged: data, seeds, number of trials, the settings of Table 6 (including
# the time limits per evaluation, 7200 s synthetic and 540 s experimental).
#
# Usage (from the repository root):
#   recommended/run.sh                          # every experiment, in order
#   BENCHES="E1 E3" TAG=new1 recommended/run.sh # a subset
#   DRY_RUN=1 recommended/run.sh                # print the commands only
#   python paper/tables.py --recommended --tag new1   # the tables of these runs
# Variables as in experiments/ (TAG, NUM_WORKERS, PYTHON, DRY_RUN), plus
# BENCHES: E1 E2 E2_sweep E3 E4 out_of_library experimental frozen_moduli.
# Computing time: about that of level 3 of experiments/ (experiments/all.sh).
source "$(dirname "$0")/../experiments/common.sh"
BENCHES="${BENCHES:-E1 E2 E2_sweep E3 E4 out_of_library experimental frozen_moduli}"
want() { [[ " $BENCHES " == *" $1 "* ]]; }

ONE=("${SYNTHETIC[@]}" "${POLISH_FINAL[@]}")
QUAD=(-m gears.cli.trivial.run_quadratic_benchmark)
POW=(-m gears.cli.trivial.run_abs_power_benchmark)
BING=(-m gears.cli.trivial.run_bingham_benchmark)

want E1 && run "$PYTHON" "${QUAD[@]}" "${ONE[@]}" --dma --timestamp "E1_$TAG"
want E2 && run "$PYTHON" "${POW[@]}" "${ONE[@]}" --dma --timestamp "E2_$TAG"
if want E2_sweep; then
    for q in 1.5 2.0 3.0; do
        run "$PYTHON" "${POW[@]}" "${ONE[@]}" --dma --phi-q "$q" --noise-free --timestamp "E2q${q}_$TAG"
    done
fi
if want E3; then
    for sy in 1.0 2.5 5.0; do
        run "$PYTHON" "${BING[@]}" "${ONE[@]}" --hysteresis --sigma-y "$sy" --timestamp "E3sy${sy}_$TAG"
    done
fi
if want E4; then
    for q in 1.0 2.0 3.0; do
        run "$PYTHON" "${BING[@]}" "${ONE[@]}" --hysteresis --sigma-y 2.5 --overstress-exponent "$q" \
            --population-size 75 --macaulay-p-set 1,2,3 --timestamp "E4q${q}_$TAG"
    done
fi
if want out_of_library; then
    for comp in "" "--no-composition"; do
        arm=$([ -z "$comp" ] && echo comp || echo nocomp)
        run "$PYTHON" "${BING[@]}" "${ONE[@]}" --hysteresis --sigma-y 2.5 \
            --exclude-primitive macaulay_softplus $comp --timestamp "severe_${arm}_$TAG"
        run "$PYTHON" "${POW[@]}" "${ONE[@]}" --dma --phi-q 3.0 --noise-free \
            --exclude-primitive abs_p $comp --timestamp "benign_${arm}_$TAG"
    done
fi

SIN=(-m gears.cli.trivial.run_experimental_sin_benchmark --variant all_amp --max-freq-hz 1.0 --n-cycles 1
     --fitness-mode hysteresis_history --preset trivial_lite_nm_restart --generations 5 --gp-tune-bound-abs 30
     --E-inf 1.2 --E1 2.0 --training-integrator euler --plotting-integrator euler
     "${POLISH_FINAL[@]}")
TUNED=(--tune-e1-min-factor 0.01 --tune-e1-max-factor 4 --tune-einf-min-factor 0.1 --tune-einf-max-factor 4)
SEARCH=(--num-trials 10 --base-seed 42 --adaptive-substep --macaulay-k-bound 10 --fitness-timeout 540
        --num-workers "$NUM_WORKERS")
if want experimental; then
    # Zener baseline: the prescribed form k*A^2, fitted with both moduli, with
    # the rollout of the searches (--adaptive-substep), so that its final error
    # is measured as theirs is (in the paper, by the separate final step).
    run "$PYTHON" "${SIN[@]}" "${TUNED[@]}" --debug-fix-expr '1.0*A**2' --num-trials 1 --fitness-timeout 7200 \
        --adaptive-substep --num-workers 1 --timestamp "Zener_$TAG"
    run "$PYTHON" "${SIN[@]}" "${TUNED[@]}" "${SEARCH[@]}" --timestamp "F_$TAG"
    run "$PYTHON" "${SIN[@]}" "${TUNED[@]}" "${SEARCH[@]}" --gp-max-nodes 20 --no-composition --timestamp "R20_$TAG"
fi
if want frozen_moduli; then
    # --no-tune-e1 with --E1 2.0 runs G_1 = 1.6, 2.0 and 2.4 (0.8, 1.0, 1.2 x --E1).
    run "$PYTHON" "${SIN[@]}" "${SEARCH[@]}" --no-tune-e1 --no-tune-einf --timestamp "frozen_$TAG"
fi
true
