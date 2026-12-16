#!/usr/bin/env bash
# Every result of the paper, at one level of reproduction (docs/reproducing.md;
# experiments/README.md for each experiment).
#
#   LEVEL=1  the tables, from the published outputs in paper/results: seconds
#   LEVEL=2  the final steps, from the published searches, then the tables.
#            Synthetic: about 4 h with 9 workers. Experimental
#            and frozen moduli: 408 optimizations of up to 3 h each, 620 CPU
#            hours in the published runs.
#   LEVEL=3  every experiment from scratch, then the tables. About 2,200 CPU
#            hours in the published runs: 1,400 for the searches, 700 for the
#            final steps, the rest for the coefficient bias. With NUM_WORKERS
#            at least the trials of a command (45 for E1 and E2, 30 for the
#            frozen moduli, 10 or 5 otherwise), the scripts run one after the
#            other in at least 10 days; the longest are E4 (about 3 days) and
#            the experimental identification (about 2 days).
#
# The scripts share TAG, which names the outputs; the tables are then printed
# with  python paper/tables.py --level LEVEL --tag TAG.
source "$(dirname "$0")/common.sh"
export TAG NUM_WORKERS PYTHON
LEVEL="${LEVEL:-1}"
E=experiments
case "$LEVEL" in
    1) ;;
    2) for s in final_step_synthetic final_step_experimental; do "$E/$s.sh"; done ;;
    3) for s in grammar_statistics E1_newtonian E2_power_law E2_exponent_sweep E3_bingham E4_perzyna \
                out_of_library bias_decomposition experimental frozen_moduli; do "$E/$s.sh"; done ;;
    *) echo "LEVEL must be 1, 2 or 3" >&2; exit 2 ;;
esac
if [ "$LEVEL" = 1 ]; then
    run "$PYTHON" paper/tables.py
else
    run "$PYTHON" paper/tables.py --level "$LEVEL" --tag "$TAG"
fi
# Figures: at level 2 their data are first rewritten from the regenerated
# datasets (paper/figures/export_data.sh).
[ "$LEVEL" = 2 ] && run env PYTHON="$PYTHON" TAG="$TAG" paper/figures/export_data.sh
run env PYTHON="$PYTHON" paper/figures/make_figures.sh
