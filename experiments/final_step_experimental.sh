#!/usr/bin/env bash
# The final step exactly as applied for the paper, from the published final
# populations in paper/results (no search): Table 13 (F, R-20, Zener) and the
# frozen-moduli errors of Section 5.2. Each polish has a 3 h wall-clock limit;
# with 8 workers the experimental arms take several hours.
source "$(dirname "$0")/common.sh"
run "$PYTHON" scripts/final_step_experimental.py --workers="$NUM_WORKERS" --out="final_step_experimental_$TAG"
run "$PYTHON" scripts/final_step_frozen_moduli.py --workers="$NUM_WORKERS" --out="final_step_frozen_moduli_$TAG"
