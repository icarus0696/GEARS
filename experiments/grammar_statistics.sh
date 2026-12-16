#!/usr/bin/env bash
# Table 4. Structure of the initial population drawn from the grammar
# (scripts/analyze_grammar_distribution.py): 20,000 draws with seed 42, with the
# sampling and the settings of the searches, classified by structure; without
# the node limit (raw grammar), and with the limits of the synthetic
# (D_max = 3, N_max = 12) and experimental (D_max = 6, N_max = 20) searches.
# Gives every value of Table 4 (the command was not recorded; 20,000 draws, not
# the script's default 5,000, reproduce the table). About 15 minutes.
source "$(dirname "$0")/common.sh"
for limits in "--max-depth 3" "--max-depth 3 --max-nodes 12" "--max-depth 6 --max-nodes 20"; do
    run "$PYTHON" scripts/analyze_grammar_distribution.py $limits --samples 20000 --seed 42
done
