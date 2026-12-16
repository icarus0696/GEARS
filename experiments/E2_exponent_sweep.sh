#!/usr/bin/env bash
# Table 9. E2 exponent sweep, q* in {1.5, 2, 3}, noise-free, 5 trials each.
# Published: 2026-10-08 (q* = 1.5, 2) and 2026-10-09 (q* = 3), search and final
# step in one command (--polish-final), tracker 'copy'. The q* = 3 run is also
# the full-library control of the benign out-of-library case (Table 12).
source "$(dirname "$0")/common.sh"
for q in 1.5 2.0 3.0; do
    run "$PYTHON" -m gears.cli.trivial.run_abs_power_benchmark "${SYNTHETIC[@]}" "${LEGACY_INIT[@]}" "${COPY[@]}" \
        "${POLISH_FINAL[@]}" --dma --phi-q "$q" --noise-free --timestamp "E2q${q}_$TAG"
done
