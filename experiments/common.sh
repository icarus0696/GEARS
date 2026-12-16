# Settings shared by the experiment scripts. Source it, do not run it.
#
# NUM_WORKERS   parallel trials (default: number of CPUs minus one)
# PYTHON        interpreter (default: python)
# TAG           suffix of the output folders (default: date and time)
#
# Every script runs from the repository root and writes to results/ and
# data/benchmarks/ (neither is versioned).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${PYTHON:-python}"
NUM_WORKERS="${NUM_WORKERS:-$(( $(getconf _NPROCESSORS_ONLN) - 1 ))}"
TAG="${TAG:-$(date +%Y%m%d_%H%M%S)}"
export OMP_NUM_THREADS=1 MPLBACKEND=Agg

# Options of the synthetic benchmarks of Section 4 (Table 5 of the paper),
# common to the search and to the final step.
# --fitness-timeout 7200: the per-evaluation limit of the regenerated runs.
SYNTHETIC=(--mode advanced --preset trivial_synthetic_v2_nm_restart --num-trials 5
           --training-integrator euler --data-integrator rk4 --plotting-integrator euler
           --fitness-timeout 7200 --num-workers "$NUM_WORKERS")
# --macaulay-c-init-mode legacy: the Macaulay threshold is initialised from the
#   elastic bound (E_inf + E1) max|eps|, as in the published synthetic searches
#   (the default of the code changed afterwards).
LEGACY_INIT=(--macaulay-c-init-mode legacy)
# The final step of the method (Section 3.3). Most published searches predate
# it: it was applied afterwards to their saved final populations, with the
# command of the search plus --polish-from on its results folder, and the
# scripts do the same (stage 'final'). The runs that had it from the start
# ran it at the end of the search, with --polish-final.
POLISH_FINAL=(--polish-final)

# STAGES selects the stages of a script (default: all, in order). A later stage
# reads the outputs of an earlier one through TAG, which must then be set
# explicitly, e.g.  TAG=run1 STAGES=final experiments/E1_newtonian.sh
has() { [[ " ${STAGES:-search final} " == *" $1 "* ]]; }

# How the best state of a search is tracked across generations. The published
# runs used two settings, both kept in the code: 'latch' for the runs made before
# 2026-09-30 and 'copy' for those of 2026-10-04 to 2026-10-10. The default of the
# code, 'rescore', was introduced afterwards and is used by no run of the paper.
LATCH=(--best-tracker latch)
COPY=(--best-tracker copy)

run() { echo "+ $*"; if [ -z "${DRY_RUN:-}" ]; then "$@"; fi; }
