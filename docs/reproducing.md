# Reproducing the paper

How to replicate the tables and figures of the paper from this repository,
and what to expect when re-running on another machine.
[experiments/README.md](../experiments/README.md) describes each experiment and
its published runs; [choices.md](choices.md) explains the choices of the paper
and how running the method anew (`recommended/run.sh`) differs from
replicating it.

## Three levels

There are three levels, from seconds to days of computation.
`LEVEL=1|2|3 TAG=... experiments/all.sh` runs a whole level and then prints
the tables from its outputs (`python paper/tables.py --level 2|3 --tag TAG`).
On another machine, re-runs can differ from the published records in the
last bits, and in a few places by more: see [Notes for re-running](#notes-for-re-running).

**1. Tables from the published outputs.** `paper/results/` holds the
per-trial outputs of the runs that produced the paper.

```bash
python paper/tables.py
```

recomputes from them Tables 7-13, the coefficient bias of Section 4.2 and the
frozen-moduli errors of Section 5.2, without running any search, and

```bash
paper/figures/make_figures.sh
```

draws the figures (Figs 3-10, 12-13) into `paper/figures/pdf/` from the data
in `paper/figures/data/`, `paper/results/` and `data/experimental_sin/`. With
the versions of `requirements-paper.txt` the ten figures are identical, pixel
for pixel at 300 dpi, to those of the revised manuscript. With a recent
matplotlib the curves and values are the same, but lines are drawn slightly
differently.

**2. The final step from the published searches.** The final step (Section
3.3) was introduced after most searches of the paper had been run, and was
applied afterwards to their saved final populations. `paper/results/` holds
those searches too (final population and search best of every trial), and two
scripts repeat the step exactly as it was applied, without searching again
(hours, parallel):

```bash
experiments/final_step_synthetic.sh      # Tables 7, 8, 10, 11, severe arm of Table 12
experiments/final_step_experimental.sh   # Table 13, frozen moduli of Section 5.2
```

The synthetic commands are the recorded commands of the searches plus
`--polish-from` on the search folder, as they were launched for the paper. The
experimental ones rebuild the data from `data/experimental_sin`. Table 9 and
the benign arm of Table 12 ran search and final step in one command; they are
repeated at level 3.

**3. The full experiments.** One script per experiment, which repeats it
from scratch in the stages of the published runs (search, then final step on
the saved populations; for the experimental identification also the Zener fit
and the recovery of the best states), with their settings:

| Script | Paper | Stages | Runtime per trial of the published search |
|---|---|---|---|
| `experiments/grammar_statistics.sh` | Table 4 | one | 15 min in all |
| `experiments/E1_newtonian.sh` | Table 7, Figs 3-5 | search, final | 3.6 h |
| `experiments/E2_power_law.sh` | Table 8, Figs 6-8 | search, final | 3.4 h |
| `experiments/E2_exponent_sweep.sh` | Table 9 | one | 1.6-6.4 h |
| `experiments/E3_bingham.sh` | Table 10, Fig 9 | search, final | 5.7-19 h |
| `experiments/E4_perzyna.sh` | Table 11 | search, final | 15-23 h |
| `experiments/out_of_library.sh` | Table 12 | search, final | 0.8-3.7 h |
| `experiments/bias_decomposition.sh` | Section 4.2 | one | 15 min per benchmark |
| `experiments/experimental.sh` | Table 13, Figs 12-13 | zener, search, recover, final | 15-19 h |
| `experiments/frozen_moduli.sh` | Section 5.2 | search, final | 6 h |

[experiments/README.md](../experiments/README.md) describes each experiment: its
purpose, its data, how and when the published results were produced, where
they are in `paper/results/`, and which script repeats which stage. It also
lists the settings the scripts pin because the defaults of the code changed
after the published runs. `STAGES` selects stages, `TAG` names the outputs (a
later stage finds the earlier ones through it), `NUM_WORKERS` and `PYTHON` set
the parallel trials and the interpreter, and `DRY_RUN=1` prints the commands
without running them.

## Notes for re-running

The published runs were made with Python 3.10.19 in the `python:3.10` Docker
image on Linux x86_64, with numpy 1.26.4, scipy 1.15.3 and sympy 1.14.0;
`requirements-paper.txt` lists the whole environment, as read from the
container that ran them. On another processor, or with other versions of
numpy and scipy, elementary functions such as `cosh` and `pow` can differ in
the last bit. Most results do not notice, but in three places of the method
such a difference can change where an optimization stops:

- **Flat directions of the objective.** Where |aA| ≪ 1 over the data,
  c(cosh(aA) − 1) equals (c a²/2) A² to double precision, so only the product
  c a² enters the error. The optimizer can stop at another pair (c, a) with the
  same potential, flow rule and error; only the way the potential is written
  changes. The same holds, approximately, for the two-parameter fits (k, q) of
  the coefficient-bias decomposition, where k and q trade off along a flat
  ridge.
- **The Macaulay bracket with a non-integer exponent.** To build the flow
  rule, SymPy writes ⟨u⟩ = max(0, u) as (u + |u|)/2, so below the threshold
  the base of the power is zero only in exact arithmetic; rounding can leave it
  slightly negative. With an integer exponent this is harmless; with a
  non-integer one it gives NaN, and the rollout fails. Which rollouts fail
  depends on the last bits of the trajectory, so the final step can take
  another path and end, with the same structure, at slightly different
  constants. The searches use the same flow rule; it is kept as it was in the
  published runs.
- **Selection in the searches.** A last-bit difference can change which of
  two candidates of nearly equal fitness survives a selection, after which the
  evolution may follow another path.

Cautions:

- `--polish-from` must point at a search folder, as in
  `experiments/final_step_synthetic.sh`. On the folder of a final step
  (`..._polish_...`) it takes as search best the potential stored in
  `results_json`, which there is already the result of the final step, and so
  applies the step a second time from that point. The search best of each
  trial is also recorded in the `polish.json` of the final step
  (`search_best`).
- The experimental identification has two limits in wall-clock time: 540 s
  per evaluation in the searches, and 3 h per optimization in the final step,
  which 34 of the 66 published optimizations of F and 50 of the 87 of R-20
  reached. Where they cut depends on the speed and load of the machine, so the
  experimental runs cannot be repeated bit for bit.

## Notes on the published outputs

**Additive constants in the records of the final step.** Every member of the
grammar is zero at the origin. The final step re-fits the constants of each
structure, and an additive constant that is not tied to the others, such as
the `-c` of `c*cosh(a*A) - c` once SymPy has expanded `c*(cosh(a*A) - 1)`, can
then drift freely: it does not enter the flow rule ż = ∂φ\*/∂A, so it does not
change the objective. 112 of the 561 records of the experimental final step,
and 2 of the 155 of the synthetic one, carry such an offset, i.e. φ\*(0) ≠ 0.
The flow rule, the errors, the moduli and the selected structures are not
affected, and the potentials written by the runs themselves (`results_json`)
are normalized. `paper/tables.py` prints every potential with φ\*(0)
subtracted, which gives the expressions reported in the paper. The records
are kept as they were produced.

**Saved best states of the frozen-moduli run.** The experimental searches ran
with a tracker of the best state (`--best-tracker latch`, the code of the
time) whose saved best can pair the error of the best state with a worse
expression. For F and R-20 the best states were recovered from the logs
before the final step; for the frozen-moduli run of Section 5.2 they were not.
In four of its 30 trials the saved state re-evaluates worse than the search
reported, and one of them gives the best error of the arm G₁ = 2.0 (0.159).
`experiments/README.md`, section "Frozen moduli", gives the details.
