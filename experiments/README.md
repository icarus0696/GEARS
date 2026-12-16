# The experiments of the paper

This folder holds one script per experiment of the paper. Each script repeats
the experiment from scratch, in the same stages and with the same settings as
the published runs. This page describes, for each experiment, what it tests,
its data, how the published results were produced, where they are in
`paper/results/`, and which script repeats which stage.

## How the published results were produced

The experiments were not run in one pass. Most searches were run before the
final step of the method (Section 3.3) existed. The step was then applied to
the final populations the searches had saved, with the command of the search
plus `--polish-from` on its results folder. In the experimental searches, which
ran with the tracker `latch`, the saved best state of a trial could be worse
than the best state the search had reached. For F and R-20 these states were
recovered from the trial logs before the final step; for the frozen-moduli run
they were not (see [Frozen moduli](#frozen-moduli)). The scripts repeat these
stages in the same order.

The published runs span several versions of the code. Two defaults have
changed since, and the scripts set them back to the published behaviour
([docs/choices.md](../docs/choices.md) explains both, and the other choices
that follow from the order of the experiments; `recommended/run.sh` runs the
same experiments with today's defaults):

- `--best-tracker latch` for runs made before 2026-09-30, `copy` for those of
  2026-10-04 to 2026-10-10. The current default, `rescore`, is used by no
  published run.
- `--macaulay-c-init-mode legacy`: the Macaulay threshold is initialised from
  the elastic bound.

## Running the scripts

```bash
experiments/E1_newtonian.sh                        # every stage, in order
TAG=run1 STAGES=search experiments/E1_newtonian.sh # one stage
TAG=run1 STAGES=final  experiments/E1_newtonian.sh # a later stage reads the earlier ones through TAG
DRY_RUN=1 experiments/E1_newtonian.sh              # print the commands only
```

| Variable | Meaning | Default |
|---|---|---|
| `STAGES` | stages to run, by name | all, in order |
| `TAG` | suffix of the output folders | date and time |
| `NUM_WORKERS` | trials run in parallel | CPUs minus one |
| `PYTHON` | interpreter | `python` |
| `DRY_RUN` | print the commands without running them | unset |

Outputs go to `results/`, `logs/` and `data/benchmarks/`; none of them is
versioned.

There are three levels of reproduction:

1. `python paper/tables.py` recomputes every table from the published outputs,
   in seconds.
2. `final_step_synthetic.sh` and `final_step_experimental.sh` repeat only the
   final step, from the published searches, in hours.
3. The per-experiment scripts below repeat everything, in days.

`LEVEL=2 TAG=run1 experiments/all.sh` runs the scripts of a level one after the
other, then prints the tables from their outputs
(`python paper/tables.py --level 2 --tag run1`). Its header estimates the
computing time of each level.

## Overview

| Experiment | Paper | Stages of the published run | Script |
|---|---|---|---|
| [Grammar statistics](#grammar-statistics) | Table 4 | 2026-05-25 | `grammar_statistics.sh` |
| [E1](#e1-newtonian-viscosity) | Table 7, Figs 3-5 | search 2026-08-28, final step 2026-10-08 | `E1_newtonian.sh` |
| [E2](#e2-power-law) | Table 8, Figs 6-8 | search 2026-08-28, final step 2026-10-08 | `E2_power_law.sh` |
| [E2 sweep](#e2-exponent-sweep) | Table 9 | search and final step 2026-10-08/09 | `E2_exponent_sweep.sh` |
| [E3](#e3-bingham) | Table 10, Fig 9 | search 2026-08-28, final step 2026-10-07/08 | `E3_bingham.sh` |
| [E4](#e4-perzyna) | Table 11 | search 2026-09-02, final step 2026-10-08 | `E4_perzyna.sh` |
| [Out of library](#out-of-library) | Table 12 | severe: search 2026-10-04, final step 2026-10-07; benign: 2026-10-09 | `out_of_library.sh` |
| [Coefficient bias](#coefficient-bias) | Section 4.2 | 2026-08-27/28 | `bias_decomposition.sh` |
| [Experimental](#experimental-identification) | Table 13, Figs 12-13 | Zener fit 2026-05-16, searches 2026-05-21 and 2026-07-31, recovery 2026-10-04, final step 2026-10-06/09 | `experimental.sh` |
| [Frozen moduli](#frozen-moduli) | Section 5.2 | search 2026-08-28, final step 2026-10-09 | `frozen_moduli.sh` |

All synthetic searches use the settings of Table 6: population 50 (75 for
E4), 5 generations, depth 3, at most 12 nodes, parsimony 0.01, Euler rollout
on data generated with RK4. In the code, the moduli G∞ and G₁ of the paper are
`E_inf` and `E1`.

Runtimes below are per trial, as measured in the published runs (median, and
maximum in brackets).

## E1, Newtonian viscosity

**Purpose.** Recover φ\*(A) = A²/(2η), the linear dissipation of a standard
linear solid, under measurement and process noise.

**Data.** φ\* = A²/2 (η = 1), G∞ = 1, G₁ = 30. Sinusoidal strain at 0.1, 1,
10, 20 and 50 Hz, amplitudes 0.01, 0.03 and 0.05, 4 cycles, generated with
RK4. Noise grid σ_m ∈ {0, 0.005, 0.01} × σ_OU ∈ {0, 0.002, 0.005}, 5 trials
per cell, 45 in all. The objective compares the first-harmonic moduli G′ and
G″.

**Published run.** The search ran on 2026-08-28, taking 3.6 h per trial
(14.9 h at most). The final step was applied to its populations on 2026-10-08.

**Published outputs.**

- `montecarlo_quadratic_20260828_001902`: the search, with its final
  populations.
- `montecarlo_quadratic_E1regen_polish_20261008_081118`: the final step, which
  is read by Table 7.

**Scripts.**

- `E1_newtonian.sh` runs the `search` and `final` stages.
- `final_step_synthetic.sh` repeats only the final step, from the published
  search.

## E2, power law

**Purpose.** Recover a nonlinear flow rule, φ\*(A) = (c/q)|A|^q with c = 2 and
q = 3.

**Data.** As E1.

**Published run.** The search ran on 2026-08-28, taking 3.4 h per trial (8.4 h
at most). The final step was applied on 2026-10-08.

**Published outputs.**

- `montecarlo_abs_power_20260828_001908`: the search.
- `montecarlo_abs_power_E2regen_polish_20261008_081118`: the final step
  (Table 8).

**Scripts.** `E2_power_law.sh` runs the `search` and `final` stages, and
`final_step_synthetic.sh` repeats the final step.

## E2, exponent sweep

**Purpose.** Recover the exponent of the power law for q\* ∈ {1.5, 2, 3}.

**Data.** As E2, noise-free, at 1, 10, 20 and 50 Hz, 5 trials per exponent.

**Published run.** Search and final step ran in one command (`--polish-final`,
tracker `copy`), on 2026-10-08 for q\* = 1.5 and 2 and on 2026-10-09 for
q\* = 3. Per trial they took 6.4, 1.6 and 2.9 h. The q\* = 3 run is also the
full-library control of the benign case of Table 12.

**Published outputs.** `montecarlo_abs_power_q{1.5,2.0}_E2q*_regen_20261008_103658`
and `montecarlo_abs_power_q3.0_E2q3.0_regen_20261009_140814` (Table 9).

**Script.** `E2_exponent_sweep.sh`, one stage.

## E3, Bingham

**Purpose.** Recover a yield threshold: φ\*(A) = ⟨|A| − σ_Y⟩²/(2η) for σ_Y ∈
{1, 2.5, 5}.

**Data.** G∞ = 0, G₁ = 30. Triangular strain ramps at 11 rates (0.03 to
300 Hz) and 3 amplitudes, noise-free, 5 trials per σ_Y. The objective
compares the full stress history of the last cycle.

**Published run.** The searches ran on 2026-08-28, taking 5.7, 11.8 and 19 h
per trial (26 h at most). The final step was applied on 2026-10-07/08.

**Published outputs.**

- `montecarlo_bingham_sy{1.0,2.5,5.0}_20260828_*`: the searches.
- The final steps, which Table 10 reads:
  - `montecarlo_bingham_sy1.0_E3sy1regen_polish_20261008_081118`;
  - `montecarlo_bingham_sy2.5_5eSev_ctrl_polish_20261007_225833`, which is also
    the control row of the severe case of Table 12;
  - `montecarlo_bingham_sy5.0_E3sy5regen_polish_20261008_081118`.

**Scripts.** `E3_bingham.sh` runs the `search` and `final` stages, and
`final_step_synthetic.sh` repeats the final step.

## E4, Perzyna

**Purpose.** Tell apart post-yield kinetics with the same threshold:
φ\*(A) = ⟨|A| − 2.5⟩^q/q for q ∈ {1, 2, 3}.

**Data.** As E3, with σ_Y = 2.5. For this benchmark only, the exponent of the
Macaulay bracket is drawn from {1, 2, 3}, and the population is 75.

**Published run.** The searches ran on 2026-09-02, taking 15 to 23 h per trial
(25 h at most). The final step was applied on 2026-10-08.

**Published outputs.**

- `montecarlo_perzyna_sy2.5_q{1.0,2.0,3.0}_20260902_*`: the searches.
- `montecarlo_perzyna_sy2.5_q*_C8a_q*_polish_20261008_103658`: the final steps
  (Table 11).

**Scripts.** `E4_perzyna.sh` runs the `search` and `final` stages, and
`final_step_synthetic.sh` repeats the final step.

## Out of library

**Purpose.** Remove from the grammar the primitive that the ground truth needs,
with and without compositions, and see what is found instead.

- **Severe case:** E3 with σ_Y = 2.5, without the Macaulay bracket.
- **Benign case:** E2 with q\* = 3, without |A|^p.

**Published run.**

- **Severe case:** the searches ran on 2026-10-04, with tracker `copy` and the
  `measured` threshold initialisation. Without the bracket the initialisation
  does not matter. They took 0.8 and 1.3 h per trial. The final step was
  applied on 2026-10-07.
- **Benign case:** search and final step ran in one command on 2026-10-09,
  taking 3.0 and 3.7 h per trial.

**Published outputs.**

- `montecarlo_bingham_sy2.5_5eSev_{comp,nocomp}_20261004_222621`: the severe
  searches.
- `..._5eSev_{comp,nocomp}_polish_20261007_225833`: their final steps.
- `montecarlo_abs_power_q3.0_5eBen_{comp,nocomp}_legacy_20261009_140814`: the
  benign case.
- The full-library controls are the σ_Y = 2.5 run of E3 and the q\* = 3 run of
  the E2 sweep.

**Scripts.**

- `out_of_library.sh`. Its `search` stage runs both cases; its `final` stage
  applies the final step to the severe case.
- `final_step_synthetic.sh` repeats the final step of the severe case.

## Coefficient bias

**Purpose.** Explain the residual bias of 0.4 to 1.7% in the recovered
coefficient of E1 and E2 (Section 4.2). The structure is pinned to the ground
truth, so that only its constants are tuned. The configuration is that of the
published runs of 2026-05-02, read back from their stored settings. Variants
then change one ingredient of the objective at a time: the rollout integrator,
the time step, the ridge penalty, or all of them. `scripts/bias_decomposition.py`
explains the variants and the two gates that check the reconstruction.

**Published run.** 2026-08-27/28:

- noise-free E1 and E2: five variants, one trial, since the result is
  deterministic;
- cells σ_m = 0.005 and σ_OU = 0.002: four variants, five trials each.

**Published outputs.**

- `rebuttal_C6/summary.json`: the results.
- `montecarlo_quadratic_20260502_210248` and
  `montecarlo_abs_power_20260502_210254`: the runs whose configuration is
  reconstructed.

**Data.** The script reads the datasets those runs wrote, if they are in
`data/benchmarks/`. Otherwise it reads the datasets of E1 and E2 regenerated by
`final_step_synthetic.sh` with the same `TAG`. On the machine of the published
runs, the datasets of 2026-05-02 and those of 2026-08-28 are identical bit for
bit, in all 90 files of E1 and of E2; regenerated on another machine they can
differ in the last bits. Gate 2 checks that the reference variant returns the published
coefficient.

**Script.** `bias_decomposition.sh`, then `scripts/bias_collect.py`, which the
script also runs. Runtime: about 15 min per noise-free benchmark.

## Experimental identification

**Purpose.** Identify φ\* and both moduli from oscillatory shear tests on a
filled PDMS elastomer (Section 5).

**Data.** The 20 tests of `data/experimental_sin` with f ≤ 1 Hz: 4 amplitudes
× 5 frequencies. Each test enters as its entire measured history, rolled out
from z(0) = 0 with Euler and adaptive sub-steps. Settings of Table 6:
population 60, depth 6, at most 20 nodes, no parsimony. Each evaluation has a
540 s limit.

**Published run.** Four stages:

1. **Zener baseline** (`zener`): fit of the prescribed form k·A² with both
   moduli, on 2026-05-16, in 35 min. Rounded to two decimals, it gives the
   start of the baseline: 3.42 A², G₁ = 0.92, G∞ = 2.50.
2. **Searches** (`search`), 10 trials each, tracker `latch`:
   - F, full grammar, on 2026-05-21: 15 h per trial (18 h at most);
   - R-20, compositions disabled and otherwise as F, on 2026-07-31: 19 h per
     trial (28 h at most).
3. **Recovery** (`recover`): with the tracker `latch`, the saved best of a
   trial can pair the fitness of its best state with a worse expression and
   worse moduli, so the best states were recovered from the trial logs on
   2026-10-04. One trial (R-20, trial 8) was rerun to print every generation.
   `scripts/recover_best_states.py` explains the procedure; on the published
   logs it reproduces `recovered.json` field by field.
4. **Final step** (`final`): from the recovered states and the final
   populations of F and R-20 (2026-10-09), and from the Zener start
   (2026-10-06). Each optimization has a 3 h wall-clock limit.

**Published outputs.**

- `experimental_sin_all_amp_advanced_20260516_103321`: the Zener fit.
- `experimental_sin_all_amp_montecarlo_20260521_124833`: the F search.
- `experimental_sin_all_amp_montecarlo_20260731_175110`: the R-20 search.
- `rebuttal_5a_recovered/recovered.json`: the recovered states.
- `rebuttal_polish_prescreen_20261009_141742`: the final step of F and R-20
  (Table 13).
- `rebuttal_polish_20261006`: the final step of the Zener baseline
  (`Zener_k*.json`).

**Scripts.**

- `experimental.sh` runs the stages `zener`, `search`, `recover` and `final`.
  - Its searches print every generation (`--log-every 1`), which changes only
    the log.
  - The Zener fit runs with a 7200 s limit per evaluation instead of the
    recorded 60 s. The code of 2026-05-16 did not enforce that limit.
- `final_step_experimental.sh` repeats the final step from the published
  searches and recovered states.

**Reproducibility.** Two limits are measured in wall-clock time, so repeating
this experiment on another machine, or under another load, does not give the
same results bit for bit:

- In the searches, 540 s per evaluation: a different set of candidates can
  time out.
- In the final step, 3 h per optimization, which 34 of the 66 published
  optimizations of F and 50 of the 87 of R-20 reached.

## Frozen moduli

**Purpose.** Test whether the moduli are identifiable (Section 5.2). The
identification of F is repeated with both moduli frozen, G∞ = 1.2 and
G₁ ∈ {1.6, 2.0, 2.4}, 10 trials each.

**Published run.**

- The search ran on 2026-08-28, taking 6.3 h per trial (12 h at most). It was
  one command: with `--no-tune-e1`, `--E1 2.0` runs G₁ = 1.6, 2.0 and 2.4.
- The final step was applied on 2026-10-09, from the saved best and the final
  population of each trial, with the moduli kept frozen. Each optimization
  has a 3 h limit, which 50 of the 252 reached.

**Saved best states.** The search ran with the tracker `latch`, and, unlike
F and R-20, its best states were not recovered from the logs: the final step
started from the saved best of each trial. Its first optimization re-evaluates
that state (`f_init` of the `_s0_k0` records, written beside the error the
search reported, `reported`). In 26 of the 30 trials the two agree to within
10⁻³. In four they do not:

| trial | reported by the search | saved state re-evaluated | after the final step |
|---|---|---|---|
| G₁ = 1.6, trial 2 | 0.1305 | 0.4374 | 0.1304 |
| G₁ = 2.0, trial 10 | 0.1772 | 0.1802 | 0.1590 |
| G₁ = 2.4, trial 1 | 0.2477 | 0.2677 | 0.2362 |
| G₁ = 2.4, trial 3 | 0.2420 | 0.2437 | 0.2326 |

In these four trials the reported error is lower than every best state the
log printed (it prints every second generation), so the state that earned it
cannot be read from the log. Only a rerun of the trial could look for it, and
a rerun does not repeat the trial exactly, because the 540 s limit per
evaluation is wall-clock. In two other trials the log shows a better state
than the saved one, and it was not recovered either: G₁ = 2.0, trial 6 (0.1773
in the log, 0.1848 saved) and G₁ = 2.4, trial 7 (0.269 in the log; the saved
state fails to integrate).

The best errors of Section 5.2 for G₁ = 1.6 (0.126) and G₁ = 2.4 (0.229) come
from trials whose saved state agrees with the search. The best for G₁ = 2.0
(0.159) comes from trial 10, one of the four: there the final step started
from a state worse than the one the search had found, so a start from that
state might have given a lower error. Across the ten trials of this arm the
final step reached 0.159 to 0.175, against 0.074 with the moduli identified
together with the potential.

**Published outputs.** `experimental_sin_all_amp_montecarlo_20260828_151748`
(the search) and `rebuttal_C8c_polish_prescreen_20261009_141742` (the final
step).

**Scripts.** `frozen_moduli.sh` runs the `search` and `final` stages, and
`final_step_experimental.sh` repeats the final step.

## Figures

`paper/figures/make_figures.sh` draws the figures of the paper into
`paper/figures/pdf/`, in seconds, from `paper/figures/data`, `paper/results` and
`data/experimental_sin`. `paper/figures/data` holds what the figures of
Section 4 are drawn from: the potential of trial 1 of the published final
steps of E1, E2 and E3, integrated again on its dataset.
`TAG=... paper/figures/export_data.sh` rewrites it after
`final_step_synthetic.sh` has regenerated the datasets with that `TAG`.
Drawn with the versions of `requirements-paper.txt` (matplotlib 3.7.5), the
ten figures are identical to those of the revised manuscript, pixel for pixel
at 300 dpi.

## Grammar statistics

**Purpose.** Table 4: the structure of the initial population the grammar
generates, without the node limit and with the limits of the synthetic and
experimental searches.

**Published run.** 2026-05-25. The command was not recorded: 20,000 draws with
seed 42 reproduce every value of the table, and of the text around it (at most
8 additive terms without the limit; 99% and 85% of single-term individuals
with it). The script's default, 5,000 draws, gives values within two points of
them.

**Script.** `grammar_statistics.sh`, about 15 minutes.
