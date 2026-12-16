# The choices of the paper, and how to run the method anew

This page collects the choices behind the published results: the settings of
the method, and the choices that come from the order in which the experiments
were run. It then explains the two ways of running the code:

- **Replicating the paper** (`experiments/`): the published runs repeated in
  their stages, with the behaviour of the code of their time. This is what
  reproduces the published numbers (see [reproducing.md](reproducing.md)).
- **Running the method anew** (`recommended/run.sh`): the same experiments,
  each in one pass, with the settings recommended today. This is not a
  replication. These runs have not been made at full scale: a reduced test
  (two trials, one generation) only checks that every command runs and that
  the tables can be read from the outputs. How their results compare with
  the published ones is therefore not known.

To apply the method to other data, start from `recommended/run.sh`: it shows
the recommended options for each kind of data the paper uses.

## 1. Settings of the method

The settings of the searches are those of Table 6 of the paper; `gears/config/presets.py`
holds them as the presets `trivial_synthetic_v2_nm_restart` (synthetic) and
`trivial_lite_nm_restart` (experimental). The choices behind them:

| Choice | Synthetic | Experimental | Why |
|---|---|---|---|
| Grammar size | depth 3, at most 12 nodes | depth 6, at most 20 nodes | the synthetic ground truths are short; the experimental potential is unknown and may need longer expressions. Table 4 shows what each limit does to the initial population. |
| Population, local-search iterations | 50, 120 | 60, 200 | larger budget for the larger grammar |
| Parsimony | 0.01 per node | 0 | the experimental candidates are compared by their error alone |
| Moduli | fixed at the values that generated the data | identified with the potential (start G∞ = 1.2, G₁ = 2.0 MPa) | in the experiment the moduli are unknown (Section 5) |
| Objective | E1, E2: storage and loss moduli G′, G″ (sinusoidal protocol). E3, E4: nRMSE of the stress over the steady-state cycle (triangular protocol) | nRMSE of the stress over the full measured histories, from z(0) = 0 | the first harmonic discards the kink at the yield threshold, so the yield benchmarks use the stress itself (Section 4.2) |
| Integrators | data RK4, 64 points per cycle; fitness explicit Euler, 128 points per cycle | Euler with adaptive sub-steps | the mismatch avoids the inverse crime and keeps each evaluation cheap; it costs a coefficient bias of 0.4–1.7 %, which matching the integrators removes (Section 4.2, `experiments/bias_decomposition.sh`) |
| Time limit per evaluation | 7200 s | 540 s | see "Time limits" below |
| Trials | 5 per noise cell, 45 per potential | 10 per arm | seeds derived from base seed 42 |
| E4 only | population 75, Macaulay exponents {1, 2, 3} | | with three exponents the Macaulay individuals split three ways; 75 restores about as many born with each exponent as 50 gives with two |

**Final step** (Section 3.3, `gears/models/symbolic/polish.py`). After the
search, the distinct structures among the best 10 % of the final population,
and that of the best individual found, are re-optimized with Nelder–Mead from
three starting points, with a budget of 500 evaluations (1500 with five or
more free parameters). The moduli are re-optimized only where the search
identified them. In the experimental objective the flow rule must be finite
and below 10⁶ on 41 points of the data range, as in the search (since
2026-10-09).

## 2. Choices that come from the order of the experiments

The experiments were run over five months, while the code was being
corrected and extended, and several choices of the published runs follow from
that order. The scripts of `experiments/` set every one of them back to the
behaviour of the published runs.

| Date | Event | Consequence for the published runs |
|---|---|---|
| 2026-05-16 | Zener fit (experimental baseline) | its recorded time limit, 60 s, was not enforced by the code of that day |
| 2026-05-18 | the time limit per evaluation is enforced (it had been absorbed by the constant tuner); in the same change the tracker of the best state starts re-tuning it in place (`latch`) | all later searches have an enforced limit and the tracker `latch` |
| 2026-05-21, 2026-07-31 | experimental searches F and R-20 | tracker `latch`, limit 540 s |
| 2026-08-28 | synthetic searches E1–E3 re-run on the same data and seeds with an enforced limit of 7200 s; frozen-moduli search | tracker `latch`, Macaulay threshold initialized from the elastic bound |
| 2026-09-02 | E4 searches | as above |
| 2026-09-18 | the Macaulay threshold is initialized from the measured force range by default | the published synthetic runs keep the elastic bound (`legacy`) |
| 2026-10-04 | tracker `copy`; best states of F and R-20 recovered from their logs; severe out-of-library searches | |
| 2026-10-06 to 10-09 | the final step is added and applied to every identification | see "Final step applied afterwards" |
| 2026-10-10 | tracker `rescore` becomes the default | used by no published run |

**Final step applied afterwards.** The final step was added during the
revision, when most searches had already been run. It was applied to the
final populations the searches had saved, with the command of the search plus
`--polish-from` (E1–E4, severe out-of-library arms), and by scripts for the
experimental searches (`scripts/final_step_experimental.py`,
`scripts/final_step_frozen_moduli.py`). The searches run after it existed (E2
exponent sweep, benign out-of-library arms) include it with `--polish-final`.
The step is the same in both cases: it starts from the saved final population
and the best individual found.

**Tracker of the best state.** With `latch`, each generation re-tunes the
tracked best in place and keeps the lower of the old and new errors, so the
saved best can pair the error of the best state with a worse expression and
worse moduli. The search itself is unaffected: selection and elitism work on
the population. Only the reported best can be wrong. `copy` (2026-10-04)
re-tunes a copy and adopts it only if it improves. `rescore` (2026-10-10)
also rescores the tracked best each generation with the current parsimony
coefficient, which grows from zero over the first generations: without it, a
best found early keeps a score with little or no charge for its size and can
outrank better individuals to the end of the run. For the experimental
searches, which have no parsimony, `copy` and `rescore` coincide. Before the
final step, the best states of F and R-20 were recovered from their logs
(`scripts/recover_best_states.py`); those of the frozen-moduli run were not
(`experiments/README.md`, "Frozen moduli").

**Initialization of the Macaulay threshold.** The threshold c of a new
⟨|A| − c⟩ term is drawn below an upper bound. The published synthetic runs
use the elastic bound (G∞ + G₁)·max|ε|, which exceeds the largest force in
the data by however much the material flows: within 1 % on the E3 sweep, but
2.6 times too large for E4 at q = 3, where 62 % of the Macaulay candidates
were born with a threshold above every force in the data and so with a flat
objective. The default since 2026-09-18 is the measured range max|A|, which
is exact. The severe out-of-library arms, which exclude the bracket, ran with
it; the benign arms were run with both and gave the same results.

**Time limits.** The limit per evaluation stops pathological candidates
(stiff or diverging flow rules). In the submitted version the synthetic
searches declared 300 s, which the code did not enforce; the synthetic
searches were then re-run with an enforced limit of 7200 s. That value was
chosen not to bind: the measured time per candidate was 1000–1500 s at
σ_Y = 1 and, from the published runtimes, about 4400 s at σ_Y = 5. The
experimental searches ran after the correction with 540 s, which does bind:
some candidates are stopped and discarded. R-20 and the frozen-moduli run use
the same 540 s as F, so that they are compared with F at equal search budget. Because the limits are
wall-clock, which candidates they stop depends on the speed and load of the
machine: the experimental searches cannot be repeated bit for bit. The
experimental final-step scripts add a limit of 3 h per optimization, for the
same reason equally machine-dependent.

**Other choices of this kind.** The Zener baseline was fitted with its moduli
and then started from the fitted values rounded to two decimals (3.42 A²,
G₁ = 0.92, G∞ = 2.50 MPa) in the final step. The frozen-moduli run is a single
command: with the moduli frozen, `--E1 2.0` runs G₁ = 1.6, 2.0 and 2.4 MPa. The
statistics of Table 4 use 20,000 draws from the grammar with seed 42.

## 3. Replicating the paper or running the method anew

| | Replicating (`experiments/`) | Running anew (`recommended/run.sh`) |
|---|---|---|
| Aim | repeat the published runs | apply the method as it stands to the same experiments |
| Stages | as published: search, then final step on the saved populations; for the experiment also the recovery of the best states from the logs | one run per experiment, search and final step together (`--polish-final`) |
| Tracker of the best state | `latch` or `copy`, as published | `rescore` (default): the saved best is the best state reached, no recovery needed |
| Macaulay threshold | elastic bound, as published | measured range (default) |
| Experimental final step | separate scripts, 3 h limit per optimization | inside the run, no wall-clock limit: it stops after its budget of evaluations |
| Time limit per evaluation | 7200 s synthetic, 540 s experimental | the same |
| Data, seeds, trials, Table 6 | as published | the same |
| Results | the published ones: exactly from the published outputs (level 1); the final steps repeated from the published populations (level 2) can differ in the last bits, and in a few places by more ([reproducing.md](reproducing.md), "Notes for re-running"); the full searches (level 3) have not been repeated at full scale, and because of the time limits they cannot be repeated bit for bit | not known: not run at full scale |
| Tables | `python paper/tables.py --level 3 --tag TAG` | `python paper/tables.py --recommended --tag TAG` |

Commands:

```bash
LEVEL=3 TAG=run1 experiments/all.sh        # replication, every stage (days)
TAG=new1 recommended/run.sh                # the method anew, every experiment (days)
BENCHES="E3 E4" TAG=new1 recommended/run.sh
python paper/tables.py --recommended --tag new1
```

`recommended/run.sh` takes the variables of `experiments/` (`TAG`,
`NUM_WORKERS`, `PYTHON`, `DRY_RUN`) and `BENCHES`, a subset of
`E1 E2 E2_sweep E3 E4 out_of_library experimental frozen_moduli`. It does not
run the coefficient-bias decomposition or the grammar statistics, which are
analyses of the published runs rather than identifications.

**Computing time.** About that of level 3 of `experiments/`, except the
experimental final step: without the 3 h limit it runs to its budget of
evaluations, which, estimated from the published records, takes about a day
per trial of F and R-20 in one process (up to about two). `--polish-workers N`
spreads the structures of a trial over N processes.

**Two choices that remain open.** Running anew keeps the experimental limit
of 540 s per evaluation, the value of the paper. It binds, so the
experimental searches still depend on the machine; a limit that does not bind
would remove that dependence, at a cost in time that has not been measured.
The experimental final step without a wall-clock limit is independent of the
machine but long; the published 3 h limit is the alternative.

The comparison in this section is between procedures, not results: the
differences listed are those of the commands and of the code paths they
take. Running `recommended/run.sh` at full scale and comparing its tables with
those of the paper is the way to measure what the differences change.
