# GEARS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25295594.svg)](https://doi.org/10.5281/zenodo.25295594)

**G**rammar-based **E**volutionary **A**dmissible **R**egression for **S**ymbolic potentials

*Symbolic regression of dissipation potentials that are thermodynamically
admissible by construction.*

Companion code of

> F. Califano and J. Ciambella, *Discovering Thermodynamically Admissible
> Dissipation Potentials via Grammar-Based Symbolic Regression*,
> [arXiv:2605.31532](https://arxiv.org/abs/2605.31532) (2026).

Results, tables and figures refer to the revised version of the paper;
arXiv:2605.31532v1 is the first version.

## The idea

Inelastic materials dissipate energy, and a constitutive law must never create
it. Within the framework of generalized standard materials, an internal
variable z evolves as ż = ∂φ\*/∂A, where A is its thermodynamic force and
φ\*(A) the dual dissipation potential. If φ\* is convex, non-negative and zero
at the origin, the dissipation is non-negative for every process. Discovering
a constitutive law from data then means finding a function with these three
properties, and writing it down. Generic symbolic regression does not
guarantee the properties, and a neural network does not give a formula.

GEARS searches only among functions that have the properties. Its grammar
builds expressions from admissible primitives (|A|^p, cosh(aA) − 1,
log cosh(aA), the Macaulay bracket ⟨|A| − σ_Y⟩^p and others), positive sums
of them, and compositions with convex, non-decreasing outer functions, so
that every expression it can generate is admissible. Genetic programming
evolves a population inside the grammar: crossover and mutation never leave
it, and the constants are tuned under the constraints that keep it. Each
candidate is scored by integrating its flow rule over the measured strain
history and comparing the predicted stress with the data. A final step
re-optimizes the best structures. Every candidate of every generation is
thermodynamically admissible, and the result is an explicit formula.

```mermaid
flowchart LR
    G["Convex grammar"] --> P["Population of admissible potentials"]
    P --> R["Integrate the flow rule over the strain history"]
    D["Measured strain and stress"] --> R
    R --> F["Fitness: predicted vs measured stress"]
    F --> E["Selection, crossover, mutation, constant tuning (inside the grammar)"]
    E --> P
    F --> S["Final step on the best structures"]
    S --> O["Explicit admissible potential"]
```

## What it finds

**Synthetic benchmarks** (Section 4 of the paper), with known ground truth,
under process and measurement noise:

| Benchmark | Ground truth φ\*(A) | Result |
|---|---|---|
| E1, Newtonian viscosity | A²/(2η) | the exact quadratic in 31 of the 45 trials of the noise grid, an equivalent power law (\|p̂ − 2\| < 0.05) in 13 more |
| E2, power law | (c/q)\|A\|^q, q = 3 | a power law with \|q̂ − 3\| < 0.15 in 42 of the 45 trials of the noise grid; q = 1.5, 2 and 3 recovered in every noise-free trial |
| E3, Bingham viscoplasticity | ⟨\|A\| − σ_Y⟩²/(2η) | the yield threshold σ_Y = 1, 2.5 and 5 recovered as 1.001, 2.503 and 5.002, in every trial |
| E4, Perzyna kinetics | (c/q)⟨\|A\| − σ_Y⟩^q, q = 1, 2, 3 | the ground-truth structure in 4 of 5 trials for each q |
| Out of library | the needed primitive removed | a missing power law is rebuilt through compositions at the same error; a missing yield threshold is imitated by smooth functions, but its value is lost |

![E2: loops of the target and of the discovered potential](docs/img/e2_power_law.png)
*E2, power law (Fig. 7): stress–strain loops of the target and of the
discovered potential, noise-free (top) and with the highest noise (bottom).*

![E3: the yield threshold recovered for three values](docs/img/e3_bingham.png)
*E3, Bingham (Fig. 9): the discovered potential reproduces the yield at
σ_Y = 1, 2.5 and 5.*

**Experiment** (Section 5). Twenty oscillatory shear tests on a silicone
elastomer filled with carbonyl iron, at strain amplitudes 0.02–0.08 and
frequencies 0.1–1 Hz, with the elastic moduli identified together with the
potential. Ten independent searches all reach an error (nRMSE) of
0.0740–0.0743, against 0.1064 for a linear Zener model fitted with the same
optimizer, and all return the same moduli (G∞ ≈ 2.56 MPa,
G₁ = 1.31–1.35 MPa). The
potentials differ in form, such as (log cosh 14.0A)^2.18 or 1.72·10⁴ |A|^4.31,
but agree over the range of the data, and they reproduce the softening of the
dynamic moduli with amplitude. Without compositions the error is the same, so
this dataset does not need them. With the moduli frozen at other values the
error rises to 0.126–0.229, evidence that the data constrain the moduli.

<p align="center"><img src="docs/img/experimental_loops.png" width="520" alt="Experimental loops: measurement, Zener and discovered potential"></p>

*Experiment (Fig. 12): last-cycle loops of the measurements, of the linear
Zener model and of a discovered potential.*

## The package

### Installation

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # recent versions
pip install -r requirements-paper.txt    # or: the versions of the published runs
```

`requirements-paper.txt` is the environment of the published runs (numpy
1.26.4, scipy 1.15.3, sympy 1.14.0, matplotlib 3.7.5). It installs from binary
packages on Python 3.10, the version of the runs, and also on Python 3.12.
With it, the figures are identical pixel for pixel to those of the paper.

Run every command from the repository root.

### Quick start

```bash
python paper/tables.py                   # the tables of the paper, from its outputs (seconds)
paper/figures/make_figures.sh            # the figures of the paper (seconds)
BENCHES=E3 TAG=new1 recommended/run.sh   # run the method on a benchmark (hours per trial)
```

Each benchmark has a command-line entry point in `gears/cli/trivial/`
(`--help` lists the options). `recommended/run.sh` shows the recommended
options for each kind of data the paper uses. To apply the method to other
measurements, start from the experimental entry point,
`run_experimental_sin_benchmark.py`, and its loader,
`gears/data/experimental_sin_loader.py`.

### Layout

| Path | Content |
|---|---|
| `gears/` | the package: data generation, grammar and GP search, final step, time integration, metrics |
| `gears/cli/trivial/` | one command-line entry point per benchmark |
| `experiments/` | one script per experiment of the paper, in the stages and with the settings of the published runs; [experiments/README.md](experiments/README.md) describes each experiment |
| `recommended/` | `run.sh`: the same experiments run anew, each in one pass, with the settings recommended today (not a replication) |
| `docs/` | `reproducing.md` (replicating the paper in detail), `choices.md` (the choices of the paper; replicating vs running anew), `img/` (the figures of this page) |
| `scripts/` | the stages the experimental identification adds to the search (recovery of the best states, final step), the coefficient-bias decomposition, and helpers |
| `paper/results/` | the per-trial outputs of the runs that produced the paper: searches (`montecarlo_*_<date>_<time>`) and final steps (`..._polish_...`, `..._regen_...`) |
| `paper/tables.py` | recomputes the tables of the paper from `paper/results/` |
| `paper/figures/` | draws the figures of the paper; `data/` holds what they are drawn from, `export_data.sh` rewrites it from the runs |
| `data/experimental_sin/` | the oscillatory shear measurements of Section 5 |

### About this code

This is the research code that produced the results of the paper, reduced to
the modules and scripts that the experiments of the paper use. **It has not
been refactored.** The large modules, `gears/train/sr_baseline.py` and
`gears/models/symbolic/gp_potential.py`, still contain options that the paper
does not use; they are kept unchanged so that the code is the code that
produced the published results.

### Experimental data

`data/experimental_sin/` holds the oscillatory shear tests of Section 5: a
polydimethylsiloxane matrix (Sylgard 184) filled with carbonyl iron powder at
30 vol%, double-shear specimens, Zwick Z250 universal testing machine, ten
sinusoidal cycles per test sampled at 100 Hz.

- File name `A<a>_F<f>_C<n>.txt`: amplitude label `a`, drive frequency `f` in
  Hz, `n` cycles. The labels 0.1, 0.2, 0.3, 0.4 correspond to the nominal shear
  strain amplitudes γ₀ = 0.02, 0.04, 0.06, 0.08.
- Layout: 10 metadata lines, 1 column header, then tab-separated columns
  `Test time [s] | Standard travel | spostamento (displacement) [mm] | Standard force [N]`.
- Conversion used by the loader (`gears/data/experimental_sin_loader.py`):
  γ = displacement / 4 mm, τ = force / 800 mm² (τ in MPa).
- The paper uses the 20 tests with f ≤ 1 Hz; the folder holds the whole
  campaign (46 tests, up to 3 Hz).
- The files are as exported by the testing machine, except for the first
  metadata line, which held a local file path and has been replaced by a
  description of the specimen.

## Reproducing the paper and re-running

Every table and figure of the paper can be recomputed from this repository,
at three levels: from the published outputs in seconds, the final step from
the published searches in hours, and every experiment from scratch in days.

- [docs/reproducing.md](docs/reproducing.md): the three levels and their
  commands, notes for re-running on another machine, and notes on the
  published outputs.
- [experiments/README.md](experiments/README.md): each experiment, its data,
  how and when its published runs were made, and which script repeats which
  stage.
- [docs/choices.md](docs/choices.md): the choices of the paper, those that
  follow from the order in which the experiments were run, and how running the
  method anew with today's settings differs from replicating it.

## Citing

If you use GEARS or its data, please cite:

```bibtex
@misc{califano2026gears,
  author        = {Califano, Federico and Ciambella, Jacopo},
  title         = {Discovering Thermodynamically Admissible Dissipation Potentials
                   via Grammar-Based Symbolic Regression},
  year          = {2026},
  eprint        = {2605.31532},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2605.31532},
  url           = {https://arxiv.org/abs/2605.31532}
}
```

To cite the code, use its Zenodo DOI, which resolves to the latest version and
lists every release:

```bibtex
@software{califano_ciambella_gears_code,
  author    = {Califano, Federico and Ciambella, Jacopo},
  title     = {{GEARS}: Grammar-based Evolutionary Admissible Regression for
               Symbolic potentials},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25295594},
  url       = {https://doi.org/10.5281/zenodo.25295594}
}
```

The version that accompanies the published paper will be the release labelled
`paper-version`. GitHub's "Cite this repository" button reads the same
information from `CITATION.cff`.

## License

The code, the published outputs and the figures are licensed under the MIT
License (`LICENSE`). The experimental measurements in `data/experimental_sin/`
are licensed under CC BY 4.0 (`data/experimental_sin/LICENSE`).
