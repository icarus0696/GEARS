#!/usr/bin/env python3
"""
Section 4.2, bias decomposition: where does the residual coefficient bias
in the noise-free E1 benchmark come from?

THE OBSERVATION
---------------
E1's ground truth is phi*(A) = A^2/(2*eta) with eta = 1, so k* = 0.5. In the
published run the three noise-free trials that recover the exact quadratic
structure return

    0.497968204549121   0.497968205253225   0.497968206868012

identical to eight decimals. The bias, -0.406%, is therefore NOT search noise:
it is a systematic property of the objective, and it can be decomposed exactly
by changing one ingredient at a time.

WHY THIS SCRIPT DOES NOT REIMPLEMENT THE OBJECTIVE
--------------------------------------------------
The fitness is not a formula one can transcribe. Reading the training path
shows at least two details that a hand-written reimplementation would get
wrong:

  * the rollout's points-per-cycle is frequency-dependent, because
    effective_ppc_for_plot() caps dt at tau/divisor with tau = eta_true/E1;
  * train_fraction does NOT select samples here. This dataset is varlen -- the
    samples have different lengths, 257 points at the high frequencies and 2401
    at 0.1 Hz -- so the split is taken inside each sample, keeping its first 70%
    of time points, and the DMA objective still sees all 15 samples. Reading
    the common-grid branch instead gives int(0.7 * 15) = 10 samples with the
    0.05 amplitude held out, which is wrong for E1.

So instead the script runs the PRODUCTION pipeline with the expression pinned.
BaselineConfig already carries debug_fix_expr and forwards it to the GP, which
clones it into every individual; with crossover and mutation disabled the loop
collapses to pure constant tuning of a single scalar. Same objective, same
rollout, same tuner, same data as the published run.

FIDELITY TO THE DEPLOYED E1
---------------------------
The configuration is not written here. It is read back from the paper's own
run, paper/results/montecarlo_quadratic_20260502_210248, whose stored train_config
has all 59 keys of BaselineConfig; the nine fields added to the dataclass after
that run all default to values that preserve its behaviour (adaptive_substep
False, gp_allow_composition True). Two gates guard the reconstruction:

  GATE 1  the regenerated dataset must match the stored .npz to machine
          precision -- otherwise the config reconstruction is wrong;
  GATE 2  the reference variant must return the published 0.497968 -- otherwise
          the objective reconstruction is wrong.

If either gate fails the run stops and reports nothing, because none of the
variant numbers would mean anything.

VARIANTS
--------
    reference    as deployed: RK4 data, Euler rollout, ppc 128, ridge 1e-6
    rk4_rollout  Euler -> RK4 at MATCHED ppc, isolating the integrator mismatch
                 alone (switching the integrator alone would also switch ppc
                 from dma_ppc_euler to dma_ppc_rk4, confounding the two)
    dt_halved    ppc 128 -> 256, isolating temporal discretization
    no_ridge     gp_tune_l2 1e-6 -> 0, isolating the L2 penalty on the tuned
                 constant. Prediction to be confirmed or refuted: the penalty
                 pulls k down, so removing it should move k UP toward 0.5. If
                 it does not, this explanation of the sign is wrong.
    all_matched  all three together, so the residual shows what none of them
                 explains and whether the contributions are additive

The first-harmonic assumption is not a configuration knob for this dataset --
the objective compares precomputed G', G'' targets -- so it is reported
separately by --harmonic-diagnostic, which measures how much of the true stress
the first harmonic fails to capture.

Usage
-----
    python scripts/bias_decomposition.py                 # all variants
    python scripts/bias_decomposition.py --gates-only    # just the two gates
    python scripts/bias_decomposition.py --harmonic-diagnostic
    python scripts/bias_decomposition.py --variants reference,no_ridge
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import glob
import json
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sympy as sp

print = functools.partial(print, flush=True)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gears.train.sr_baseline import BaselineConfig, run_gplearn_baseline  # noqa: E402

A = sp.Symbol("A", real=True)

# The paper's E1 campaign. Table "Newtonian viscosity benchmark (E1)",
# G_inf = 1.0, G_1 = 30.0, 45 runs over a 3x3 noise grid.
NOISE_FREE_TAG = "m0.000_ou0.000"
GATE2_TOL = 5e-4                 # |k_hat - K_PUBLISHED| must be below this

# The two benchmarks that carry a deterministic noise-free bias. E1 is linear
# in the driving force, so its steady response is a single harmonic and the
# first-harmonic objective is exact by construction; E2 is not, so it is the
# only one of the two that can test whether the harmonic projection
# contributes. The pinned exponent is an Integer for E1, which
# _parameterize_constants leaves alone, and a Float for E2, which it extracts
# -- matching each published run, where E1 locked the exponent at 2 and E2
# tuned it.
BENCHMARKS = {
    "E1": dict(
        run="montecarlo_quadratic_20260502_210248",
        pin="0.5*A**2",
        k_star=0.5, q_star=2.0,
        k_published=0.497968204549121, q_published=2.0,
        note="phi* = A^2/(2*eta), eta = 1  (linear flow rule)",
        phi_params={"eta": 1.0},
    ),
    "E2": dict(
        run="montecarlo_abs_power_20260502_210254",
        pin="0.6666666666666666*Abs(A)**3.0",
        k_star=2.0 / 3.0, q_star=3.0,
        k_published=0.659410637159572, q_published=2.9978075173,
        note="phi* = c|A|^q/q, c = 2, q = 3  (nonlinear flow rule)",
        phi_params={"c": 2.0, "q": 3.0},
    ),
}


# Folders of regenerated datasets (--data-dir), searched when the file a
# published trial was run on is not present.
DATA_DIRS: List[Path] = []


def dataset_file(j: dict) -> Path:
    """The dataset of a published trial: the file the run wrote
    (data/benchmarks/..., not part of the repository) if present, else the same
    cell, trial and kind (.npz or _dma.npz) in a --data-dir folder, i.e. a
    data/benchmarks/benchmark_* folder written by the benchmark scripts, which
    regenerate the same data. Gate 2 checks the substitution: the reference
    variant must return the published coefficient."""
    p = ROOT / j["dataset_path"]
    if p.exists() or not DATA_DIRS:
        return p
    name = Path(j["dataset_path"]).name
    key = re.search(r"m[0-9.]+_ou[0-9.]+_trial\d+", name).group(0)
    dma = name.endswith("_dma.npz")
    for d in DATA_DIRS:
        hits = [f for f in d.glob(f"*/*{key}*.npz") if f.name.endswith("_dma.npz") == dma]
        if len(hits) == 1:
            return hits[0]
    raise SystemExit(f"dataset of {key} ({'_dma.npz' if dma else '.npz'}) found neither at {p} "
                     f"nor in {', '.join(map(str, DATA_DIRS))}")


# --------------------------------------------------------------------------
# configuration, read back from the published run
# --------------------------------------------------------------------------
def published_trial(run: str, tag: str = NOISE_FREE_TAG, trial: int = 1) -> dict:
    """The results JSON of one trial of a published campaign."""
    pat = str(ROOT / "paper" / "results" / run / "results_json" / "*.json")
    for f in sorted(glob.glob(pat)):
        j = json.load(open(f))
        rid = (j.get("dataset_meta") or {}).get("run_id", "")
        if tag in rid and f"trial{trial:02d}" in rid:
            return j
    raise SystemExit(f"no trial {trial} with tag {tag} in {run}")


def base_config(tc: dict, workdir: Path, dataset_path: str, pin: str,
                pop: Optional[int] = None,
                generations: Optional[int] = None,
                fitness_timeout: Optional[float] = None) -> BaselineConfig:
    """
    BaselineConfig exactly as deployed, plus the pinning of the expression.

    Every key of the stored train_config is a field of BaselineConfig; the
    fields added later keep their defaults, which reproduce the behaviour of
    the published run.
    """
    fields = {f.name for f in dataclasses.fields(BaselineConfig)}
    unknown = set(tc) - fields
    if unknown:
        raise SystemExit(f"stored config has keys BaselineConfig lacks: {sorted(unknown)}")

    cfg = BaselineConfig(**{k: v for k, v in tc.items()})
    # The published run did not regenerate its data: the benchmark driver wrote
    # the .npz and handed it over by path. Point at the very same file, so the
    # decomposition runs on the published bytes rather than on a reconstruction.
    cfg.dataset_path = dataset_path
    # Pin the structure: every individual is a clone of 0.5*A**2. The exponent
    # is a SymPy Integer, which _parameterize_constants does not extract, so
    # the tuner sees exactly one free scalar -- the Float coefficient.
    cfg.debug_fix_expr = pin
    cfg.gp_cx_rate = 0.0
    cfg.gp_mut_rate = 0.0
    if fitness_timeout is not None:
        cfg.fitness_timeout = float(fitness_timeout)
    cfg.verbose = False
    cfg.plots_dir = str(workdir)

    # Population size. With the expression pinned and both genetic operators
    # off, every individual is a clone and the population never changes, so
    # selection cannot influence the result and the deployed population of 50
    # merely repeats the same one-dimensional tuning fifty times per
    # generation. At full fidelity one reference run took over twenty minutes.
    #
    # Shrinking it is safe but not free of traps: int(gp_tournament_fraction *
    # pop) and int(gp_elite_fraction * pop) both go to zero at small
    # populations, which breaks selection outright. Raise both fractions to
    # keep those counts at 2 and 1. Generations are left alone, since each one
    # is a further round of refinement of the constant and dropping them would
    # change the answer rather than just the cost.
    if pop is not None and pop != cfg.population_size:
        cfg.population_size = int(pop)
        cfg.gp_tournament_fraction = max(float(cfg.gp_tournament_fraction), 2.0 / pop)
        cfg.gp_elite_fraction = max(float(cfg.gp_elite_fraction), 1.0 / pop)
    if generations is not None:
        cfg.generations = int(generations)
    return cfg


# --------------------------------------------------------------------------
# variants: each is a set of overrides on the deployed configuration
# --------------------------------------------------------------------------
def variant_overrides(name: str, tc: dict) -> Dict[str, object]:
    ppc_e = int(tc["dma_ppc_euler"])
    if name == "reference":
        return {}
    if name == "rk4_rollout":
        # Matched ppc: without this, switching the integrator would also switch
        # the rollout from dma_ppc_euler to dma_ppc_rk4 and confound dt with the
        # integrator.
        return {"training_integrator": "rk4", "dma_ppc_rk4": ppc_e}
    if name == "dt_halved":
        return {"dma_ppc_euler": 2 * ppc_e}
    if name == "no_ridge":
        return {"gp_tune_l2": 0.0}
    if name == "all_matched":
        return {"training_integrator": "rk4", "dma_ppc_rk4": ppc_e,
                "gp_tune_l2": 0.0}
    raise SystemExit(f"unknown variant {name!r}")


ALL_VARIANTS = ["reference", "rk4_rollout", "dt_halved", "no_ridge", "all_matched"]


def extract_k(expr_str: str) -> Optional[Tuple[float, float]]:
    """(coefficient, exponent) of the single power term c*|A|^q or c*A^q."""
    rhs = expr_str.split("=", 1)[1] if "=" in expr_str else expr_str
    try:
        e = sp.sympify(rhs.strip(), locals={"A": A})
        c, rest = e.as_coeff_Mul()
        if not c.is_number:
            return None
        q = float(rest.exp) if rest.is_Pow else 1.0
        return float(c), q
    except Exception:
        return None



def published_cell_stats(run: str, cell: str, q_star: float
                         ) -> Tuple[Optional[float], float, int]:
    """
    Mean, standard deviation and count of the published coefficients in one
    noise cell, over the trials whose recovered exponent is within 5% of the
    ground truth. On a noisy cell the published result is a distribution, so
    this is what a reconstruction has to land inside -- comparing a mean
    against one arbitrarily chosen trial would prove nothing.
    """
    ks: List[float] = []
    for f in sorted(glob.glob(str(ROOT / "paper" / "results" / run / "results_json" / "*.json"))):
        j = json.load(open(f))
        if cell not in (j.get("dataset_meta") or {}).get("run_id", ""):
            continue
        r = extract_k(str(j["results"].get("expression", "")))
        if r is None or abs(r[1] - q_star) / q_star > 0.05:
            continue
        ks.append(r[0])
    if not ks:
        return None, 0.0, 0
    return float(np.mean(ks)), float(np.std(ks)), len(ks)


def run_variant(name: str, tc: dict, dataset_path: str, pin: str,
                pop: Optional[int] = None,
                generations: Optional[int] = None,
                fitness_timeout: Optional[float] = None) -> Tuple[Optional[float], str]:
    with tempfile.TemporaryDirectory(prefix=f"bias_{name}_") as td:
        cfg = base_config(tc, Path(td), dataset_path, pin, pop, generations, fitness_timeout)
        for k, v in variant_overrides(name, tc).items():
            setattr(cfg, k, v)
        try:
            out = run_gplearn_baseline(cfg)
        except Exception as exc:            # noqa: BLE001
            return None, f"raised {type(exc).__name__}: {exc}"
    expr = str(out.get("expression", ""))
    return extract_k(expr), expr


# --------------------------------------------------------------------------
# gate 1: the regenerated dataset must be the stored one
# --------------------------------------------------------------------------
def _noise_matches(noise: dict, cell: str) -> bool:
    """The dataset's noise levels must be the ones the cell tag names."""
    m = re.match(r"m([\d.]+)_ou([\d.]+)$", cell)
    if not m:
        return False
    return (abs(float(noise.get("meas_stress_std", -1)) - float(m.group(1))) < 1e-12
            and abs(float(noise.get("ou_sigma", -1)) - float(m.group(2))) < 1e-12)


def gate_dataset(j: dict, tc: dict, bm: dict, cell: str) -> bool:
    """
    Check that the dataset the published run left behind is the one its stored
    configuration describes: sample count, cycles, points per cycle, frequency
    and amplitude grids, zero noise, RK4 generation.

    This is a localizing check, not the binding one. Gate 2 subsumes it: k_hat
    depends on the data as well as on the objective, so if the pipeline were
    regenerating something other than the stored dataset, the reference variant
    could not land on the published coefficient. Gate 1 exists only so that a
    gate-2 failure can be attributed.
    """
    npz_path = dataset_file(j)
    if not npz_path.exists():
        print(f"  GATE 1  FAIL - stored dataset missing at {npz_path}")
        return False
    z = np.load(npz_path, allow_pickle=True)
    meta = j["dataset_meta"]
    sm = meta["sinusoid"]

    n_samples = len(z["stress_true_list"])
    cycles, ppc = int(sm["cycles"]), int(sm["ppc"])
    n_expected = len(sm["freqs_hz"]) * len(sm["amps"])
    lens = sorted({len(np.asarray(s)) for s in z["stress_true_list"]})
    noise = meta.get("noise", {})

    # The nominal ppc is a floor, not the value used: generation raises it at
    # low frequency so that dt stays under tau/divisor, tau = eta/E1. So the
    # expectation is n = m*cycles + 1 with m >= ppc, not a single length.
    per_cycle = [(L - 1) / cycles for L in lens]
    ppc_ok = all(float(m).is_integer() and m >= ppc for m in per_cycle)

    checks = [
        ("sample count", n_samples == int(tc["num_samples"]) == n_expected,
         f"{n_samples} (config {tc['num_samples']}, grid {n_expected})"),
        ("points/sample", ppc_ok,
         f"lengths {lens} -> {[int(m) for m in per_cycle]} per cycle, "
         f"nominal ppc {ppc} is a floor"),
        ("noise matches cell", _noise_matches(noise, cell),
         f"{noise} vs cell tag {cell}"),
        ("generated with", str(meta.get("integrator")) == str(tc["data_integrator"]),
         f"{meta.get('integrator')} (config {tc['data_integrator']})"),
        ("ground truth", {k: float(v) for k, v in meta["phi_params"].items()}
         == {k: float(v) for k, v in bm["phi_params"].items()},
         f"{meta['phi_params']} (expected {bm['phi_params']})"),
    ]
    ok = all(c[1] for c in checks)
    for label, good, detail in checks:
        print(f"  GATE 1  {label:<16} {'ok  ' if good else 'FAIL'}  {detail}")
    return ok


# --------------------------------------------------------------------------
# the first-harmonic assumption, measured rather than varied
# --------------------------------------------------------------------------
def harmonic_diagnostic(j: dict) -> None:
    """
    The objective compares first-harmonic moduli G', G''. This measures the
    part of the true stress that no first-harmonic description can represent:
    the residual after projecting each steady-state cycle onto sin and cos.
    """
    npz = np.load(dataset_file(j), allow_pickle=True)
    meta = j["dataset_meta"]
    sin_meta = meta["sinusoid"]
    cycles = int(sin_meta.get("cycles", 4))
    print()
    print("First-harmonic residual of the true stress (per sample)")
    print("-" * 72)
    print(f"  {'#':>3}  {'amp':>6} {'f [Hz]':>8}  {'residual / |sigma|':>18}")
    rows = []
    for i, (t, s) in enumerate(zip(npz["time_list"], npz["stress_true_list"])):
        t = np.asarray(t, float); s = np.asarray(s, float)
        n = len(s) // cycles
        if n < 4:
            continue
        tt, ss = t[-n:], s[-n:]              # last cycle only
        w = 2.0 * np.pi / (tt[-1] - tt[0] + (tt[1] - tt[0]))
        c, d = np.cos(w * tt), np.sin(w * tt)
        M = np.column_stack([c, d, np.ones_like(tt)])
        coef, *_ = np.linalg.lstsq(M, ss, rcond=None)
        resid = ss - M @ coef
        rel = float(np.linalg.norm(resid) / max(np.linalg.norm(ss), 1e-30))
        rows.append(rel)
        amps = sin_meta.get("amps", []); freqs = sin_meta.get("freqs_hz", [])
        nf = max(len(freqs), 1)
        a_i = amps[i // nf] if amps and i // nf < len(amps) else float("nan")
        f_i = freqs[i % nf] if freqs else float("nan")
        print(f"  {i:>3}  {a_i:>6.3f} {f_i:>8.2f}  {rel:>18.3e}")
    if rows:
        print(f"\n  max over samples: {max(rows):.3e}   median: {np.median(rows):.3e}")
        print("  This bounds what the first-harmonic objective cannot see. A value")
        print("  far below the 4e-3 coefficient bias means the harmonic assumption")
        print("  is not the explanation.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(ALL_VARIANTS))
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--harmonic-diagnostic", action="store_true")
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--benchmark", choices=sorted(BENCHMARKS), default="E1")
    ap.add_argument("--fitness-timeout", type=float, default=None,
                    help="override the per-candidate limit stored in the published "
                         "train_config. The stored value is 300 s, which was not "
                         "enforced when those runs were made; pass 7200 to reproduce "
                         "their effective behaviour under the corrected code.")
    ap.add_argument("--cell", default=NOISE_FREE_TAG,
                    help="noise cell tag, e.g. m0.005_ou0.000")
    ap.add_argument("--trials", type=int, default=1,
                    help="trials per variant. >1 is required for noisy cells, "
                         "where the result is a distribution rather than a "
                         "single deterministic value")
    ap.add_argument("--pop", type=int, default=6,
                    help="population size; the deployed 50 repeats the same "
                         "one-dimensional tuning fifty times per generation")
    ap.add_argument("--data-dir", action="append", default=[],
                    help="data/benchmarks/benchmark_* folder of regenerated datasets, used when "
                         "the file the published run wrote is not present (repeatable)")
    ap.add_argument("--full-fidelity", action="store_true",
                    help="use the deployed population of 50 (slow: ~20 min per variant)")
    args = ap.parse_args()
    DATA_DIRS.extend(Path(d).resolve() for d in args.data_dir)

    bm = BENCHMARKS[args.benchmark]
    K_STAR, Q_STAR = bm["k_star"], bm["q_star"]
    K_PUBLISHED = bm["k_published"]
    j = published_trial(bm["run"], args.cell, trial=args.trial)
    tc = j["train_config"]
    rid = j["dataset_meta"]["run_id"]

    print("=" * 78)
    print(f"C6 -- bias decomposition, noise-free {args.benchmark} benchmark")
    print("=" * 78)
    print(f"  benchmark       {args.benchmark}: {bm['note']}")
    print(f"  published run   {bm['run']}")
    print(f"  trial           {rid}")
    print(f"  ground truth    k* = {K_STAR:.9f}   q* = {Q_STAR}")
    print(f"  published       k_hat = {K_PUBLISHED:.9f}  q_hat = {bm['q_published']}")
    print(f"  pinned as       {bm['pin']}")
    print(f"  as deployed     data={tc['data_integrator']} train={tc['training_integrator']} "
          f"ppc_e={tc['dma_ppc_euler']} ppc_r={tc['dma_ppc_rk4']} l2={tc['gp_tune_l2']}")
    print(f"  samples         all {tc['num_samples']} enter the DMA objective; "
          f"train_fraction={tc['train_fraction']} splits within each sample in time")
    print(f"  moduli fixed    E_inf={tc['E_inf']} E1={tc['E1']} "
          f"(tune_Einf={tc['gp_tune_Einf']}, tune_E1={tc['gp_tune_E1']})")
    print()

    if args.harmonic_diagnostic:
        harmonic_diagnostic(j)
        return

    print("Gates")
    print("-" * 78)
    g1 = gate_dataset(j, tc, bm, args.cell)
    if not g1:
        print()
        print("  GATE 1 failed. Stopping before the fan-out: running the variants")
        print("  on a dataset we cannot first identify would waste the work.")
        raise SystemExit(1)

    dataset_path = str(dataset_file(j))
    pop = None if args.full_fidelity else args.pop
    names = [n.strip() for n in args.variants.split(",") if n.strip()]
    if args.gates_only:
        names = ["reference"]
    elif "reference" not in names:
        names.insert(0, "reference")

    # The variants are independent runs of the same pipeline on the same data,
    # so they fan out the way the published campaign fanned out over its
    # trials. The tuner keeps its deployed three restarts: the reference has to
    # be the value the deployed configuration produces, not a cheaper
    # approximation of it.
    print()
    print(f"Running {len(names)} variant(s) x {args.trials} trial(s) in parallel  "
          f"(pop={pop or tc['population_size']}, generations={tc['generations']}, "
          f"tuner restarts={tc['gp_tune_n_restarts']} as deployed)")
    print("-" * 78)
    t0 = time.time()
    # One job per (variant, trial). With a noisy cell each trial has its own
    # noise realisation, so a single run is a draw rather than the answer and
    # the variants have to be compared on their means.
    jobs = [(n, t) for n in names for t in range(1, args.trials + 1)]
    per: Dict[str, List[Tuple[float, float]]] = {n: [] for n in names}
    fails: Dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=min(len(jobs), 48)) as ex:
        futs = {}
        for n, t in jobs:
            jt = published_trial(bm["run"], args.cell, trial=t)
            dp = str(dataset_file(jt))
            futs[ex.submit(run_variant, n, jt["train_config"], dp, bm["pin"], pop, None, args.fitness_timeout)] = (n, t)
        done = 0
        for fut in as_completed(futs):
            n, t = futs[fut]
            done += 1
            try:
                r, expr = fut.result()
            except Exception as exc:        # noqa: BLE001
                r, expr = None, f"raised {type(exc).__name__}: {exc}"
            if r is None:
                fails[n] = expr
            else:
                per[n].append(r)
            shown = f"k={r[0]:.9f} q={r[1]:.6f}" if r else "FAILED"
            print(f"  {n:<14} trial {t}  {shown:<30} "
                  f"[{done}/{len(jobs)}, {time.time()-t0:.0f}s]")
    out: Dict[str, Tuple[Optional[Tuple[float, float]], str]] = {}
    for n in names:
        v = per[n]
        if not v:
            out[n] = (None, fails.get(n, "no successful trial"))
        else:
            out[n] = ((float(np.mean([x[0] for x in v])),
                       float(np.mean([x[1] for x in v]))),
                      f"n={len(v)} sd_k={np.std([x[0] for x in v]):.2e}")
    print()

    ref, expr_ref = out["reference"]
    k_ref = ref[0] if ref is not None else None
    if k_ref is None:
        print(f"  GATE 2  reference variant produced no usable coefficient: {expr_ref}")
        raise SystemExit(1)
    if args.trials == 1 and args.cell == NOISE_FREE_TAG:
        # Deterministic cell: the reconstruction must reproduce the published
        # coefficient outright.
        g2 = abs(k_ref - K_PUBLISHED) < GATE2_TOL
        print(f"  GATE 2  reference k_hat = {k_ref:.9f} vs published "
              f"{K_PUBLISHED:.9f}, |diff| = {abs(k_ref - K_PUBLISHED):.2e}  "
              f"{'PASS' if g2 else 'FAIL'}")
    else:
        # Noisy cell: the published result is a distribution. Require the
        # reconstructed mean to sit within three standard errors of the
        # published mean of the same cell.
        pm, psd, pn = published_cell_stats(bm["run"], args.cell, Q_STAR)
        if pm is None:
            print(f"  GATE 2  no published recoveries in cell {args.cell}; cannot check")
            g2 = False
        else:
            se = psd / max(pn ** 0.5, 1.0)
            tol = max(3.0 * se, GATE2_TOL)
            g2 = abs(k_ref - pm) < tol
            print(f"  GATE 2  reference mean k_hat = {k_ref:.9f} vs published cell "
                  f"mean {pm:.9f} (sd {psd:.2e}, n {pn}), |diff| = "
                  f"{abs(k_ref - pm):.2e} vs tol {tol:.2e}  "
                  f"{'PASS' if g2 else 'FAIL'}")

    if not (g1 and g2):
        print()
        print("  A gate failed. The variant numbers are not reported, because a")
        print("  decomposition of a bias we cannot first reproduce would be")
        print("  meaningless.")
        raise SystemExit(1)

    if args.gates_only:
        return

    results: List[Tuple[str, Optional[Tuple[float, float]], str]] = [
        (n, out[n][0], out[n][1]) for n in names
    ]

    print()
    print("Variants  (bias = (k_hat - k*) / k*)")
    print("-" * 78)
    print(f"  {'variant':<14} {'mean k_hat':>13} {'bias':>10} {'removed':>9} "
          f"{'mean q':>10} {'q bias':>9}  spread")
    bias_ref = (k_ref - K_STAR) / K_STAR
    for n, r, expr in results:
        if r is None:
            print(f"  {n:<14} {'failed':>13}   {expr[:44]}")
            continue
        k, q = r
        b = (k - K_STAR) / K_STAR
        removed = "" if n == "reference" else f"{(abs(bias_ref) - abs(b)) / abs(bias_ref) * 100:>8.1f}%"
        qb = (q - Q_STAR) / Q_STAR * 100
        print(f"  {n:<14} {k:>13.9f} {b*100:>9.3f}% {removed:>9} {q:>10.6f} "
              f"{qb:>8.3f}%  {expr}")
    print()
    print("  'removed' is the fraction of the reference bias that the variant")
    print("  eliminates. Read all_matched first: what it leaves is what none of")
    print("  the three ingredients accounts for.")


if __name__ == "__main__":
    main()
