"""
Final polishing of the structures found by the search (method step, 2026-10-06).

The search selects structures well but, with a few generations and a short
inner Nelder-Mead, it does not bring their constants and the moduli to
convergence: the same structure c|A|^p is reported anywhere between 0.108 and
0.085 on the experimental campaign depending on where the tuner stopped, and
converges to 0.074 from all of them (scripts/refine_best_structures.py).

The step: after the last generation, take the distinct structures among the
best ``frac`` of the final population, together with the structure of the best
individual found, and re-optimise each in all its constants and in both moduli
(G1 = E1, G_inf = E_inf) with Nelder-Mead from ``n_starts`` starting points
(start 0 = the structure's own constants, the others perturbed). The reported
potential is the best of them.

Objective: the training error of the experimental mode, i.e. the mean over the
histories of the nRMSE between the measured stress and the stress simulated
from the measured strain over the whole history, from z(0) = 0, with the
integrator and adaptive sub-stepping of the search. It reproduces the search
fitness of --fitness-mode hysteresis_history with parsimony 0, including its
numerical pre-screen of the flow rule (since 2026-10-09).

The parametrisation keeps the sign constraints: positive constants stay
positive (log), negative ones keep their sign, exponents stay > 1 (1 + exp;
an exponent at exactly 1 starts at 1 + 1e-6, since 2026-10-10).
Constants of equal magnitude are tied, which keeps structural offsets such as
a*(cosh(bA) - 1) intact. The box bounds of the search tuner are not applied.
Constants the grammar ties through a relation rather than an equal value (the
1/a^2 and 1/a of the Arrhenius primitive) are not tied, so since 2026-10-08
both objectives reject a re-optimised potential whose flow rule is not
admissible (gp_potential.flow_is_admissible).

Synthetic benchmarks (2026-10-07): their objectives (hysteresis, DMA) are built
inside the pipeline, so the step takes the search fitness itself as objective,
through FitnessObjective, and re-optimises the moduli only if the search tuned
them.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import sympy as sp
from scipy.optimize import minimize

A = sp.Symbol("A", real=True)
_C = sp.Symbol("c")
_P_EPS = 1e-6   # start of an exponent at exactly 1: p = 1 + exp(theta) cannot reach 1


def structure_key(expr: str) -> str:
    """The expression with every numeric constant replaced by one symbol."""
    e = sp.sympify(str(expr), locals={"A": A})
    return str(e.xreplace({f: _C for f in e.atoms(sp.Float)}))


def select_structures(population: Sequence[Dict], best_expr: Optional[str] = None,
                      frac: float = 0.1) -> List[str]:
    """Distinct structures among the best ``frac`` of ``population`` (dicts with
    'expression' and 'fitness'), preceded by the structure of ``best_expr``.
    Each structure is represented by its best-ranked member."""
    pop = [p for p in population if isinstance(p.get("fitness"), (int, float)) and np.isfinite(p["fitness"])]
    pop.sort(key=lambda p: p["fitness"])
    k = max(1, int(math.ceil(frac * len(population)))) if population else 0
    out, seen = [], set()
    for expr in ([best_expr] if best_expr is not None else []) + [p["expression"] for p in pop[:k]]:
        try:
            key = structure_key(expr)
        except Exception:
            continue
        if key not in seen:
            seen.add(key)
            out.append(str(expr))
    return out


def parametrize(expr: str):
    """Free every Float of ``expr``: returns (phi, symbols, kinds, theta0) with
    kinds 'pos' (log of the magnitude) or 'exp' (log(p - 1), exponents >= 1).
    An exponent at exactly 1 (the lower bound of the search box) starts at
    1 + _P_EPS; until 2026-10-10 it was taken as 'pos', p = exp(theta), and
    could fall below 1."""
    e = sp.sympify(str(expr), locals={"A": A})
    floats = sorted({abs(float(f)) for f in e.atoms(sp.Float) if float(f) != 0.0})
    syms = [sp.Symbol(f"p{i}", positive=True) for i in range(len(floats))]
    key = {round(v, 12): s for v, s in zip(floats, syms)}
    expo = {round(abs(float(p.exp)), 12) for p in e.atoms(sp.Pow) if isinstance(p.exp, sp.Float)}
    e2 = e.xreplace({f: (1 if float(f) > 0 else -1) * key[round(abs(float(f)), 12)]
                     for f in e.atoms(sp.Float) if float(f) != 0.0})
    kinds = ["exp" if (round(v, 12) in expo and v >= 1.0) else "pos" for v in floats]
    theta0 = [math.log(max(v - 1, _P_EPS)) if k == "exp" else math.log(v) for v, k in zip(floats, kinds)]
    return e2, syms, kinds, theta0


def training_error(phi_num: sp.Expr, histories, E1: float, Einf: float, integrator: str = "euler",
                   adaptive: bool = True, substep_kw: Optional[Dict] = None) -> float:
    """Mean nRMSE over (t, strain, stress) histories of the rollout on the
    measured strain, from z(0) = 0."""
    from gears.eval.metrics import compute_nrmse
    from gears.models.symbolic import gp_potential as _gp
    from gears.models.symbolic.gp_potential import adaptive_n_substeps
    from gears.simulate.rollout import rollout_candidate
    g = sp.lambdify(A, sp.diff(phi_num, A), "numpy")
    if histories:
        a_max = max(float(E1) * max(float(np.nanmax(np.abs(np.asarray(e, float)))) for _, e, _ in histories) + 0.1, 0.2)
        # Numerical pre-screen of the search fitness (gp_potential.evaluate_fitness),
        # added 2026-10-09: the flow rule must be finite and below 1e6 on 41 points
        # of [-A_lim, A_lim]. Without it the step, free of box bounds, reached
        # potentials the search rejects (exponents up to 560 on the 8(c) sweep).
        try:
            vals = np.array([g(a) for a in np.linspace(-a_max, a_max, 41)], dtype=float)
        except Exception:
            return 1e6
        if not np.all(np.isfinite(vals)) or np.max(np.abs(vals)) > 1e6:
            return 1e6
        # Admissibility of the re-optimised constants, as in the search fitness
        # (2026-10-08). A process that loaded gp_potential before that change has
        # no flow_is_admissible and keeps its previous behaviour.
        guard = getattr(_gp, "flow_is_admissible", None)
        if guard is not None and not guard(g, a_max):
            return 1e6
    errs = []
    for t_j, e_j, s_j in histories:
        t_j = np.asarray(t_j, float); e_j = np.asarray(e_j, float); s_j = np.asarray(s_j, float)
        n = (adaptive_n_substeps(g, e_j, E1, float(t_j[1] - t_j[0]), integrator=integrator, **(substep_kw or {}))
             if adaptive else 1)
        p = rollout_candidate(g, t_j, e_j, Einf, E1, integrator=integrator, n_substeps=n)
        errs.append(compute_nrmse(p, s_j) if p is not None and np.all(np.isfinite(p)) else 1e6)
    v = float(np.mean(errs)) if errs else float("nan")
    return v if np.isfinite(v) else 1e6


class FitnessObjective:
    """The search fitness (gp_potential.evaluate_fitness) without constant tuning
    and without parsimony, as a picklable callable (phi_num, E1, Einf) -> error.
    The parsimony charge depends on the structure only, so it does not move the
    optimum of the constants; the caller adds it back when ranking structures."""

    def __init__(self, time_arr, strain, stress, mask=None, integrator: str = "euler",
                 dma_configs=None, z0_list=None):
        self.time_arr, self.strain, self.stress, self.mask = time_arr, strain, stress, mask
        self.integrator, self.dma_configs, self.z0_list = integrator, dma_configs, z0_list

    def __call__(self, phi_num: sp.Expr, E1: float, Einf: float) -> float:
        from gears.models.symbolic.gp_potential import Individual, evaluate_fitness
        v = evaluate_fitness(Individual(phi_num), self.time_arr, self.strain, self.stress, Einf, E1,
                             max_nodes=10 ** 9, tune=None, parsimony=0.0, mask_train=self.mask,
                             integrator=self.integrator, dma_configs=self.dma_configs, z0_list=self.z0_list)
        v = float(v)
        return v if np.isfinite(v) else 1e6


class _Timeout(Exception):
    pass


def polish_one(expr: str, histories, E1_0: float, Einf_0: float, start: int = 0, seed: int = 1000,
               perturb: float = 0.2, maxfev: Optional[int] = None, wall: Optional[float] = None,
               integrator: str = "euler", adaptive: bool = True, substep_kw: Optional[Dict] = None,
               objective=None, tune_E1: bool = True, tune_Einf: bool = True) -> Dict:
    """Polish one structure from one starting point; see the module docstring.
    ``objective(phi_num, E1, Einf)`` replaces the experimental training error
    when given; moduli not tuned stay at their initial values."""
    phi, syms, kinds, th_c = parametrize(expr)
    tune_E1 = bool(tune_E1) and E1_0 > 0
    tune_Einf = bool(tune_Einf) and Einf_0 > 0
    theta0 = np.array(list(th_c) + ([math.log(E1_0)] if tune_E1 else [])
                      + ([math.log(Einf_0)] if tune_Einf else []))
    nc = len(th_c)

    def unpack(th):
        vals = [1 + math.exp(x) if k == "exp" else math.exp(x) for x, k in zip(th[:nc], kinds)]
        i = nc
        E1 = math.exp(th[i]) if tune_E1 else float(E1_0)
        i += int(tune_E1)
        Einf = math.exp(th[i]) if tune_Einf else float(Einf_0)
        return vals, E1, Einf

    best = {"f": float("inf"), "th": None}
    nev = [0]
    t0 = time.time()

    def f(th):
        if wall is not None and time.time() - t0 > wall:
            raise _Timeout
        vals, E1, Einf = unpack(th)
        try:
            phi_num = phi.xreplace({s: sp.Float(v) for s, v in zip(syms, vals)})
            if objective is not None:
                val = float(objective(phi_num, E1, Einf))
            else:
                val = training_error(phi_num, histories, E1, Einf, integrator, adaptive, substep_kw)
        except Exception:
            val = 1e6
        nev[0] += 1
        if val < best["f"]:
            best.update(f=val, th=np.array(th, float))
        return val

    rng = np.random.default_rng(seed + start)
    x = theta0 + (0.0 if start == 0 else rng.normal(0.0, perturb, theta0.size))
    f_init = f(x)
    if maxfev is None:
        maxfev = 1500 if theta0.size >= 5 else 500
    rounds, last = 0, float("inf")
    try:
        while theta0.size and nev[0] < maxfev and rounds < 6:   # nothing to move if no free parameter
            simplex = np.vstack([x] + [x + 0.15 * np.eye(x.size)[i] for i in range(x.size)])
            minimize(f, x, method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, maxfev=maxfev - nev[0],
                                  xatol=1e-4, fatol=1e-7, adaptive=True))
            rounds += 1
            x = best["th"]
            if last - best["f"] < 1e-5:
                break
            last = best["f"]
    except _Timeout:
        pass
    vals, E1, Einf = unpack(best["th"])
    phi_best = phi.xreplace({s: sp.Float(v, 12) for s, v in zip(syms, vals)})
    return dict(expr_in=str(expr), structure=structure_key(expr), start=int(start), f_init=float(f_init),
                f_best=float(best["f"]), n_eval=int(nev[0]), rounds=int(rounds), wall_s=round(time.time() - t0, 1),
                E1=float(E1), Einf=float(Einf), phi=str(phi_best))


def _polish_task(args):
    expr, histories, E1_0, Einf_0, start, kw = args
    return polish_one(expr, histories, E1_0, Einf_0, start=start, **kw)


def polish_structures(structures: Sequence[str], histories, E1_0: float, Einf_0: float,
                      n_starts: int = 3, n_workers: int = 1, **kw) -> Dict:
    """Polish every structure from ``n_starts`` points; returns
    {'best': record or None, 'records': [...]} (records as in polish_one)."""
    import multiprocessing as _mp
    tasks = [(s, histories, E1_0, Einf_0, k, kw) for s in structures for k in range(n_starts)]
    # A trial running inside a multiprocessing.Pool worker is a daemon process and
    # cannot start children: polish sequentially there.
    if n_workers > 1 and len(tasks) > 1 and not _mp.current_process().daemon:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            records = list(ex.map(_polish_task, tasks))
    else:
        records = [_polish_task(t) for t in tasks]
    ok = [r for r in records if np.isfinite(r["f_best"]) and r["f_best"] < 1e5]
    return {"best": min(ok, key=lambda r: r["f_best"]) if ok else None, "records": records}
