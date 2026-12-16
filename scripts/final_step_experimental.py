#!/usr/bin/env python3
"""
Final step (gears/models/symbolic/polish.py) of the experimental searches of
Section 5, as applied for the paper (Table 13): arms F (full grammar) and R-20
(compositions disabled, N_max = 20), whose searches predate the step, and the
linear Zener baseline.

For each trial: the distinct structures among the best 10% of the saved final
population, plus the structure of the best state the trial recorded
(recovered.json, written by scripts/recover_best_states.py), each polished
from 3 starting points with the moduli of that best state as initial moduli.
The searches did not store per-individual moduli, which is the only difference
from the step as run inside the pipeline (--polish-final), where each
structure starts from its own moduli.

The best recorded state is read from recovered.json because, in the searches
of F and R-20, the saved best could be worse than the best state the search
had reached (a defect of the best-state tracker, fixed on 2026-10-04); the
states were recovered from the trial logs and re-evaluated.

Zener: the quadratic structure k A^2, polished from G_1 and G_inf with the same
optimiser and objective. The paper's start, 3.42 A^2 with G_1 = 0.92 MPa and
G_inf = 2.50 MPa, is the fit of the prescribed form of 2026-05-16 rounded to
two decimals; --zener-from takes it, rounded the same way, from a new fit
(experiments/experimental.sh).

Each polish has a wall-clock limit of 3 h, as in the paper's run, in which 34
of the 66 optimizations of F and 50 of the 87 of R-20 reached it: where those
stop depends on the speed and load of the machine. The Zener optimizations
take minutes.

Changes from the script that produced paper/results/rebuttal_polish_prescreen_
20261009_141742 and paper/results/rebuttal_polish_20261006 (Zener): the data
are rebuilt from data/experimental_sin (scripts/sin_histories.py) instead of
being read from the runs' .npz files, the paths, and the options to apply the
step to new searches. The procedure is the same.

Usage (from the repository root):
    OMP_NUM_THREADS=1 python scripts/final_step_experimental.py [--workers=N] [--out=DIR] [--arms=F,R-20,Zener]
        [--searches=F=RESULTS_DIR,R-20=RESULTS_DIR] [--zener-from=RESULTS_DIR]
    python scripts/final_step_experimental.py --summary [--out=DIR]
Without --searches, the published searches in paper/results and their
recovered states. A search given with --searches must hold its recovered.json.
Outputs: results/<DIR>/ (default results/final_step_experimental), one JSON per
(arm, trial, structure, start), and SUMMARY.md. A full run takes hours; the
paper's run used 35 workers.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

PUBLISHED = ROOT / "paper" / "results"
RECOVERED_PUBLISHED = PUBLISHED / "rebuttal_5a_recovered" / "recovered.json"


def _opt(name, default):
    """Value of --name=VALUE on the command line, else default."""
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


SEARCHES = {"F": PUBLISHED / "experimental_sin_all_amp_montecarlo_20260521_124833",
            "R-20": PUBLISHED / "experimental_sin_all_amp_montecarlo_20260731_175110"}
if _opt("searches", None):
    SEARCHES = {lab: Path(d).resolve() for lab, d in (x.split("=", 1) for x in _opt("searches", "").split(","))}
OUT = ROOT / "results" / _opt("out", "final_step_experimental")
ARMS = _opt("arms", "F,R-20,Zener").split(",")
N_STARTS, FRAC, WALL = 3, 0.1, 3 * 3600


def run_id(d: Path) -> str:
    return d.name.split("montecarlo_", 1)[-1]


def trial_json(d: Path, trial: int):
    return next(j for j in (json.load(open(f)) for f in sorted((d / "results_json").glob("*.json")))
                if j.get("trial_number") == trial)


def best_state(d: Path, trial: int):
    f = d / "recovered.json"
    if not f.is_file():
        if d.parent != PUBLISHED:
            sys.exit(f"{d} has no recovered.json: run scripts/recover_best_states.py on it first")
        f = RECOVERED_PUBLISHED
    r = next(r for r in json.load(open(f)) if r["run"] == run_id(d) and r["trial"] == trial)
    if r["chosen"] == "log":
        return r["expr"], r["E1"], r["Einf"], r["value"]
    j = trial_json(d, trial)["results"]
    return r["saved_expr"], j["E1_best"], j["Einf_best"], r["value"]


def zener_start():
    """Start of the Zener optimisation: the paper's, or a new fit of the
    prescribed form rounded to two decimals as the paper's was."""
    src = _opt("zener-from", None)
    if src is None:
        return dict(expr="3.42*A**2", E1=0.92, Einf=2.50)
    import sympy as sp
    from gears.models.symbolic.gp_potential import A
    r = json.load(open(next((Path(src) / "results_json").glob("*.json"))))["results"]
    phi = sp.sympify(r["expression"].split("=", 1)[-1], locals={"A": A})
    k, rest = phi.as_coeff_Mul()
    if rest != A**2:
        sys.exit(f"the fit in {src} is not of the form k*A**2: {phi}")
    return dict(expr=f"{float(k):.2f}*A**2", E1=round(float(r["E1_best"]), 2), Einf=round(float(r["Einf_best"]), 2))


def tasks():
    from gears.models.symbolic.polish import select_structures
    out = []
    for lab, d in SEARCHES.items():
        if lab not in ARMS:
            continue
        trials = sorted(json.load(open(f)).get("trial_number") for f in (d / "results_json").glob("*.json"))
        for t in trials:
            td = next(x for x in d.glob(f"*trial{t:02d}_*") if x.is_dir())
            pop = json.load(open(td / "final_population.json"))["population"]
            expr, e1, ei, val = best_state(d, t)
            for si, s in enumerate(select_structures(pop, best_expr=expr, frac=FRAC)):
                out += [dict(arm=lab, run=run_id(d), trial=t, s_idx=si, expr=s, E1=e1, Einf=ei, search=val, start=k)
                        for k in range(N_STARTS)]
    if "Zener" in ARMS:
        z = zener_start()
        print(f"Zener start: {z['expr']}, G1 = {z['E1']}, Ginf = {z['Einf']}", flush=True)
        out += [dict(arm="Zener", run=None, trial=0, s_idx=0, expr=z["expr"], E1=z["E1"],
                     Einf=z["Einf"], search=None, start=k) for k in range(N_STARTS)]
    return out


def job(task):
    from gears.models.symbolic.polish import polish_one
    from sin_histories import histories
    H = histories()
    rec = polish_one(task["expr"], H, task["E1"], task["Einf"], start=task["start"], wall=WALL,
                     integrator="euler", adaptive=True)
    rec.update({k: task[k] for k in ("arm", "run", "trial", "s_idx", "search")})
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"Zener_k{task['start']}" if task["arm"] == "Zener" else f"{task['arm']}_t{task['trial']:02d}_s{task['s_idx']}_k{task['start']}"
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1))
    search = f"{task['search']:.4f}" if task["search"] is not None else "  -   "
    print(f"{name:18s} search {search}  init {rec['f_init']:.4f}  polished {rec['f_best']:.4f}  "
          f"{rec['n_eval']} evals {rec['wall_s']:.0f}s  {rec['phi'][:70]}", flush=True)
    return rec


def summary():
    recs = [json.load(open(f)) for f in sorted(OUT.glob("*.json"))]
    lines = ["# Final step on the experimental searches F and R-20, and the Zener baseline\n",
             "Per trial: error of the best recorded state (search) and of the best polished structure.\n"]
    stats = []
    for lab, d in SEARCHES.items():
        run = run_id(d)
        rs_arm = [r for r in recs if r["arm"] == lab]
        if not rs_arm:
            continue
        lines += [f"\n## {lab}  run {run}\n", "| trial | search | polished | structures | best polished potential | G1 | Ginf |",
                  "|---|---|---|---|---|---|---|"]
        s_v, p_v = [], []
        for t in range(1, 11):
            rs = [r for r in rs_arm if r["trial"] == t]
            if not rs:
                continue
            b = min(rs, key=lambda r: r["f_best"])
            s_v.append(rs[0]["search"]); p_v.append(b["f_best"])
            lines.append(f"| {t} | {rs[0]['search']:.4f} | **{b['f_best']:.4f}** | {len({r['s_idx'] for r in rs})} | "
                         f"`{b['phi'][:80]}` | {b['E1']:.3f} | {b['Einf']:.3f} |")
        stats.append((lab, np.array(s_v), np.array(p_v)))
    if stats:
        ref = min(p.min() for _, _, p in stats)
        lines[2:2] = ["| run | search best | search median | polished best | polished median | polished worst | polished within 1% of best |",
                      "|---|---|---|---|---|---|---|"] + \
                     [f"| {lab} | {s.min():.4f} | {np.median(s):.4f} | {p.min():.4f} | {np.median(p):.4f} | {p.max():.4f} | "
                      f"{int(np.sum(p <= 1.01 * ref))}/{p.size} |" for lab, s, p in stats]
    z = [r for r in recs if r["arm"] == "Zener"]
    if z:
        b = min(z, key=lambda r: r["f_best"])
        lines += ["\n## Zener\n", f"best {b['f_best']:.4f}: `{b['phi']}`, G1 {b['E1']:.3f}, Ginf {b['Einf']:.3f}"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    if "--summary" in sys.argv:
        return summary()
    ts = tasks()
    print(f"{len(ts)} tasks", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(ts), int(_opt("workers", 8)))) as ex:
        list(ex.map(job, ts))
    summary()


if __name__ == "__main__":
    main()
