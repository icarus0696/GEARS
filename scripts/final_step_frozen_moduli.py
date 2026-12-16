#!/usr/bin/env python3
"""
Final step (gears/models/symbolic/polish.py) of the frozen-moduli
identification of Section 5.2, as applied for the paper.

Run paper/results/experimental_sin_all_amp_montecarlo_20260828_151748: the
experimental identification repeated with both moduli frozen (G_inf = 1.2 MPa,
G_1 in {1.6, 2.0, 2.4} MPa, ten trials per value; the three arms share one
directory and are told apart by train_config.E1). The co-optimised searches
they are compared with (F, R-20) went through the final step, so the frozen
arms do too, with the moduli kept at their frozen values.

For each trial: the distinct structures among the best 10% of the saved final
population, plus the structure of the reported best, each polished from 3
starting points with the moduli frozen. The search ran with the tracker
'latch' and, unlike F and R-20 (scripts/recover_best_states.py), its best
states were not recovered from the logs: the reported best is the saved one.
Start 0 of its structure re-evaluates it, and each record keeps the error the
search reported ('reported') beside it ('f_init' of the s0_k0 record), so a
state left by the tracker defect shows; experiments/README.md, "Frozen
moduli", lists the four trials where the two differ. The objective is the experimental
training error (full history from z(0) = 0, Euler, adaptive sub-steps), the
fitness of those runs without parsimony.

Each polish has a wall-clock limit of 3 h, as in the paper's run, in which 50
of the 252 optimizations reached it: where those stop depends on the speed and
load of the machine.

Changes from the script that produced paper/results/rebuttal_C8c_polish_
prescreen_20261009_141742: the data are rebuilt from data/experimental_sin
(scripts/sin_histories.py) instead of being read from the run's .npz files,
the paths, and the option to apply the step to new searches. The procedure is
the same.

Usage (from the repository root):
    OMP_NUM_THREADS=1 python scripts/final_step_frozen_moduli.py [--workers=N] [--out=DIR] [--runs=DIR,DIR,...]
    python scripts/final_step_frozen_moduli.py --summary [--out=DIR]
--runs: results folders of new frozen-moduli searches (default: the published
run). Outputs: results/<DIR>/ (default results/final_step_frozen_moduli).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))



def _opt(name, default):
    """Value of --name=VALUE on the command line, else default."""
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


OUT = ROOT / "results" / _opt("out", "final_step_frozen_moduli")
RUNS = [Path(d).resolve() for d in _opt("runs", "").split(",") if d] or \
       [ROOT / "paper" / "results" / "experimental_sin_all_amp_montecarlo_20260828_151748"]
N_STARTS, FRAC, WALL = 3, 0.1, 3 * 3600


def trials():
    out = []
    for RUN, jf in ((d, f) for d in RUNS for f in sorted((d / "results_json").glob("*.json"))):
        j = json.load(open(jf))
        tc, r = j["train_config"], j["results"]
        tag = jf.stem                                   # e.g. E1_1.60_trial01
        tdir = next(d for d in RUN.iterdir() if d.is_dir() and f"_{tag}_" in d.name)
        out.append(dict(tag=tag, arm=f"G1={float(tc['E1']):.1f}", E1=float(tc["E1"]), Einf=float(tc["E_inf"]),
                        tune_E1=bool(tc["gp_tune_E1"]), tune_Einf=bool(tc["gp_tune_Einf"]),
                        reported=float(r["train_nrmse"]),
                        best=str(r["expression"]).replace("phi_star(A) = ", ""),
                        pop=json.load(open(tdir / "final_population.json"))["population"],
                        substep_kw=dict(divisor_euler=tc["adaptive_substep_divisor_euler"],
                                        divisor_rk4=tc["adaptive_substep_divisor_rk4"],
                                        n_max=tc["adaptive_substep_max"]),
                        adaptive=bool(tc["adaptive_substep"]), integrator=tc["training_integrator"]))
    return out


def tasks():
    from gears.models.symbolic.polish import select_structures
    out = []
    for t in trials():
        assert not t["tune_E1"] and not t["tune_Einf"], t["tag"]
        for si, s in enumerate(select_structures(t["pop"], best_expr=t["best"], frac=FRAC)):
            for k in range(N_STARTS):
                out.append(dict({k2: v for k2, v in t.items() if k2 != "pop"}, s_idx=si, expr=s, start=k))
    return out


def job(task):
    from gears.models.symbolic.polish import polish_one
    from sin_histories import histories
    H = histories(task["Einf"], task["E1"])
    rec = polish_one(task["expr"], H, task["E1"], task["Einf"], start=task["start"], wall=WALL,
                     integrator=task["integrator"], adaptive=task["adaptive"], substep_kw=task["substep_kw"],
                     tune_E1=False, tune_Einf=False)
    rec.update({k: task[k] for k in ("tag", "arm", "s_idx", "reported")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{task['tag']}_s{task['s_idx']}_k{task['start']}.json").write_text(json.dumps(rec, indent=1))
    print(f"{task['tag']} s{task['s_idx']} k{task['start']}  reported {task['reported']:.4f}  "
          f"init {rec['f_init']:.4f}  polished {rec['f_best']:.4f}  {rec['n_eval']} evals {rec['wall_s']:.0f}s  "
          f"{rec['phi'][:60]}", flush=True)
    return rec


def summary():
    recs = [json.load(open(f)) for f in sorted(OUT.glob("*_s*_k*.json"))]
    lines = ["# Final step on the frozen-moduli identification (Section 5.2)\n",
             "Moduli frozen (G_inf = 1.2). `reported` = train_nrmse saved by the search; `start-0` = the saved "
             "best re-evaluated (s0, k0); `polished` = best over structures and starts.\n",
             "| arm | best reported | best polished | median polished | trials |", "|---|---|---|---|---|"]
    detail = ["\n| trial | reported | start-0 | polished | potential |", "|---|---|---|---|---|"]
    for arm in sorted({r["arm"] for r in recs}):
        rep, pol = [], []
        for tag in sorted({r["tag"] for r in recs if r["arm"] == arm}):
            rs = [r for r in recs if r["tag"] == tag]
            b = min(rs, key=lambda r: r["f_best"])
            s0 = next((r["f_init"] for r in rs if r["s_idx"] == 0 and r["start"] == 0), float("nan"))
            rep.append(rs[0]["reported"]); pol.append(b["f_best"])
            detail.append(f"| {tag} | {rs[0]['reported']:.4f} | {s0:.4f} | **{b['f_best']:.4f}** | `{b['phi'][:70]}` |")
        lines.append(f"| {arm} | {min(rep):.4f} | {min(pol):.4f} | {np.median(pol):.4f} | {len(pol)} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines + detail) + "\n")
    print("\n".join(lines + detail))


def main():
    if "--summary" in sys.argv:
        return summary()
    ts = tasks()
    print(f"{len(ts)} tasks ({len({(t['tag'], t['s_idx']) for t in ts})} structures)", flush=True)
    with ProcessPoolExecutor(max_workers=min(len(ts), int(_opt("workers", 8)))) as ex:
        list(ex.map(job, ts))
    summary()


if __name__ == "__main__":
    main()
