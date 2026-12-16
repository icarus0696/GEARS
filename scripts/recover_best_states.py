#!/usr/bin/env python3
"""
Recover, from the trial logs of an experimental search, the best state each
trial reached. This is the step between the search and the final step in the
experimental identification of Section 5 (Table 13).

Why it is needed. With --best-tracker latch, the behaviour of the published
searches F (2026-05-21) and R-20 (2026-07-31), the tracked best is re-evaluated
in place every generation. The re-evaluation re-tunes its constants and moduli
and can land in a worse optimum, while its fitness is kept at min(old, new). The
saved best can then pair the old fitness with a worse expression and worse
moduli. The tracker takes no part in the evolution (selection and elitism work
on the population), so the searches are valid; only the saved best can be
wrong. For the paper, the best states were recovered from the logs, as this
script does, and the final step started from them
(scripts/final_step_experimental.py).

How. Each trial log prints the tracker (">>> BEST OVERALL: fit=... E1=...
E_inf=... expression") every `log_every` generations. The first line that
reaches the trial's minimum fitness is printed in the generation in which the
candidate became the best, before any re-tuning. The script takes that line,
completes an expression the log truncated from the generation snapshots
(generations_population.json), recomputes its error with its own moduli, and
accepts it if the recomputed error matches the logged fitness to 1e-3. The
saved state (results.expression with E1_best and Einf_best) is recomputed in the
same way, and the better of the two is chosen.

The published searches printed every second generation. One trial (R-20,
trial 8) found its best in a generation the log did not print; it was rerun
alone printing every generation, and its log replaces the original one
(--trial-log). experiments/experimental.sh runs the searches with --log-every 1,
so that every generation is printed.

Usage (from the repository root):
    python scripts/recover_best_states.py --run=RESULTS_DIR --logs=LOG_DIR \\
        [--trial-log=T=LOG_FILE] [--workers=N] [--out=FILE]
RESULTS_DIR is the results folder of the search
(results/experimental_sin_all_amp_montecarlo_<timestamp>), LOG_DIR its log
folder (logs/benchmark_sin_all_amp_montecarlo_<timestamp>). Writes
RESULTS_DIR/recovered.json (or FILE), one record per trial, in the format read
by scripts/final_step_experimental.py.
"""
from __future__ import annotations

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

LINE = re.compile(r">>> BEST OVERALL: fit=([0-9.eE+-]+)\s+E1=([0-9.eE+-]+)\s+E_inf=([0-9.eE+-]+)\s+(.*)$")
# A logged state counts only if recomputing it with its own moduli reproduces
# the logged fitness; otherwise the line was printed after the tracker drifted.
VERIFY_TOL = 1e-3


def _opt(name, default):
    """Value of --name=VALUE on the command line, else default."""
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def run_id(folder: Path) -> str:
    """The timestamp part of a results or log folder name."""
    return folder.name.split("montecarlo_", 1)[-1]


def rhs(expr: str) -> str:
    return expr.split("=", 1)[1].strip() if "=" in expr else expr.strip()


def parse(log: Path):
    """First tracker line that reaches the minimum logged fitness, and the number of lines."""
    rows = [m.groups() for m in (LINE.search(l) for l in log.read_text().splitlines()) if m]
    rows = [(float(f), float(e1), float(ei), ex.strip()) for f, e1, ei, ex in rows]
    fmin = min(r[0] for r in rows)
    first = next(r for r in rows if abs(r[0] - fmin) <= 1e-9)
    return first, len(rows)


def histories(dataset_path: str):
    """The run's own dataset if it is present, else the same histories rebuilt
    from data/experimental_sin."""
    p = ROOT / dataset_path
    if p.is_file():
        z = np.load(p, allow_pickle=True)
        return list(zip(z["time_list"], z["strain_list"], z["stress_meas_list"])), "npz"
    from sin_histories import histories as rebuild
    return rebuild(), "rebuilt"


def train_error(phi, H, Einf: float, E1: float) -> float:
    """Error of a state as the search measures it (--fitness-mode
    hysteresis_history, parsimony 0): mean nRMSE of the Euler rollout on each
    measured history from z(0) = 0, adaptive sub-steps. Equal to the
    train_nrmse the runs save."""
    import sympy as sp
    from gears.eval.metrics import compute_nrmse
    from gears.models.symbolic.gp_potential import A, adaptive_n_substeps
    from gears.simulate.rollout import rollout_candidate
    g = sp.lambdify(A, sp.diff(phi, A), "numpy")
    errs = []
    for t, e, s in H:
        t = np.asarray(t, float); e = np.asarray(e, float); s = np.asarray(s, float)
        if t.size < 2:
            continue
        n = adaptive_n_substeps(g, e, E1, float(t[1] - t[0]), integrator="euler")
        p = rollout_candidate(g, t, e, Einf, E1, integrator="euler", n_substeps=n)
        errs.append(compute_nrmse(p, s) if p is not None and np.all(np.isfinite(p)) else 1e6)
    return float(np.mean(errs)) if errs else float("nan")


def job(task):
    import sympy as sp
    from gears.models.symbolic.gp_potential import A
    run_dir, trial, jf, log = Path(task["run_dir"]), task["trial"], Path(task["json"]), Path(task["log"])
    (fit, e1, einf, expr), nlines = parse(log)
    source = "log"
    if expr.endswith("..."):
        # The log truncates long expressions; the generation snapshots keep the
        # full string with its fitness: take the individual whose fitness
        # matches the logged one and whose string starts the same.
        if task["log_overridden"]:
            raise RuntimeError(f"trial {trial}: truncated expression in a replacement log; "
                               f"its generation snapshots are not known")
        prefix = expr[:-3].rstrip()
        d = next(x for x in run_dir.glob(f"*trial{trial:02d}_*") if x.is_dir())
        g = json.load(open(d / "generations_population.json"))["generations"]
        gens = g if isinstance(g, list) else [g[k] for k in sorted(g)]
        cands = [p["expression"] for pop in gens for p in pop
                 if isinstance(p.get("fitness"), (int, float)) and abs(p["fitness"] - fit) < 5e-7
                 and str(p["expression"]).startswith(prefix[:40])]
        if not cands:
            raise RuntimeError(f"trial {trial}: truncated expression not found in the generation snapshots")
        expr, source = cands[0], "history"
    j = json.load(open(jf))
    r = j["results"]
    H, data = histories(j.get("dataset_path", ""))
    rec = train_error(sp.sympify(expr, locals={"A": A}), H, einf, e1)
    # The saved state may come from the final population and be better than
    # the tracker: recompute it with the same routine, so that both candidates
    # of every trial are measured identically.
    saved_expr = rhs(str(r["expression"]))
    saved_rec = train_error(sp.sympify(saved_expr, locals={"A": A}), H, r.get("Einf_best"), r.get("E1_best"))
    log_ok = abs(rec - fit) <= VERIFY_TOL
    value, chosen = min([(saved_rec, "saved")] + ([(rec, "log")] if log_ok else []))
    return dict(run=run_id(run_dir), trial=trial, log_run=run_id(log.parent), log_fit=fit, recomputed=rec,
                log_verified=log_ok, E1=e1, Einf=einf, expr=expr, expr_source=source,
                saved_train_nrmse=r["train_nrmse"], saved_recomputed=saved_rec, saved_expr=saved_expr,
                value=value, chosen=chosen, n_best_lines=nlines, data=data)


def main():
    run_dir = Path(_opt("run", "")).resolve()
    log_dir = Path(_opt("logs", "")).resolve()
    if not (run_dir / "results_json").is_dir() or not log_dir.is_dir():
        sys.exit(__doc__)
    overrides = {}
    for a in sys.argv:
        if a.startswith("--trial-log="):
            t, path = a.split("=", 1)[1].split("=", 1)
            overrides[int(t)] = Path(path).resolve()
    tasks = []
    for jf in sorted((run_dir / "results_json").glob("*.json")):
        trial = json.load(open(jf)).get("trial_number")
        log = overrides.get(trial, log_dir / f"trial_{jf.stem}.log")
        tasks.append(dict(run_dir=str(run_dir), trial=trial, json=str(jf), log=str(log),
                          log_overridden=trial in overrides))
    with ProcessPoolExecutor(max_workers=min(len(tasks), int(_opt("workers", 8)))) as ex:
        res = sorted(ex.map(job, tasks), key=lambda r: r["trial"])
    out = Path(_opt("out", run_dir / "recovered.json"))
    out.write_text(json.dumps(res, indent=1))
    print("| trial | log fit | log recomputed | verified | saved recomputed | value | from | data |")
    print("|---|---|---|---|---|---|---|---|")
    for r in res:
        print(f"| {r['trial']} | {r['log_fit']:.4f} | {r['recomputed']:.4f} | {'yes' if r['log_verified'] else 'NO'} | "
              f"{r['saved_recomputed']:.4f} | {r['value']:.4f} | {r['chosen']} | {r['data']} |")
    print(f"written {out}")


if __name__ == "__main__":
    main()
