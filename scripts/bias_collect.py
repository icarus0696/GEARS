#!/usr/bin/env python3
"""
Consolidate the C6 bias-decomposition runs into one machine-readable record.

Each run of bias_decomposition.py writes a text log holding, for every
(variant, trial) pair, the coefficient and exponent the deployed objective
converges to. That is the durable artefact -- the per-run working directories
are temporary and are deleted -- but text is not something to re-read by hand
when assembling a table for the response. This script parses every log in the
results directory and emits:

  * results/bias_decomposition/summary.json   full per-trial detail
  * a printed table, one block per (benchmark, noise cell)
  * with --latex, a LaTeX tabular

Nothing is recomputed here. If a number is wrong it is wrong in the log, and
the log records which gates passed before any variant was run.

Usage:
    python scripts/bias_collect.py
    python scripts/bias_collect.py --latex
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
LOGDIR = ROOT / "results" / "bias_decomposition"

RE_BENCH = re.compile(r"benchmark\s+(\w+):")
RE_RUN = re.compile(r"published run\s+(\S+)")
RE_TRUTH = re.compile(r"ground truth\s+k\* = ([\d.]+)\s+q\* = ([\d.]+)")
RE_CELL = re.compile(r"noise matches cell.*cell tag (\S+)")
RE_GATE1F = re.compile(r"GATE 1.*FAIL")
RE_GATE2 = re.compile(r"GATE 2.*?(PASS|FAIL)")
RE_TRIAL = re.compile(
    r"^\s+(\w+)\s+trial\s+(\d+)\s+k=([-\d.eE+]+)\s+q=([-\d.eE+]+)")

# Deterministic single-trial logs print no "trial N" lines; catch the summary row.
RE_SUMMARY = re.compile(
    r"^\s+(reference|rk4_rollout|dt_halved|no_ridge|all_matched)\s+"
    r"([-\d.]+)\s+([-\d.]+)%")


def parse_log(path: Path) -> Optional[Dict]:
    txt = path.read_text(errors="replace")
    bench = RE_BENCH.search(txt)
    truth = RE_TRUTH.search(txt)
    run_m = RE_RUN.search(txt)

    # Legacy header: the first version of the decomposition script predated the
    # --benchmark switch and printed the ground truth in prose. That log holds
    # the completed noise-free E1 result, so it is parsed rather than skipped.
    bench_name = bench.group(1) if bench else None
    if bench_name is None and run_m:
        r = run_m.group(1)
        bench_name = "E1" if "quadratic" in r else ("E2" if "abs_power" in r else None)
    if truth:
        k_star, q_star = float(truth.group(1)), float(truth.group(2))
    else:
        m = re.search(r"k\* = ([\d.]+)", txt)
        if not (m and bench_name):
            return None
        k_star = float(m.group(1))
        q_star = 2.0 if bench_name == "E1" else 3.0
    cell = RE_CELL.search(txt)
    g2 = RE_GATE2.search(txt)

    trials: Dict[str, List[Dict]] = {}
    for line in txt.splitlines():
        m = RE_TRIAL.match(line)
        if m:
            trials.setdefault(m.group(1), []).append(
                dict(trial=int(m.group(2)), k=float(m.group(3)), q=float(m.group(4))))
    if not trials:
        for line in txt.splitlines():
            m = RE_SUMMARY.match(line)
            if m:
                trials.setdefault(m.group(1), []).append(
                    dict(trial=1, k=float(m.group(2)), q=float("nan")))

    return dict(
        log=path.name,
        mtime=path.stat().st_mtime,
        benchmark=bench_name,
        run=(run_m.group(1) if run_m else None),
        cell=(cell.group(1) if cell else "m0.000_ou0.000"),
        k_star=k_star, q_star=q_star,
        gate1_failed=bool(RE_GATE1F.search(txt)),
        gate2=(g2.group(1) if g2 else "not reached"),
        variants=trials,
        complete=bool(re.search(r"^Variants", txt, re.M)),
    )


def agg(v: List[Dict]) -> Dict:
    ks = [x["k"] for x in v]
    qs = [x["q"] for x in v if x["q"] == x["q"]]
    return dict(n=len(ks), k_mean=statistics.fmean(ks),
                k_sd=(statistics.pstdev(ks) if len(ks) > 1 else 0.0),
                q_mean=(statistics.fmean(qs) if qs else float("nan")))


ORDER = ["reference", "rk4_rollout", "dt_halved", "no_ridge", "all_matched"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    runs = [r for r in (parse_log(Path(p)) for p in sorted(glob.glob(str(LOGDIR / "*.log"))))
            if r]
    if not runs:
        raise SystemExit(f"no parsable logs in {LOGDIR}")

    # Two logs can describe the same (benchmark, cell) -- for instance when a
    # run is repeated under a newer version of the harness. Keep the one that
    # actually finished and passed, and say so, rather than emitting both as
    # separate rows of the LaTeX table where the duplication would be silent.
    best: Dict[tuple, Dict] = {}
    dropped: List[str] = []
    for r in runs:
        key = (r["benchmark"], r["cell"])
        cur = best.get(key)
        # Completed beats unfinished, passing beats failing, and among equals
        # the most recent log wins -- a repeat under a newer harness supersedes
        # the original, not the other way round.
        rank = (r["complete"], r["gate2"] == "PASS", r["mtime"])
        if cur is None or rank > (cur["complete"], cur["gate2"] == "PASS", cur["mtime"]):
            if cur is not None:
                dropped.append(f"{cur['log']} (superseded by {r['log']})")
            best[key] = r
        else:
            dropped.append(f"{r['log']} (superseded by {cur['log']})")
    if dropped:
        print("Duplicate (benchmark, cell) logs, keeping the completed/passing one:")
        for d in dropped:
            print(f"  dropped {d}")
        print()
    runs = list(best.values())

    out = LOGDIR / "summary.json"
    # NaN is not valid JSON: a strict parser rejects it. Exponents that were
    # never recorded are written as null instead.
    def _clean(o):
        if isinstance(o, float):
            return None if o != o else o
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        return o
    out.write_text(json.dumps(_clean(runs), indent=2, allow_nan=False))

    for r in sorted(runs, key=lambda x: (x["benchmark"], x["cell"])):
        status = ("INCOMPLETE - still running or aborted" if not r["complete"]
                  else f"gate2 {r['gate2']}")
        print("=" * 82)
        print(f"{r['benchmark']}  cell {r['cell']}   k* = {r['k_star']:.9f}   [{status}]")
        print("=" * 82)
        if r["gate1_failed"]:
            print("  gate 1 failed; numbers below, if any, are not to be used.")
        print(f"  {'variant':<14} {'n':>2} {'mean k':>13} {'bias':>9} {'removed':>9} "
              f"{'sd':>10} {'mean q':>10}")
        ref = agg(r["variants"]["reference"]) if "reference" in r["variants"] else None
        bref = ((ref["k_mean"] - r["k_star"]) / r["k_star"]) if ref else None
        for name in ORDER:
            if name not in r["variants"]:
                continue
            a = agg(r["variants"][name])
            b = (a["k_mean"] - r["k_star"]) / r["k_star"]
            rem = ("" if name == "reference" or not bref
                   else f"{(abs(bref)-abs(b))/abs(bref)*100:>8.1f}%")
            print(f"  {name:<14} {a['n']:>2} {a['k_mean']:>13.9f} {b*100:>8.3f}% "
                  f"{rem:>9} {a['k_sd']:>10.2e} {a['q_mean']:>10.6f}")
        print()

    print(f"Full per-trial detail written to {out}")

    if args.latex:
        print()
        print(r"% --- bias decomposition, generated by scripts/bias_collect.py ---")
        print(r"\begin{tabular}{@{}llrrrr@{}}")
        print(r"\toprule")
        print(r"Benchmark & Noise cell & Variant & $\hat{k}$ & Bias & Removed \\")
        print(r"\midrule")
        for r in sorted(runs, key=lambda x: (x["benchmark"], x["cell"])):
            if not r["complete"] or r["gate1_failed"]:
                continue
            ref = agg(r["variants"]["reference"])
            bref = (ref["k_mean"] - r["k_star"]) / r["k_star"]
            for name in ORDER:
                if name not in r["variants"]:
                    continue
                a = agg(r["variants"][name])
                b = (a["k_mean"] - r["k_star"]) / r["k_star"]
                rem = ("---" if name == "reference"
                       else f"{(abs(bref)-abs(b))/abs(bref)*100:.1f}\\%")
                cell = r["cell"].replace("_", r"\_")
                print(f"{r['benchmark']} & {cell} & {name.replace('_', ' ')} & "
                      f"{a['k_mean']:.6f} & {b*100:.3f}\\% & {rem} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")


if __name__ == "__main__":
    main()
