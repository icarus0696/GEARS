"""Recompute the tables of the paper from the published outputs in paper/results.

Every number is read from the per-trial result files written by the runs that
produced the paper; nothing is re-run. Usage, from the repository root:

    python paper/tables.py              # all tables
    python paper/tables.py E1 E2        # selected tables
    python paper/tables.py --level 2 --tag TAG   # from the outputs of a re-run
    python paper/tables.py --level 3 --tag TAG

--level 2 reads the final steps repeated by experiments/final_step_*.sh, and
--level 3 the experiments repeated from scratch by the other scripts of
experiments/, both run with TAG (outputs in results/). Parts that a level does
not repeat are read from paper/results; parts not found are reported as such.

Statistics are mean +/- standard deviation over the trials of a cell. The paper
uses the sample standard deviation (ddof = 1) in Tables 7 and 8 and the
population one (ddof = 0) in Table 9; each table below uses the paper's choice.
"""
import argparse
import copy
import json
import re
from pathlib import Path

import numpy as np
import sympy as sp

RESULTS = Path(__file__).resolve().parent / "results"
A = sp.Symbol("A", real=True)

RUNS = {
    "E1": "montecarlo_quadratic_E1regen_polish_20261008_081118",
    "E2": "montecarlo_abs_power_E2regen_polish_20261008_081118",
    "E2_sweep": {
        1.5: "montecarlo_abs_power_q1.5_E2q1.5_regen_20261008_103658",
        2.0: "montecarlo_abs_power_q2.0_E2q2.0_regen_20261008_103658",
        3.0: "montecarlo_abs_power_q3.0_E2q3.0_regen_20261009_140814",
    },
    "E3": {
        1.0: "montecarlo_bingham_sy1.0_E3sy1regen_polish_20261008_081118",
        2.5: "montecarlo_bingham_sy2.5_5eSev_ctrl_polish_20261007_225833",
        5.0: "montecarlo_bingham_sy5.0_E3sy5regen_polish_20261008_081118",
    },
    "E4": {
        1: "montecarlo_perzyna_sy2.5_q1.0_C8a_q1.0_polish_20261008_103658",
        2: "montecarlo_perzyna_sy2.5_q2.0_C8a_q2.0_polish_20261008_103658",
        3: "montecarlo_perzyna_sy2.5_q3.0_C8a_q3.0_polish_20261008_103658",
    },
    "out_of_library": [
        ("Severe", "full", "montecarlo_bingham_sy2.5_5eSev_ctrl_polish_20261007_225833"),
        ("Severe", "without bracket", "montecarlo_bingham_sy2.5_5eSev_comp_polish_20261007_225833"),
        ("Severe", "without bracket, no compositions", "montecarlo_bingham_sy2.5_5eSev_nocomp_polish_20261007_225833"),
        ("Benign", "full", "montecarlo_abs_power_q3.0_E2q3.0_regen_20261009_140814"),
        ("Benign", "without |A|^p", "montecarlo_abs_power_q3.0_5eBen_comp_legacy_20261009_140814"),
        ("Benign", "without |A|^p, no compositions", "montecarlo_abs_power_q3.0_5eBen_nocomp_legacy_20261009_140814"),
    ],
    # Section 5: final step of the experimental searches (F: full grammar,
    # R-20: compositions disabled, N_max = 20), Zener baseline, frozen moduli.
    "experimental": "rebuttal_polish_prescreen_20261009_141742",
    "zener": "rebuttal_polish_20261006",
    "frozen_moduli": "rebuttal_C8c_polish_prescreen_20261009_141742",
    # Section 4.2: coefficient bias with the structure pinned to the ground truth.
    "bias": "rebuttal_C6/summary.json",
}


# ---------------------------------------------------------------- utilities

def _folder(run):
    d = RESULTS / run
    if not d.exists():
        raise FileNotFoundError(d)
    return d


def load_trials(run):
    """Per-trial records of a Monte Carlo run: noise cell, expression, errors."""
    _folder(run)
    out = []
    for f in sorted((RESULTS / run / "results_json").glob("*.json")):
        j = json.loads(f.read_text())
        r = j["results"]
        m = re.search(r"_m([0-9.]+)_ou([0-9.]+)_trial(\d+)", f.stem)
        expr = r["expression"].split("=", 1)[1].strip()
        out.append({
            "sigma_m": float(m.group(1)),
            "sigma_ou": float(m.group(2)),
            "trial": int(m.group(3)),
            "expr": sp.sympify(expr, locals={"A": A}),
            "e_Gp": r.get("dma_Gp_rel_err"),
            "e_Gpp": r.get("dma_Gpp_rel_err"),
            "nrmse": r.get("train_nrmse"),
        })
    return out


def single_power(expr):
    """(k, p, kind) if expr is k*A**2 or k*|A|**p with a single term, else None."""
    if isinstance(expr, sp.Add):
        return None
    k, rest = expr.as_coeff_Mul()
    if rest == A**2:
        return float(k), 2.0, "A2"
    if isinstance(rest, sp.Pow) and rest.base in (A, sp.Abs(A)):
        return float(k), float(rest.exp), "A2" if (rest.base == A and rest.exp == 2) else "abs"
    if rest == sp.Abs(A):
        return float(k), 1.0, "abs"
    return None


def macaulay(expr):
    """(k, sigma, r) if expr is k*<|A| - sigma>_+**r with a single term, else None."""
    if isinstance(expr, sp.Add):
        return None
    k, rest = expr.as_coeff_Mul()
    r = 1.0
    if isinstance(rest, sp.Pow):
        rest, r = rest.base, float(rest.exp)
    if not isinstance(rest, sp.Max) or len(rest.args) != 2 or 0 not in rest.args:
        return None
    inner = [a for a in rest.args if a != 0][0]
    sigma = -float(inner - sp.Abs(A))
    if sp.simplify(inner + sigma - sp.Abs(A)) != 0:
        return None
    return float(k), sigma, r


def rounded(expr, digits=4):
    """Expression with every floating constant rounded to `digits` significant digits."""
    return sp.sstr(expr.xreplace({n: sp.Float(f"{float(n):.{digits}g}") for n in expr.atoms(sp.Float)}))


def pm(values, ddof, fmt):
    v = np.asarray(list(values), dtype=float)
    return f"{v.mean():{fmt}} $\\pm$ {v.std(ddof=ddof):{fmt}}"


def mean_std(values, ddof):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return f"{v.mean():.4f} $\\pm$ {v.std(ddof=ddof):.4f}"


def cells(trials):
    keys = sorted({(t["sigma_m"], t["sigma_ou"]) for t in trials})
    return [(k, [t for t in trials if (t["sigma_m"], t["sigma_ou"]) == k]) for k in keys]


# ------------------------------------------------------------------- tables

def table_E1():
    """Table 7: Newtonian viscosity benchmark (E1)."""
    print("Table 7 (E1): sigma_m & sigma_OU & Exact (%) & Near-exact (%) & e_G' & e_G''")
    trials = load_trials(RUNS["E1"])
    n_exact = n_near = 0
    for (sm, so), ts in cells(trials):
        cls = [single_power(t["expr"]) for t in ts]
        exact = [c is not None and c[2] == "A2" for c in cls]
        near = [c is not None and (c[2] == "A2" or abs(c[1] - 2.0) < 0.05) for c in cls]
        n_exact += sum(exact)
        n_near += sum(near)
        print(f"{sm:.3f} & {so:.3f} & {100 * np.mean(exact):5.1f} & {100 * np.mean(near):5.1f} & "
              f"{mean_std((t['e_Gp'] for t in ts), 1)} & {mean_std((t['e_Gpp'] for t in ts), 1)} \\\\")
    print(f"exact {n_exact}/{len(trials)}, near-exact only {n_near - n_exact}/{len(trials)}\n")


def table_E2():
    """Table 8: power-law benchmark (E2), q* = 3."""
    print("Table 8 (E2): sigma_m & sigma_OU & Exact (%) & e_G' & e_G''")
    trials = load_trials(RUNS["E2"])
    hits, ks, qs = 0, [], []
    for (sm, so), ts in cells(trials):
        cls = [single_power(t["expr"]) for t in ts]
        exact = [c is not None and c[2] == "abs" and abs(c[1] - 3.0) < 0.15 for c in cls]
        for c, e in zip(cls, exact):
            if e:
                ks.append(c[0])
                qs.append(c[1])
        hits += sum(exact)
        print(f"{sm:.3f} & {so:.3f} & {100 * np.mean(exact):5.1f} & "
              f"{mean_std((t['e_Gp'] for t in ts), 1)} & {mean_std((t['e_Gpp'] for t in ts), 1)} \\\\")
    print(f"exact {hits}/{len(trials)}; over them k = {np.mean(ks):.4f} +/- {np.std(ks, ddof=1):.4f}, "
          f"q = {np.mean(qs):.3f} +/- {np.std(qs, ddof=1):.3f}")
    allp = [t for t in trials]
    print(f"over all {len(allp)} runs: e_G' = {mean_std((t['e_Gp'] for t in allp), 1)}, "
          f"e_G'' = {mean_std((t['e_Gpp'] for t in allp), 1)}\n")


def table_E2_sweep():
    """Table 9: exponent sweep of E2, noise-free."""
    print("Table 9 (E2 sweep): q* & Exact (%) & Alt. form (%) & q & k & e_G' & e_G''")
    for q, run in RUNS["E2_sweep"].items():
        ts = load_trials(run)
        cls = [single_power(t["expr"]) for t in ts]
        hit = [c is not None and abs(c[1] - q) < 0.15 for c in cls]
        good = [c for c, h in zip(cls, hit) if h]
        print(f"{q:.1f} & {100 * np.mean(hit):.0f} & {100 * (1 - np.mean(hit)):.0f} & "
              f"{pm((c[1] for c in good), 0, '.3f')} & {pm((c[0] for c in good), 0, '.3f')} & "
              f"{pm((t['e_Gp'] for t in ts), 0, '.4f')} & {pm((t['e_Gpp'] for t in ts), 0, '.4f')} \\\\")
    print()


def table_E3():
    """Table 10: Bingham benchmark (E3), noise-free."""
    print("Table 10 (E3): sigma_Y & Exact (%) & sigma & r & k & nRMSE & Alt. form (%)")
    for sy, run in RUNS["E3"].items():
        ts = load_trials(run)
        cls = [macaulay(t["expr"]) for t in ts]
        hit = [c is not None and abs(c[2] - 2.0) < 0.15 for c in cls]
        good = [c for c, h in zip(cls, hit) if h]
        print(f"{sy:.1f} & {100 * np.mean(hit):.0f} & {pm((c[1] for c in good), 0, '.3f')} & "
              f"{pm((c[2] for c in good), 0, '.2f')} & {pm((c[0] for c in good), 0, '.3f')} & "
              f"{np.mean([t['nrmse'] for t in ts]):.4f} & {100 * (1 - np.mean(hit)):.0f} \\\\")
    print()


def table_E4():
    """Table 11: same threshold, different post-yield kinetics (E4)."""
    print("Table 11 (E4): q & Identified & nRMSE & Trials (ground-truth structure)")
    for q, run in RUNS["E4"].items():
        ts = load_trials(run)
        ok = [(t, macaulay(t["expr"])) for t in ts]
        ok = [(t, c) for t, c in ok if c is not None and c[2] == q]
        if not ok:
            print(f"{q} & none & -- & 0/{len(ts)} \\\\")
            continue
        t, c = min(ok, key=lambda tc: tc[0]["nrmse"])
        print(f"{q} & {c[0]:.3f} <|A|-{c[1]:.3f}>^{c[2]:g} & {t['nrmse']:.4f} & {len(ok)}/{len(ts)} \\\\")
    print()


def table_out_of_library():
    """Table 12: out-of-library benchmarks. Distinct identified forms per arm."""
    print("Table 12 (out of library): case & library & identified & trials & nRMSE")
    for case, lib, run in RUNS["out_of_library"]:
        ts = load_trials(run)
        groups = {}
        for t in ts:
            key = round(t["nrmse"], 4)
            groups.setdefault(key, []).append(t)
        for key, g in sorted(groups.items()):
            e = rounded(g[0]["expr"])
            print(f"{case} & {lib} & {e} & {len(g)}/{len(ts)} & {key:.4f}")
    print()


def _inrun_best(run):
    """Best of the final step run inside the search (--polish-final), per trial."""
    out = {}
    for f in sorted((_folder(run) / "results_json").glob("*.json")):
        polish = json.loads(f.read_text())["results"]["result_info"].get("polish") or {}
        if polish.get("best"):
            out[f.stem] = polish["best"]
    return out


def _best_records(folder, pattern, key):
    """Best polished record (lowest f_best) per group of final-step files."""
    best = {}
    for f in sorted(_folder(folder).glob(pattern)):
        rec = json.loads(f.read_text())
        g = key(f.stem)
        if g not in best or float(rec["f_best"]) < float(best[g]["f_best"]):
            best[g] = rec
    return best


def normalized(phi):
    """phi - phi(0). The final step re-fits the additive constants of a structure too
    (the -1 of cosh(u) - 1 becomes a free constant), so a stored expression can carry
    an offset. The offset does not enter the flow rule, which depends only on the
    derivative; the paper reports the normalized form, with phi*(0) = 0."""
    e = sp.sympify(phi, locals={"A": A})
    return sp.expand(e - e.subs(A, 0))


def table_experimental():
    """Table 13: experimental campaign, best potential per trial after the final step."""
    print("Table 13 (experimental): arm & trial & potential & nRMSE & G_inf & G_1")
    if isinstance(RUNS["experimental"], dict):      # recommended/run.sh: final step inside each run
        for arm, run in RUNS["experimental"].items():
            for stem, r in _inrun_best(run).items():
                print(f"{arm} & {stem.split('trial')[-1]} & {rounded(normalized(r['phi']), 3)} & "
                      f"{float(r['f_best']):.4f} & {float(r['Einf']):.2f} & {float(r['E1']):.2f}")
        z = min(_inrun_best(RUNS["zener"]).values(), key=lambda r: float(r["f_best"]))
        print(f"linear Zener & - & {rounded(normalized(z['phi']), 3)} & "
              f"{float(z['f_best']):.4f} & {float(z['Einf']):.2f} & {float(z['E1']):.2f}\n")
        return
    for arm in ("F", "R-20"):
        best = _best_records(RUNS["experimental"], f"{arm}_t*.json", lambda s: s.split("_s")[0])
        for tag, r in best.items():
            phi = rounded(normalized(r["phi"]), 3)
            print(f"{arm} & {tag.split('_t')[-1]} & {phi} & {float(r['f_best']):.4f} & "
                  f"{float(r['Einf']):.2f} & {float(r['E1']):.2f}")
    z = min((json.loads(f.read_text()) for f in (RESULTS / RUNS["zener"]).glob("Zener_k*.json")),
            key=lambda r: float(r["f_best"]))
    print(f"linear Zener & - & {rounded(normalized(z['phi']), 3)} & "
          f"{float(z['f_best']):.4f} & {float(z['Einf']):.2f} & {float(z['E1']):.2f}\n")


def frozen_moduli():
    """Section 5.2: best error with the moduli frozen at G_inf = 1.2 MPa and three G_1."""
    print("Section 5.2 (frozen moduli): G_1 & best nRMSE over ten trials")
    if (_folder(RUNS["frozen_moduli"]) / "results_json").exists():   # recommended/run.sh
        best = {}
        for stem, r in _inrun_best(RUNS["frozen_moduli"]).items():
            g = stem.split("_trial")[0]
            if g not in best or float(r["f_best"]) < float(best[g]["f_best"]):
                best[g] = r
    else:
        best = _best_records(RUNS["frozen_moduli"], "E1_*.json", lambda s: s.split("_trial")[0])
    for tag, r in sorted(best.items()):
        print(f"{float(r['E1']):.1f} & {float(r['f_best']):.4f}  (G_inf = {float(r['Einf']):.1f})")
    print()


def bias_decomposition():
    """Section 4.2: bias of the coefficient with the structure fixed to the ground truth,
    and the share of it removed by integrating the rollout with the data integrator."""
    print("Section 4.2 (bias): benchmark & cell & trials & bias of k (%) & removed by matching the integrators (%)")
    for b in json.loads(_folder(RUNS["bias"]).read_text()):
        v = b["variants"]
        ref = np.mean([x["k"] for x in v["reference"]])
        rk4 = np.mean([x["k"] for x in v["rk4_rollout"]])
        bias = 100 * (ref - b["k_star"]) / b["k_star"]
        removed = 100 * (ref - rk4) / (ref - b["k_star"])
        print(f"{b['benchmark']} & {b['cell']} & {len(v['reference'])} & {bias:+.3f} & {removed:.1f}   "
              f"(gate 2 {b['gate2']})")
    print()


TABLES = {"E1": table_E1, "E2": table_E2, "E2_sweep": table_E2_sweep, "E3": table_E3,
          "E4": table_E4, "out_of_library": table_out_of_library,
          "experimental": table_experimental, "frozen_moduli": frozen_moduli,
          "bias": bias_decomposition}


def rerun_runs(level, tag):
    """RUNS for the outputs that the scripts of experiments/ write with TAG in
    results/. Parts a level does not repeat keep the published outputs."""
    new = lambda name: str(RESULTS.parents[1] / "results" / name)
    runs = copy.deepcopy(RUNS)
    if level == 2:
        ren = lambda n: new(re.sub(r"_2026\d{4}_\d{6}$", f"_{tag}", n))
        runs["E1"], runs["E2"] = ren(RUNS["E1"]), ren(RUNS["E2"])
        runs["E3"] = {k: ren(v) for k, v in RUNS["E3"].items()}
        runs["E4"] = {k: ren(v) for k, v in RUNS["E4"].items()}
        runs["out_of_library"] = [(c, lib, ren(r) if c == "Severe" else r) for c, lib, r in RUNS["out_of_library"]]
    else:
        runs["E1"] = new(f"montecarlo_quadratic_E1_polish_{tag}")
        runs["E2"] = new(f"montecarlo_abs_power_E2_polish_{tag}")
        runs["E2_sweep"] = {q: new(f"montecarlo_abs_power_q{q}_E2q{q}_{tag}") for q in (1.5, 2.0, 3.0)}
        runs["E3"] = {sy: new(f"montecarlo_bingham_sy{sy}_E3sy{sy}_polish_{tag}") for sy in (1.0, 2.5, 5.0)}
        runs["E4"] = {q: new(f"montecarlo_perzyna_sy2.5_q{q:.1f}_E4q{q:.1f}_polish_{tag}") for q in (1, 2, 3)}
        runs["out_of_library"] = [
            ("Severe", "full", runs["E3"][2.5]),
            ("Severe", "without bracket", new(f"montecarlo_bingham_sy2.5_severe_comp_polish_{tag}")),
            ("Severe", "without bracket, no compositions", new(f"montecarlo_bingham_sy2.5_severe_nocomp_polish_{tag}")),
            ("Benign", "full", runs["E2_sweep"][3.0]),
            ("Benign", "without |A|^p", new(f"montecarlo_abs_power_q3.0_benign_comp_{tag}")),
            ("Benign", "without |A|^p, no compositions", new(f"montecarlo_abs_power_q3.0_benign_nocomp_{tag}")),
        ]
        runs["bias"] = new("bias_decomposition/summary.json")
    runs["experimental"] = runs["zener"] = new(f"final_step_experimental_{tag}")
    runs["frozen_moduli"] = new(f"final_step_frozen_moduli_{tag}")
    return runs


def recommended_runs(tag):
    """RUNS for the outputs of recommended/run.sh run with TAG: one folder per
    run, with the final step inside it. The bias decomposition is not part of
    those runs."""
    new = lambda name: str(RESULTS.parents[1] / "results" / name)
    runs = copy.deepcopy(RUNS)
    runs["E1"] = new(f"montecarlo_quadratic_E1_{tag}")
    runs["E2"] = new(f"montecarlo_abs_power_E2_{tag}")
    runs["E2_sweep"] = {q: new(f"montecarlo_abs_power_q{q}_E2q{q}_{tag}") for q in (1.5, 2.0, 3.0)}
    runs["E3"] = {sy: new(f"montecarlo_bingham_sy{sy}_E3sy{sy}_{tag}") for sy in (1.0, 2.5, 5.0)}
    runs["E4"] = {q: new(f"montecarlo_perzyna_sy2.5_q{q:.1f}_E4q{q:.1f}_{tag}") for q in (1, 2, 3)}
    runs["out_of_library"] = [
        ("Severe", "full", runs["E3"][2.5]),
        ("Severe", "without bracket", new(f"montecarlo_bingham_sy2.5_severe_comp_{tag}")),
        ("Severe", "without bracket, no compositions", new(f"montecarlo_bingham_sy2.5_severe_nocomp_{tag}")),
        ("Benign", "full", runs["E2_sweep"][3.0]),
        ("Benign", "without |A|^p", new(f"montecarlo_abs_power_q3.0_benign_comp_{tag}")),
        ("Benign", "without |A|^p, no compositions", new(f"montecarlo_abs_power_q3.0_benign_nocomp_{tag}")),
    ]
    runs["experimental"] = {"F": new(f"experimental_sin_all_amp_montecarlo_F_{tag}"),
                            "R-20": new(f"experimental_sin_all_amp_montecarlo_R20_{tag}")}
    runs["zener"] = new(f"experimental_sin_all_amp_advanced_Zener_{tag}")
    runs["frozen_moduli"] = new(f"experimental_sin_all_amp_montecarlo_frozen_{tag}")
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tables", nargs="*", choices=list(TABLES), help="tables to print (default: all)")
    ap.add_argument("--level", type=int, choices=(1, 2, 3), default=1,
                    help="1: published outputs (default); 2, 3: outputs of experiments/ run with --tag")
    ap.add_argument("--tag", help="TAG the scripts of experiments/ were run with (levels 2 and 3)")
    ap.add_argument("--recommended", action="store_true",
                    help="outputs of recommended/run.sh run with --tag (not a replication; see docs/choices.md)")
    args = ap.parse_args()
    if args.recommended:
        if not args.tag:
            ap.error("--recommended needs --tag")
        RUNS.clear()
        RUNS.update(recommended_runs(args.tag))
        args.tables = args.tables or [t for t in TABLES if t != "bias"]
    elif args.level > 1:
        if not args.tag:
            ap.error("--level 2 and 3 need --tag")
        runs = rerun_runs(args.level, args.tag)
        RUNS.clear()
        RUNS.update(runs)
    for name in args.tables or TABLES:
        try:
            TABLES[name]()
        except FileNotFoundError as e:
            print(f"{name}: outputs not found ({e})\n")


if __name__ == "__main__":
    main()
