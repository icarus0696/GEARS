"""
Experimental SIN benchmark: discover dissipation potential from raw
sinusoidal stress–strain time series (Zwick rig data, May 2026 batch).

Pipeline mirrors ``run_experimental_diab_et_al_benchmark`` but uses the
SIN loader (raw .txt files with γ = spostamento/0.04 and τ = force/800).

Filename pattern: ``A<amp>_F<freq>_C<n_cycles>.txt``
(e.g. ``A0.1_F1.00_C10.txt`` = amp label 0.1, freq 1 Hz, 10 cycles).

By default we keep frequencies ≤ 1 Hz (per supervisor instructions).
``--variant low_amp`` restricts to A0.1 only; ``--variant all_amp``
uses every amplitude found.
"""
import argparse
import json
import multiprocessing
import random
import signal
import sys
import time
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gears.train.sr_baseline import BaselineConfig, run_gplearn_baseline
from gears.config.presets import get_preset, PRESETS, BENCHMARK_TO_PRESET
from gears.data.experimental_sin_loader import (
    build_sin_dataset, extract_last_cycle, load_sin_file, parse_sin_filename,
    add_dma_scalars_to_dataset,
)
from gears.data.experimental_hysteresis_loader import estimate_moduli_from_loops
from gears.utils.plotting import save_dataset_plots
from gears.utils.statistics import make_summary_plots
from gears.utils.expression_comparison import compare_expressions_across_runs
from gears.utils.run_signature import log_run_signature

DEFAULT_PPC = 128
DEFAULT_CYCLES = 1
SIN_BENCHMARK = "experimental_sin"

_current_pool = None


def _signal_handler(signum, frame):
    global _current_pool
    if _current_pool is not None:
        print("\n[INTERRUPTED] Terminating workers...", file=sys.stderr)
        _current_pool.terminate()
        _current_pool.join()
    sys.exit(130 if signum == signal.SIGINT else 0)


def _save_npz_dataset(out_path: Path, data: dict, meta: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for key in ("time_list", "strain_list", "stress_true_list",
                "stress_meas_list", "z_true_list"):
        val = data.get(key)
        if val is not None:
            payload[key] = np.array(val, dtype=object)
    payload["meta"] = json.dumps(meta)
    np.savez_compressed(out_path, **payload)


def _sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_single_sin_config(
    txt_paths: List[Path], E_inf: float, E1: float, ts: str, run_id: str,
    seed: int = 42, preset: Optional[Dict[str, Any]] = None,
    ppc: int = DEFAULT_PPC,
    base_results_dir: Optional[Path] = None,
    base_data_dir: Optional[Path] = None,
    trial_number: Optional[int] = None,
    trial_log_file: Optional[Path] = None,
    training_integrator: str = "euler",
    plotting_integrator: str = "rk4",
    fitness_timeout: Optional[float] = None,
    tune_E1: bool = False,
    tune_E1_min_factor: float = 0.5, tune_E1_max_factor: float = 2.0,
    tune_Einf: bool = False,
    tune_Einf_min_factor: float = 0.5, tune_Einf_max_factor: float = 2.0,
    fitness_mode: str = "hysteresis",
    loop_area_weight: float = 0.5,
    n_cycles: int = 10,
    debug_fix_expr: Optional[str] = None,
    train_fraction: float = 1.0,
    adaptive_substep: bool = False,
    macaulay_k_bound: Optional[float] = None,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)

    if trial_log_file is not None:
        trial_log_file.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(trial_log_file, "w", encoding="utf-8")
        stdout_ctx = redirect_stdout(log_fh); stderr_ctx = redirect_stderr(log_fh)
        stdout_ctx.__enter__(); stderr_ctx.__enter__()
    else:
        log_fh = None; stdout_ctx = stderr_ctx = None

    try:
        log_run_signature(print, title="TRIAL", items={
            'benchmark': SIN_BENCHMARK, 'seed': seed, 'E_inf': E_inf, 'E1': E1,
            'ppc': ppc, 'training_integrator': training_integrator,
            'plotting_integrator': plotting_integrator,
            'fitness_timeout': fitness_timeout,
            'tune_E1': bool(tune_E1), 'tune_Einf': bool(tune_Einf),
            'trial_number': trial_number, 'run_id': run_id, 'timestamp': ts,
            'txt_paths': [str(p) for p in txt_paths], 'preset': preset or {},
        })

        print(f"[SIN] Building dataset from {len(txt_paths)} .txt file(s)...")
        _full_history_n_cycles = n_cycles if fitness_mode == "hysteresis_history" else 0
        data = build_sin_dataset(
            txt_paths=txt_paths, ppc=ppc, cycles=DEFAULT_CYCLES,
            E_inf=E_inf, E1=E1,
            full_history_n_cycles=_full_history_n_cycles,
        )
        if fitness_mode == "hysteresis_history":
            print(f"[SIN] fitness_mode=hysteresis_history: fitting full "
                  f"{n_cycles}-cycle history per sample (transient + steady)")
        meta = data["meta"]
        meta["seed"] = seed; meta["run_id"] = run_id

        S_eff = len(data["strain_list"])
        unique_freqs = meta["sinusoid"]["freqs_hz"]
        unique_amps = meta["sinusoid"]["amps"]
        print(f"[SIN] {S_eff} samples "
              f"({meta['num_amplitudes']} amps × {meta['num_frequencies']} freqs)")
        print(f"[SIN] Amplitudes (γ actual): {unique_amps}")
        print(f"[SIN] Amplitudes (filename labels, mm): {meta['sinusoid'].get('nominal_amps', [])}")
        print(f"[SIN] Frequencies: {unique_freqs} Hz")

        data_dir = base_data_dir if base_data_dir is not None else Path("data/benchmarks")
        experiment_dir = data_dir / f"experimental_sin_{run_id}_{ts}"
        experiment_dir.mkdir(parents=True, exist_ok=True)
        ds_path = experiment_dir / f"experimental_sin_{run_id}_{ts}.npz"
        _save_npz_dataset(ds_path, data, meta)
        print(f"[SIN] Saved dataset: {ds_path}")

        # Switch to DMA scalar fitness if requested: precompute G'/G'' and
        # inject them into the metadata before saving the .npz file.
        if fitness_mode == "dma_scalars":
            add_dma_scalars_to_dataset(data, txt_paths)
            # Re-save with updated metadata
            _save_npz_dataset(ds_path, data, data["meta"])
            meta = data["meta"]
        elif fitness_mode == "hysteresis_meas":
            # Tell the GP fitness to use the measured strain history as the
            # rollout input (instead of regenerating a pure sinusoid).
            # Eliminates the "input mismatch" bias documented in
            # rollout_candidate_hysteresis_measured(). Costs ~8x more per
            # fitness eval (periodic burn-in over the measured cycle).
            meta["sinusoid"]["rollout_strain_mode"] = "measured"
            data["meta"] = meta
            _save_npz_dataset(ds_path, data, meta)
            print("[SIN] fitness_mode=hysteresis_meas: rollout will use "
                  "measured γ(t) as input (not A·sin(ωt))")
        elif fitness_mode == "hysteresis_loop":
            # Add a loop-area penalty to the σ(t) NRMSE fitness:
            #   err_j = NRMSE_σ + λ · |area(σ_pred, γ) − area(σ_meas, γ)| / area(σ_meas, γ)
            # Captures the dissipation per cycle (∮ σ dγ) which a small
            # NRMSE on σ(t) does NOT always reflect (elastic backbone
            # dominates σ; thin hysteresis loop ≠ low NRMSE).
            meta["sinusoid"]["loop_area_weight"] = float(loop_area_weight)
            data["meta"] = meta
            _save_npz_dataset(ds_path, data, meta)
            print(f"[SIN] fitness_mode=hysteresis_loop: σ NRMSE + "
                  f"{loop_area_weight}·loop_area_error")

        try:
            print(f"[SIGNATURE] dataset_npz_sha256: {_sha256_file(ds_path)}  "
                  f"bytes={ds_path.stat().st_size}  path={ds_path}")
        except Exception as e:
            print(f"[SIGNATURE] dataset_npz_sha256: N/A (error: {e})")

        save_dataset_plots(
            data, ds_path.with_suffix(""), title_prefix=f"sin_{run_id}",
            amps=unique_amps, freqs=unique_freqs,
        )

        gp_params: Dict[str, Any] = {
            "population_size": 100, "generations": 10,
            "parsimony_coefficient": 3e-3, "gp_max_depth": 3, "gp_max_nodes": 10,
            "gp_tournament_fraction": 0.05, "gp_elite_fraction": 0.1,
            "gp_cx_rate": 0.8, "gp_mut_rate": 0.5,
            "gp_tune_constants": True, "gp_tune_maxiter": 100,
            "gp_tune_exponents": True, "log_every": 1,
        }
        if preset:
            gp_params.update(preset)
        for _k in ("dma_mode", "dma_adaptive", "dma_use_last_cycles",
                   "dma_adaptive_min_cycles", "dma_adaptive_max_cycles",
                   "dma_adaptive_tol", "dma_ppc"):
            gp_params.pop(_k, None)
        if debug_fix_expr:
            gp_params["debug_fix_expr"] = debug_fix_expr
            # Force tiny dummy pop and zero crossover/mutation: every gen
            # = one round of constant tuning on the fixed expression.
            gp_params["population_size"] = 5
            gp_params["gp_cx_rate"] = 0.0
            gp_params["gp_mut_rate"] = 0.0
            print(f"[DEBUG-FIX] Forcing initial pop to: {debug_fix_expr} "
                  f"(pop=5, cx=0, mut=0)")

        if base_results_dir is not None:
            plots_dir = base_results_dir / f"experimental_sin_{run_id}_{ts}"
        else:
            plots_dir = Path("results") / f"experimental_sin_{run_id}_{ts}"

        cfg = BaselineConfig(
            T=DEFAULT_CYCLES / min(unique_freqs),
            num_time_points=0, num_samples=S_eff,
            E_inf=E_inf, E1=E1, eta_true=1.0,
            ou_sigma=0.0, meas_stress_std=0.0,
            train_fraction=float(train_fraction), random_state=seed,
            adaptive_substep=bool(adaptive_substep),
            macaulay_k_bound=(float(macaulay_k_bound) if macaulay_k_bound is not None else None),
            smooth_win=5, verbose=True,
            dataset_path=str(ds_path), save_path=None,
            plots_dir=str(plots_dir),
            training_integrator=training_integrator,
            plotting_integrator=plotting_integrator,
            fitness_timeout=fitness_timeout,
            gp_tune_E1=bool(tune_E1),
            gp_tune_E1_min_factor=float(tune_E1_min_factor),
            gp_tune_E1_max_factor=float(tune_E1_max_factor),
            gp_tune_Einf=bool(tune_Einf),
            gp_tune_Einf_min_factor=float(tune_Einf_min_factor),
            gp_tune_Einf_max_factor=float(tune_Einf_max_factor),
            dma_mode=True, dma_adaptive=True,
            dma_use_last_cycles=2, dma_adaptive_min_cycles=5,
            dma_adaptive_max_cycles=15, dma_adaptive_tol=0.05,
            dma_ppc=ppc, **gp_params,
        )

        t0 = time.time()
        results = run_gplearn_baseline(cfg)
        elapsed = time.time() - t0

        if results.get("result_info"):
            rd = Path(cfg.plots_dir); rd.mkdir(parents=True, exist_ok=True)
            for label in ("initial_population", "final_population"):
                pop = results["result_info"].get(label)
                if pop:
                    with open(rd / f"{label}.json", "w") as f:
                        json.dump({"run_id": run_id, "timestamp": ts,
                                   "population_size": len(pop),
                                   "population": pop}, f, indent=2)

        config_dict = {
            "E_inf": E_inf, "E1": E1,
            "freqs_hz": unique_freqs, "amplitudes": unique_amps,
            "source": SIN_BENCHMARK,
        }
        result_dict: Dict[str, Any] = {
            "run_id": run_id, "config": config_dict,
            "dataset_path": str(ds_path), "dataset_meta": meta,
            "train_config": {k: v for k, v in vars(cfg).items()
                             if not k.endswith("_path")},
            "results": results, "elapsed_sec": elapsed,
        }
        if trial_number is not None:
            result_dict["trial_number"] = trial_number
    finally:
        if stdout_ctx is not None:
            stdout_ctx.__exit__(None, None, None)
        if stderr_ctx is not None:
            stderr_ctx.__exit__(None, None, None)
        if log_fh is not None:
            log_fh.close()

    return result_dict


def _run_single_task_wrapper(args):
    (txt_paths, E_inf_val, E1_val, ts_val, run_id_val, seed_val,
     preset_val, ppc, base_res, base_data, trial_num, trial_log,
     train_int, plot_int, fit_to,
     tune_e1, tune_e1_min, tune_e1_max,
     tune_einf, tune_einf_min, tune_einf_max,
     fitness_mode, loop_area_weight, n_cycles, debug_fix_expr,
     train_fraction, adaptive_substep, macaulay_k_bound) = args
    return run_single_sin_config(
        txt_paths=txt_paths, E_inf=E_inf_val, E1=E1_val, ts=ts_val,
        run_id=run_id_val, seed=seed_val, preset=preset_val, ppc=ppc,
        base_results_dir=base_res, base_data_dir=base_data,
        trial_number=trial_num, trial_log_file=trial_log,
        training_integrator=train_int, plotting_integrator=plot_int,
        fitness_timeout=fit_to,
        tune_E1=bool(tune_e1),
        tune_E1_min_factor=float(tune_e1_min),
        tune_E1_max_factor=float(tune_e1_max),
        tune_Einf=bool(tune_einf),
        tune_Einf_min_factor=float(tune_einf_min),
        tune_Einf_max_factor=float(tune_einf_max),
        fitness_mode=fitness_mode,
        loop_area_weight=float(loop_area_weight),
        n_cycles=int(n_cycles),
        debug_fix_expr=debug_fix_expr,
        train_fraction=float(train_fraction),
        adaptive_substep=bool(adaptive_substep),
        macaulay_k_bound=macaulay_k_bound,
    )


def run_advanced_mode(
    ts: str, txt_paths: List[Path],
    preset: Optional[Dict[str, Any]] = None,
    E_inf: float = 0.8, E1_values: Optional[List[float]] = None,
    num_trials: int = 1, base_seed: int = 42,
    training_integrator: str = "euler", plotting_integrator: str = "rk4",
    fitness_timeout: Optional[float] = None,
    num_workers: Optional[int] = None,
    tune_E1: bool = False,
    tune_E1_min_factor: float = 0.5, tune_E1_max_factor: float = 2.0,
    tune_Einf: bool = False,
    tune_Einf_min_factor: float = 0.5, tune_Einf_max_factor: float = 2.0,
    variant_tag: str = "all_amp",
    fitness_mode: str = "hysteresis",
    loop_area_weight: float = 0.5,
    n_cycles: int = 10,
    debug_fix_expr: Optional[str] = None,
    train_fraction: float = 1.0,
    adaptive_substep: bool = False,
    macaulay_k_bound: Optional[float] = None,
) -> List[Dict[str, Any]]:
    if E1_values is None:
        E1_values = [1.0, 1.6, 2.5]

    print("=" * 60)
    print(f"SIN BENCHMARK – ADVANCED MODE [variant={variant_tag}, fitness={fitness_mode}]")
    if num_trials > 1:
        print(f"Monte Carlo: {num_trials} trials per E1 value")
    print("=" * 60)

    results: List[Dict[str, Any]] = []
    mode_str = "montecarlo" if num_trials > 1 else "advanced"
    summary_dir = Path("results") / f"experimental_sin_{variant_tag}_{mode_str}_{ts}"
    benchmark_data_dir = Path("data/benchmarks") / f"benchmark_sin_{variant_tag}_{mode_str}_{ts}"
    results_json_dir = summary_dir / "results_json"
    results_json_dir.mkdir(parents=True, exist_ok=True)
    benchmark_data_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path("logs") / f"benchmark_sin_{variant_tag}_{mode_str}_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)
    main_log = open(log_dir / "main.log", "w", encoding="utf-8")

    def log_main(msg, end="\n"):
        print(msg, end=end)
        main_log.write(msg + "\n"); main_log.flush()

    tasks = []
    for E1 in E1_values:
        for trial in range(1, num_trials + 1):
            rid = f"E1_{E1:.2f}_trial{trial:02d}" if num_trials > 1 else f"E1_{E1:.2f}"
            config_hash = int(abs(hash(E1))) % (2**20)
            trial_seed = (base_seed + config_hash * 10000 + trial * 1000) % (2**31)
            tlf = log_dir / f"trial_{rid}.log" if num_trials > 1 else None
            tasks.append((
                txt_paths, E_inf, E1, ts, rid, trial_seed,
                preset, DEFAULT_PPC, summary_dir, benchmark_data_dir,
                trial if num_trials > 1 else None, tlf,
                training_integrator, plotting_integrator, fitness_timeout,
                bool(tune_E1), float(tune_E1_min_factor), float(tune_E1_max_factor),
                bool(tune_Einf), float(tune_Einf_min_factor), float(tune_Einf_max_factor),
                fitness_mode, float(loop_area_weight), int(n_cycles),
                debug_fix_expr, float(train_fraction),
                bool(adaptive_substep), macaulay_k_bound,
            ))

    total_runs = len(tasks)
    log_main(f"\nTotal runs: {total_runs}")

    if num_trials > 1 and len(tasks) > 1:
        if num_workers is None:
            try:
                num_workers = min(16, max(1, multiprocessing.cpu_count() - 1))
            except NotImplementedError:
                num_workers = 1
        else:
            num_workers = max(1, int(num_workers))

        log_main(f"Parallelising across {num_workers} workers...")
        global _current_pool
        pool = None
        try:
            signal.signal(signal.SIGTERM, _signal_handler)
            signal.signal(signal.SIGINT, _signal_handler)
            pool = multiprocessing.Pool(processes=num_workers)
            _current_pool = pool
            for i, result in enumerate(pool.imap_unordered(_run_single_task_wrapper, tasks), 1):
                rf = results_json_dir / f"{result['run_id']}.json"
                with open(rf, "w") as f:
                    json.dump(result, f, indent=2)
                results.append(result)
                log_main(f"\r  [{i}/{total_runs}] done", end="")
            log_main("")
        except KeyboardInterrupt:
            log_main("\n[INTERRUPTED]")
            if pool:
                pool.terminate(); pool.join(timeout=5)
            raise
        finally:
            _current_pool = None
            if pool:
                pool.close(); pool.join()
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
    else:
        for i, task in enumerate(tasks, 1):
            log_main(f"\n[Run {i}/{total_runs}] {task[5]}")
            result = _run_single_task_wrapper(task)
            rf = results_json_dir / f"{result['run_id']}.json"
            with open(rf, "w") as f:
                json.dump(result, f, indent=2)
            results.append(result)

    log_main("\n" + "=" * 60); log_main("SUMMARY"); log_main("=" * 60)
    log_main(f"{'Run ID':<35} {'Train nRMSE':<15} {'Test nRMSE':<15}")
    log_main("-" * 70)
    for r in results:
        tr = r["results"].get("train_nrmse", float("nan"))
        te = r["results"].get("test_nrmse", float("nan"))
        log_main(f"{r['run_id']:<35} {tr:<15.4f} {te:<15.4f}")

    try:
        make_summary_plots(results, summary_dir, per_e1=True)
    except Exception as e:
        log_main(f"[WARN] summary plots failed: {e}")
    try:
        comp = compare_expressions_across_runs(
            [{"expression": r["results"].get("expression", ""),
              "run_id": r["run_id"], "config": r["config"]} for r in results]
        )
        log_main(f"\nUnique expressions: {comp['unique_expressions']}")
        with open(summary_dir / "expression_comparison.json", "w") as f:
            json.dump(comp["summary"], f, indent=2)
    except Exception as e:
        log_main(f"[WARN] expression comparison failed: {e}")

    main_log.close()
    return results


def _discover_and_filter(
    data_dir: Path, variant: str, max_freq_hz: float,
    freq_eq: Optional[float] = None,
) -> List[Tuple[Path, float, float]]:
    paths = sorted(data_dir.glob("A*_F*_C*.txt"))
    if not paths:
        sys.exit(f"[ERROR] No SIN .txt files found in {data_dir}")
    rows: List[Tuple[Path, float, float]] = []
    for p in paths:
        try:
            amp, fq, _ = parse_sin_filename(p)
        except ValueError as e:
            print(f"  [WARN] {e}; skipped"); continue
        if freq_eq is not None:
            if not np.isclose(fq, freq_eq, atol=1e-6):
                continue
        elif fq > max_freq_hz + 1e-9:
            continue
        if variant == "low_amp" and not np.isclose(amp, 0.1, atol=1e-9):
            continue
        rows.append((p, amp, fq))
    if not rows:
        sys.exit(f"[ERROR] No files left after filtering (variant={variant}, max_freq={max_freq_hz}, freq_eq={freq_eq})")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Discover dissipation potential from SIN raw time-series data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", type=str,
                        default="data/experimental_sin")
    parser.add_argument("--variant", choices=["low_amp", "all_amp"],
                        default="all_amp")
    parser.add_argument("--max-freq-hz", type=float, default=1.0)
    parser.add_argument("--freq-eq", type=float, default=None,
                        help="If set, keep only files at this exact frequency (overrides --max-freq-hz). "
                             "Useful for amplitude-only sweeps at fixed f.")
    parser.add_argument("--E-inf", type=float, default=None)
    parser.add_argument("--E1", type=float, default=None)
    parser.add_argument("--E1-values", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None,
                        choices=sorted(PRESETS.keys()))
    parser.add_argument("--num-trials", type=int, default=1)
    parser.add_argument("--generations", type=int, default=None,
                        help="Override preset 'generations' (e.g. 5 for fast iteration).")
    parser.add_argument("--population-size", type=int, default=None,
                        help="Override preset 'population_size'.")
    parser.add_argument("--macaulay-k-bound", type=float, default=None,
                        help="Upper bound for the Macaulay coefficient k "
                             "(default: 1.0, optimized for Bingham synthetic "
                             "where k=1/(2η)≤1). For MRE-like experimental data "
                             "where the optimal k can be 4-10, raise this (e.g. "
                             "10) so the tuner can reach the true optimum.")
    parser.add_argument("--adaptive-substep", action="store_true",
                        help="Enable auto-adaptive ODE sub-stepping in the "
                             "fitness rollout. Per-sample n_substeps is "
                             "computed from τ_eff = 1/(|g(A_max)|·E1) so "
                             "stiff candidates get more inner steps without "
                             "resampling the data grid. Mirrors the "
                             "dt_max_tau_divisor protection of the synthetic "
                             "DMA path. Off by default (only the simple raw "
                             "dt is used).")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Fraction of each sample used for GP training "
                             "(rest goes to test set). Default 1.0 for SIN: "
                             "experimental data is fitted entirely (matches the "
                             "supervisor's Prony approach). Lower it (e.g. 0.7) "
                             "only if you want a held-out test set for "
                             "generalization metrics — but be aware that the "
                             "GP fitness will then ignore the last (1-x) of "
                             "each cycle/trace.")
    parser.add_argument("--debug-fix-expr", type=str, default=None,
                        help="DEBUG: force all initial individuals to this "
                             "SymPy expression. Use a numeric placeholder for "
                             "the coefficient (e.g. '1.0*A**2'), NOT a symbol "
                             "like c1 — the tuner needs an sp.Float to start "
                             "from. Automatically sets pop=5, cx=0, mut=0.")
    parser.add_argument("--n-cycles", type=int, default=10,
                        help="(Legacy) Was the # of cycles for the cycle-based "
                             "history extractor. With the current raw-window "
                             "approach the entire file is used; this flag is "
                             "kept only as a switch (>0 → full-history mode).")
    parser.add_argument("--loop-area-weight", type=float, default=0.5,
                        help="λ in fitness_mode=hysteresis_loop. Higher → more "
                             "weight on dissipation matching, less on σ(t) NRMSE. "
                             "Default 0.5 balances both.")
    parser.add_argument("--gp-tune-bound-abs", type=float, default=None,
                        help="Override the absolute bound for tuned constants "
                             "(default 12.0 in preset). Increase (e.g. 30) when "
                             "discovered φ* coefficients saturate at the ceiling "
                             "(typical sign: 'c·|A|^p' with c ≈ bound or 'cosh(c·A)' "
                             "with c ≈ bound in the BEST OVERALL output).")
    parser.add_argument("--gp-max-nodes", type=int, default=None,
                        help="Override the node budget for candidate expressions "
                             "(preset default 20). Needed for the composition "
                             "ablation, where the restricted grammar is swept "
                             "over several budgets.")
    parser.add_argument("--no-composition", action="store_true",
                        help="Restrict the grammar to positively scaled sums of "
                             "primitives, i.e. disable compositions f(g(A)). "
                             "Ablation of the composition extension (arm R-20 "
                             "of Table 13). Affects initial population AND mutation.")
    parser.add_argument("--log-every", type=int, default=None,
                        help="Print the tracked best and the top of the population every N "
                             "generations (overrides the preset; printing only, the search "
                             "is unchanged). 1 lets scripts/recover_best_states.py read the "
                             "best state of every generation from the trial logs.")
    parser.add_argument("--best-tracker", choices=["rescore", "copy", "latch"], default=None,
                        help="How the tracked best is re-evaluated each generation. "
                             "'rescore' (default): as 'copy', and scored with the "
                             "current parsimony coefficient, like the population. "
                             "'copy': on a copy, adopted only if it "
                             "improves, so the saved expression, moduli and "
                             "fitness belong to one state (runs of 2026-10-04..10). "
                             "'latch': the "
                             "pre-2026-09-30 behaviour, needed only to reproduce "
                             "the published runs.")
    parser.add_argument("--macaulay-c-init-mode", choices=["measured", "legacy"],
                        default=None,
                        help="Range for the Macaulay threshold init: 'measured' "
                             "(default) = max|A_train|; 'legacy' = the elastic "
                             "bound (E_inf+E1)*max|eps| of the runs made before "
                             "2026-09-18.")
    parser.add_argument("--polish-final", action="store_true",
                        help="Final polishing step (gears/models/symbolic/polish.py): "
                             "re-optimise all constants and both moduli of the distinct "
                             "structures among the best fraction of the final population, "
                             "plus the best individual found, and report the best.")
    parser.add_argument("--polish-fraction", type=float, default=None,
                        help="Fraction of the final population whose distinct structures are polished (default 0.1).")
    parser.add_argument("--polish-starts", type=int, default=None,
                        help="Nelder-Mead starting points per structure (default 3).")
    parser.add_argument("--polish-workers", type=int, default=None,
                        help="Processes for the polishing step within a trial (default 1).")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--training-integrator", choices=["euler", "rk4"], default="euler")
    parser.add_argument("--plotting-integrator", choices=["euler", "rk4"], default="rk4")
    parser.add_argument("--fitness-timeout", type=float, default=None)
    # Default ON: auto-estimated moduli are noisy, so always tune unless asked.
    parser.add_argument("--tune-e1", action=argparse.BooleanOptionalAction, default=True,
                        help="Co-tune E1 in GP fitness (default: on; use --no-tune-e1 to disable).")
    parser.add_argument("--tune-e1-min-factor", type=float, default=0.3,
                        help="Lower bound for E1 tuning as a fraction of the nominal value "
                             "(default: 0.3, i.e. E1_lb = 0.3 × E1_nominal). "
                             "Avoid values below 0.1 – they allow E1→0 collapse.")
    parser.add_argument("--tune-e1-max-factor", type=float, default=10.0)
    parser.add_argument("--tune-einf", action=argparse.BooleanOptionalAction, default=True,
                        help="Co-tune E_inf in GP fitness (default: on; use --no-tune-einf to disable).")
    parser.add_argument("--tune-einf-min-factor", type=float, default=0.1)
    parser.add_argument("--tune-einf-max-factor", type=float, default=10.0)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--timestamp", type=str, default=None)
    parser.add_argument(
        "--fitness-mode",
        choices=["hysteresis", "hysteresis_meas", "hysteresis_loop",
                 "hysteresis_history", "dma_scalars"],
        default="hysteresis",
        help="Fitness mode. 'hysteresis' (default): NRMSE on σ(t), 1 cycle, "
             "rollout under A·sin(ωt). 'hysteresis_meas': same but rollout "
             "under measured γ(t). 'hysteresis_loop': σ NRMSE + λ·loop_area "
             "(λ from --loop-area-weight). 'hysteresis_history': fits the "
             "ENTIRE raw measured time series (no trim, no cycle counting), "
             "rollout from z(0)=0 — apples-to-apples with the supervisor's "
             "Prony fit. 'dma_scalars': scalar G'/G''.",
    )

    args = parser.parse_args()
    ts = args.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        sys.exit(f"[ERROR] data dir not found: {data_dir}")

    rows = _discover_and_filter(data_dir, args.variant, args.max_freq_hz,
                                 freq_eq=args.freq_eq)
    freq_tag = f"freq_eq={args.freq_eq}" if args.freq_eq is not None else f"max_freq={args.max_freq_hz} Hz"
    print(f"\n>>> Selected {len(rows)} SIN file(s) "
          f"[variant={args.variant}, {freq_tag}]:")
    for p, amp, fq in rows:
        print(f"    {p.name}  (A={amp}, f={fq:.2f} Hz)")
    txt_paths = [p for p, _, _ in rows]

    need_e1 = (args.E1 is None) and (args.E1_values is None)
    if args.E_inf is None or need_e1:
        amps_actual, peaks, freqs = [], [], []
        for p, _, fq in rows:
            t, gamma, tau = load_sin_file(p)
            _, g_loop, t_loop = extract_last_cycle(t, gamma, tau, fq)
            amps_actual.append(float(np.max(np.abs(g_loop))))
            peaks.append(float(np.max(np.abs(t_loop))))
            freqs.append(fq)
        E_inf_est, E1_est = estimate_moduli_from_loops(
            amps_actual, peaks, freqs_hz=freqs,
        )
        if args.E_inf is None:
            args.E_inf = E_inf_est
            print(f">>> Auto-estimated E_inf = {args.E_inf:.4f} MPa")
        if need_e1:
            args.E1 = E1_est
            print(f">>> Auto-estimated E1 = {args.E1:.4f} MPa")

    _preset_name = args.preset or BENCHMARK_TO_PRESET.get(SIN_BENCHMARK) \
        or BENCHMARK_TO_PRESET.get("experimental_diab_et_al")
    if args.preset is None and _preset_name:
        print(f">>> Using preset: {_preset_name}")
    preset = get_preset(_preset_name) if _preset_name else None
    if preset is not None:
        # Apply CLI overrides on top of the preset.
        preset = dict(preset)  # don't mutate the cached PRESETS entry
        if args.generations is not None:
            preset["generations"] = int(args.generations)
            print(f">>> Override: generations = {args.generations}")
        if args.population_size is not None:
            preset["population_size"] = int(args.population_size)
            print(f">>> Override: population_size = {args.population_size}")
        if args.gp_tune_bound_abs is not None:
            preset["gp_tune_bound_abs"] = float(args.gp_tune_bound_abs)
            print(f">>> Override: gp_tune_bound_abs = {args.gp_tune_bound_abs}")
        if args.gp_max_nodes is not None:
            preset["gp_max_nodes"] = int(args.gp_max_nodes)
            print(f">>> Override: gp_max_nodes = {args.gp_max_nodes}")
        if args.no_composition:
            preset["gp_allow_composition"] = False
            print(">>> Override: gp_allow_composition = False "
                  "(restricted grammar: sums of primitives only)")
        if args.log_every is not None:
            preset["log_every"] = int(args.log_every)
            print(f">>> Override: log_every = {args.log_every} (printing only)")
        if args.best_tracker is not None:
            preset["gp_best_tracker"] = args.best_tracker
            print(f">>> Override: gp_best_tracker = {args.best_tracker}")
        if args.macaulay_c_init_mode is not None:
            preset["macaulay_c_init_mode"] = args.macaulay_c_init_mode
            print(f">>> Override: macaulay_c_init_mode = {args.macaulay_c_init_mode}")
        if args.polish_final:
            preset["gp_polish_final"] = True
            for _k, _v in (("gp_polish_fraction", args.polish_fraction), ("gp_polish_starts", args.polish_starts),
                           ("gp_polish_workers", args.polish_workers)):
                if _v is not None:
                    preset[_k] = _v
            print(">>> Override: gp_polish_final = True "
                  f"(fraction {preset.get('gp_polish_fraction', 0.1)}, starts {preset.get('gp_polish_starts', 3)})")

    if args.E1_values:
        E1_values = [float(x.strip()) for x in args.E1_values.split(",")]
    else:
        e1_center = float(args.E1) if args.E1 is not None else 1.6
        if args.tune_e1:
            E1_values = [e1_center]
            print(f">>> Advanced + tune-e1: E1 center = {e1_center:.4f} MPa")
        else:
            E1_values = [0.8 * e1_center, 1.0 * e1_center, 1.2 * e1_center]
            print(f">>> Default E1 sweep ±20%: "
                  f"{E1_values[0]:.3f}, {E1_values[1]:.3f}, {E1_values[2]:.3f} MPa")

    run_advanced_mode(
        ts=ts, txt_paths=txt_paths,
        preset=preset, E_inf=args.E_inf, E1_values=E1_values,
        num_trials=args.num_trials, base_seed=args.base_seed,
        training_integrator=args.training_integrator,
        plotting_integrator=args.plotting_integrator,
        fitness_timeout=args.fitness_timeout,
        num_workers=args.num_workers,
        tune_E1=bool(args.tune_e1),
        tune_E1_min_factor=float(args.tune_e1_min_factor),
        tune_E1_max_factor=float(args.tune_e1_max_factor),
        tune_Einf=bool(args.tune_einf),
        tune_Einf_min_factor=float(args.tune_einf_min_factor),
        tune_Einf_max_factor=float(args.tune_einf_max_factor),
        variant_tag=(args.variant if args.freq_eq is None
                     else f"{args.variant}_f{args.freq_eq:g}"),
        fitness_mode=args.fitness_mode,
        loop_area_weight=float(args.loop_area_weight),
        n_cycles=int(args.n_cycles),
        debug_fix_expr=args.debug_fix_expr,
        train_fraction=float(args.train_fraction),
        adaptive_substep=bool(args.adaptive_substep),
        macaulay_k_bound=args.macaulay_k_bound,
    )

    print("\n>>> SIN benchmark complete.")


if __name__ == "__main__":
    main()
