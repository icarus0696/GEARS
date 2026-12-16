import json
import signal
import sys
import traceback
from dataclasses import dataclass, asdict
from typing import Optional, Dict
from pathlib import Path
import numpy as np
import sympy as sp

from gears.data.generators import generate_viscoelastic_data, get_phi_star, _effective_tau
from gears.preprocess.reconstruct import reconstruct_internal_variables
# compute_potential_targets: not used, we use rollout-based fitness instead
from gears.models.symbolic.gp_potential import search_potential_gp, adaptive_n_substeps
from gears.simulate.rollout import (
    rollout_candidate,
    rollout_candidate_dma,
    rollout_candidate_hysteresis,
    DMAConfig,
    effective_ppc_for_plot,
)
from gears.data.dma_analysis import reconstruct_linear_stress, extract_dma_moduli_fft
from gears.eval.metrics import compute_nrmse
from gears.utils.plotting import save_result_plots


@dataclass
class BaselineConfig:
    """
    Configuration dataclass for symbolic regression training.

    Groups all hyperparameters for data generation, GP search, constant tuning,
    and I/O paths. Can be serialized to JSON for experiment logging.
    """
    # Data
    T: float = 5.0
    num_time_points: int = 100
    num_samples: int = 30
    E_inf: float = 1.0
    E1: float = 2.0
    eta_true: float = 1.0
    meas_stress_std: float = 0.02
    ou_sigma: float = 0.05
    ou_rate: float = 1.0
    use_process_noise: bool = True
    train_fraction: float = 0.7
    # GP (gplearn)
    population_size: int = 2000
    generations: int = 30
    parsimony_coefficient: float = 1e-3
    random_state: int = 42
    # Smoothing/FD
    smooth_win: int = 3
    # Logging
    verbose: bool = False
    log_every: int = 5
    # GP for potential structure
    gp_max_depth: int = 3
    gp_max_nodes: int = 25
    gp_tournament_fraction: float = 0.05
    gp_elite_fraction: float = 0.1
    gp_cx_rate: float = 0.8
    gp_mut_rate: float = 0.5
    # Constant tuning (hybrid)
    gp_tune_constants: bool = True
    gp_tune_maxiter: int = 100
    gp_tune_l2: float = 1e-6
    gp_tune_bound_abs: float = 12.0
    gp_tune_exponents: bool = True  # If True, exponents (p in |A|^p) are optimized continuously; if False, fixed integers
    debug_fix_expr: Optional[str] = None  # Debug-only: force all initial individuals to this SymPy expression string
    adaptive_substep: bool = False  # Auto-adaptive ODE sub-stepping in fitness (helps stiff candidates on full-history)
    # Divisors and cap for the adaptive sub-stepping. Mirror the defaults of the
    # GP tuner so that the post-search re-evaluation integrates each candidate
    # exactly as the fitness that selected it did.
    adaptive_substep_divisor_euler: float = 4.0
    adaptive_substep_divisor_rk4: float = 2.0
    adaptive_substep_max: int = 200
    macaulay_k_bound: Optional[float] = None  # Upper bound for Macaulay k coefficient (None → 1.0 default; raise for MRE-like data)
    gp_monotone_best: bool = True  # keep the historical best's fitness monotone (de3e7ff6); False reproduces the pre-fix overwrite, diagnostic only
    gp_best_tracker: str = 'rescore'  # 'rescore' (default since 2026-10-10: tracked best scored with the current parsimony), 'copy' (runs of 2026-10-04..10) or 'latch' (pre-2026-09-30 behaviour, reproduces the published runs)
    # Final polishing (gears/models/symbolic/polish.py): after the search, the
    # distinct structures among the best gp_polish_fraction of the final population,
    # plus the structure of the best individual found, are re-optimised in all
    # constants and both moduli from gp_polish_starts points; the best is reported.
    # Off by default so that the published commands reproduce; supported for
    # variable-length (experimental) histories with the full-history error.
    gp_polish_final: bool = False
    gp_polish_fraction: float = 0.1
    gp_polish_starts: int = 3
    gp_polish_workers: int = 1
    gp_polish_wall: Optional[float] = None   # seconds per start; synthetic default: fitness_timeout
    gp_polish_from: Optional[str] = None     # trial dir of a previous run: skip the search, apply the final step to its final population
    macaulay_c_init_mode: str = 'measured'  # 'measured' = max|A_train| (exact); 'legacy' = (E_inf+E1)*max|eps| (published runs)
    # Optional: tune E1 jointly with GP constants (expensive; can overfit)
    gp_tune_E1: bool = False
    gp_tune_E1_min_factor: float = 0.5
    gp_tune_E1_max_factor: float = 2.0
    # Optional: tune E_inf jointly with GP constants
    gp_tune_Einf: bool = False
    gp_tune_Einf_min_factor: float = 0.5
    gp_tune_Einf_max_factor: float = 2.0
    # Intra-block sum probability (0.0 = disabled; 0.1 = 10% chance per recursion level)
    gp_inner_sum_prob: float = 0.0
    # Composition extension of the grammar. True (default) = full grammar
    # G_cvx^comp, admitting compositions f(g(A)) with f in the outer-function
    # class. False = restricted grammar G_cvx, i.e. positively scaled sums of
    # primitives only. Used for the composition-extension ablation.
    gp_allow_composition: bool = True
    # Names removed from the primitive library, for the out-of-library ablation
    # (Table 12). Empty tuple = full library, i.e. published behaviour.
    gp_exclude_primitives: tuple = ()
    # Integer exponents available to the Macaulay primitive. () = published
    # default (1, 2). (1, 2, 3) is used by the E4 kinetics benchmark.
    gp_macaulay_p_set: tuple = ()
    # Tune Macaulay exponent p continuously. Default False (p fixed at physical {1, 2}).
    # Enable only when the physical prior should be ignored.
    gp_tune_macaulay_p: bool = False
    # Tuning method: 'lbfgsb' (fast local) or 'basinhopping' (global, escapes local minima)
    gp_tune_method: str = 'lbfgsb'
    # Multi-restart count for lbfgsb (1 = no restarts, 2+ = multi-restart)
    gp_tune_n_restarts: int = 1
    # Basin-hopping parameters (only used when gp_tune_method='basinhopping')
    gp_tune_bh_niter: int = 10
    gp_tune_bh_temperature: float = 1.0
    gp_tune_bh_stepsize: float = 0.5
    # Data generation
    data_integrator: str = 'rk4'  # Integrator for data generation: 'euler' or 'rk4' (RK4 for accuracy)
    # Training
    training_integrator: str = 'euler'  # Integrator for GP fitness/tuning: 'euler' (avoids inverse crime) or 'rk4'
    fitness_timeout: Optional[float] = None  # Timeout in seconds for each fitness evaluation (None = no timeout, recommended: 30-60s)
    # Plotting
    plotting_integrator: str = 'rk4'  # Integrator for final plotting: 'euler' (fast) or 'rk4' (accurate, default)
    # DMA mode parameters
    dma_mode: bool = False  # If True, use DMA-based fitness evaluation (burn-in + FFT extraction)
    dma_use_last_cycles: int = 2  # Last N cycles for G', G'' (window should be < min_cycles so steady-state only)
    dma_burn_in_cycles: int = 4  # Additional cycles for burn-in (fixed mode only)
    dma_ppc: int = 256  # Points per cycle for DMA rollout (legacy / data generation)
    dma_ppc_euler: int = 256  # Points per cycle when plotting with Euler integrator
    dma_ppc_rk4: int = 128  # Points per cycle when plotting with RK4 integrator
    # dt cap for low-frequency DMA where dt = 1/(ppc*f) can become too large compared to material time scale.
    # Linearized: z_dot ~ E1*(eps - z)/eta => tau = eta/E1.
    # We cap dt via dt_max = tau / divisor. Smaller divisor => larger dt_max => fewer points.
    # Defaults are conservative and match historical behavior.
    dma_dt_max_tau_divisor_euler: float = 8.0
    dma_dt_max_tau_divisor_rk4: float = 4.0
    # Adaptive DMA mode (like data generation convergence check).
    # When to use: training = cfg.dma_adaptive (default True); plotting/scripts = always adaptive.
    # Fixed mode (dma_adaptive=False) only when explicitly set (e.g. reproducible fixed cycles).
    dma_adaptive: bool = True  # If True, adaptively find cycles for convergence
    dma_adaptive_min_cycles: int = 4  # Min cycles per run; keep > dma_use_last_cycles so window is in steady-state
    dma_adaptive_max_cycles: int = 15  # Maximum cycles to try (reduced from 30 for speed)
    dma_adaptive_tol: float = 0.05  # Convergence tolerance (5% relative error, was 2%)
    # IO
    save_path: Optional[str] = None  # JSON results path
    dataset_path: Optional[str] = None  # Optional NPZ dataset to load instead of generating
    plots_dir: Optional[str] = None  # Directory for result comparison plots
    # [Amin et al. benchmark — not used in paper, see archive/]
    # amin_clip_overshoot: bool = True


def _load_previous_search(trial_dir: str, cfg: BaselineConfig):
    """Final step only (gp_polish_from): rebuild the outputs of the search of a
    previous run of the same trial -- its saved final population and reported
    best -- so that the final step and the rest of the pipeline run unchanged.
    The dataset is regenerated from the same seed; it is checked against the
    previous run's and a mismatch is an error."""
    d = Path(trial_dir)
    pop = json.load(open(d / "final_population.json"))["population"]
    cands = [q for q in (d.parent / "results_json").glob("*.json") if q.stem in d.name]
    if not cands:
        raise FileNotFoundError(f"[POLISH-FROM] no results_json entry for {d}")
    prev = json.load(open(max(cands, key=lambda q: len(q.stem))))
    prev = prev.get("results", prev)
    A_ = sp.Symbol('A', real=True)
    best_str = str(prev["expression"]).replace("phi_star(A) = ", "")
    best = sp.sympify(best_str, locals={'A': A_})
    E1_b = float(prev.get("E1_best", cfg.E1))
    Ei_b = float(prev.get("Einf_best", cfg.E_inf))
    # same dataset as the previous run?
    if cfg.dataset_path:
        sfx = "_dma.npz" if str(cfg.dataset_path).endswith("_dma.npz") else ".npz"
        _found = sorted(Path("data/benchmarks").glob(f"*/{d.name}/{d.name}{sfx}"))
        prev_npz = _found[0] if len(_found) == 1 else Path("data/benchmarks") / d.name / (d.name + sfx)
        if prev_npz.exists():
            a, b = np.load(cfg.dataset_path, allow_pickle=True), np.load(prev_npz, allow_pickle=True)
            diff = 0.0
            for key in a.files:
                if key == "meta" or key not in b.files:
                    continue
                xa, xb = a[key], b[key]
                if xa.dtype == object:
                    diff = max([diff] + [float(np.max(np.abs(np.asarray(u, float) - np.asarray(v, float))))
                                         for u, v in zip(xa, xb)])
                else:
                    diff = max(diff, float(np.max(np.abs(np.asarray(xa, float) - np.asarray(xb, float)))))
            print(f"[POLISH-FROM] dataset vs {prev_npz}: max|diff| = {diff:.3e}", flush=True)
            if diff > 1e-12:
                raise ValueError(f"[POLISH-FROM] regenerated dataset differs from {prev_npz}")
        else:
            print(f"[POLISH-FROM] previous dataset not found ({prev_npz}); not checked", flush=True)
    ranked = sorted([q for q in pop if isinstance(q.get("fitness"), (int, float))], key=lambda q: q["fitness"])
    pop_best = sp.sympify(str(ranked[0]["expression"]), locals={'A': A_}) if ranked else best
    try:
        from gears.models.symbolic.gp_potential import expr_node_count
        best_fit = float(prev.get("train_nrmse")) + float(cfg.parsimony_coefficient or 0.0) * expr_node_count(best)
    except Exception:
        best_fit = float("inf")
    print(f"[POLISH-FROM] search skipped; previous best {best_str}  (train_nrmse {prev.get('train_nrmse')}), "
          f"{len(pop)} individuals from {d}", flush=True)
    result_info = {
        'best_overall_expr': best, 'best_overall_fitness': best_fit,
        'best_overall_E1': E1_b, 'best_overall_Einf': Ei_b,
        'best_pop_final_expr': pop_best, 'best_pop_final_fitness': ranked[0]["fitness"] if ranked else best_fit,
        'best_pop_final_E1': E1_b, 'best_pop_final_Einf': Ei_b,
        'history': [], 'history_best_expr': [],
        'final_population': pop, 'polish_from': str(d),
    }
    deriv = sp.lambdify(A_, sp.diff(best, A_), 'numpy')
    top5 = [str(q["expression"]) for q in ranked[:5]]
    return best, deriv, [], top5, result_info


def run_gplearn_baseline(cfg: BaselineConfig) -> Dict:
    """
    Run the full symbolic regression pipeline for dissipation potential discovery.

    This function orchestrates:
      1. Data loading (from NPZ) or generation (synthetic Maxwell model)
      2. Reconstruction of internal variables z, driving force A, and target ż
      3. Train/test split along the time axis
      4. GP-based search for the dissipation potential φ*(A)
      5. Rollout evaluation on train and test sets
      6. Optional result plotting

    The discovered potential φ*(A) governs the flow rule ż = dφ*/dA(A), where
    A = E1*(ε - z) is the thermodynamic driving force.

    Args:
        cfg: BaselineConfig with all hyperparameters and paths.

    Returns:
        Dictionary containing:
            - 'config': Serialized configuration
            - 'expression': String representation of discovered φ*(A)
            - 'train_nrmse': Mean nRMSE on training data
            - 'test_nrmse': Mean nRMSE on test data
            - 'top5_expressions': List of top-5 expressions from final population
            - 'dataset_meta': Metadata from loaded dataset (if any)
    """
    # 1) Load or generate data
    dataset_meta = None
    mask = None
    time_arr_list = None
    strain_list = None
    stress_meas_list = None
    z_true_list = None
    if cfg.dataset_path:
        npz = np.load(cfg.dataset_path, allow_pickle=True)
        arr_time_list = npz['time_list'] if 'time_list' in npz.files else None
        if arr_time_list is not None and arr_time_list.size > 0:
            # guard against array(None, dtype=object)
            if arr_time_list.shape != () or arr_time_list.item() is not None:
                time_arr_list = list(arr_time_list)
                strain_list = list(npz['strain_list'])
                stress_meas_list = list(npz['stress_meas_list']) if 'stress_meas_list' in npz.files else list(npz['stress_true_list'])
                z_true_list = list(npz['z_true_list'])
        else:
            time_arr = npz['time']
            strain = npz['strain']
            stress_meas = npz['stress_meas'] if 'stress_meas' in npz.files else npz['stress_true']
            if 'mask' in npz.files:
                mask = npz['mask']
        try:
            meta_raw = npz['meta'].item() if hasattr(npz['meta'], 'item') else npz['meta'].tolist()
            dataset_meta = json.loads(meta_raw) if isinstance(meta_raw, (str, bytes)) else meta_raw
        except Exception:
            dataset_meta = None
        # override counts from loaded data to stay consistent
        if time_arr_list is None:
            cfg.num_time_points = int(time_arr.shape[0])
            cfg.num_samples = int(strain.shape[0])
        else:
            cfg.num_time_points = 0  # not used for varlen
            cfg.num_samples = len(strain_list)
    else:
        data = generate_viscoelastic_data(
            T=cfg.T,
            num_time_points=cfg.num_time_points,
            num_samples=cfg.num_samples,
            E_inf=cfg.E_inf,
            E1=cfg.E1,
            eta=cfg.eta_true,
            use_process_noise=cfg.use_process_noise and (cfg.ou_sigma > 0.0),
            ou_rate=cfg.ou_rate,
            ou_sigma=cfg.ou_sigma,
            meas_stress_std=cfg.meas_stress_std,
            base_seed=cfg.random_state,
            integrator=cfg.data_integrator  # RK4 by default to avoid inverse crime
        )
        time_arr = data['time']
        strain = data['strain']
        stress_meas = data['stress_meas']
        mask = data.get('mask', None)
        
        # Check for NaN in loaded data
        if np.any(~np.isfinite(strain)):
            nan_count = np.sum(~np.isfinite(strain))
            total_count = strain.size
            nan_locs = np.where(~np.isfinite(strain))
            print(f"[WARNING] Found {nan_count}/{total_count} NaN/Inf values in strain after loading from NPZ", flush=True)
            print(f"  - NaN locations (first 10): {list(zip(nan_locs[0][:10], nan_locs[1][:10])) if len(nan_locs[0]) > 0 else 'none'}", flush=True)
        if np.any(~np.isfinite(stress_meas)):
            nan_count = np.sum(~np.isfinite(stress_meas))
            total_count = stress_meas.size
            print(f"[WARNING] Found {nan_count}/{total_count} NaN/Inf values in stress_meas after loading from NPZ", flush=True)

    # 2) Reconstruct A and z_dot from measured data
    if time_arr_list is None:
        _, A_recon, z_dot_target = reconstruct_internal_variables(
            time_arr, strain, stress_meas, cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win
        )
        # Check for NaN after reconstruction
        if np.any(~np.isfinite(A_recon)):
            nan_count = np.sum(~np.isfinite(A_recon))
            total_count = A_recon.size
            print(f"[WARNING] Found {nan_count}/{total_count} NaN/Inf values in A_recon after reconstruction", flush=True)
        if np.any(~np.isfinite(z_dot_target)):
            nan_count = np.sum(~np.isfinite(z_dot_target))
            total_count = z_dot_target.size
            print(f"[WARNING] Found {nan_count}/{total_count} NaN/Inf values in z_dot_target after reconstruction", flush=True)
    else:
        # varlen: reconstruct per-sample and keep lists
        # Check for NaN in input data before reconstruction
        for i, (t_i, eps_i, sigma_i) in enumerate(zip(time_arr_list, strain_list, stress_meas_list)):
            eps_arr = np.asarray(eps_i, dtype=float)
            sig_arr = np.asarray(sigma_i, dtype=float)
            if np.any(~np.isfinite(eps_arr)):
                nan_count = np.sum(~np.isfinite(eps_arr))
                print(f"[WARNING] varlen sample {i}: Found {nan_count}/{len(eps_arr)} NaN/Inf in strain before reconstruction", flush=True)
            if np.any(~np.isfinite(sig_arr)):
                nan_count = np.sum(~np.isfinite(sig_arr))
                print(f"[WARNING] varlen sample {i}: Found {nan_count}/{len(sig_arr)} NaN/Inf in stress_meas before reconstruction", flush=True)
        
        A_recon_list = []
        z_dot_list = []
        for t_i, eps_i, sigma_i in zip(time_arr_list, strain_list, stress_meas_list):
            _, A_i, z_dot_i = reconstruct_internal_variables(
                t_i, eps_i[None, :], sigma_i[None, :], cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win
            )
            A_recon_list.append(A_i[0])
            z_dot_list.append(z_dot_i[0])
        
        # Check for NaN after reconstruction (varlen)
        for i, (A_i, z_dot_i) in enumerate(zip(A_recon_list, z_dot_list)):
            if np.any(~np.isfinite(A_i)):
                nan_count = np.sum(~np.isfinite(A_i))
                print(f"[WARNING] varlen sample {i}: Found {nan_count}/{len(A_i)} NaN/Inf in A_recon after reconstruction", flush=True)
            if np.any(~np.isfinite(z_dot_i)):
                nan_count = np.sum(~np.isfinite(z_dot_i))
                print(f"[WARNING] varlen sample {i}: Found {nan_count}/{len(z_dot_i)} NaN/Inf in z_dot after reconstruction", flush=True)

    # 3) Train/test split along time axis
    if time_arr_list is None:
        split_idx = int(cfg.train_fraction * len(time_arr))
        time_train = time_arr[:split_idx]
        time_test = time_arr[split_idx:]
        strain_train = strain[:, :split_idx]
        strain_test = strain[:, split_idx:]
        stress_train = stress_meas[:, :split_idx]
        stress_test = stress_meas[:, split_idx:]
        A_train = A_recon[:, :split_idx]
        z_dot_train = z_dot_target[:, :split_idx]
        mask_train = mask[:, :split_idx] if mask is not None else None
        mask_test = mask[:, split_idx:] if mask is not None else None
        z0_list = None

        # Check for NaN after train/test split
        if np.any(~np.isfinite(strain_train)):
            nan_count = np.sum(~np.isfinite(strain_train))
            total_count = strain_train.size
            print(f"[WARNING] Found {nan_count}/{total_count} NaN/Inf values in strain_train after train/test split", flush=True)
            # Check which samples have NaN
            samples_with_nan = []
            for j in range(strain_train.shape[0]):
                if np.any(~np.isfinite(strain_train[j])):
                    nan_in_sample = np.sum(~np.isfinite(strain_train[j]))
                    samples_with_nan.append((j, nan_in_sample))
            print(f"  - Samples with NaN: {samples_with_nan}", flush=True)
    else:
        time_train_list = []
        time_test_list = []
        strain_train_list = []
        strain_test_list = []
        stress_train_list = []
        stress_test_list = []
        A_train_list = []
        z_dot_train_list = []
        for t_i, eps_i, sigma_i, A_i, zd_i in zip(time_arr_list, strain_list, stress_meas_list, A_recon_list, z_dot_list):
            split_idx = int(cfg.train_fraction * len(t_i))
            time_train_list.append(t_i[:split_idx])
            time_test_list.append(t_i[split_idx:])
            strain_train_list.append(eps_i[:split_idx])
            strain_test_list.append(eps_i[split_idx:])
            stress_train_list.append(sigma_i[:split_idx])
            stress_test_list.append(sigma_i[split_idx:])
            A_train_list.append(A_i[:split_idx])
            z_dot_train_list.append(zd_i[:split_idx])
        time_train = time_train_list
        time_test = time_test_list
        strain_train = strain_train_list
        A_train = A_train_list
        z_dot_train = z_dot_train_list
        # [Amin et al. benchmark — not used in paper, see archive/]
        # Per-sample masks for hold-only comparison (step-relaxation protocol):
        # keep only finite hold points, optionally clip overshoot above (E0+E1)*strain.
        # This block never activates for DMA or Diab hysteresis data.
        # if dataset_meta and dataset_meta.get("protocol", {}).get("hold_only_comparison"):
        #     mask_train_list = []
        #     mask_test_list = []
        #     E0_plus_E1 = float(cfg.E_inf + cfg.E1)
        #     for eps_tr, sig_tr, eps_te, sig_te in zip(
        #         strain_train_list, stress_train_list, strain_test_list, stress_test_list
        #     ):
        #         eps_tr_arr = np.asarray(eps_tr, dtype=float)
        #         sig_tr_arr = np.asarray(sig_tr, dtype=float)
        #         eps_te_arr = np.asarray(eps_te, dtype=float)
        #         sig_te_arr = np.asarray(sig_te, dtype=float)
        #         finite_tr = np.isfinite(sig_tr_arr)
        #         finite_te = np.isfinite(sig_te_arr)
        #         if cfg.amin_clip_overshoot:
        #             upper_tr = E0_plus_E1 * eps_tr_arr
        #             upper_te = E0_plus_E1 * eps_te_arr
        #             phys_tr = sig_tr_arr <= upper_tr
        #             phys_te = sig_te_arr <= upper_te
        #             mask_train_list.append(finite_tr & phys_tr)
        #             mask_test_list.append(finite_te & phys_te)
        #         else:
        #             mask_train_list.append(finite_tr)
        #             mask_test_list.append(finite_te)
        #     mask_train = mask_train_list
        #     mask_test = mask_test_list
        # else:
        #     mask_train = None
        #     mask_test = None
        mask_train = None
        mask_test = None
        z0_list = None

        # Check for NaN after train/test split (varlen)
        for i, eps_train_i in enumerate(strain_train_list):
            eps_arr = np.asarray(eps_train_i, dtype=float)
            if np.any(~np.isfinite(eps_arr)):
                nan_count = np.sum(~np.isfinite(eps_arr))
                print(f"[WARNING] varlen sample {i}: Found {nan_count}/{len(eps_arr)} NaN/Inf in strain_train after train/test split", flush=True)

    # 4) Build DMA configs if DMA mode is enabled
    dma_configs_train = None
    if cfg.dma_mode and dataset_meta:
        # Extract sinusoid metadata
        sin_meta = dataset_meta.get('sinusoid', {})
        freqs_hz = sin_meta.get('freqs_hz', [])
        amps = sin_meta.get('amps', [])
        _samples_list_meta = sin_meta.get('samples_list', None)  # per-sample (amp, freq) pairs if not Cartesian
        offset = sin_meta.get('offset', 0.0)

        # Compute dt_max from effective tau if phi_kind is known (synthetic data).
        # For experimental data (no phi_kind), dt_max stays None (legacy ppc-only cap).
        _phi_kind_meta = dataset_meta.get('phi_kind', None)
        _phi_params_meta = dataset_meta.get('phi_params', {})
        _amps_meta = amps if amps else [0.01]
        _integ_train = (getattr(cfg, "training_integrator", None) or "euler").lower()
        _div_train = (getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0)
                      if _integ_train == "euler"
                      else getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0))
        _dt_max_for_dma = None
        if _phi_kind_meta and _phi_kind_meta not in ('unknown', 'experimental', 'experimental_dma'):
            _tau_eff = _effective_tau(
                _phi_kind_meta, _phi_params_meta, cfg.E1,
                getattr(cfg, "eta_true", 1.0), _amps_meta,
            )
            _dt_max_for_dma = _tau_eff / _div_train
        
        # Try to get pre-computed G', G'' from DMA processing metadata
        dma_processing = dataset_meta.get('dma_processing', {})
        G_prime_list = dma_processing.get('G_prime', [])
        G_double_prime_list = dma_processing.get('G_double_prime', [])
        sigma_0_list = dma_processing.get('sigma_0', [])
        has_precomputed = len(G_prime_list) > 0 and len(G_double_prime_list) > 0

        # Hysteresis (full-stress) mode: compare all harmonics, not just G'/G''.
        # NOTE: 'experimental_sin_dma' is *intentionally excluded* — when the
        # source is set to that, add_dma_scalars_to_dataset() has already
        # populated G_prime_list / G_double_prime_list and we want the cheap
        # scalar DMA fitness (has_precomputed branch), NOT full-waveform NRMSE.
        _source = dataset_meta.get('source', '')
        is_hysteresis = _source in ('experimental_hysteresis', 'synthetic_hysteresis', 'experimental_sin')
        if _source == 'experimental_sin_dma':
            assert has_precomputed, (
                "experimental_sin_dma source requires precomputed G', G'' in "
                "dataset_meta['dma_processing']. Run add_dma_scalars_to_dataset() first."
            )
        # 'experimental_sin_full_history' bypasses the DMA configs entirely:
        # the fitness compares full multi-cycle σ_pred(t) vs σ_meas(t) using
        # rollout_candidate(deriv_fn, time, strain, ...) directly from z(0)=0.
        # Set is_full_history flag; we'll skip dma_configs build below.
        is_full_history = _source == 'experimental_sin_full_history'
        
        # For varlen datasets: each sample has its own (amp, freq) pair
        # For common-grid datasets: all samples share the same parameters
        if freqs_hz and amps and not is_full_history:
            # Determine which indices are in the training set
            if time_arr_list is not None:
                # Varlen: training samples are the first num_train samples
                num_train = len(strain_train_list) if 'strain_train_list' in dir() else len(strain_train)
            else:
                # Common-grid: training samples based on train_fraction
                num_train = int(cfg.train_fraction * cfg.num_samples)
            
            # Build DMA configs for training samples
            dma_configs_train = []
            for j in range(num_train):
                # Get freq and amp for this sample
                if _samples_list_meta is not None and j < len(_samples_list_meta):
                    # Per-sample (amp, freq) pairs from samples_list (non-Cartesian grid)
                    amp_j = float(_samples_list_meta[j][0])
                    freq_j = float(_samples_list_meta[j][1])
                elif len(freqs_hz) == 1:
                    freq_j = freqs_hz[0]
                    amp_j = amps[j] if j < len(amps) else amps[0]
                elif len(amps) == 1:
                    amp_j = amps[0]
                    freq_j = freqs_hz[j] if j < len(freqs_hz) else freqs_hz[0]
                else:
                    # Multiple amps and freqs: assume (amp_idx, freq_idx) pattern
                    num_freqs = len(freqs_hz)
                    freq_idx = j % num_freqs
                    amp_idx = j // num_freqs
                    freq_j = freqs_hz[freq_idx] if freq_idx < len(freqs_hz) else freqs_hz[0]
                    amp_j = amps[amp_idx] if amp_idx < len(amps) else amps[0]
                
                # Get pre-computed G', G'' if available (standard DMA mode only)
                G_prime_target = None
                G_double_prime_target = None
                sigma_0_target = None
                if not is_hysteresis and has_precomputed and j < len(G_prime_list):
                    G_prime_target = float(G_prime_list[j])
                    G_double_prime_target = float(G_double_prime_list[j])
                    if j < len(sigma_0_list):
                        sigma_0_target = float(sigma_0_list[j])

                # For hysteresis mode: full-cycle target stress from original data
                stress_target_cycle = None
                if is_hysteresis and stress_meas_list is not None and j < len(stress_meas_list):
                    stress_full_j = np.asarray(stress_meas_list[j], dtype=float)
                    if dataset_meta.get('source', '') == 'synthetic_hysteresis':
                        # Synthetic: multi-cycle data, extract last cycle
                        n_cycles = sin_meta.get('cycles', 5)
                        ppc_j = len(stress_full_j) // n_cycles
                        stress_target_cycle = stress_full_j[-ppc_j:]
                    else:
                        # Experimental: data is already one cycle
                        stress_target_cycle = stress_full_j
                # Ppc by integrator; cap dt for low freq (same as data generation: dt <= tau/4)
                _integ_train = (getattr(cfg, "training_integrator", None) or "euler").lower()
                _ppc_train = cfg.dma_ppc_euler if _integ_train == "euler" else cfg.dma_ppc_rk4
                # If E1 is tunable during fitness, use the *upper* bound here
                # (smaller tau => stricter dt cap) to keep integration stable.
                _E1_dt_ref = cfg.E1
                if getattr(cfg, 'gp_tune_E1', False):
                    _E1_dt_ref = float(cfg.E1) * float(getattr(cfg, 'gp_tune_E1_max_factor', 2.0))
                _ppc_train = effective_ppc_for_plot(
                    _ppc_train,
                    float(freq_j),
                    _E1_dt_ref,
                    getattr(cfg, "eta_true", 1.0),
                    integrator=_integ_train,
                    dt_max_tau_divisor_euler=getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0),
                    dt_max_tau_divisor_rk4=getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0),
                )
                # Hysteresis full-stress comparison requires matching the target loop discretization.
                # The dataset stores exactly one cycle per sample with a specific points-per-cycle.
                if is_hysteresis and stress_target_cycle is not None:
                    try:
                        _ppc_train = int(len(stress_target_cycle))
                    except Exception:
                        pass
                # Opt-in: feed the measured strain history into the rollout
                # (instead of regenerated A·sin(ωt)) — only when the dataset
                # meta flags 'rollout_strain_mode' = 'measured'. Eliminates
                # the input-mismatch bias on the experimental fitness.
                _strain_target = None
                if (is_hysteresis and
                        sin_meta.get('rollout_strain_mode') == 'measured' and
                        strain_list is not None and j < len(strain_list)):
                    _strain_target = np.asarray(strain_list[j], dtype=float)

                # Opt-in: loop-area penalty for the hysteresis fitness.
                # When meta['loop_area_weight'] > 0, compute the target loop
                # area ∮ σ dγ from the measured cycle and pass to DMAConfig.
                _loop_area_target = None
                _loop_area_weight = float(sin_meta.get('loop_area_weight', 0.0))
                if (is_hysteresis and _loop_area_weight > 0
                        and strain_list is not None and j < len(strain_list)
                        and stress_target_cycle is not None):
                    eps_j = np.asarray(strain_list[j], dtype=float)
                    sig_j = np.asarray(stress_target_cycle, dtype=float)
                    eps_c = np.concatenate([eps_j, eps_j[:1]])
                    sig_c = np.concatenate([sig_j, sig_j[:1]])
                    _loop_area_target = float(abs((getattr(np, "trapezoid", None) or np.trapz)(sig_c, eps_c)))

                dma_cfg = DMAConfig(
                    freq_hz=float(freq_j),
                    amplitude=float(amp_j),
                    offset=float(offset),
                    use_last_cycles=cfg.dma_use_last_cycles,
                    burn_in_cycles=cfg.dma_burn_in_cycles,
                    ppc=_ppc_train,
                    adaptive=cfg.dma_adaptive,
                    adaptive_min_cycles=cfg.dma_adaptive_min_cycles,
                    adaptive_max_cycles=cfg.dma_adaptive_max_cycles,
                    adaptive_tol=cfg.dma_adaptive_tol,
                    G_prime_target=G_prime_target,
                    G_double_prime_target=G_double_prime_target,
                    sigma_0_target=sigma_0_target,
                    full_stress_mode=is_hysteresis,
                    stress_target=stress_target_cycle,
                    strain_target=_strain_target,
                    loop_area_target=_loop_area_target,
                    loop_area_weight=_loop_area_weight,
                    waveform=sin_meta.get('waveform', 'sin'),
                    dt_max=_dt_max_for_dma,
                )
                dma_configs_train.append(dma_cfg)
            
            if cfg.verbose:
                if is_hysteresis:
                    print(f"[HYSTERESIS MODE] Built {len(dma_configs_train)} configs (full-stress comparison)", flush=True)
                else:
                    print(f"[DMA MODE] Built {len(dma_configs_train)} DMA configs for training samples", flush=True)
                    if has_precomputed:
                        print(f"  - Using pre-computed G', G'' from dataset metadata (efficient)", flush=True)
                    else:
                        print(f"  - G', G'' will be extracted at runtime (slower)", flush=True)
                if cfg.dma_adaptive:
                    print(f"  - ADAPTIVE mode: min_cycles={cfg.dma_adaptive_min_cycles}, max_cycles={cfg.dma_adaptive_max_cycles}, tol={cfg.dma_adaptive_tol}", flush=True)
                else:
                    print(f"  - FIXED mode: use_last_cycles={cfg.dma_use_last_cycles}, burn_in_cycles={cfg.dma_burn_in_cycles}", flush=True)
    
    # 5) Fit potential directly via derivative matching (Tomassetti-style)
    # Range for the Macaulay threshold init, c ~ U(0.01, c_init_max).
    #
    # A = E1*(ε - z) is the thermodynamic force and for a yield-type potential
    # sigma_y must lie in (0, max|A|]: a threshold above the largest force in the
    # data makes <|A| - c> vanish identically over the whole rollout, so phi* == 0,
    # the objective is EXACTLY FLAT in c, and the tuner has no signal. Such a
    # candidate is born dead, and no amount of population or generations revives
    # it -- it has to be born live.
    #
    # 'measured' uses max|A_train|, which is exact and free: A_recon comes out of
    # reconstruct_internal_variables above, so there is nothing left to estimate.
    #
    # 'legacy' is the upper bound (E_inf + E1)*max|eps|, the high-frequency
    # elastic asymptote of A. It was introduced to avoid running the
    # reconstruction, which by then was already running unconditionally, and it
    # is loose by however much the material actually flows: within 1% of max|A|
    # on the E3 sweep, but 2.6x too large on the q=3 Perzyna arm, where it left
    # 62% of Macaulay candidates born dead. Kept so the published runs stay
    # reproducible byte for byte (they all use --macaulay-c-init-mode legacy).
    _mode = str(getattr(cfg, 'macaulay_c_init_mode', 'measured')).lower()
    if _mode not in ('measured', 'legacy'):
        raise ValueError(f"macaulay_c_init_mode must be 'measured' or 'legacy', got {_mode!r}")
    _macaulay_c_init_max = None
    if _mode == 'measured':
        try:
            if isinstance(A_train, list):
                _macaulay_c_init_max = max(
                    float(np.nanmax(np.abs(np.asarray(a, dtype=float)))) for a in A_train)
            else:
                _macaulay_c_init_max = float(np.nanmax(np.abs(A_train)))
            if not np.isfinite(_macaulay_c_init_max) or _macaulay_c_init_max <= 0:
                _macaulay_c_init_max = None
        except Exception:
            _macaulay_c_init_max = None
        if _macaulay_c_init_max is None:
            # Fall back rather than fail: a looser range still searches, it just
            # searches worse. Say so, because a silent fallback here would look
            # like the fix was applied when it was not.
            print("[MACAULAY] max|A_train| unusable, falling back to the elastic "
                  "upper bound for the threshold init range", flush=True)
            _mode = 'legacy'
    if _mode == 'legacy':
        try:
            if isinstance(strain_train, list):
                _max_strain = max(float(np.max(np.abs(np.asarray(s, dtype=float)))) for s in strain_train)
            else:
                _max_strain = float(np.nanmax(np.abs(strain_train)))
            _macaulay_c_init_max = float((float(cfg.E_inf) + float(cfg.E1)) * _max_strain)
            if not np.isfinite(_macaulay_c_init_max) or _macaulay_c_init_max <= 0:
                _macaulay_c_init_max = None
        except Exception:
            _macaulay_c_init_max = None
    if cfg.verbose and _macaulay_c_init_max is not None:
        print(f"[MACAULAY] threshold init range = (0.01, {_macaulay_c_init_max:.4f}] "
              f"({_mode})", flush=True)

    _polish_from = getattr(cfg, 'gp_polish_from', None)
    try:
        if _polish_from:
            phi_expr, deriv_fn, history, top5, result_info = _load_previous_search(_polish_from, cfg)
        else:
            phi_expr, deriv_fn, history, top5, result_info = search_potential_gp(
                time_train, strain_train if time_arr_list is None else strain_train,
                stress_train if time_arr_list is None else stress_train_list,
                cfg.E_inf, cfg.E1,
                pop_size=cfg.population_size,
                gens=cfg.generations,
                max_depth=cfg.gp_max_depth,
                max_nodes=cfg.gp_max_nodes,
                tournament_fraction=cfg.gp_tournament_fraction,
                elite_fraction=cfg.gp_elite_fraction,
                cx_rate=cfg.gp_cx_rate,
                mut_rate=cfg.gp_mut_rate,
                random_state=cfg.random_state,
                tune_constants=cfg.gp_tune_constants,
                tune_maxiter=cfg.gp_tune_maxiter,
                tune_l2=cfg.gp_tune_l2,
                tune_bound_abs=cfg.gp_tune_bound_abs,
                tune_exponents=cfg.gp_tune_exponents,
                tune_E1=getattr(cfg, 'gp_tune_E1', False),
                tune_E1_min_factor=float(getattr(cfg, 'gp_tune_E1_min_factor', 0.5)),
                tune_E1_max_factor=float(getattr(cfg, 'gp_tune_E1_max_factor', 2.0)),
                tune_Einf=getattr(cfg, 'gp_tune_Einf', False),
                tune_Einf_min_factor=float(getattr(cfg, 'gp_tune_Einf_min_factor', 0.5)),
                tune_Einf_max_factor=float(getattr(cfg, 'gp_tune_Einf_max_factor', 2.0)),
                verbose=cfg.verbose,
                log_every=cfg.log_every,
                parsimony=cfg.parsimony_coefficient,
                mask_train=mask_train,
                integrator=cfg.training_integrator,
                dma_configs=dma_configs_train,
                fitness_timeout=cfg.fitness_timeout,
                z0_list=z0_list,
                inner_sum_prob=cfg.gp_inner_sum_prob,
                allow_composition=cfg.gp_allow_composition,
                macaulay_c_init_max=_macaulay_c_init_max,
                macaulay_c_bound=_macaulay_c_init_max,  # Widen tuner bound to match init range
                tune_macaulay_p=getattr(cfg, 'gp_tune_macaulay_p', False),
                tune_method=cfg.gp_tune_method,
                tune_n_restarts=cfg.gp_tune_n_restarts,
                tune_bh_niter=cfg.gp_tune_bh_niter,
                tune_bh_temperature=cfg.gp_tune_bh_temperature,
                tune_bh_stepsize=cfg.gp_tune_bh_stepsize,
                # Live progress: when plots_dir is available, write generations_population.json
                # after every generation so monitoring tools (or the user) can observe the
                # evolution in real time without waiting for the trial to finish.
                progress_save_path=(
                    str(Path(cfg.plots_dir) / "generations_population.json")
                    if cfg.plots_dir else None
                ),
                debug_fix_expr=getattr(cfg, 'debug_fix_expr', None),
                exclude_primitives=tuple(getattr(cfg, 'gp_exclude_primitives', ()) or ()),
                macaulay_p_set=tuple(getattr(cfg, 'gp_macaulay_p_set', ()) or ()) or None,
                adaptive_substep=bool(getattr(cfg, 'adaptive_substep', False)),
                macaulay_k_bound=getattr(cfg, 'macaulay_k_bound', None),
                monotone_best=bool(getattr(cfg, 'gp_monotone_best', True)),
                best_tracker=(str(getattr(cfg, 'gp_best_tracker', 'rescore'))
                              if bool(getattr(cfg, 'gp_monotone_best', True)) else 'latch'),
            )
    except Exception as e:
        print(f"[ERROR] search_potential_gp failed with exception: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        print(f"[ERROR] Traceback:", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        # Re-raise to let the caller handle it (or return a default result)
        raise

    if bool(getattr(cfg, 'gp_polish_final', False)) and isinstance(result_info, dict):
        from gears.models.symbolic.polish import (select_structures, polish_structures,
                                                     structure_key, FitnessObjective)
        from gears.models.symbolic.gp_potential import expr_node_count
        _A = sp.Symbol('A', real=True)
        # A trial in which every candidate failed records no moduli for its
        # best (None): start the final step from the given ones.
        _E1_0 = result_info.get('best_overall_E1')
        _E1_0 = float(cfg.E1 if _E1_0 is None else _E1_0)
        _Ei_0 = result_info.get('best_overall_Einf')
        _Ei_0 = float(cfg.E_inf if _Ei_0 is None else _Ei_0)
        _best_expr = str(result_info.get('best_overall_expr', phi_expr))
        _structs = select_structures(result_info.get('final_population') or [], best_expr=_best_expr,
                                     frac=float(getattr(cfg, 'gp_polish_fraction', 0.1)))
        if dma_configs_train:
            # Synthetic benchmarks (DMA or hysteresis configs built above): the
            # objective is the search fitness itself; moduli are re-optimised
            # only if the search tuned them. The datasets carry time_list too,
            # so time_arr_list does not tell the two paths apart.
            _hist = None
            _kw = dict(objective=FitnessObjective(time_train, strain_train,
                                                  stress_train if time_arr_list is None else stress_train_list,
                                                  mask_train, cfg.training_integrator, dma_configs_train, z0_list),
                       tune_E1=bool(getattr(cfg, 'gp_tune_E1', False)),
                       tune_Einf=bool(getattr(cfg, 'gp_tune_Einf', False)),
                       wall=getattr(cfg, 'gp_polish_wall', None) or cfg.fitness_timeout)
        else:
            _hist = list(zip(time_train, strain_train, stress_train_list))
            # Experimental histories: moduli re-optimised only if the search
            # tuned them (frozen-moduli runs keep them fixed).
            _kw = dict(integrator=cfg.training_integrator, adaptive=bool(getattr(cfg, 'adaptive_substep', False)),
                       substep_kw=dict(divisor_euler=cfg.adaptive_substep_divisor_euler,
                                       divisor_rk4=cfg.adaptive_substep_divisor_rk4,
                                       n_max=cfg.adaptive_substep_max),
                       tune_E1=bool(getattr(cfg, 'gp_tune_E1', False)),
                       tune_Einf=bool(getattr(cfg, 'gp_tune_Einf', False)),
                       wall=getattr(cfg, 'gp_polish_wall', None))
        print(f"[POLISH] {len(_structs)} distinct structures x {int(cfg.gp_polish_starts)} starts", flush=True)
        _pol = polish_structures(_structs, _hist, _E1_0, _Ei_0, n_starts=int(cfg.gp_polish_starts),
                                 n_workers=int(getattr(cfg, 'gp_polish_workers', 1)), **_kw)
        # Rank by the search fitness: error plus the parsimony charge of the
        # structure (zero in the experimental campaign).
        _par = float(getattr(cfg, 'parsimony_coefficient', 0.0) or 0.0)
        for _r in _pol['records']:
            try:
                _r['nodes'] = int(expr_node_count(sp.sympify(_r['phi'], locals={'A': _A})))
            except Exception:
                _r['nodes'] = 0
            _r['fitness'] = float(_r['f_best']) + _par * _r['nodes']
            _r['fitness_init'] = float(_r['f_init']) + _par * _r['nodes']
        _ok = [r for r in _pol['records'] if np.isfinite(r['f_best']) and r['f_best'] < 1e5]
        _b = min(_ok, key=lambda r: r['fitness']) if _ok else None
        _pol['best'] = _b
        result_info['polish'] = _pol
        # The search best, scored by the same objective and node count: the
        # unperturbed start of its own structure.
        try:
            _k0 = structure_key(_best_expr)
            _r0 = next(r for r in _pol['records'] if r['start'] == 0 and r['structure'] == _k0)
            _search_fit = _r0['fitness_init']
        except Exception:
            _search_fit = float(result_info.get('best_overall_fitness', float('inf')))
        result_info['search_best'] = {
            'expr': _best_expr, 'fitness': _search_fit,
            'fitness_reported_by_search': result_info.get('best_overall_fitness'),
            'E1': _E1_0, 'Einf': _Ei_0}
        if _b is not None and _b['fitness'] < _search_fit:
            phi_expr = sp.sympify(_b['phi'], locals={'A': _A})
            deriv_fn = sp.lambdify(_A, sp.diff(phi_expr, _A), 'numpy')
            result_info.update(best_overall_expr=phi_expr, best_overall_fitness=_b['fitness'],
                               best_overall_E1=_b['E1'], best_overall_Einf=_b['Einf'], polished=True)
            print(f"[POLISH] best {_b['fitness']:.6f} (error {_b['f_best']:.6f}; search {_search_fit:.6f}): "
                  f"{_b['phi']}  G1={_b['E1']:.4f} Ginf={_b['Einf']:.4f}", flush=True)
        else:
            print(f"[POLISH] no improvement over the search best ({_search_fit:.6f})", flush=True)
    # Normalize printed potential to enforce phi*(0)=0 for display
    #
    # IMPORTANT: use the same Symbol assumptions as the GP expressions.
    # The GP builds expressions using A = Symbol('A', real=True). If we use a
    # different Symbol instance (e.g., Symbol('A') without assumptions),
    # SymPy may treat it as a different variable and `subs` will not substitute,
    # causing (phi_expr - phi_expr.subs(...)) to incorrectly collapse to 0.
    try:
        A_sym = sp.Symbol('A', real=True)
        expr_norm = sp.simplify(phi_expr - phi_expr.subs(A_sym, 0))
    except Exception:
        expr_norm = phi_expr
    expr_str = f"phi_star(A) = {str(sp.simplify(expr_norm))}"

    # If E1 was tuned inside the GP fitness, propagate the best E1 for
    # evaluation and plotting (otherwise it stays equal to cfg.E1).
    E1_best = cfg.E1
    E1_pop_final = cfg.E1
    if isinstance(result_info, dict):
        try:
            _E1b = float(result_info.get('best_overall_E1', cfg.E1))
            if np.isfinite(_E1b) and _E1b > 0:
                E1_best = _E1b
        except Exception:
            pass
        try:
            _E1p = float(result_info.get('best_pop_final_E1', E1_best))
            if np.isfinite(_E1p) and _E1p > 0:
                E1_pop_final = _E1p
            else:
                E1_pop_final = E1_best
        except Exception:
            E1_pop_final = E1_best

    # Same for E_inf
    Einf_best = cfg.E_inf
    Einf_pop_final = cfg.E_inf
    if isinstance(result_info, dict):
        try:
            _Eib = float(result_info.get('best_overall_Einf', cfg.E_inf))
            if np.isfinite(_Eib) and _Eib > 0:
                Einf_best = _Eib
        except Exception:
            pass
        try:
            _Eip = float(result_info.get('best_pop_final_Einf', Einf_best))
            if np.isfinite(_Eip) and _Eip > 0:
                Einf_pop_final = _Eip
            else:
                Einf_pop_final = Einf_best
        except Exception:
            Einf_pop_final = Einf_best

    # 5) Evaluate via rollout on train/test
    # NOTE (DMA mode): if cfg.dma_mode and the dataset has DMA metadata, we
    # compute nRMSE between *linearized* predicted stress (via FFT + first
    # harmonic reconstruction) and the *linearized* target stress stored in the
    # DMA dataset. This aligns the reported metrics with the DMA-based fitness.
    train_errors = []
    if time_arr_list is None:
        # Common-grid datasets
        if cfg.dma_mode and dataset_meta and 'dma_processing' in dataset_meta:
            dma_proc = dataset_meta.get('dma_processing', {})
            freqs_hz = dma_proc.get('freqs_hz', [])

            for j in range(cfg.num_samples):
                # Rollout full trajectory (needed for DMA extraction)
                pred_full = rollout_candidate(
                    deriv_fn, time_arr, strain[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    m_j = mask_train[j] if mask_train is not None else None
                    train_errors.append(compute_nrmse(None, stress_train[j], mask=m_j))
                    continue

                # Frequency for this sample (fallback to 1.0 Hz if missing)
                if freqs_hz and j < len(freqs_hz):
                    freq_j = float(freqs_hz[j])
                elif freqs_hz:
                    freq_j = float(freqs_hz[0])
                else:
                    freq_j = 1.0

                # Extract DMA moduli from predicted stress and reconstruct
                try:
                    sigma_0_pred, Gp_pred, Gpp_pred = extract_dma_moduli_fft(
                        time_arr, strain[j], pred_full, freq_j,
                        use_last_cycles=cfg.dma_use_last_cycles, window='hanning'
                    )
                    stress_linear_pred = reconstruct_linear_stress(
                        time_arr, strain[j], sigma_0_pred, Gp_pred, Gpp_pred, freq_j
                    )
                except Exception:
                    stress_linear_pred = None

                # In DMA mode we evaluate nRMSE on the full linearized signal;
                # the temporal train/test split is not used as a true hold-out.
                if stress_linear_pred is not None and np.all(np.isfinite(stress_linear_pred)):
                    pred_train = stress_linear_pred
                else:
                    pred_train = None
                m_j = mask_train[j] if mask_train is not None else None
                train_errors.append(compute_nrmse(pred_train, stress_train[j], mask=m_j))
        else:
            # Standard (non-DMA) evaluation: compare full stress trajectories
            for j in range(cfg.num_samples):
                pred = rollout_candidate(
                    deriv_fn, time_train, strain_train[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator
                )
                m_j = mask_train[j] if mask_train is not None else None
                train_errors.append(compute_nrmse(pred, stress_train[j], mask=m_j))
    else:
        # Varlen datasets
        if cfg.dma_mode and dataset_meta and 'dma_processing' in dataset_meta:
            dma_proc = dataset_meta.get('dma_processing', {})
            freqs_hz = dma_proc.get('freqs_hz', [])

            for j in range(cfg.num_samples):
                t_j = time_arr_list[j]
                eps_j = strain_list[j]

                # Integrate with the SAME sub-stepping the fitness used to select
                # this candidate. Without it a stiff-but-valid candidate blows up
                # here and every sample falls back to the 1e6 sentinel, so the
                # reported error contradicts the value the search obtained.
                _n_sub_j = 1
                if getattr(cfg, 'adaptive_substep', False) and len(t_j) > 1:
                    _n_sub_j = adaptive_n_substeps(
                        deriv_fn, eps_j, E1_best,
                        float(t_j[1] - t_j[0]),
                        integrator=cfg.training_integrator,
                        divisor_euler=cfg.adaptive_substep_divisor_euler,
                        divisor_rk4=cfg.adaptive_substep_divisor_rk4,
                        n_max=cfg.adaptive_substep_max,
                    )
                pred_full = rollout_candidate(
                    deriv_fn, t_j, eps_j, Einf_best, E1_best,
                    integrator=cfg.training_integrator, n_substeps=_n_sub_j
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    train_errors.append(compute_nrmse(None, stress_train_list[j], mask=None))
                    continue

                # Frequency for this sample
                if freqs_hz and j < len(freqs_hz):
                    freq_j = float(freqs_hz[j])
                elif freqs_hz:
                    freq_j = float(freqs_hz[0])
                else:
                    freq_j = 1.0

                # nRMSE on the last N cycles (stationary regime) of the direct
                # rollout — both pred and target are sliced to the same window
                # so we compare stationary vs stationary.
                # NOTE: concat(train, test) reconstructs the original full signal;
                # the 70/30 split has no effect here (could use stress_meas_list[j] directly).
                stress_full_j = np.concatenate([np.asarray(stress_train_list[j]), np.asarray(stress_test_list[j])])
                period_pts = max(1, int(round(len(t_j) / (t_j[-1] * freq_j)))) if freq_j > 0 else len(t_j)
                last_n = cfg.dma_use_last_cycles * period_pts
                if last_n > 0 and last_n <= len(pred_full):
                    pred_tail = pred_full[-last_n:]
                    target_tail = stress_full_j[-last_n:]
                else:
                    pred_tail = pred_full
                    target_tail = stress_full_j
                train_errors.append(compute_nrmse(pred_tail, target_tail, mask=None))
        else:
            # Standard (non-DMA) evaluation for varlen
            for j in range(cfg.num_samples):
                z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                pred = rollout_candidate(
                    deriv_fn, time_train_list[j], strain_train[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator, z0=z0_j
                )
                m_j = mask_train[j] if (isinstance(mask_train, list) and j < len(mask_train)) else None
                train_errors.append(compute_nrmse(pred, stress_train_list[j], mask=m_j))

    train_nrmse = float(np.mean(train_errors))

    test_errors = []
    if time_arr_list is None:
        if cfg.dma_mode and dataset_meta and 'dma_processing' in dataset_meta:
            dma_proc = dataset_meta.get('dma_processing', {})
            freqs_hz = dma_proc.get('freqs_hz', [])

            for j in range(cfg.num_samples):
                pred_full = rollout_candidate(
                    deriv_fn, time_arr, strain[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    m_j = mask_test[j] if mask_test is not None else None
                    test_errors.append(compute_nrmse(None, stress_test[j], mask=m_j))
                    continue

                if freqs_hz and j < len(freqs_hz):
                    freq_j = float(freqs_hz[j])
                elif freqs_hz:
                    freq_j = float(freqs_hz[0])
                else:
                    freq_j = 1.0

                # nRMSE on the last N cycles (stationary) of direct rollout
                N_total = len(time_arr)
                period_pts = max(1, int(round(1.0 / (freq_j * (time_arr[1] - time_arr[0]))))) if freq_j > 0 else N_total
                last_n = cfg.dma_use_last_cycles * period_pts
                if last_n > 0 and last_n <= len(pred_full):
                    pred_tail = pred_full[-last_n:]
                    stress_full_j = np.concatenate([stress_train[j], stress_test[j]]) if mask is None else stress_meas[j]
                    target_tail = stress_full_j[-last_n:]
                else:
                    pred_tail = pred_full
                    stress_full_j = np.concatenate([stress_train[j], stress_test[j]]) if mask is None else stress_meas[j]
                    target_tail = stress_full_j
                test_errors.append(compute_nrmse(pred_tail, target_tail, mask=None))
        else:
            for j in range(cfg.num_samples):
                pred_full = rollout_candidate(
                    deriv_fn, time_arr, strain[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator
                )
                if pred_full is not None:
                    pred = pred_full[split_idx:]
                else:
                    pred = None
                m_j = mask_test[j] if mask_test is not None else None
                test_errors.append(compute_nrmse(pred, stress_test[j], mask=m_j))
    else:
        if cfg.dma_mode and dataset_meta and 'dma_processing' in dataset_meta:
            dma_proc = dataset_meta.get('dma_processing', {})
            freqs_hz = dma_proc.get('freqs_hz', [])

            for j in range(cfg.num_samples):
                t_j = time_arr_list[j]
                eps_j = strain_list[j]
                z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0

                pred_full = rollout_candidate(
                    deriv_fn, t_j, eps_j, Einf_best, E1_best,
                    integrator=cfg.training_integrator, z0=z0_j
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    test_errors.append(compute_nrmse(None, stress_test_list[j], mask=None))
                    continue

                if freqs_hz and j < len(freqs_hz):
                    freq_j = float(freqs_hz[j])
                elif freqs_hz:
                    freq_j = float(freqs_hz[0])
                else:
                    freq_j = 1.0

                # nRMSE on the last N cycles (stationary) of direct rollout
                # NOTE: concat(train, test) reconstructs the original full signal;
                # the 70/30 split has no effect here (could use stress_meas_list[j] directly).
                stress_full_j = np.concatenate([np.asarray(stress_train_list[j]), np.asarray(stress_test_list[j])])
                period_pts = max(1, int(round(len(t_j) / (t_j[-1] * freq_j)))) if freq_j > 0 else len(t_j)
                last_n = cfg.dma_use_last_cycles * period_pts
                if last_n > 0 and last_n <= len(pred_full):
                    pred_tail = pred_full[-last_n:]
                    target_tail = stress_full_j[-last_n:]
                else:
                    pred_tail = pred_full
                    target_tail = stress_full_j
                test_errors.append(compute_nrmse(pred_tail, target_tail, mask=None))
        else:
            for j in range(cfg.num_samples):
                z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                pred_full = rollout_candidate(
                    deriv_fn, time_arr_list[j], strain_list[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator, z0=z0_j
                )
                if pred_full is not None:
                    pred = pred_full[len(time_train_list[j]):]
                else:
                    pred = None
                m_j = mask_test[j] if (isinstance(mask_test, list) and j < len(mask_test)) else None
                test_errors.append(compute_nrmse(pred, stress_test_list[j], mask=m_j))

    # With train_fraction=1.0 the test set is empty by design: skip the
    # mean() to avoid noisy "Mean of empty slice" RuntimeWarning chains.
    if cfg.train_fraction >= 1.0 - 1e-12 or len(test_errors) == 0:
        test_nrmse = float('nan')
    else:
        test_nrmse = float(np.mean(test_errors))

    # ------------------------------------------------------------------
    # Optional DMA-specific reporting metrics (for analysis / plotting)
    # ------------------------------------------------------------------
    dma_last_cycles_nrmse = None
    dma_moduli_rel_err = None  # kept for backward compatibility (average of G' and G'')
    dma_Gp_rel_err = None
    dma_Gpp_rel_err = None
    if cfg.dma_mode and dataset_meta and 'dma_processing' in dataset_meta:
        dma_proc = dataset_meta.get('dma_processing', {})
        freqs_hz = dma_proc.get('freqs_hz', [])
        Gp_target_list = dma_proc.get('G_prime', [])
        Gpp_target_list = dma_proc.get('G_double_prime', [])

        dma_stress_errs = []
        dma_mod_errs = []
        dma_Gp_errs = []
        dma_Gpp_errs = []

        # Helper to compute per-sample DMA metrics
        def _per_sample_dma_metrics(t_j, eps_j, sig_j, pred_full, j_idx: int):
            """Return (nrmse_last_cycles, rel_err_Gp, rel_err_Gpp) for sample j_idx."""
            # Frequency mapping as in DMAConfig construction
            if freqs_hz and j_idx < len(freqs_hz):
                freq_j = float(freqs_hz[j_idx])
            elif freqs_hz:
                freq_j = float(freqs_hz[0])
            else:
                freq_j = 1.0
            if freq_j <= 0 or not np.isfinite(freq_j):
                freq_j = 1.0

            # Predicted moduli from full predicted stress
            try:
                sigma0_pred, Gp_pred, Gpp_pred = extract_dma_moduli_fft(
                    t_j, eps_j, pred_full, freq_j,
                    use_last_cycles=cfg.dma_use_last_cycles,
                    window='hanning',
                )
            except Exception:
                return (compute_nrmse(None, sig_j), 1e6, 1e6)

            # Target moduli from metadata if available, else extract from target
            if j_idx < len(Gp_target_list) and j_idx < len(Gpp_target_list):
                Gp_t = float(Gp_target_list[j_idx])
                Gpp_t = float(Gpp_target_list[j_idx])
            else:
                try:
                    _, Gp_t, Gpp_t = extract_dma_moduli_fft(
                        t_j, eps_j, sig_j, freq_j,
                        use_last_cycles=cfg.dma_use_last_cycles,
                        window='hanning',
                    )
                except Exception:
                    return (compute_nrmse(None, sig_j), 1e6, 1e6)

            # Relative error on moduli (same formula as evaluate_fitness DMA)
            if abs(Gp_t) > 1e-10:
                rel_Gp = abs(Gp_pred - Gp_t) / abs(Gp_t)
            else:
                rel_Gp = abs(Gp_pred - Gp_t)
            if abs(Gpp_t) > 1e-10:
                rel_Gpp = abs(Gpp_pred - Gpp_t) / abs(Gpp_t)
            else:
                rel_Gpp = abs(Gpp_pred - Gpp_t)
            mod_err = 0.5 * (rel_Gp + rel_Gpp)

            # nRMSE on linearized stress, restricted to last dma_use_last_cycles
            try:
                stress_lin_pred = reconstruct_linear_stress(
                    t_j, eps_j, sigma0_pred, Gp_pred, Gpp_pred, freq_j
                )
            except Exception:
                return (compute_nrmse(None, sig_j), rel_Gp, rel_Gpp)

            if not np.all(np.isfinite(stress_lin_pred)):
                return (compute_nrmse(None, sig_j), rel_Gp, rel_Gpp)

            # Build mask for last cycles
            period = 1.0 / freq_j
            t_start = t_j[-1] - cfg.dma_use_last_cycles * period
            mask_last = t_j >= t_start
            if not np.any(mask_last):
                # Fallback: entire signal
                mask_last = np.ones_like(t_j, dtype=bool)

            nrmse_last = compute_nrmse(
                stress_lin_pred[mask_last],
                sig_j[mask_last],
            )
            return (nrmse_last, rel_Gp, rel_Gpp)

        if time_arr_list is None:
            # Common-grid
            for j in range(cfg.num_samples):
                pred_full = rollout_candidate(
                    deriv_fn, time_arr, strain[j], Einf_best, E1_best,
                    integrator=cfg.training_integrator,
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    dma_stress_errs.append(compute_nrmse(None, stress_meas[j]))
                    dma_mod_errs.append(1e6)
                    dma_Gp_errs.append(1e6)
                    dma_Gpp_errs.append(1e6)
                    continue
                nrmse_last, gp_err, gpp_err = _per_sample_dma_metrics(
                    time_arr, strain[j], stress_meas[j], pred_full, j
                )
                dma_stress_errs.append(nrmse_last)
                dma_Gp_errs.append(gp_err)
                dma_Gpp_errs.append(gpp_err)
                dma_mod_errs.append(0.5 * (gp_err + gpp_err))
        else:
            # Varlen
            for j in range(cfg.num_samples):
                t_j = np.asarray(time_arr_list[j], dtype=float)
                eps_j = np.asarray(strain_list[j], dtype=float)
                sig_j = np.asarray(stress_meas_list[j], dtype=float)
                pred_full = rollout_candidate(
                    deriv_fn, t_j, eps_j, Einf_best, E1_best,
                    integrator=cfg.training_integrator,
                )
                if pred_full is None or not np.all(np.isfinite(pred_full)):
                    dma_stress_errs.append(compute_nrmse(None, sig_j))
                    dma_mod_errs.append(1e6)
                    dma_Gp_errs.append(1e6)
                    dma_Gpp_errs.append(1e6)
                    continue
                nrmse_last, gp_err, gpp_err = _per_sample_dma_metrics(
                    t_j, eps_j, sig_j, pred_full, j
                )
                dma_stress_errs.append(nrmse_last)
                dma_Gp_errs.append(gp_err)
                dma_Gpp_errs.append(gpp_err)
                dma_mod_errs.append(0.5 * (gp_err + gpp_err))

        if dma_stress_errs:
            dma_last_cycles_nrmse = float(np.mean(dma_stress_errs))
        if dma_mod_errs:
            dma_moduli_rel_err = float(np.mean(dma_mod_errs))
        if dma_Gp_errs:
            dma_Gp_rel_err = float(np.mean(dma_Gp_errs))
        if dma_Gpp_errs:
            dma_Gpp_rel_err = float(np.mean(dma_Gpp_errs))

    # Convert SymPy expressions in result_info to strings for JSON serialization
    serializable_result_info = {}
    for key, value in result_info.items():
        if key == 'final_population':
            serializable_result_info[key] = value  # Already serializable
        elif key == 'history_best_expr':
            # List of expression strings (already serializable)
            serializable_result_info[key] = value
        elif key.endswith('_expr'):
            # Convert SymPy expression to string
            if value is None:
                serializable_result_info[key] = None
            else:
                try:
                    # Check if it's a SymPy object (has __class__.__module__ starting with 'sympy')
                    if hasattr(value, '__class__') and hasattr(value.__class__, '__module__'):
                        if value.__class__.__module__.startswith('sympy'):
                            serializable_result_info[key] = str(value)
                        else:
                            serializable_result_info[key] = value
                    else:
                        serializable_result_info[key] = str(value)
                except Exception as e:
                    # Fallback: try to convert to string anyway
                    try:
                        serializable_result_info[key] = str(value)
                    except Exception:
                        serializable_result_info[key] = None
        else:
            serializable_result_info[key] = value
    
    results = {
        'config': asdict(cfg),
        'expression': expr_str,
        'E1_best': float(E1_best),
        'E1_pop_final': float(E1_pop_final),
        'Einf_best': float(Einf_best),
        'Einf_pop_final': float(Einf_pop_final),
        'train_nrmse': train_nrmse,
        'test_nrmse': test_nrmse,
        'dma_last_cycles_nrmse': dma_last_cycles_nrmse,
        'dma_moduli_rel_err': dma_moduli_rel_err,
        'dma_Gp_rel_err': dma_Gp_rel_err,
        'dma_Gpp_rel_err': dma_Gpp_rel_err,
        'top5_expressions': top5,
        'dataset_meta': dataset_meta,
        'result_info': serializable_result_info,  # Includes final_population
    }

    if cfg.save_path:
        with open(cfg.save_path, 'w') as f:
            json.dump(results, f, indent=2)

    # --- Generate comparison plots if requested ---
    if cfg.plots_dir:
        print(f"[PLOTTING] Starting comparison plots generation...", flush=True)
        print(f"[PLOTTING] Using integrator: {cfg.plotting_integrator}", flush=True)
        
        # Build DMA configs for all samples (for plotting) if DMA mode is enabled.
        # Skip entirely for full_history source: the plotter will use
        # rollout_candidate(time, strain, ...) directly on the raw history.
        dma_configs_plot = None
        if cfg.dma_mode and dataset_meta and not is_full_history:
            sin_meta = dataset_meta.get('sinusoid', {})
            freqs_hz = sin_meta.get('freqs_hz', [])
            amps = sin_meta.get('amps', [])
            offset = sin_meta.get('offset', 0.0)
            dma_processing = dataset_meta.get('dma_processing', {})
            G_prime_list = dma_processing.get('G_prime', [])
            G_double_prime_list = dma_processing.get('G_double_prime', [])
            sigma_0_list = dma_processing.get('sigma_0', [])
            has_precomputed = len(G_prime_list) > 0 and len(G_double_prime_list) > 0

            if freqs_hz and amps:
                dma_configs_plot = []
                for j in range(cfg.num_samples):
                    if _samples_list_meta is not None and j < len(_samples_list_meta):
                        amp_j = float(_samples_list_meta[j][0])
                        freq_j = float(_samples_list_meta[j][1])
                    elif len(freqs_hz) == 1:
                        freq_j = freqs_hz[0]
                        amp_j = amps[j] if j < len(amps) else amps[0]
                    elif len(amps) == 1:
                        amp_j = amps[0]
                        freq_j = freqs_hz[j] if j < len(freqs_hz) else freqs_hz[0]
                    else:
                        num_freqs = len(freqs_hz)
                        freq_idx = j % num_freqs
                        amp_idx = j // num_freqs
                        freq_j = freqs_hz[freq_idx] if freq_idx < len(freqs_hz) else freqs_hz[0]
                        amp_j = amps[amp_idx] if amp_idx < len(amps) else amps[0]

                    G_prime_target = None
                    G_double_prime_target = None
                    sigma_0_target = None
                    if has_precomputed and j < len(G_prime_list):
                        G_prime_target = float(G_prime_list[j])
                        G_double_prime_target = float(G_double_prime_list[j])
                        if j < len(sigma_0_list):
                            sigma_0_target = float(sigma_0_list[j])
                    # Ppc by plotting integrator; cap dt for low freq (dt <= tau/4)
                    _integ_plot = (getattr(cfg, "plotting_integrator", None) or "rk4").lower()
                    _ppc_plot = cfg.dma_ppc_euler if _integ_plot == "euler" else cfg.dma_ppc_rk4
                    _ppc_plot = effective_ppc_for_plot(
                        _ppc_plot,
                        float(freq_j),
                        (float(cfg.E1) * float(getattr(cfg, 'gp_tune_E1_max_factor', 2.0))) if getattr(cfg, 'gp_tune_E1', False) else cfg.E1,
                        getattr(cfg, "eta_true", 1.0),
                        integrator=_integ_plot,
                        dt_max_tau_divisor_euler=getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0),
                        dt_max_tau_divisor_rk4=getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0),
                    )
                    # Hysteresis plotting needs to match the stored target loop discretization.
                    # Otherwise, the last-cycle arrays won't align with the original sample grid.
                    if dataset_meta.get('source', '') in ('experimental_hysteresis', 'experimental_sin'):
                        try:
                            if time_arr_list is not None and stress_meas_list is not None and j < len(stress_meas_list):
                                _ppc_plot = int(len(stress_meas_list[j]))
                        except Exception:
                            pass
                    # Plotting: always use ADAPTIVE (same as training) for consistent G'/G'' accuracy.
                    # Compute dt_max for plotting integrator
                    _div_plot = (getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0)
                                 if _integ_plot == "euler"
                                 else getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0))
                    _dt_max_for_plot = None
                    if _phi_kind_meta and _phi_kind_meta not in ('unknown', 'experimental', 'experimental_dma'):
                        _tau_eff_plot = _effective_tau(
                            _phi_kind_meta, _phi_params_meta, cfg.E1,
                            getattr(cfg, "eta_true", 1.0), _amps_meta,
                        )
                        _dt_max_for_plot = _tau_eff_plot / _div_plot
                    dma_cfg = DMAConfig(
                        freq_hz=float(freq_j),
                        amplitude=float(amp_j),
                        offset=float(offset),
                        use_last_cycles=cfg.dma_use_last_cycles,
                        burn_in_cycles=cfg.dma_burn_in_cycles,
                        ppc=_ppc_plot,
                        adaptive=True,
                        adaptive_min_cycles=cfg.dma_adaptive_min_cycles,
                        adaptive_max_cycles=cfg.dma_adaptive_max_cycles,
                        adaptive_tol=cfg.dma_adaptive_tol,
                        G_prime_target=G_prime_target,
                        G_double_prime_target=G_double_prime_target,
                        sigma_0_target=sigma_0_target,
                        waveform=sin_meta.get('waveform', 'sin'),
                        dt_max=_dt_max_for_plot,
                    )
                    dma_configs_plot.append(dma_cfg)
        
        if time_arr_list is None:
            # Fixed-grid plotting
            print(f"[PLOTTING] Fixed-grid mode, {cfg.num_samples} samples", flush=True)
            stress_pred_all = np.zeros_like(stress_meas)
            z_pred_all = np.zeros((cfg.num_samples, len(time_arr)))
            
            for j in range(cfg.num_samples):
                if cfg.dma_mode and dma_configs_plot and j < len(dma_configs_plot):
                    dma_cfg = dma_configs_plot[j]
                    _source_fg = dataset_meta.get('source', '') if dataset_meta else ''
                    if _source_fg in ('experimental_hysteresis', 'experimental_sin'):
                        # Reach steady state by repeating the measured strain N_burnin times,
                        # then take the last cycle — z_pred on the same grid as measured data.
                        print(f"[PLOTTING] Sample {j+1}/{cfg.num_samples}: steady-state on measured strain...", flush=True)
                        eps_j_fg = strain[j]
                        N_j_fg = len(eps_j_fg)
                        dt_j_fg = float(time_arr[1] - time_arr[0])
                        _N_burnin_fg = 5
                        t_rep_fg = np.arange((_N_burnin_fg + 1) * N_j_fg) * dt_j_fg
                        eps_rep_fg = np.tile(eps_j_fg, _N_burnin_fg + 1)
                        stress_rep_fg = rollout_candidate(deriv_fn, t_rep_fg, eps_rep_fg, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if stress_rep_fg is not None:
                            stress_pred_all[j] = stress_rep_fg[-N_j_fg:]
                            z_pred_all[j] = eps_j_fg - (stress_pred_all[j] - Einf_best * eps_j_fg) / E1_best
                        else:
                            result = rollout_candidate_hysteresis(deriv_fn, dma_cfg, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                            if result is not None:
                                stress_pred_all[j] = result[2]
                                strain_last = result[1]
                                z_pred_all[j] = strain_last - (result[2] - Einf_best * strain_last) / E1_best
                            else:
                                z_pred_all[j] = _rollout_z(deriv_fn, time_arr, strain[j], Einf_best, E1_best, integrator='rk4')
                    elif _source_fg == 'synthetic_hysteresis':
                        # Synthetic hysteresis: direct rollout on actual data strain (triangle wave)
                        print(f"[PLOTTING] Sample {j+1}/{cfg.num_samples}: hysteresis (direct rollout)...", flush=True)
                        t_j = time_arr[j] if is_list else time_arr
                        pred = rollout_candidate(deriv_fn, t_j, strain[j], Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if pred is not None:
                            stress_pred_all[j] = pred
                        z_pred_all[j] = _rollout_z(deriv_fn, t_j, strain[j], Einf_best, E1_best, integrator=cfg.plotting_integrator)
                    else:
                        # DMA mode: use rollout_candidate_dma and reconstruct from G', G''
                        print(f"[PLOTTING] Sample {j+1}/{cfg.num_samples}: DMA rollout...", flush=True)
                        result = rollout_candidate_dma(deriv_fn, dma_cfg, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if result is not None:
                            time_eval, stress_recon, sigma_0, G_prime, G_double_prime = result
                            # Reconstruct stress on the full time array for plotting
                            stress_pred_all[j] = reconstruct_linear_stress(
                                time_arr, strain[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                            )
                            # For z_pred in DMA mode: derive from stress_pred to ensure consistency
                            # σ = E_inf*ε + E1*(ε - z) → z = ε - (σ - E_inf*ε) / E1
                            z_pred_all[j] = strain[j] - (stress_pred_all[j] - Einf_best * strain[j]) / E1_best
                        else:
                            # Fallback: use full rollout (may diverge, but better than nothing)
                            z_pred_all[j] = _rollout_z(deriv_fn, time_arr, strain[j], Einf_best, E1_best, integrator='rk4')
                else:
                    # Standard mode: use RK4 for plotting (more accurate than Euler used in fitness)
                    print(f"[PLOTTING] Sample {j+1}/{cfg.num_samples}: standard rollout...", flush=True)
                    pred = rollout_candidate(deriv_fn, time_arr, strain[j], Einf_best, E1_best, integrator=cfg.plotting_integrator)
                    if pred is not None:
                        stress_pred_all[j] = pred
                    # Also get z prediction from rollout with RK4
                    z_pred_all[j] = _rollout_z(deriv_fn, time_arr, strain[j], Einf_best, E1_best, integrator='rk4')

            # Reconstruct z and A from measured data (full time)
            z_recon, A_recon, _ = reconstruct_internal_variables(
                time_arr, strain, stress_meas, Einf_best, E1_best, smooth_win=cfg.smooth_win
            )

            # If best-of-final-pop is available and different, rollout it too
            stress_pred_all_pop = None
            z_pred_all_pop = None
            A_pred_all_pop = None
            if result_info.get('best_pop_final_expr') is not None and str(result_info.get('best_pop_final_expr')) != str(phi_expr):
                phi_pop_final_expr = result_info.get('best_pop_final_expr')
                try:
                    A_sym = sp.Symbol('A', real=True)
                    dphi_pop = sp.diff(phi_pop_final_expr, A_sym)
                    g_pop = sp.lambdify(A_sym, dphi_pop, modules=['numpy'])
                except Exception:
                    g_pop = None
                if g_pop is not None:
                    stress_pred_all_pop = np.zeros_like(stress_meas)
                    z_pred_all_pop = np.zeros((cfg.num_samples, len(time_arr)))
                    for j in range(cfg.num_samples):
                        if cfg.dma_mode and dma_configs_plot and j < len(dma_configs_plot):
                            # DMA mode: use rollout_candidate_dma and reconstruct from G', G''
                            dma_cfg = dma_configs_plot[j]
                            result = rollout_candidate_dma(g_pop, dma_cfg, Einf_pop_final, E1_pop_final, integrator='rk4')
                            if result is not None:
                                time_eval, stress_recon, sigma_0, G_prime, G_double_prime = result
                                stress_pred_all_pop[j] = reconstruct_linear_stress(
                                    time_arr, strain[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                                )
                            if result is not None:
                                time_eval, _, _, _, _ = result
                                # Ensure arrays are float64 to avoid dtype('O') errors
                                time_eval = np.asarray(time_eval, dtype=np.float64)
                                time_arr_float = np.asarray(time_arr, dtype=np.float64)
                                mask = np.isin(time_arr_float, time_eval)
                                if np.any(mask):
                                    strain_eval = np.asarray(strain[j][mask], dtype=np.float64)
                                    z_eval = _rollout_z(g_pop, time_eval, strain_eval, Einf_pop_final, E1_pop_final, integrator='rk4')
                                    z_eval = np.asarray(z_eval, dtype=np.float64)
                                    z_pred_all_pop[j] = np.interp(time_arr_float, time_eval, z_eval, left=z_eval[0] if len(z_eval) > 0 else 0.0, right=z_eval[-1] if len(z_eval) > 0 else 0.0)
                                else:
                                    z_pred_all_pop[j] = _rollout_z(g_pop, time_arr, strain[j], Einf_pop_final, E1_pop_final, integrator=cfg.plotting_integrator)
                            else:
                                z_pred_all_pop[j] = _rollout_z(g_pop, time_arr, strain[j], Einf_pop_final, E1_pop_final, integrator=cfg.plotting_integrator)
                        else:
                            pred_pop = rollout_candidate(g_pop, time_arr, strain[j], Einf_pop_final, E1_pop_final, integrator=cfg.plotting_integrator)
                            if pred_pop is not None:
                                stress_pred_all_pop[j] = pred_pop
                            z_pred_all_pop[j] = _rollout_z(g_pop, time_arr, strain[j], Einf_pop_final, E1_pop_final, integrator=cfg.plotting_integrator)
                    A_pred_all_pop = E1_pop_final * (strain - z_pred_all_pop)
        else:
            # Varlen plotting on per-sample grids
            stress_pred_all = []
            z_pred_all = []
            _source = dataset_meta.get('source', '') if dataset_meta else ''
            for j in range(cfg.num_samples):
                if cfg.dma_mode and dma_configs_plot and j < len(dma_configs_plot):
                    dma_cfg = dma_configs_plot[j]
                    if _source in ('experimental_hysteresis', 'experimental_sin'):
                        # Reach steady state by repeating the measured strain N_burnin times,
                        # then take the last cycle — so z_pred is on the same time grid as the
                        # measured data (same phase) and A_pred / A_recon are directly comparable.
                        t_j = time_arr_list[j]
                        eps_j = strain_list[j]
                        N_j = len(t_j)
                        dt_j = float(t_j[1] - t_j[0])
                        _N_burnin = 5
                        t_rep = np.arange((_N_burnin + 1) * N_j) * dt_j
                        eps_rep = np.tile(eps_j, _N_burnin + 1)
                        stress_rep = rollout_candidate(deriv_fn, t_rep, eps_rep, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if stress_rep is not None:
                            stress_pred = stress_rep[-N_j:]
                            stress_pred_all.append(stress_pred)
                            z_pred = eps_j - (stress_pred - Einf_best * eps_j) / E1_best
                            z_pred_all.append(z_pred)
                        else:
                            # Fallback: hysteresis with idealized sinusoid
                            result = rollout_candidate_hysteresis(deriv_fn, dma_cfg, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                            if result is not None:
                                _, strain_last, stress_pred = result[0], result[1], result[2]
                                stress_pred_all.append(stress_pred)
                                z_pred = strain_last - (stress_pred - Einf_best * strain_last) / E1_best
                                z_pred_all.append(z_pred)
                            else:
                                stress_pred_all.append(np.full_like(eps_j, np.nan, dtype=float))
                                z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                                z_pred_all.append(_rollout_z(deriv_fn, t_j, eps_j, Einf_best, E1_best, integrator=cfg.plotting_integrator, z0=z0_j))
                    elif _source == 'synthetic_hysteresis':
                        # Synthetic hysteresis: direct rollout on actual data strain (triangle wave).
                        # Multi-cycle data starts from z0=0 (virgin); the transient is physical.
                        t_j = time_arr_list[j] if time_arr_list is not None else time_arr
                        pred = rollout_candidate(deriv_fn, t_j, strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if pred is not None:
                            stress_pred_all.append(pred)
                            z_pred = _rollout_z(deriv_fn, t_j, strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator)
                            z_pred_all.append(z_pred)
                        else:
                            stress_pred_all.append(np.full_like(strain_list[j], np.nan, dtype=float))
                            z_pred_all.append(_rollout_z(deriv_fn, t_j, strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator))
                    else:
                        # DMA mode: use rollout_candidate_dma and reconstruct from G', G''
                        result = rollout_candidate_dma(deriv_fn, dma_cfg, Einf_best, E1_best, integrator=cfg.plotting_integrator)
                        if result is not None:
                            time_eval, stress_recon, sigma_0, G_prime, G_double_prime = result
                            stress_pred = reconstruct_linear_stress(
                                time_arr_list[j], strain_list[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                            )
                            stress_pred_all.append(stress_pred)
                            z_pred = strain_list[j] - (stress_pred - Einf_best * strain_list[j]) / E1_best
                            z_pred_all.append(z_pred)
                        else:
                            stress_pred_all.append(np.full_like(strain_list[j], np.nan, dtype=float))
                            z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                            z_pred_all.append(_rollout_z(deriv_fn, time_arr_list[j], strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator, z0=z0_j))
                else:
                    z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                    pred = rollout_candidate(deriv_fn, time_arr_list[j], strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator, z0=z0_j)
                    if pred is None:
                        pred = np.full_like(strain_list[j], np.nan, dtype=float)
                    stress_pred_all.append(pred)
                    z_pred_all.append(_rollout_z(deriv_fn, time_arr_list[j], strain_list[j], Einf_best, E1_best, integrator=cfg.plotting_integrator, z0=z0_j))

            # Reconstruct z and A from measured data (per sample)
            z_recon_list = []
            A_recon_list = []
            for t_i, eps_i, sigma_i in zip(time_arr_list, strain_list, stress_meas_list):
                z_r, A_r, _ = reconstruct_internal_variables(
                    t_i, eps_i[None, :], sigma_i[None, :], Einf_best, E1_best, smooth_win=cfg.smooth_win
                )
                z_recon_list.append(z_r[0])
                A_recon_list.append(A_r[0])
            z_recon = z_recon_list
            A_recon = A_recon_list

            # Optional best-of-final-pop rollout for varlen
            stress_pred_all_pop = None
            z_pred_all_pop = None
            A_pred_all_pop = None
            # The whole best-of-final-pop rollout is OPTIONAL diagnostics for the
            # plots. It must never be able to abort a GP search that has already
            # completed: a failure here used to propagate out of the worker and
            # discard the trial together with its result.
            #
            # It also needs a wall-clock cap. cfg.fitness_timeout bounds each GP
            # fitness evaluation, but nothing bounded these rollouts, so a stiff
            # candidate that the search would have killed at the timeout could
            # spin here indefinitely (observed: 40+ min per trial with zero plots
            # produced, against <1 min in the reference run).
            _diag_budget = float(cfg.fitness_timeout) if cfg.fitness_timeout else 300.0
            _diag_prev_handler = None
            _diag_armed = False
            try:
                def _diag_timeout(signum, frame):
                    raise TimeoutError(
                        f"best-of-final-pop diagnostics exceeded {_diag_budget:.0f}s")
                try:
                    _diag_prev_handler = signal.signal(signal.SIGALRM, _diag_timeout)
                    signal.setitimer(signal.ITIMER_REAL, _diag_budget)
                    _diag_armed = True
                except (ValueError, AttributeError):
                    # Not in the main thread of this process: run uncapped.
                    _diag_armed = False
                if result_info.get('best_pop_final_expr') is not None and str(result_info.get('best_pop_final_expr')) != str(phi_expr):
                    phi_pop_final_expr = result_info.get('best_pop_final_expr')
                    try:
                        A_sym = sp.Symbol('A', real=True)
                        dphi_pop = sp.diff(phi_pop_final_expr, A_sym)
                        g_pop = sp.lambdify(A_sym, dphi_pop, modules=['numpy'])
                    except Exception:
                        g_pop = None
                    if g_pop is not None:
                        stress_pred_all_pop = []
                        z_pred_all_pop = []
                        for j in range(cfg.num_samples):
                            if cfg.dma_mode and dma_configs_plot and j < len(dma_configs_plot):
                                dma_cfg = dma_configs_plot[j]
                                if _source in ('experimental_hysteresis', 'experimental_sin'):
                                    t_j_pop = time_arr_list[j]
                                    eps_j_pop = strain_list[j]
                                    N_j_pop = len(eps_j_pop)
                                    dt_j_pop = float(t_j_pop[1] - t_j_pop[0])
                                    _N_burnin_pop = 5
                                    t_rep_pop = np.arange((_N_burnin_pop + 1) * N_j_pop) * dt_j_pop
                                    eps_rep_pop = np.tile(eps_j_pop, _N_burnin_pop + 1)
                                    stress_rep_pop = rollout_candidate(g_pop, t_rep_pop, eps_rep_pop, Einf_pop_final, E1_pop_final, integrator='rk4')
                                    if stress_rep_pop is not None:
                                        stress_pred = stress_rep_pop[-N_j_pop:]
                                        stress_pred_all_pop.append(stress_pred)
                                        z_pred = eps_j_pop - (stress_pred - Einf_pop_final * eps_j_pop) / E1_pop_final
                                        z_pred_all_pop.append(z_pred)
                                    else:
                                        result = rollout_candidate_hysteresis(g_pop, dma_cfg, Einf_pop_final, E1_pop_final, integrator='rk4')
                                        if result is not None:
                                            _, strain_last, stress_pred = result[0], result[1], result[2]
                                            stress_pred_all_pop.append(stress_pred)
                                            z_pred = strain_last - (stress_pred - Einf_pop_final * strain_last) / E1_pop_final
                                            z_pred_all_pop.append(z_pred)
                                        else:
                                            stress_pred_all_pop.append(np.full_like(eps_j_pop, np.nan, dtype=float))
                                            z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                                            z_pred_all_pop.append(_rollout_z(g_pop, t_j_pop, eps_j_pop, Einf_pop_final, E1_pop_final, integrator='rk4', z0=z0_j))
                                else:
                                    # DMA mode: use rollout_candidate_dma and reconstruct from G', G''
                                    result = rollout_candidate_dma(g_pop, dma_cfg, Einf_pop_final, E1_pop_final, integrator='rk4')
                                    if result is not None:
                                        time_eval, stress_recon, sigma_0, G_prime, G_double_prime = result
                                        stress_pred = reconstruct_linear_stress(
                                            time_arr_list[j], strain_list[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                                        )
                                        stress_pred_all_pop.append(stress_pred)
                                    else:
                                        stress_pred_all_pop.append(np.full_like(strain_list[j], np.nan, dtype=float))
                                
                                    if result is not None:
                                        time_eval, _, _, _, _ = result
                                        time_eval = np.asarray(time_eval, dtype=np.float64)
                                        time_arr_j_float = np.asarray(time_arr_list[j], dtype=np.float64)
                                        if time_eval.size > 0 and time_arr_j_float.size > 0:
                                            # Sample the strain ON time_eval by interpolation.
                                            # The previous np.isin() mask required bit-exact
                                            # float equality between two independently built
                                            # grids (the dataset grid at ppc_euler and the DMA
                                            # rollout grid at ppc_rk4), so it silently returned
                                            # fewer points than time_eval and _rollout_z then
                                            # indexed past the end of strain_eval.
                                            strain_eval = np.interp(
                                                time_eval, time_arr_j_float,
                                                np.asarray(strain_list[j], dtype=np.float64),
                                            )
                                            z_eval = _rollout_z(g_pop, time_eval, strain_eval, Einf_pop_final, E1_pop_final, integrator='rk4')
                                            z_eval = np.asarray(z_eval, dtype=np.float64)
                                            z_pred = np.interp(time_arr_j_float, time_eval, z_eval, left=z_eval[0] if len(z_eval) > 0 else 0.0, right=z_eval[-1] if len(z_eval) > 0 else 0.0)
                                            z_pred_all_pop.append(z_pred)
                                        else:
                                            z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                                            z_pred_all_pop.append(_rollout_z(g_pop, time_arr_list[j], strain_list[j], Einf_pop_final, E1_pop_final, integrator='rk4', z0=z0_j))
                                    else:
                                        z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                                        z_pred_all_pop.append(_rollout_z(g_pop, time_arr_list[j], strain_list[j], Einf_pop_final, E1_pop_final, integrator='rk4', z0=z0_j))
                            else:
                                z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                                pred_pop = rollout_candidate(g_pop, time_arr_list[j], strain_list[j], Einf_pop_final, E1_pop_final, integrator=cfg.plotting_integrator, z0=z0_j)
                                if pred_pop is None:
                                    pred_pop = np.full_like(strain_list[j], np.nan, dtype=float)
                                stress_pred_all_pop.append(pred_pop)
                                z_pred_all_pop.append(_rollout_z(g_pop, time_arr_list[j], strain_list[j], Einf_pop_final, E1_pop_final, integrator='rk4', z0=z0_j))
                        A_pred_all_pop = [E1_pop_final * (strain_list[j] - z_pred_all_pop[j]) for j in range(cfg.num_samples)]
            except (Exception, TimeoutError) as _diag_exc:
                print(f"[PLOTTING] best-of-final-pop diagnostics skipped: "
                      f"{type(_diag_exc).__name__}: {_diag_exc}", flush=True)
                stress_pred_all_pop = None
                z_pred_all_pop = None
                A_pred_all_pop = None
            finally:
                if _diag_armed:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    if _diag_prev_handler is not None:
                        signal.signal(signal.SIGALRM, _diag_prev_handler)

        # Get true potential function if available from dataset metadata
        # Skip for experimental/unknown potentials (they are what we're trying to discover!)
        phi_true_fn = None
        if dataset_meta and 'phi_kind' in dataset_meta:
            phi_kind = dataset_meta['phi_kind']
            # Don't try to get true potential for unknown/experimental data
            if phi_kind.lower() not in ('unknown', 'experimental', 'experimental_dma'):
                phi_params = dataset_meta.get('phi_params', {})
                try:
                    phi_true_fn, _ = get_phi_star(phi_kind, phi_params)
                except Exception:
                    pass

        # Extract amps and freqs from metadata for plot titles/filenames
        amps_plot = None
        freqs_plot = None
        if dataset_meta and 'sinusoid' in dataset_meta:
            sin_meta = dataset_meta['sinusoid']
            freqs_plot = sin_meta.get('freqs_hz', None)
            amps_plot = sin_meta.get('amps', None)

        print(f"[PLOTTING] All rollouts complete. Saving plots to {cfg.plots_dir}...", flush=True)
        save_result_plots(
            out_dir=Path(cfg.plots_dir),
            time_arr=time_arr if time_arr_list is None else time_arr_list,
            strain=strain if time_arr_list is None else strain_list,
            stress_meas=stress_meas if time_arr_list is None else stress_meas_list,
            stress_pred=stress_pred_all,
            z_recon=z_recon,
            z_pred=z_pred_all,
            A_recon=A_recon,
            phi_expr=phi_expr,
            E1=E1_best,
            phi_true_fn=phi_true_fn,
            sample_indices=list(range(min(5, cfg.num_samples))),
            title_prefix=dataset_meta.get('phi_kind', '') if dataset_meta else '',
            phi_pop_final_expr=result_info.get('best_pop_final_expr'),
            # Disable "final pop best" overlay in the comparison plots:
            # it adds clutter without diagnostic value (under-converged best
            # of the last gen, often differs from best_overall only in tuned
            # constants, not in expression). To re-enable for debugging,
            # pass the *_all_pop arrays here instead of None.
            stress_pred_pop=None,
            z_pred_pop=None,
            A_pred_pop=None,
            amps=amps_plot,
            freqs=freqs_plot,
            samples_list=_samples_list_meta,
        )
        print(f"[PLOTTING] Plots saved successfully.", flush=True)

    return results


def _rollout_z(
    deriv_fn,
    time_arr: np.ndarray,
    strain_j: np.ndarray,
    E_inf: float,
    E1: float,
    integrator: str = 'euler',
    z0: float = 0.0,
) -> np.ndarray:
    """
    Compute internal variable z trajectory via numerical integration.

    Simulates ż = dφ*/dA(A) where A = E1*(ε - z) for a single sample.
    Used for generating z predictions for comparison plots.

    Args:
        deriv_fn: Callable returning dφ*/dA given A.
        time_arr: (N,) time array.
        strain_j: (N,) strain trajectory for one sample.
        E_inf: Equilibrium modulus (not used in z evolution, kept for API consistency).
        E1: Branch modulus.
        integrator: 'euler' (fast) or 'rk4' (accurate, for plotting).
        z0: Initial value of z (aligns with data when protocol has pre-step phase).

    Returns:
        (N,) array of predicted internal variable z(t).
    """
    # Integrate over the SHORTER of the two arrays, but always return one value
    # per entry of time_arr, since callers feed the result straight into
    # np.interp(time_arr, ..., z) which requires matching lengths. Callers are
    # expected to pass a strain already sampled on time_arr; a mismatch used to
    # raise IndexError from inside the plotting stage, destroying an
    # already-completed GP search.
    N_out = len(time_arr)
    N = min(N_out, len(strain_j))
    dt = time_arr[1] - time_arr[0] if N > 1 else 1e-3
    z = np.zeros(N_out)
    z_val = float(z0)
    use_rk4 = integrator.lower() == 'rk4'

    def _z_dot(zv: float, k_idx: int) -> float:
        eps_k = strain_j[min(k_idx, N - 1)]
        A_k = E1 * (eps_k - zv)
        try:
            raw = deriv_fn(A_k)
            if isinstance(raw, np.ndarray):
                raw = raw.flat[0]
            zd = float(np.real(raw))
            if not np.isfinite(zd):
                return 0.0
            return zd
        except Exception:
            return 0.0
    
    for k in range(N):
        z[k] = z_val
        if k < N - 1:
            if use_rk4:
                k1 = _z_dot(z_val, k)
                k2 = _z_dot(z_val + 0.5 * dt * k1, min(k + 1, N - 1))
                k3 = _z_dot(z_val + 0.5 * dt * k2, min(k + 1, N - 1))
                k4 = _z_dot(z_val + dt * k3, min(k + 1, N - 1))
                z_dot = (k1 + 2*k2 + 2*k3 + k4) / 6.0
            else:
                z_dot = _z_dot(z_val, k)
            z_val = z_val + dt * z_dot
    # Hold the last integrated value over any tail time_arr entries that had no
    # corresponding strain sample (only reachable on a caller-side mismatch).
    if N < N_out:
        z[N:] = z_val
    return z


