import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple, Any, Dict, List

# Repository root, so that "import gears" works when run as paper/figures/replot_from_results.py
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parents[1]
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _paths  # noqa: E402

import numpy as np
import sympy as sp

from gears.train.sr_baseline import BaselineConfig
from gears.preprocess.reconstruct import reconstruct_internal_variables
from gears.simulate.rollout import rollout_candidate, rollout_candidate_dma, DMAConfig, effective_ppc_for_plot
from gears.data.dma_analysis import reconstruct_linear_stress
from gears.utils.plotting import save_result_plots
from gears.data.generators import get_phi_star


def _load_dataset_from_npz(dataset_path: Path) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Load dataset and metadata from an NPZ file, mirroring the logic in run_gplearn_baseline.

    Returns:
        data_dict: dict with keys like 'time', 'strain', 'stress_meas', 'mask', or
                   varlen equivalents 'time_list', 'strain_list', 'stress_meas_list'.
        meta:      metadata dict (may be None).
    """
    npz = np.load(dataset_path, allow_pickle=True)
    data: Dict[str, Any] = {}

    # Varlen format: time_list present and non-empty
    arr_time_list = npz['time_list'] if 'time_list' in npz.files else None
    if arr_time_list is not None and arr_time_list.size > 0:
        if arr_time_list.shape != () or arr_time_list.item() is not None:
            data['time_list'] = list(arr_time_list)
            data['strain_list'] = list(npz['strain_list'])
            if 'stress_meas_list' in npz.files:
                data['stress_meas_list'] = list(npz['stress_meas_list'])
            elif 'stress_true_list' in npz.files:
                data['stress_meas_list'] = list(npz['stress_true_list'])
    else:
        # Common-grid format
        data['time'] = npz['time']
        data['strain'] = npz['strain']
        if 'stress_meas' in npz.files:
            data['stress_meas'] = npz['stress_meas']
        else:
            data['stress_meas'] = npz['stress_true']
        if 'mask' in npz.files:
            data['mask'] = npz['mask']

    # Metadata
    meta = None
    if 'meta' in npz.files:
        try:
            meta_raw = npz['meta'].item() if hasattr(npz['meta'], 'item') else npz['meta'].tolist()
            meta = json.loads(meta_raw) if isinstance(meta_raw, (str, bytes)) else meta_raw
        except Exception:
            meta = None

    return data, meta


def _reconstruct_internal_vars_for_plotting(
    cfg: BaselineConfig,
    data: Dict[str, Any],
) -> Tuple[Any, Any, Any, Any]:
    """
    Reconstruct z and A from data for plotting, mirroring run_gplearn_baseline.

    Returns:
        time_arr_or_list, strain_or_list, stress_meas_or_list, (z_recon, A_recon)
    """
    if 'time_list' in data:
        # Varlen case
        time_list = data['time_list']
        strain_list = data['strain_list']
        stress_list = data['stress_meas_list']

        z_recon_list: List[np.ndarray] = []
        A_recon_list: List[np.ndarray] = []
        for t_i, eps_i, sig_i in zip(time_list, strain_list, stress_list):
            z_i, A_i, _ = reconstruct_internal_variables(
                t_i, np.asarray(eps_i)[None, :], np.asarray(sig_i)[None, :],
                cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win
            )
            z_recon_list.append(z_i[0])
            A_recon_list.append(A_i[0])

        return time_list, strain_list, stress_list, (z_recon_list, A_recon_list)

    # Common-grid
    time_arr = data['time']
    strain = data['strain']
    stress_meas = data['stress_meas']

    z_recon, A_recon, _ = reconstruct_internal_variables(
        time_arr, strain, stress_meas, cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win
    )
    return time_arr, strain, stress_meas, (z_recon, A_recon)


def _sympify_phi_from_expression_str(expr_str: str) -> sp.Expr:
    """
    Take a string like 'phi_star(A) = ...' and return a SymPy expression for φ*(A).
    """
    if not (expr_str and expr_str.strip()):
        raise ValueError("Expression string is empty; cannot parse φ*(A).")
    if '=' in expr_str:
        rhs = expr_str.split('=', 1)[1].strip()
    else:
        rhs = expr_str.strip()
    if not rhs:
        raise ValueError("Expression string has no right-hand side (e.g. 'phi_star(A) = ' with nothing after '=').")

    A_sym = sp.Symbol('A', real=True)
    # Provide common function symbols used in grammar
    local_dict = {
        'A': A_sym,
        'Abs': sp.Abs,
        'exp': sp.exp,
        'log': sp.log,
        'sqrt': sp.sqrt,
        'sinh': sp.sinh,
        'cosh': sp.cosh,
        'tanh': sp.tanh,
        'sign': sp.sign,
        'sin': sp.sin,
        'cos': sp.cos,
        'atan': sp.atan,
        'asinh': sp.asinh,
        'acosh': sp.acosh,
        'Piecewise': sp.Piecewise,
        'Max': sp.Max,
        'Min': sp.Min,
    }
    return sp.sympify(rhs, locals=local_dict)


def _build_dma_configs_for_plotting(cfg: BaselineConfig, dataset_meta: Optional[Dict[str, Any]]):
    """
    Build DMAConfig objects for plotting, following the logic in run_gplearn_baseline.
    """
    if not cfg.dma_mode or not dataset_meta:
        return None

    sin_meta = dataset_meta.get('sinusoid', {})
    freqs_hz = sin_meta.get('freqs_hz', [])
    amps = sin_meta.get('amps', [])
    offset = sin_meta.get('offset', 0.0)
    dma_processing = dataset_meta.get('dma_processing', {})
    G_prime_list = dma_processing.get('G_prime', [])
    G_double_prime_list = dma_processing.get('G_double_prime', [])
    sigma_0_list = dma_processing.get('sigma_0', [])
    has_precomputed = len(G_prime_list) > 0 and len(G_double_prime_list) > 0

    if not (freqs_hz and amps):
        return None

    dma_configs_plot = []
    for j in range(cfg.num_samples):
        if len(freqs_hz) == 1:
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

        integ = (getattr(cfg, "plotting_integrator", None) or "rk4").lower()
        ppc_plot = cfg.dma_ppc_euler if integ == "euler" else cfg.dma_ppc_rk4
        ppc_plot = effective_ppc_for_plot(
            ppc_plot,
            float(freq_j),
            cfg.E1,
            getattr(cfg, "eta_true", 1.0),
            integrator=integ,
            dt_max_tau_divisor_euler=getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0),
            dt_max_tau_divisor_rk4=getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0),
        )
        dma_cfg = DMAConfig(
            freq_hz=float(freq_j),
            amplitude=float(amp_j),
            offset=float(offset),
            use_last_cycles=cfg.dma_use_last_cycles,
            burn_in_cycles=cfg.dma_burn_in_cycles,
            ppc=ppc_plot,
            adaptive=True,
            adaptive_min_cycles=cfg.dma_adaptive_min_cycles,
            adaptive_max_cycles=cfg.dma_adaptive_max_cycles,
            adaptive_tol=cfg.dma_adaptive_tol,
            G_prime_target=G_prime_target,
            G_double_prime_target=G_double_prime_target,
            sigma_0_target=sigma_0_target,
        )
        dma_configs_plot.append(dma_cfg)

    return dma_configs_plot


def _freqs_per_sample(cfg: BaselineConfig, dataset_meta: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    """Return list of frequency (Hz) per sample, length num_samples, or None if unknown."""
    if not dataset_meta:
        return None
    S = cfg.num_samples
    dma = dataset_meta.get("dma_processing") or {}
    if dma and "freqs_hz" in dma:
        f = dma["freqs_hz"]
        if len(f) >= S:
            return [float(f[j]) for j in range(S)]
        if len(f) == 1:
            return [float(f[0])] * S
        n_f = len(f)
        return [float(f[j % n_f]) for j in range(S)]
    sin_meta = dataset_meta.get("sinusoid") or {}
    freqs_hz = sin_meta.get("freqs_hz") or []
    amps = sin_meta.get("amps") or []
    if not freqs_hz:
        return None
    n_freqs = len(freqs_hz)
    return [float(freqs_hz[j % n_freqs]) for j in range(S)]


def _resample_to_ppc(
    t: np.ndarray,
    strain: np.ndarray,
    stress: np.ndarray,
    freq_hz: float,
    ppc: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample one sample to ppc points per cycle. Returns (t_new, strain_new, stress_new)."""
    t = np.asarray(t, dtype=float)
    strain = np.asarray(strain, dtype=float)
    stress = np.asarray(stress, dtype=float)
    duration = t[-1] - t[0]
    n_cycles = duration * freq_hz
    n_new = max(2, int(round(n_cycles * ppc)))
    t_new = np.linspace(t[0], t[-1], n_new, endpoint=True)
    strain_new = np.interp(t_new, t, strain)
    stress_new = np.interp(t_new, t, stress)
    return t_new, strain_new, stress_new


def _resample_all_to_plot_ppc(
    cfg: BaselineConfig,
    time_arr_or_list: Any,
    strain_or_list: Any,
    stress_meas_or_list: Any,
    z_recon: Any,
    A_recon: Any,
    freqs_per_sample: List[float],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Resample all samples to plot ppc (256 euler / 128 rk4, with dt cap per sample). Returns (time_list, strain_list, stress_list, z_recon_list, A_recon_list).
    """
    integ = (getattr(cfg, "plotting_integrator", None) or "rk4").lower()
    ppc_base = cfg.dma_ppc_euler if integ == "euler" else cfg.dma_ppc_rk4
    eta = getattr(cfg, "eta_true", 1.0)
    num_samples = cfg.num_samples

    if isinstance(time_arr_or_list, list):
        time_in = time_arr_or_list
        strain_in = strain_or_list
        stress_in = stress_meas_or_list
        z_in = z_recon if isinstance(z_recon, (list, tuple)) else [z_recon[j] for j in range(num_samples)]
        A_in = A_recon if isinstance(A_recon, (list, tuple)) else [A_recon[j] for j in range(num_samples)]
    else:
        time_arr = np.asarray(time_arr_or_list, dtype=float)
        strain = np.asarray(strain_or_list, dtype=float)
        stress_meas = np.asarray(stress_meas_or_list, dtype=float)
        z_arr = np.asarray(z_recon, dtype=float)
        A_arr = np.asarray(A_recon, dtype=float)
        time_in = [time_arr] * num_samples if time_arr.ndim == 1 else [time_arr[j] for j in range(num_samples)]
        strain_in = [strain[j] for j in range(num_samples)]
        stress_in = [stress_meas[j] for j in range(num_samples)]
        z_in = [z_arr[j] for j in range(num_samples)]
        A_in = [A_arr[j] for j in range(num_samples)]

    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_list: List[np.ndarray] = []
    z_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []

    for j in range(num_samples):
        t_j = np.asarray(time_in[j], dtype=float)
        eps_j = np.asarray(strain_in[j], dtype=float)
        sig_j = np.asarray(stress_in[j], dtype=float)
        f_j = float(freqs_per_sample[j])
        ppc_j = effective_ppc_for_plot(
            ppc_base,
            f_j,
            cfg.E1,
            eta,
            integrator=integ,
            dt_max_tau_divisor_euler=getattr(cfg, "dma_dt_max_tau_divisor_euler", 8.0),
            dt_max_tau_divisor_rk4=getattr(cfg, "dma_dt_max_tau_divisor_rk4", 4.0),
        )
        t_new, eps_new, sig_new = _resample_to_ppc(t_j, eps_j, sig_j, f_j, ppc_j)
        time_list.append(t_new)
        strain_list.append(eps_new)
        stress_list.append(sig_new)
        z_j, A_j, _ = reconstruct_internal_variables(
            t_new, eps_new[None, :], sig_new[None, :],
            cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win,
        )
        z_list.append(z_j[0])
        A_list.append(A_j[0])

    return time_list, strain_list, stress_list, z_list, A_list


def _slice_to_stationary_cycles(
    time_arr_or_list: Any,
    strain_or_list: Any,
    stress_meas_or_list: Any,
    z_recon: Any,
    A_recon: Any,
    freqs_per_sample: List[float],
    use_last_cycles: int,
    num_samples: int,
    stress_pred_list: Optional[List[np.ndarray]] = None,
    z_pred_list: Optional[List[np.ndarray]] = None,
):
    """
    Slice time, strain, stress_meas, z_recon, A_recon to the last use_last_cycles
    per sample (same window used for G', G''). Returns (time_list, strain_list,
    stress_meas_list, z_recon_list, A_recon_list) always in list form.
    If stress_pred_list and z_pred_list are provided, slice them with the same
    mask and return (..., stress_pred_sliced, z_pred_sliced) so the prediction
    is also in the stationary window (no cold-start transient).
    """
    if use_last_cycles <= 0:
        raise ValueError("use_last_cycles must be positive.")

    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_meas_list: List[np.ndarray] = []
    z_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []
    stress_pred_out: Optional[List[np.ndarray]] = [] if stress_pred_list is not None else None
    z_pred_out: Optional[List[np.ndarray]] = [] if z_pred_list is not None else None

    if isinstance(time_arr_or_list, list):
        time_in = time_arr_or_list
        strain_in = strain_or_list
        stress_in = stress_meas_or_list
        z_in = z_recon if isinstance(z_recon, (list, tuple)) else [z_recon[j] for j in range(num_samples)]
        A_in = A_recon if isinstance(A_recon, (list, tuple)) else [A_recon[j] for j in range(num_samples)]
        for j in range(num_samples):
            t_j = np.asarray(time_in[j], dtype=float)
            period_j = 1.0 / freqs_per_sample[j]
            t_end = t_j[-1]
            t_start = t_end - use_last_cycles * period_j
            mask = t_j >= t_start
            t_sliced = t_j[mask]
            # Rebase time to 0 so the plot shows "time within stationary window" (0 to use_last_cycles*period)
            time_list.append(t_sliced - t_sliced[0])
            strain_list.append(np.asarray(strain_in[j], dtype=float)[mask])
            stress_meas_list.append(np.asarray(stress_in[j], dtype=float)[mask])
            z_list.append(np.asarray(z_in[j], dtype=float)[mask])
            A_list.append(np.asarray(A_in[j], dtype=float)[mask])
            if stress_pred_out is not None and z_pred_out is not None:
                stress_pred_out.append(np.asarray(stress_pred_list[j], dtype=float)[mask])
                z_pred_out.append(np.asarray(z_pred_list[j], dtype=float)[mask])
    else:
        time_arr = np.asarray(time_arr_or_list, dtype=float)
        strain = np.asarray(strain_or_list, dtype=float)
        stress_meas = np.asarray(stress_meas_or_list, dtype=float)
        z_arr = np.asarray(z_recon, dtype=float)
        A_arr = np.asarray(A_recon, dtype=float)
        sp = stress_pred_list  # list or 2D array
        zp = z_pred_list
        for j in range(num_samples):
            period_j = 1.0 / freqs_per_sample[j]
            t_end = time_arr[-1]
            t_start = t_end - use_last_cycles * period_j
            mask = time_arr >= t_start
            t_sliced = time_arr[mask]
            time_list.append(t_sliced - t_sliced[0])
            strain_list.append(strain[j][mask])
            stress_meas_list.append(stress_meas[j][mask])
            z_list.append(z_arr[j][mask])
            A_list.append(A_arr[j][mask])
            if stress_pred_out is not None and z_pred_out is not None:
                stress_pred_out.append(np.asarray(sp[j], dtype=float)[mask])
                z_pred_out.append(np.asarray(zp[j], dtype=float)[mask])

    if stress_pred_out is not None and z_pred_out is not None:
        return time_list, strain_list, stress_meas_list, z_list, A_list, stress_pred_out, z_pred_out
    return time_list, strain_list, stress_meas_list, z_list, A_list


def replot_from_results(
    results_path: Path,
    out_dir: Optional[Path] = None,
    full_time_debug: bool = False,
    true_rollout_debug: bool = False,
    plot_integrator: Optional[str] = None,
    stationary_raw: bool = False,
    export_data: Optional[Path] = None,
) -> None:
    """
    Regenerate comparison plots from an existing results JSON, without rerunning GP search.
    """
    with results_path.open("r") as f:
        results = json.load(f)

    # Prefer train_config (full BaselineConfig fields); fall back to config + results.results.config
    cfg_dict = results.get("train_config") or results.get("config", {})
    full_cfg = (results.get("results") or {}).get("config", {})
    if full_cfg:
        cfg_dict = {**cfg_dict, **full_cfg}
    # Ensure dataset_path is set (often at top level)
    if results.get("dataset_path") and not cfg_dict.get("dataset_path"):
        cfg_dict["dataset_path"] = results["dataset_path"]
    # Only pass keys that BaselineConfig accepts (JSON may have meas_noise, S, dma from sweep)
    valid_keys = set(getattr(BaselineConfig, "__dataclass_fields__", {}).keys())
    cfg_dict = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    cfg = BaselineConfig(**cfg_dict)
    # Override E_inf / E1 with tuned values stored in results (if present and valid)
    _res_sub = results.get("results") or {}
    _einf_tuned = _res_sub.get("Einf_best") or results.get("Einf_best")
    _e1_tuned   = _res_sub.get("E1_best")   or results.get("E1_best")
    if _einf_tuned is not None:
        try:
            _v = float(_einf_tuned)
            if _v > 0 and np.isfinite(_v):
                cfg.E_inf = _v
        except Exception:
            pass
    if _e1_tuned is not None:
        try:
            _v = float(_e1_tuned)
            if _v > 0 and np.isfinite(_v):
                cfg.E1 = _v
        except Exception:
            pass
    # Allow overriding the plotting integrator (e.g. force 'rk4' instead of 'euler')
    if plot_integrator is not None:
        cfg.plotting_integrator = plot_integrator
    dataset_meta = results.get("dataset_meta", None)

    dataset_path_str = cfg.dataset_path or results.get("dataset_path")
    if not dataset_path_str:
        raise ValueError("Results JSON does not contain 'dataset_path' (in config or top-level).")

    dataset_path = _paths.dataset(dataset_path_str)

    # In DMA mode dataset_path usually points to the *_dma.npz file.
    # For full_time_debug the raw dataset (not _dma) is wanted instead.
    raw_path = dataset_path
    if "_dma.npz" in dataset_path.name:
        raw_path = dataset_path.with_name(dataset_path.stem.replace("_dma", "") + ".npz")

    load_path = raw_path if full_time_debug else dataset_path
    if not load_path.exists():
        raise FileNotFoundError(f"Dataset path from config does not exist: {load_path}")

    data, meta_from_npz = _load_dataset_from_npz(load_path)
    # Prefer metadata from results JSON, fall back to NPZ meta if missing
    if dataset_meta is None:
        dataset_meta = meta_from_npz

    # Reconstruct internal variables for plotting (always from dataset, i.e. experimental)
    time_arr_or_list, strain_or_list, stress_meas_or_list, (z_recon, A_recon) = _reconstruct_internal_vars_for_plotting(
        cfg, data
    )

    # When stationary_raw: validate and defer slice until after rollout so the prediction is also stationary (no cold-start transient).
    slice_after_rollout = False
    if full_time_debug and stationary_raw:
        freqs_per_sample_raw = _freqs_per_sample(cfg, dataset_meta)
        if freqs_per_sample_raw is None:
            raise ValueError(
                "stationary_raw requires per-sample frequencies in dataset_meta "
                "(dma_processing.freqs_hz or sinusoid.freqs_hz)."
            )
        slice_after_rollout = True

    # Build discovered potential φ*(A) from string in results (top-level or results.expression)
    expr_str = results.get("expression") or (results.get("results") or {}).get("expression") or ""
    if not expr_str:
        top5 = results.get("results", {}).get("top5_expressions") or results.get("top5_expressions") or []
        if top5 and isinstance(top5[0], dict) and top5[0].get("expression"):
            expr_str = top5[0]["expression"]
        elif top5 and isinstance(top5[0], str):
            expr_str = top5[0]
    if not expr_str:
        raise ValueError(
            "Results JSON has no 'expression' (nor in results.expression or top5_expressions). "
            "Cannot regenerate plots without the discovered potential."
        )
    phi_expr = _sympify_phi_from_expression_str(expr_str)
    A_sym = sp.Symbol('A', real=True)
    dphi = sp.diff(phi_expr, A_sym)
    deriv_fn = sp.lambdify(A_sym, dphi, modules=["numpy"])

    # Prepare DMA configs for plotting if needed (skipped in full_time_debug)
    dma_configs_plot = None if full_time_debug else _build_dma_configs_for_plotting(cfg, dataset_meta)

    # Resample to plot ppc (256 euler / 128 rk4) when using direct rollout path (full-time, true-rollout, or non-DMA)
    use_direct_rollout = full_time_debug or true_rollout_debug or not cfg.dma_mode or (dma_configs_plot is None)
    if use_direct_rollout:
        freqs_plot_resample = _freqs_per_sample(cfg, dataset_meta)
        if freqs_plot_resample is not None:
            time_arr_or_list, strain_or_list, stress_meas_or_list, z_recon, A_recon = _resample_all_to_plot_ppc(
                cfg, time_arr_or_list, strain_or_list, stress_meas_or_list, z_recon, A_recon, freqs_plot_resample
            )

    # Generate predictions for plotting
    if isinstance(time_arr_or_list, list):
        # Varlen case
        time_list = time_arr_or_list
        strain_list = strain_or_list
        stress_meas_list = stress_meas_or_list
        stress_pred_all = []
        z_pred_all = []

        if cfg.dma_mode and dma_configs_plot and not (full_time_debug or true_rollout_debug):
            for j in range(cfg.num_samples):
                dma_cfg = dma_configs_plot[j]
                result = rollout_candidate_dma(deriv_fn, dma_cfg, cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator)
                if result is not None:
                    _, stress_recon, sigma_0, G_prime, G_double_prime = result
                    stress_pred = reconstruct_linear_stress(
                        time_list[j], strain_list[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                    )
                    stress_pred_all.append(stress_pred)
                    z_pred = strain_list[j] - (stress_pred - cfg.E_inf * strain_list[j]) / cfg.E1
                    z_pred_all.append(z_pred)
                else:
                    stress_pred_all.append(np.full_like(strain_list[j], np.nan, dtype=float))
                    z_pred_all.append(
                        np.full_like(strain_list[j], np.nan, dtype=float)
                    )
        else:
            # Standard (non-DMA) rollout on per-sample grids.
            # For experimental_sin/hysteresis data, the single measured cycle may
            # not converge from z0=0 — tile it N_burnin times to reach steady state,
            # then keep only the last cycle so z_pred is on the same time grid as
            # the measured data (same phase → A_pred and A_recon are comparable).
            _source_replot = (dataset_meta or {}).get('source', '')
            _use_tiled_burnin = _source_replot in ('experimental_sin', 'experimental_hysteresis')
            _N_burnin_replot = 5
            for j in range(cfg.num_samples):
                t_j = np.asarray(time_list[j], dtype=float)
                eps_j = np.asarray(strain_list[j], dtype=float)
                pred = None
                if _use_tiled_burnin:
                    N_j = len(t_j)
                    dt_j = float(t_j[1] - t_j[0])
                    t_rep = np.arange((_N_burnin_replot + 1) * N_j) * dt_j
                    eps_rep = np.tile(eps_j, _N_burnin_replot + 1)
                    stress_rep = rollout_candidate(deriv_fn, t_rep, eps_rep, cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator)
                    if stress_rep is not None:
                        pred = stress_rep[-N_j:]
                if pred is None:
                    pred = rollout_candidate(deriv_fn, t_j, eps_j, cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator)
                if pred is None:
                    pred = np.full_like(eps_j, np.nan, dtype=float)
                stress_pred_all.append(pred)
                # z from stress_pred: σ = E_inf*ε + E1*(ε - z)
                z_pred = eps_j - (pred - cfg.E_inf * eps_j) / cfg.E1
                z_pred_all.append(z_pred)

        # With stationary_raw: slice to last N cycles *after* rollout so the prediction is also stationary (no cold-start transient).
        if slice_after_rollout:
            freqs_ps = _freqs_per_sample(cfg, dataset_meta)
            n_before = len(time_list[0])
            out = _slice_to_stationary_cycles(
                time_list, strain_list, stress_meas_list, z_recon, A_recon,
                freqs_ps, cfg.dma_use_last_cycles, cfg.num_samples,
                stress_pred_list=stress_pred_all, z_pred_list=z_pred_all,
            )
            time_list, strain_list, stress_meas_list, z_recon, A_recon, stress_pred_all, z_pred_all = out
            n_after = len(time_list[0])
            if n_before > 0 and n_after >= 0.95 * n_before:
                print(
                    "Warning: stationary_raw: sliced window is ~100%% of the series (sample has only ~%d cycles total). "
                    "The plot may still show a transient at the start; use a benchmark with more cycles per sample "
                    "if you want a clearly stationary window."
                    % (cfg.dma_use_last_cycles,),
                    file=sys.stderr,
                )

        time_arr = time_list
        strain = strain_list
        stress_meas = stress_meas_list
        z_pred = z_pred_all
    else:
        # Common-grid case
        time_arr = time_arr_or_list
        strain = strain_or_list
        stress_meas = stress_meas_or_list

        S = cfg.num_samples
        stress_pred_all = np.zeros_like(stress_meas)
        z_pred_all = np.zeros_like(strain)

        if cfg.dma_mode and dma_configs_plot and not (full_time_debug or true_rollout_debug):
            for j in range(S):
                dma_cfg = dma_configs_plot[j]
                result = rollout_candidate_dma(deriv_fn, dma_cfg, cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator)
                if result is not None:
                    _, stress_recon, sigma_0, G_prime, G_double_prime = result
                    stress_pred = reconstruct_linear_stress(
                        time_arr, strain[j], sigma_0, G_prime, G_double_prime, dma_cfg.freq_hz
                    )
                    stress_pred_all[j] = stress_pred
                    z_pred_all[j] = strain[j] - (stress_pred - cfg.E_inf * strain[j]) / cfg.E1
                else:
                    stress_pred_all[j] = np.nan
                    z_pred_all[j] = np.nan
        else:
            for j in range(S):
                pred = rollout_candidate(
                    deriv_fn, time_arr, strain[j], cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator
                )
                if pred is not None:
                    stress_pred_all[j] = pred
                z_pred_all[j] = strain[j] - (stress_pred_all[j] - cfg.E_inf * strain[j]) / cfg.E1

        # With stationary_raw: slice to last N cycles after rollout so the prediction is also stationary.
        if slice_after_rollout:
            freqs_ps = _freqs_per_sample(cfg, dataset_meta)
            n_before = time_arr.shape[0]
            out = _slice_to_stationary_cycles(
                time_arr, strain, stress_meas, z_recon, A_recon,
                freqs_ps, cfg.dma_use_last_cycles, S,
                stress_pred_list=stress_pred_all, z_pred_list=z_pred_all,
            )
            time_list, strain_list, stress_meas_list, z_list, A_list, stress_pred_sliced, z_pred_sliced = out
            n_after = len(time_list[0])
            if n_before > 0 and n_after >= 0.95 * n_before:
                print(
                    "Warning: stationary_raw: sliced window is ~100%% of the series (sample has only ~%d cycles total). "
                    "The plot may still show a transient at the start; use a benchmark with more cycles per sample "
                    "if you want a clearly stationary window."
                    % (cfg.dma_use_last_cycles,),
                    file=sys.stderr,
                )
            time_arr = time_list
            strain = strain_list
            stress_meas = stress_meas_list
            z_recon = z_list
            A_recon = A_list
            stress_pred_all = stress_pred_sliced
            z_pred_all = z_pred_sliced

        z_pred = z_pred_all

    # ── Export computed data (one .npz per sample) ─────────────────────
    if export_data is not None:
        export_dir = Path(export_data)
        export_dir.mkdir(parents=True, exist_ok=True)

        # Resolve per-sample (amp, freq) from metadata.
        # Priority: explicit samples_list (used by the bingham/asymmetric benchmarks
        # where amps×freqs is NOT a Cartesian product) > Cartesian product fallback
        # > unknown (None).
        _freqs_exp = None
        _amps_exp = None
        _samples_list_exp = None
        if dataset_meta and "sinusoid" in dataset_meta:
            _freqs_exp = dataset_meta["sinusoid"].get("freqs_hz")
            _amps_exp = dataset_meta["sinusoid"].get("amps")
            _samples_list_exp = dataset_meta["sinusoid"].get("samples_list")

        S_exp = len(time_arr) if isinstance(time_arr, list) else (time_arr.shape[0] if time_arr.ndim > 1 else cfg.num_samples)
        sample_idx = 0
        amp_freq_pairs = []
        if _samples_list_exp and len(_samples_list_exp) >= S_exp:
            # Canonical: each sample j corresponds to samples_list[j] = (amp, freq).
            # Required for benchmarks (e.g. Bingham) where the dataset specifies a
            # custom (amp, freq) combination per sample, not the full Cartesian product.
            amp_freq_pairs = [(float(p[0]), float(p[1])) for p in _samples_list_exp[:S_exp]]
        elif _amps_exp and _freqs_exp:
            # Legacy fallback for benchmarks that genuinely sweep the Cartesian product
            # of amps and freqs (e.g. quadratic / abs_power DMA).
            for a in _amps_exp:
                for f in _freqs_exp:
                    amp_freq_pairs.append((a, f))
        else:
            amp_freq_pairs = [(None, None)] * S_exp

        for j in range(S_exp):
            amp_j, freq_j = amp_freq_pairs[j] if j < len(amp_freq_pairs) else (None, None)
            t_j = np.asarray(time_arr[j] if isinstance(time_arr, list) else time_arr, dtype=float)
            eps_j = np.asarray(strain[j] if isinstance(strain, list) else strain[j], dtype=float)
            sig_meas_j = np.asarray(stress_meas[j] if isinstance(stress_meas, list) else stress_meas[j], dtype=float)
            sig_pred_j = np.asarray(stress_pred_all[j] if isinstance(stress_pred_all, list) else stress_pred_all[j], dtype=float)

            sample_data = {
                "time": t_j,
                "strain": eps_j,
                "stress_target": sig_meas_j,
                "stress_pred": sig_pred_j,
                "amplitude": float("nan") if amp_j is None else amp_j,
                "freq_hz": float("nan") if freq_j is None else freq_j,
                "expression": expr_str,
                "E_inf": cfg.E_inf,
                "E1": cfg.E1,
                "meas_noise": cfg.meas_stress_std,
                "ou_sigma": cfg.ou_sigma,
            }
            tag = f"A{amp_j}_f{freq_j}Hz" if amp_j is not None else f"sample{j:03d}"
            np.savez(export_dir / f"hysteresis_{tag}.npz", **sample_data)

        print(f"[export] Saved {S_exp} sample .npz files to {export_dir}")

    # True potential (if available) for optional true-rollout debug
    phi_true_fn = None
    dphi_true_fn = None
    if dataset_meta and "phi_kind" in dataset_meta:
        phi_kind = dataset_meta["phi_kind"]
        if str(phi_kind).lower() not in ("unknown", "experimental", "experimental_dma"):
            phi_params = dataset_meta.get("phi_params", {})
            try:
                phi_true_fn, dphi_true_fn = get_phi_star(phi_kind, phi_params)
            except Exception:
                phi_true_fn = None
                dphi_true_fn = None

    # Optional: regenerate "experimental" stress via true potential (re-run on same grid as candidate, e.g. resampled 256/128 ppc)
    if true_rollout_debug and dphi_true_fn is not None:
        if isinstance(time_arr, list):
            S = len(time_arr)
            stress_true_all = []
            for j in range(S):
                t_j = np.asarray(time_arr[j], dtype=float)
                eps_j = np.asarray(strain[j], dtype=float)
                pred_true = rollout_candidate(
                    dphi_true_fn,
                    t_j,
                    eps_j,
                    cfg.E_inf,
                    cfg.E1,
                    integrator=cfg.plotting_integrator,
                )
                if pred_true is None:
                    pred_true = np.full_like(eps_j, np.nan, dtype=float)
                stress_true_all.append(pred_true)
            stress_meas = stress_true_all
        else:
            S = strain.shape[0]
            stress_true_all = np.zeros_like(strain)
            for j in range(S):
                pred_true = rollout_candidate(
                    dphi_true_fn,
                    time_arr,
                    strain[j],
                    cfg.E_inf,
                    cfg.E1,
                    integrator=cfg.plotting_integrator,
                )
                if pred_true is None:
                    pred_true = np.full_like(strain[j], np.nan, dtype=float)
                stress_true_all[j] = pred_true
            stress_meas = stress_true_all

        # Recompute z_recon and A_recon from true rollout stress so "Reconstructed" in plots is from true potential
        if isinstance(time_arr, list):
            z_recon_list = []
            A_recon_list = []
            for j in range(len(time_arr)):
                t_j = np.asarray(time_arr[j], dtype=float)
                eps_j = np.asarray(strain[j], dtype=float)
                sig_j = np.asarray(stress_meas[j], dtype=float)
                z_j, A_j, _ = reconstruct_internal_variables(
                    t_j, eps_j[None, :], sig_j[None, :],
                    cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win,
                )
                z_recon_list.append(z_j[0])
                A_recon_list.append(A_j[0])
            z_recon = z_recon_list
            A_recon = A_recon_list
        else:
            z_recon, A_recon, _ = reconstruct_internal_variables(
                time_arr, strain, stress_meas, cfg.E_inf, cfg.E1, smooth_win=cfg.smooth_win,
            )

    # Amplitudes/frequencies for titles
    amps_plot = None
    freqs_plot = None
    if dataset_meta and "sinusoid" in dataset_meta:
        sin_meta = dataset_meta["sinusoid"]
        freqs_plot = sin_meta.get("freqs_hz", None)
        amps_plot = sin_meta.get("amps", None)

    # Output directory
    if out_dir is None:
        # Default: sibling 'replots_<integrator>' folder next to original plots_dir, if available
        plots_dir_str = cfg.plots_dir or ""
        integ_tag = (cfg.plotting_integrator or "default").lower()
        folder_name = f"replots_{integ_tag}"
        if plots_dir_str:
            out_dir = Path(plots_dir_str) / folder_name
        else:
            out_dir = results_path.parent / folder_name

    # Finally, save plots
    save_result_plots(
        out_dir=out_dir,
        time_arr=time_arr,
        strain=strain,
        stress_meas=stress_meas,
        stress_pred=np.asarray(stress_pred_all, dtype=object) if isinstance(time_arr, list) else stress_pred_all,
        z_recon=z_recon,
        z_pred=z_pred,
        A_recon=A_recon,
        phi_expr=phi_expr,
        E1=cfg.E1,
        phi_true_fn=phi_true_fn,
        sample_indices=None,
        title_prefix="",
        phi_pop_final_expr=None,
        stress_pred_pop=None,
        z_pred_pop=None,
        A_pred_pop=None,
        amps=amps_plot,
        freqs=freqs_plot,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate comparison plots (stress, z, A, potential, flow rule) from an existing results JSON, without rerunning GP."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--results-json",
        type=str,
        help="Path to a single results JSON file produced by gears.train.sr_baseline.",
    )
    src.add_argument(
        "--results-dir",
        type=str,
        help="Batch mode: path to a Monte Carlo results directory (e.g. results/montecarlo_*), or directly to a results_json/ folder. The script will replot all *.json files inside results_json/.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory for plots. If not provided, uses <plots_dir>/replots or <results-json-dir>/replots. In batch mode (--results-dir), if provided it is used as a base folder and each trial is written to <out-dir>/<json-stem>/.",
    )
    parser.add_argument(
        "--full-time-debug",
        action="store_true",
        help="Use the raw dataset (not *_dma) and a full rollout with rollout_candidate, to compare the transient and steady state of the best with the original data.",
    )
    parser.add_argument(
        "--true-rollout-debug",
        action="store_true",
        help="Also regenerate the 'experimental' stress from the known potential (get_phi_star) with the candidate's integrator; compares two rollouts on the same time grid.",
    )
    parser.add_argument(
        "--plot-integrator",
        type=str,
        choices=["euler", "rk4"],
        default=None,
        help="Integrator of the debug rollouts (overrides cfg.plotting_integrator). Leave it out to reproduce the published figures.",
    )
    parser.add_argument(
        "--stationary-raw",
        action="store_true",
        help="With --full-time-debug, cut each sample to its last dma_use_last_cycles cycles (the window used for G', G''). All plots then use only this steady-state window.",
    )
    parser.add_argument(
        "--export-data",
        type=str,
        default=None,
        help="Export per-sample .npz files (time, strain, stress_target, stress_pred) "
             "to this directory. Useful for paper-quality re-plotting.",
    )
    parser.add_argument(
        "--dataset-dir", action="append", default=[],
        help="data/benchmarks/benchmark_* folder of regenerated datasets, used when the dataset "
             "the run wrote is not present (repeatable).",
    )
    args = parser.parse_args()
    _paths.DATASET_DIRS.extend(Path(d).resolve() for d in args.dataset_dir)

    base_out_dir = Path(args.out_dir) if args.out_dir is not None else None

    if args.results_dir:
        root = Path(args.results_dir)
        if not root.exists():
            raise SystemExit(f"results-dir not found: {root}")

        if root.is_dir() and root.name == "results_json":
            results_json_dir = root
        elif root.is_dir() and (root / "results_json").is_dir():
            results_json_dir = root / "results_json"
        else:
            raise SystemExit(
                "--results-dir must point to a results/montecarlo_* directory containing results_json/, "
                "or to the results_json/ directory itself."
            )

        json_paths = sorted(results_json_dir.glob("*.json"))
        if not json_paths:
            raise SystemExit(f"No results JSON files found under: {results_json_dir}")

        print(f"[replot] Batch mode: {len(json_paths)} JSON files under {results_json_dir}")
        for i, results_path in enumerate(json_paths, start=1):
            print(f"[replot] ({i}/{len(json_paths)}) {results_path}")
            out_dir = (base_out_dir / results_path.stem) if base_out_dir is not None else None
            replot_from_results(
                results_path,
                out_dir,
                full_time_debug=args.full_time_debug,
                true_rollout_debug=args.true_rollout_debug,
                plot_integrator=args.plot_integrator,
                stationary_raw=args.stationary_raw,
                export_data=Path(args.export_data) / results_path.stem if args.export_data else None,
            )
        return

    results_path = Path(args.results_json)
    out_dir = base_out_dir
    replot_from_results(
        results_path,
        out_dir,
        full_time_debug=args.full_time_debug,
        true_rollout_debug=args.true_rollout_debug,
        plot_integrator=args.plot_integrator,
        stationary_raw=args.stationary_raw,
        export_data=Path(args.export_data) if args.export_data else None,
    )


if __name__ == "__main__":
    main()

