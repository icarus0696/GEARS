#!/usr/bin/env python3
"""
Plot DMA moduli comparison (G', G'') between synthetic/original data and
the discovered potential for a single trial.

Typical usage (from the repository root):

  python paper/figures/plot_dma_moduli_comparison.py \
      --results-json results/montecarlo_quadratic_20260214_170530/results_json/E1_30.0_m0.000_ou0.000_trial01_traineuler.json

This script:
  - reads the per-trial results JSON (BaselineConfig, expression, dataset_meta)
  - reconstructs the discovered φ*(A) and its derivative
  - builds DMAConfig objects matching the original sinusoidal grid
  - runs rollout_candidate_dma to obtain predicted G', G''
  - plots original vs predicted moduli on a 2x2 figure:
      1. G' vs amplitude (curves by frequency)
      2. G'' vs amplitude (curves by frequency)
      3. G' vs frequency (curves by amplitude)
      4. G'' vs frequency (curves by amplitude)

The output PNG is saved next to the results JSON by default, or in a custom
directory if --out is provided.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

# Ensure "import gears" works when running from scripts/
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parents[1]
for _p in (_PROJECT_ROOT, _SCRIPT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _paths  # noqa: E402

from gears.train.sr_baseline import BaselineConfig  # noqa: E402
from gears.simulate.rollout import rollout_candidate_dma, DMAConfig, effective_ppc_for_plot  # noqa: E402


def _build_dma_configs_for_comparison(
    cfg: BaselineConfig, dataset_meta: Optional[Dict[str, Any]]
) -> Tuple[Optional[List[DMAConfig]], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Build DMAConfig objects and extract original moduli from dataset_meta.

    Returns:
        dma_configs: list[DMAConfig] or None
        freqs: np.ndarray of shape (S,)
        amps: np.ndarray of shape (S,)
        Gp_true: np.ndarray of shape (S,)
        Gpp_true: np.ndarray of shape (S,)
    """
    if not cfg.dma_mode or not dataset_meta:
        return None, None, None, None, None

    sin_meta = dataset_meta.get("sinusoid", {})
    freqs_hz = sin_meta.get("freqs_hz", [])
    amps = sin_meta.get("amps", [])
    offset = sin_meta.get("offset", 0.0)
    dma_proc = dataset_meta.get("dma_processing", {})
    G_prime_list = dma_proc.get("G_prime", [])
    G_double_prime_list = dma_proc.get("G_double_prime", [])

    if not (freqs_hz and amps and G_prime_list and G_double_prime_list):
        return None, None, None, None, None

    S = cfg.num_samples
    dma_configs: List[DMAConfig] = []
    freqs_arr: List[float] = []
    amps_arr: List[float] = []
    Gp_true: List[float] = []
    Gpp_true: List[float] = []

    for j in range(S):
        if len(freqs_hz) == 1:
            freq_j = float(freqs_hz[0])
            amp_j = float(amps[j] if j < len(amps) else amps[0])
        elif len(amps) == 1:
            amp_j = float(amps[0])
            freq_j = float(freqs_hz[j] if j < len(freqs_hz) else freqs_hz[0])
        else:
            num_freqs = len(freqs_hz)
            freq_idx = j % num_freqs
            amp_idx = j // num_freqs
            freq_j = float(freqs_hz[freq_idx] if freq_idx < len(freqs_hz) else freqs_hz[0])
            amp_j = float(amps[amp_idx] if amp_idx < len(amps) else amps[0])

        if j >= len(G_prime_list) or j >= len(G_double_prime_list):
            continue

        integ = (getattr(cfg, "plotting_integrator", None) or "rk4").lower()
        ppc = cfg.dma_ppc_euler if integ == "euler" else cfg.dma_ppc_rk4
        ppc = effective_ppc_for_plot(ppc, float(freq_j), cfg.E1, getattr(cfg, "eta_true", 1.0), integrator=integ)
        dma_cfg = DMAConfig(
            freq_hz=freq_j,
            amplitude=amp_j,
            offset=float(offset),
            use_last_cycles=cfg.dma_use_last_cycles,
            burn_in_cycles=cfg.dma_burn_in_cycles,
            ppc=ppc,
            adaptive=True,
            adaptive_min_cycles=cfg.dma_adaptive_min_cycles,
            adaptive_max_cycles=cfg.dma_adaptive_max_cycles,
            adaptive_tol=cfg.dma_adaptive_tol,
            G_prime_target=float(G_prime_list[j]),
            G_double_prime_target=float(G_double_prime_list[j]),
            sigma_0_target=None,
        )
        dma_configs.append(dma_cfg)
        freqs_arr.append(freq_j)
        amps_arr.append(amp_j)
        Gp_true.append(float(G_prime_list[j]))
        Gpp_true.append(float(G_double_prime_list[j]))

    if not dma_configs:
        return None, None, None, None, None

    return (
        dma_configs,
        np.asarray(freqs_arr, dtype=float),
        np.asarray(amps_arr, dtype=float),
        np.asarray(Gp_true, dtype=float),
        np.asarray(Gpp_true, dtype=float),
    )


def _load_meta_from_npz(npz_path: Path) -> Optional[Dict[str, Any]]:
    """
    Helper to load and decode the 'meta' field from an NPZ dataset.

    Returns:
        meta dict or None if not available / malformed.
    """
    if not npz_path.exists():
        return None
    try:
        npz = np.load(npz_path, allow_pickle=True)
    except Exception:
        return None
    if "meta" not in npz.files:
        return None
    try:
        meta_raw = npz["meta"].item() if hasattr(npz["meta"], "item") else npz["meta"].tolist()
        meta = json.loads(meta_raw) if isinstance(meta_raw, (str, bytes)) else meta_raw
        return meta
    except Exception:
        return None


def _plot_moduli_comparison(
    freqs: np.ndarray,
    amps: np.ndarray,
    Gp_true: np.ndarray,
    Gpp_true: np.ndarray,
    Gp_pred: np.ndarray,
    Gpp_pred: np.ndarray,
    out_path: Path,
    title_prefix: str = "DMA Moduli Comparison",
) -> None:
    """Create a 2x2 figure comparing true vs predicted G', G''."""
    freqs_arr = np.asarray(freqs, dtype=float)
    amps_arr = np.asarray(amps, dtype=float)
    Gp_true = np.asarray(Gp_true, dtype=float)
    Gpp_true = np.asarray(Gpp_true, dtype=float)
    Gp_pred = np.asarray(Gp_pred, dtype=float)
    Gpp_pred = np.asarray(Gpp_pred, dtype=float)

    unique_freqs = np.unique(freqs_arr)
    unique_amps = np.unique(amps_arr)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax1, ax2, ax3, ax4 = axes.flatten()

    # Top-left: G' vs amplitude (curves by frequency)
    for f in unique_freqs:
        mask = freqs_arr == f
        amps_f = amps_arr[mask]
        Gp_t_f = Gp_true[mask]
        Gp_p_f = Gp_pred[mask]
        idx = np.argsort(amps_f)
        if len(idx) == 0:
            continue
        ax1.plot(
            amps_f[idx],
            Gp_t_f[idx],
            "o-",
            label=f"True f={f:.2f} Hz",
            alpha=0.8,
        )
        ax1.plot(
            amps_f[idx],
            Gp_p_f[idx],
            "x--",
            label=f"Pred f={f:.2f} Hz",
            alpha=0.8,
        )
    ax1.set_xlabel("Amplitude A")
    ax1.set_ylabel("G' (storage modulus)")
    ax1.set_title("G' vs Amplitude (by frequency)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, ncol=2)

    # Top-right: G'' vs amplitude (curves by frequency)
    for f in unique_freqs:
        mask = freqs_arr == f
        amps_f = amps_arr[mask]
        Gpp_t_f = Gpp_true[mask]
        Gpp_p_f = Gpp_pred[mask]
        idx = np.argsort(amps_f)
        if len(idx) == 0:
            continue
        ax2.plot(
            amps_f[idx],
            Gpp_t_f[idx],
            "s-",
            label=f"True f={f:.2f} Hz",
            alpha=0.8,
        )
        ax2.plot(
            amps_f[idx],
            Gpp_p_f[idx],
            "x--",
            label=f"Pred f={f:.2f} Hz",
            alpha=0.8,
        )
    ax2.set_xlabel("Amplitude A")
    ax2.set_ylabel("G'' (loss modulus)")
    ax2.set_title("G'' vs Amplitude (by frequency)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, ncol=2)

    # Bottom-left: G' vs frequency (curves by amplitude)
    for A in unique_amps:
        mask = amps_arr == A
        freqs_A = freqs_arr[mask]
        Gp_t_A = Gp_true[mask]
        Gp_p_A = Gp_pred[mask]
        idx = np.argsort(freqs_A)
        if len(idx) == 0:
            continue
        ax3.plot(
            freqs_A[idx],
            Gp_t_A[idx],
            "o-",
            label=f"True A={A:.3f}",
            alpha=0.8,
        )
        ax3.plot(
            freqs_A[idx],
            Gp_p_A[idx],
            "x--",
            label=f"Pred A={A:.3f}",
            alpha=0.8,
        )
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("G'")
    ax3.set_title("G' vs Frequency (by amplitude)")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8, ncol=2)

    # Bottom-right: G'' vs frequency (curves by amplitude)
    for A in unique_amps:
        mask = amps_arr == A
        freqs_A = freqs_arr[mask]
        Gpp_t_A = Gpp_true[mask]
        Gpp_p_A = Gpp_pred[mask]
        idx = np.argsort(freqs_A)
        if len(idx) == 0:
            continue
        ax4.plot(
            freqs_A[idx],
            Gpp_t_A[idx],
            "s-",
            label=f"True A={A:.3f}",
            alpha=0.8,
        )
        ax4.plot(
            freqs_A[idx],
            Gpp_p_A[idx],
            "x--",
            label=f"Pred A={A:.3f}",
            alpha=0.8,
        )
    ax4.set_xlabel("Frequency (Hz)")
    ax4.set_ylabel("G''")
    ax4.set_title("G'' vs Frequency (by amplitude)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8, ncol=2)

    fig.suptitle(title_prefix, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[dma-compare] Saved DMA moduli comparison to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare DMA moduli (G', G'') between dataset and discovered potential for a single trial."
    )
    parser.add_argument(
        "--results-json",
        type=str,
        required=True,
        help="Path to a results JSON file produced by gears.train.sr_baseline.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output PNG path. Default: <results-json-dir>/dma_moduli_comparison.png",
    )
    parser.add_argument(
        "--amp",
        type=float,
        default=None,
        help="If set together with --freq, print per-sample errors for this amplitude.",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=None,
        help="If set together with --amp, print per-sample errors for this frequency (Hz).",
    )
    parser.add_argument(
        "--export-data",
        type=str,
        default=None,
        help="Export DMA moduli data (freqs, amps, Gp/Gpp true/pred) as CSV "
             "to this path. For paper-quality re-plotting.",
    )
    parser.add_argument(
        "--dataset-dir", action="append", default=[],
        help="data/benchmarks/benchmark_* folder of regenerated datasets, used when the dataset "
             "the run wrote is not present (repeatable).",
    )
    args = parser.parse_args()
    _paths.DATASET_DIRS.extend(Path(d).resolve() for d in args.dataset_dir)

    results_path = Path(args.results_json)
    if not results_path.exists():
        raise FileNotFoundError(f"Results JSON not found: {results_path}")

    with results_path.open("r") as f:
        results = json.load(f)

    cfg_dict = results.get("train_config") or results.get("config", {})
    full_cfg = (results.get("results") or {}).get("config", {})
    if full_cfg:
        cfg_dict = {**cfg_dict, **full_cfg}
    valid_keys = set(getattr(BaselineConfig, "__dataclass_fields__", {}).keys())
    cfg_dict = {k: v for k, v in cfg_dict.items() if k in valid_keys}
    cfg = BaselineConfig(**cfg_dict)

    dataset_meta = results.get("dataset_meta", None)

    # Ensure we have DMA metadata. Older JSONs or certain code paths might not
    # carry 'dma_processing' in dataset_meta even though the corresponding
    # *_dma.npz dataset does. In that case, fall back to reading meta from NPZ.
    if not dataset_meta or "dma_processing" not in dataset_meta:
        # Try to infer dataset path from config / top level
        dataset_path = cfg.dataset_path or results.get("dataset_path")
        if dataset_path:
            npz_path = _paths.dataset(dataset_path)
            # First try the exact NPZ, then the *_dma.npz companion file
            meta_from_npz = _load_meta_from_npz(npz_path)
            if not meta_from_npz:
                dma_npz_path = npz_path.with_name(npz_path.stem + "_dma.npz")
                meta_from_npz = _load_meta_from_npz(dma_npz_path)
            if meta_from_npz and "dma_processing" in meta_from_npz:
                dataset_meta = meta_from_npz
        # If still no DMA metadata, abort with a clear message
        if not dataset_meta or "dma_processing" not in dataset_meta:
            raise RuntimeError(
                "DMA metadata not found in results JSON nor associated NPZ "
                "(no 'dma_processing' in dataset_meta or *_dma.npz meta)."
            )

    if not cfg.dma_mode:
        print("[dma-compare] WARNING: cfg.dma_mode is False; proceeding, but this script is intended for DMA runs.")

    dma_configs, freqs, amps, Gp_true, Gpp_true = _build_dma_configs_for_comparison(cfg, dataset_meta)
    if dma_configs is None:
        raise RuntimeError("Could not build DMA configs or extract true moduli from dataset_meta.")

    # Build φ*(A) from expression string
    expr_str = results.get("expression") or (results.get("results") or {}).get("expression") or ""
    if not expr_str:
        top5 = results.get("results", {}).get("top5_expressions") or results.get("top5_expressions") or []
        if top5 and isinstance(top5[0], dict) and top5[0].get("expression"):
            expr_str = top5[0]["expression"]
        elif top5 and isinstance(top5[0], str):
            expr_str = top5[0]
    if not expr_str:
        raise ValueError("Results JSON has no 'expression'; cannot build discovered potential.")

    # Parse SymPy expression (reuse the same parsing logic as replot_from_results)
    if "=" in expr_str:
        rhs = expr_str.split("=", 1)[1].strip()
    else:
        rhs = expr_str.strip()
    if not rhs:
        raise ValueError("Expression string has empty right-hand side.")
    A_sym = sp.Symbol("A", real=True)
    local_dict = {
        "A": A_sym,
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "sin": sp.sin,
        "cos": sp.cos,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "log": sp.log,
        "exp": sp.exp,
        "sqrt": sp.sqrt,
        "sign": sp.sign,
        "tanh": sp.tanh,
        "asinh": sp.asinh,
        "acosh": sp.acosh,
        "Piecewise": sp.Piecewise,
        "Max": sp.Max,
        "Min": sp.Min,
    }
    phi_expr = sp.sympify(rhs, locals=local_dict)
    dphi = sp.diff(phi_expr, A_sym)
    deriv_fn = sp.lambdify(A_sym, dphi, modules=["numpy"])

    # Compute predicted moduli for each DMAConfig
    Gp_pred: List[float] = []
    Gpp_pred: List[float] = []
    for j, dma_cfg in enumerate(dma_configs):
        result = rollout_candidate_dma(deriv_fn, dma_cfg, cfg.E_inf, cfg.E1, integrator=cfg.plotting_integrator)
        if result is None:
            print(f"[dma-compare] WARNING: rollout_candidate_dma failed for sample {j}; using NaNs.")
            Gp_pred.append(np.nan)
            Gpp_pred.append(np.nan)
            continue
        _, _, _, G_prime_pred, G_double_prime_pred = result
        Gp_pred.append(float(G_prime_pred))
        Gpp_pred.append(float(G_double_prime_pred))

    Gp_pred_arr = np.array(Gp_pred, dtype=float)
    Gpp_pred_arr = np.array(Gpp_pred, dtype=float)

    # Optional: export data as CSV
    if args.export_data:
        import pandas as pd
        export_path = Path(args.export_data)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame({
            "freq_hz": freqs,
            "amplitude": amps,
            "Gp_true": Gp_true,
            "Gpp_true": Gpp_true,
            "Gp_pred": Gp_pred_arr,
            "Gpp_pred": Gpp_pred_arr,
        })
        df.to_csv(export_path, index=False)
        print(f"[dma-compare] Exported moduli data to: {export_path}")

    # Optional: print per-sample error at a given (amp, freq)
    if args.amp is not None and args.freq is not None:
        mask = (np.isclose(amps, args.amp, rtol=1e-6, atol=1e-9) &
                np.isclose(freqs, args.freq, rtol=1e-6, atol=1e-9))
        idxs = np.where(mask)[0]
        if idxs.size == 0:
            print(f"[dma-compare] No sample found with A={args.amp} and f={args.freq} Hz.")
        else:
            print(f"[dma-compare] Per-sample errors for A={args.amp}, f={args.freq} Hz:")
            for j in idxs:
                Gp_t = Gp_true[j]
                Gpp_t = Gpp_true[j]
                Gp_p = Gp_pred_arr[j]
                Gpp_p = Gpp_pred_arr[j]
                rel_Gp = np.nan if Gp_t == 0 else abs(Gp_p - Gp_t) / abs(Gp_t)
                rel_Gpp = np.nan if Gpp_t == 0 else abs(Gpp_p - Gpp_t) / abs(Gpp_t)
                print(
                    f"  sample {j:03d}: "
                    f"G': true={Gp_t:.6f}, pred={Gp_p:.6f}, rel_err={rel_Gp:.3e}; "
                    f"G'': true={Gpp_t:.6f}, pred={Gpp_p:.6f}, rel_err={rel_Gpp:.3e}"
                )

    # Determine output path
    if args.out:
        out_path = Path(args.out)
    else:
        out_path = results_path.parent / "dma_moduli_comparison.png"

    run_id = results.get("run_id", results_path.stem)
    title_prefix = f"DMA Moduli Comparison – {run_id}"
    _plot_moduli_comparison(freqs, amps, Gp_true, Gpp_true, Gp_pred_arr, Gpp_pred_arr, out_path, title_prefix)


if __name__ == "__main__":
    main()

