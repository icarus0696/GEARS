import numpy as np
import matplotlib.pyplot as plt
import sympy as sp
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from gears.utils.expression_comparison import expressions_are_equivalent, normalize_expression, get_expected_expression_symbolic


def _plot_noise_summaries(
    meas_noise,
    ou_sigma,
    test_nrmse,
    train_nrmse,
    success,
    out_dir: Path,
    y_label: str = "Test nRMSE",
    title_prefix: str = "Test nRMSE",
):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Histogram for the chosen test metric vs noise combinations (meas_noise / ou_sigma)
    meas_unique = np.unique(meas_noise)
    ou_unique = np.unique(ou_sigma)
    
    # Create labels and values for each combination
    labels = []
    values = []
    errors = []  # Standard deviation for error bars
    has_multiple_trials = False
    
    for m in meas_unique:
        for o in ou_unique:
            mask = (meas_noise == m) & (ou_sigma == o)
            if np.any(mask):
                labels.append(f'{m:.3f}/{o:.3f}')
                n_trials = np.sum(mask)
                # With single trial: np.mean() just returns the value itself (not a statistical mean)
                # With multiple trials: np.mean() computes the actual mean
                values.append(float(np.mean(test_nrmse[mask])))
                if n_trials > 1:
                    errors.append(float(np.std(test_nrmse[mask])))
                    has_multiple_trials = True
                else:
                    errors.append(0.0)
    
    plt.figure(figsize=(max(8, len(labels) * 0.8), 5))
    bars = plt.bar(range(len(labels)), values, alpha=0.8, color='steelblue')
    
    # Add error bars if we have multiple trials
    if has_multiple_trials:
        plt.errorbar(range(len(labels)), values, yerr=errors, fmt='none', 
                    color='black', capsize=3, capthick=1, alpha=0.6)
    
    plt.xlabel('Noise combination (σ_m / σ_ou)')
    plt.ylabel(y_label)
    title = f'{title_prefix} by noise combination'
    if has_multiple_trials:
        title += ' (mean ± std)'
    else:
        title += ' (single trial per config)'
    plt.title(title)
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on top of bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        if np.isfinite(val):
            label = f'{val:.3f}'
            if has_multiple_trials and errors[i] > 0:
                label += f'±{errors[i]:.3f}'
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                    label, ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'summary_noise_test_nrmse.png', dpi=150)
    plt.close()

    # Success rate vs meas noise - only meaningful with multiple trials
    meas_unique = np.unique(meas_noise)
    rates = []
    n_trials_per_noise = []
    for m in meas_unique:
        mask = meas_noise == m
        n_trials = np.sum(mask)
        n_trials_per_noise.append(n_trials)
        if n_trials > 1:
            rates.append(np.mean(success[mask]) if np.any(mask) else np.nan)
        else:
            # With single trial, success rate is just 0 or 1 - not meaningful
            rates.append(np.nan)
    
    # Only plot success rate if we have multiple trials for at least one noise level
    if any(n > 1 for n in n_trials_per_noise):
        plt.figure(figsize=(6, 4))
        bars = plt.bar(meas_unique, rates, width=0.002 if len(meas_unique) > 1 else 0.002, 
                      alpha=0.8, color='tab:green')
        plt.ylim(0, 1.05)
        plt.xlabel('Measurement noise σ_m')
        plt.ylabel('Success rate')
        plt.title('Success rate vs measurement noise (multiple trials required)')
        plt.grid(True, axis='y', alpha=0.3)
        for x, r, n in zip(meas_unique, rates, n_trials_per_noise):
            if np.isfinite(r):
                plt.text(x, r + 0.02, f"{r*100:.1f}% (n={n})", ha='center', va='bottom', fontsize=8)
            elif n == 1:
                # Show single trial result as 0% or 100%
                single_success = np.mean(success[meas_noise == x]) if np.any(meas_noise == x) else 0
                plt.text(x, 0.5, f"n=1 ({'✓' if single_success else '✗'})", 
                        ha='center', va='center', fontsize=8, style='italic', color='gray')
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_noise_success.png', dpi=150)
        plt.close()

    # Heatmap ou_sigma vs meas_noise for the chosen test metric
    try:
        ou_unique = np.unique(ou_sigma)
        meas_unique = np.unique(meas_noise)
        heat = np.full((len(meas_unique), len(ou_unique)), np.nan)
        heat_has_multiple = np.full((len(meas_unique), len(ou_unique)), False)
        for i, m in enumerate(meas_unique):
            for j, o in enumerate(ou_unique):
                mask = (meas_noise == m) & (ou_sigma == o)
                if np.any(mask):
                    # With single trial: np.mean() just returns the value itself
                    # With multiple trials: np.mean() computes the actual statistical mean
                    heat[i, j] = float(np.mean(test_nrmse[mask]))
                    heat_has_multiple[i, j] = np.sum(mask) > 1
        plt.figure(figsize=(5, 4))
        im = plt.imshow(
            heat,
            origin='lower',
            aspect='auto',
            cmap='YlOrRd'
        )
        # Set ticks to show only the tested values
        plt.xticks(range(len(ou_unique)), [f'{o:.3f}' for o in ou_unique])
        plt.yticks(range(len(meas_unique)), [f'{m:.3f}' for m in meas_unique])
        cb_label = f"{title_prefix} (mean)" if has_multiple_trials else title_prefix
        plt.colorbar(im, label=cb_label)
        plt.xlabel('Process noise σ_ou')
        plt.ylabel('Measurement noise σ_m')
        title = 'Test nRMSE heatmap (noise sweep)'
        if has_multiple_trials:
            title += ' (mean values)'
        else:
            title += ' (single trial per config)'
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_dir / 'summary_noise_heatmap.png', dpi=150)
        plt.close()
    except Exception:
        # If anything fails, skip the heatmap gracefully
        pass


def _plot_E1_summaries(
    E1_vals,
    test_nrmse,
    train_nrmse,
    success,
    meas_noise,
    ou_sigma,
    out_dir: Path,
    y_label: str = "Test nRMSE",
    title_prefix: str = "Test nRMSE",
):
    out_dir.mkdir(parents=True, exist_ok=True)

    E1_unique = np.unique(E1_vals)
    meas_unique = np.unique(meas_noise)
    ou_unique = np.unique(ou_sigma)
    
    # Check if we have multiple trials
    has_multiple_trials = False
    for e in E1_unique:
        for m in meas_unique:
            for o in ou_unique:
                mask = (E1_vals == e) & (meas_noise == m) & (ou_sigma == o)
                if np.sum(mask) > 1:
                    has_multiple_trials = True
                    break
            if has_multiple_trials:
                break
        if has_multiple_trials:
            break
    
    # Create grouped bar chart for the chosen test metric vs E1
    x = np.arange(len(E1_unique))
    width = 0.8 / (len(meas_unique) * len(ou_unique)) if len(meas_unique) * len(ou_unique) > 1 else 0.8
    
    fig, ax = plt.subplots(figsize=(max(8, len(E1_unique) * 1.5), 5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(meas_unique) * len(ou_unique)))
    color_idx = 0
    
    # Create legend entries
    legend_elements = []
    
    for m in meas_unique:
        for o in ou_unique:
            values = []
            errors = []
            for e in E1_unique:
                mask = (E1_vals == e) & (meas_noise == m) & (ou_sigma == o)
                if np.any(mask):
                    values.append(float(np.mean(test_nrmse[mask])))
                    n_trials = np.sum(mask)
                    if n_trials > 1:
                        errors.append(float(np.std(test_nrmse[mask])))
                    else:
                        errors.append(0.0)
                else:
                    values.append(np.nan)
                    errors.append(0.0)
            
            if any(np.isfinite(v) for v in values):
                offset = (color_idx - (len(meas_unique) * len(ou_unique) - 1) / 2) * width
                bars = ax.bar(x + offset, values, width, label=f'σ_m={m:.3f}/σ_ou={o:.3f}', 
                             color=colors[color_idx], alpha=0.8)
                # Add error bars if we have multiple trials
                if has_multiple_trials:
                    valid_mask = np.isfinite(values)
                    valid_x = x[valid_mask] + offset
                    valid_values = np.array(values)[valid_mask]
                    valid_errors = np.array(errors)[valid_mask]
                    ax.errorbar(valid_x, valid_values, yerr=valid_errors, fmt='none',
                              color='black', capsize=2, capthick=1, alpha=0.5)
                legend_elements.append((f'σ_m={m:.3f}/σ_ou={o:.3f}', colors[color_idx]))
                color_idx += 1
    
    ax.set_xlabel('E1')
    ax.set_ylabel(y_label)
    title = f'{title_prefix} vs E1 (grouped by noise)'
    if has_multiple_trials:
        title += ' (mean ± std)'
    else:
        title += ' (single trial per config)'
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{e:.1f}' for e in E1_unique])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'summary_E1_test_nrmse.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Create grouped bar chart for Train nRMSE vs E1
    fig, ax = plt.subplots(figsize=(max(8, len(E1_unique) * 1.5), 5))
    color_idx = 0
    
    for m in meas_unique:
        for o in ou_unique:
            values = []
            errors = []
            for e in E1_unique:
                mask = (E1_vals == e) & (meas_noise == m) & (ou_sigma == o)
                if np.any(mask):
                    values.append(float(np.mean(train_nrmse[mask])))
                    n_trials = np.sum(mask)
                    if n_trials > 1:
                        errors.append(float(np.std(train_nrmse[mask])))
                    else:
                        errors.append(0.0)
                else:
                    values.append(np.nan)
                    errors.append(0.0)
            
            if any(np.isfinite(v) for v in values):
                offset = (color_idx - (len(meas_unique) * len(ou_unique) - 1) / 2) * width
                bars = ax.bar(x + offset, values, width, label=f'σ_m={m:.3f}/σ_ou={o:.3f}', 
                             color=colors[color_idx], alpha=0.8)
                # Add error bars if we have multiple trials
                if has_multiple_trials:
                    valid_mask = np.isfinite(values)
                    valid_x = x[valid_mask] + offset
                    valid_values = np.array(values)[valid_mask]
                    valid_errors = np.array(errors)[valid_mask]
                    ax.errorbar(valid_x, valid_values, yerr=valid_errors, fmt='none',
                              color='black', capsize=2, capthick=1, alpha=0.5)
                color_idx += 1
    
    ax.set_xlabel('E1')
    ax.set_ylabel('Train nRMSE')
    title = 'Train nRMSE vs E1 (grouped by noise)'
    if has_multiple_trials:
        title += ' (mean ± std)'
    else:
        title += ' (single trial per config)'
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{e:.1f}' for e in E1_unique])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / 'summary_E1_train_nrmse.png', dpi=150, bbox_inches='tight')
    plt.close()

    # Success rate vs E1 - only meaningful with multiple trials
    try:
        E1_unique = np.unique(E1_vals)
        rates = []
        n_trials_per_e1 = []
        for e in E1_unique:
            mask = E1_vals == e
            n_trials = np.sum(mask)
            n_trials_per_e1.append(n_trials)
            if n_trials > 1:
                rates.append(np.mean(success[mask]) if np.any(mask) else np.nan)
            else:
                rates.append(np.nan)
        
        # Only plot success rate if we have multiple trials for at least one E1 value
        if any(n > 1 for n in n_trials_per_e1):
            plt.figure(figsize=(6, 4))
            bars = plt.bar(E1_unique, rates, width=1.5 if len(E1_unique) > 1 else 1.5, 
                          alpha=0.8, color='tab:green')
            plt.ylim(0, 1.05)
            plt.xlabel('E1')
            plt.ylabel('Success rate')
            plt.title('Success rate vs E1 (multiple trials required)')
            plt.grid(True, axis='y', alpha=0.3)
            for x_val, r, n in zip(E1_unique, rates, n_trials_per_e1):
                if np.isfinite(r):
                    plt.text(x_val, r + 0.02, f"{r*100:.1f}% (n={n})", 
                            ha='center', va='bottom', fontsize=8)
                elif n == 1:
                    # Show single trial result
                    single_success = np.mean(success[E1_vals == x_val]) if np.any(E1_vals == x_val) else 0
                    plt.text(x_val, 0.5, f"n=1 ({'✓' if single_success else '✗'})", 
                            ha='center', va='center', fontsize=8, style='italic', color='gray')
            plt.tight_layout()
            plt.savefig(out_dir / 'summary_E1_success.png', dpi=150)
            plt.close()
    except Exception:
        pass


def _metric_safe_filename(metric_name: str) -> str:
    """Build a filesystem-safe filename from metric name. G' and G'' must stay distinct."""
    s = metric_name.strip()
    # Replace two primes first (so "G''" doesn't become "Gp'"), then one prime. Support ASCII (') and Unicode prime (′).
    s = s.replace("G''", "Gpp").replace("G′′", "Gpp")
    s = s.replace("G'", "Gp").replace("G′", "Gp")
    return s.lower().replace(" ", "_").replace("'", "").replace("′", "").replace('"', "").replace("″", "")


def _plot_noise_metric_summaries(meas_noise, ou_sigma, metric, metric_name: str, out_dir: Path):
    """
    Plot the same noise-sweep summaries as _plot_noise_summaries, but for an
    arbitrary scalar metric (e.g., DMA moduli error).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meas_unique = np.unique(meas_noise)
    ou_unique = np.unique(ou_sigma)

    labels = []
    values = []
    errors = []
    has_multiple_trials = False

    for m in meas_unique:
        for o in ou_unique:
            mask = (meas_noise == m) & (ou_sigma == o)
            if np.any(mask):
                labels.append(f'{m:.3f}/{o:.3f}')
                n_trials = np.sum(mask)
                values.append(float(np.mean(metric[mask])))
                if n_trials > 1:
                    errors.append(float(np.std(metric[mask])))
                    has_multiple_trials = True
                else:
                    errors.append(0.0)

    plt.figure(figsize=(max(8, len(labels) * 0.8), 5))
    bars = plt.bar(range(len(labels)), values, alpha=0.8, color='slateblue')
    if has_multiple_trials:
        plt.errorbar(range(len(labels)), values, yerr=errors, fmt='none',
                     color='black', capsize=3, capthick=1, alpha=0.6)
    plt.xlabel('Noise combination (σ_m / σ_ou)')
    plt.ylabel(metric_name)
    title = f'{metric_name} by noise combination'
    title += ' (mean ± std)' if has_multiple_trials else ' (single trial per config)'
    plt.title(title)
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    safe_name = _metric_safe_filename(metric_name)
    plt.savefig(out_dir / f'summary_noise_{safe_name}.png', dpi=150)
    plt.close()

    # Heatmap
    try:
        heat = np.full((len(meas_unique), len(ou_unique)), np.nan)
        for i, m in enumerate(meas_unique):
            for j, o in enumerate(ou_unique):
                mask = (meas_noise == m) & (ou_sigma == o)
                if np.any(mask):
                    heat[i, j] = float(np.mean(metric[mask]))
        plt.figure(figsize=(5, 4))
        im = plt.imshow(heat, origin='lower', aspect='auto', cmap='YlOrRd')
        plt.xticks(range(len(ou_unique)), [f'{o:.3f}' for o in ou_unique])
        plt.yticks(range(len(meas_unique)), [f'{m:.3f}' for m in meas_unique])
        plt.colorbar(im, label=f'{metric_name} (mean)' if has_multiple_trials else metric_name)
        plt.xlabel('Process noise σ_ou')
        plt.ylabel('Measurement noise σ_m')
        plt.title(f'{metric_name} heatmap (noise sweep)')
        plt.tight_layout()
        plt.savefig(out_dir / f'summary_noise_heatmap_{safe_name}.png', dpi=150)
        plt.close()
    except Exception:
        pass


def _plot_E1_metric_summaries(E1_vals, metric, metric_name: str, meas_noise, ou_sigma, out_dir: Path):
    """
    Plot the same E1-sweep grouped bars as _plot_E1_summaries, but for an
    arbitrary scalar metric.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    E1_unique = np.unique(E1_vals)
    meas_unique = np.unique(meas_noise)
    ou_unique = np.unique(ou_sigma)

    # Check if we have multiple trials
    has_multiple_trials = False
    for e in E1_unique:
        for m in meas_unique:
            for o in ou_unique:
                mask = (E1_vals == e) & (meas_noise == m) & (ou_sigma == o)
                if np.sum(mask) > 1:
                    has_multiple_trials = True
                    break
            if has_multiple_trials:
                break
        if has_multiple_trials:
            break

    x = np.arange(len(E1_unique))
    width = 0.8 / (len(meas_unique) * len(ou_unique)) if len(meas_unique) * len(ou_unique) > 1 else 0.8

    fig, ax = plt.subplots(figsize=(max(8, len(E1_unique) * 1.5), 5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(meas_unique) * len(ou_unique)))
    color_idx = 0
    for m in meas_unique:
        for o in ou_unique:
            values = []
            errors = []
            for e in E1_unique:
                mask = (E1_vals == e) & (meas_noise == m) & (ou_sigma == o)
                if np.any(mask):
                    values.append(float(np.mean(metric[mask])))
                    n_trials = np.sum(mask)
                    errors.append(float(np.std(metric[mask])) if n_trials > 1 else 0.0)
                else:
                    values.append(np.nan)
                    errors.append(0.0)
            if any(np.isfinite(v) for v in values):
                offset = (color_idx - (len(meas_unique) * len(ou_unique) - 1) / 2) * width
                ax.bar(x + offset, values, width, label=f'σ_m={m:.3f}/σ_ou={o:.3f}',
                       color=colors[color_idx], alpha=0.8)
                if has_multiple_trials:
                    valid_mask = np.isfinite(values)
                    valid_x = x[valid_mask] + offset
                    valid_values = np.array(values)[valid_mask]
                    valid_errors = np.array(errors)[valid_mask]
                    ax.errorbar(valid_x, valid_values, yerr=valid_errors, fmt='none',
                                color='black', capsize=2, capthick=1, alpha=0.5)
                color_idx += 1

    ax.set_xlabel('E1')
    ax.set_ylabel(metric_name)
    title = f'{metric_name} vs E1 (grouped by noise)'
    title += ' (mean ± std)' if has_multiple_trials else ' (single trial per config)'
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{e:.1f}' for e in E1_unique])
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    safe_name = _metric_safe_filename(metric_name)
    plt.savefig(out_dir / f'summary_E1_{safe_name}.png', dpi=150, bbox_inches='tight')
    plt.close()


def _check_expression_match(expr_str: str, phi_kind: str, phi_params: Dict[str, Any]) -> Tuple[bool, str]:
    """
    Check if a discovered expression matches the expected form using symbolic comparison.
    
    Args:
        expr_str: String representation of the discovered expression
        phi_kind: Expected potential type
        phi_params: Parameters for the expected potential
    
    Returns:
        Tuple of (is_match, reason)
    """
    A_sym = sp.Symbol('A', real=True)
    
    # Get expected expression
    expected_expr = get_expected_expression_symbolic(phi_kind, phi_params)
    if expected_expr is None:
        return False, "unsupported_potential"
    
    # Parse discovered expression
    try:
        # Extract expression from string like "phi_star(A) = ..."
        if '=' in expr_str:
            expr_str = expr_str.split('=', 1)[1].strip()
        
        discovered_expr = sp.sympify(expr_str)
    except Exception as e:
        return False, f"parse_error: {str(e)}"
    
    # Compare using symbolic equivalence with structural comparison (robust to numerical approximations)
    # This uses the same parameterization logic as constant tuning to compare tree structures
    is_equiv, reason = expressions_are_equivalent(
        discovered_expr, expected_expr, A_sym, 
        tolerance=1e-4, 
        use_structural_comparison=True  # Enable structural comparison (ignores coefficient values)
    )
    return is_equiv, reason


def make_summary_plots(runs: List[Dict[str, Any]], out_dir: Path, per_e1: bool = True) -> None:
    """
    Create summary plots over noise (measurement/process) and over E1 sweep.
    
    Automatically detects if multiple trials exist per configuration:
    - With multiple trials: shows error bars (std), meaningful success rates
    - With single trial: shows single values, skips or marks success rate plots as non-statistical
    
    Args:
        runs: List of run dictionaries, each containing 'results' and 'dataset_meta'
        out_dir: Output directory for plots
        per_e1: If True, create subdirectories with plots per E1 value
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    meas_noise = []
    ou_sigma = []
    E1_vals = []
    test_nrmse = []
    train_nrmse = []
    dma_last_cycles_nrmse = []
    dma_moduli_rel_err = []
    dma_Gp_rel_err = []
    dma_Gpp_rel_err = []
    exact_match_flags = []
    for r in runs:
        meta = r.get('dataset_meta', {})
        noise = meta.get('noise', {})
        meas = noise.get('meas_stress_std', None)
        ou = noise.get('ou_sigma', None)
        E1_v = meta.get('E1', None)
        res = r.get('results', {})

        # In DMA-mode runs, prefer DMA-specific metrics for summary plots:
        # - test_nrmse: use dma_last_cycles_nrmse (nRMSE on last cycles of linearized stress)
        #   if available; fall back to legacy test_nrmse otherwise.
        # - train_nrmse: keep as-is (not DMA-specific), mainly for reference.
        if meta.get('dma_processing') or ('dma_last_cycles_nrmse' in res):
            tn = res.get('dma_last_cycles_nrmse', res.get('test_nrmse', np.nan))
        else:
            tn = res.get('test_nrmse', np.nan)
        trn = res.get('train_nrmse', np.nan)

        dma_last_cycles_nrmse.append(res.get('dma_last_cycles_nrmse', np.nan))
        dma_moduli_rel_err.append(res.get('dma_moduli_rel_err', np.nan))
        dma_Gp_rel_err.append(res.get('dma_Gp_rel_err', np.nan))
        dma_Gpp_rel_err.append(res.get('dma_Gpp_rel_err', np.nan))
        # Check if expression matches expected form using symbolic comparison
        expr_str = res.get('expression', '')
        exact = False
        reason = "not_checked"
        
        if meta and meta.get('phi_kind'):
            phi_kind = meta.get('phi_kind')
            phi_params = meta.get('phi_params', {})
            exact, reason = _check_expression_match(expr_str, phi_kind, phi_params)
        
        exact_match_flags.append(exact)
        meas_noise.append(meas)
        ou_sigma.append(ou)
        E1_vals.append(E1_v)
        test_nrmse.append(tn)
        train_nrmse.append(trn)

    meas_noise = np.array(meas_noise, dtype=float)
    ou_sigma = np.array(ou_sigma, dtype=float)
    E1_vals = np.array(E1_vals, dtype=float)
    test_nrmse = np.array(test_nrmse, dtype=float)
    train_nrmse = np.array(train_nrmse, dtype=float)
    dma_last_cycles_nrmse = np.array(dma_last_cycles_nrmse, dtype=float)
    dma_moduli_rel_err = np.array(dma_moduli_rel_err, dtype=float)
    dma_Gp_rel_err = np.array(dma_Gp_rel_err, dtype=float)
    dma_Gpp_rel_err = np.array(dma_Gpp_rel_err, dtype=float)
    success = np.array(exact_match_flags, dtype=bool)

    # If DMA-specific nRMSE is present, clarify labels to reflect that the
    # "test" metric actually refers to nRMSE on the linearized stress over
    # the last cycles (rather than full stress trajectory).
    if np.any(np.isfinite(dma_last_cycles_nrmse)):
        y_label = "DMA last-cycles stress nRMSE"
        title_prefix = "DMA last-cycles stress nRMSE"
    else:
        y_label = "Test nRMSE"
        title_prefix = "Test nRMSE"

    _plot_noise_summaries(
        meas_noise,
        ou_sigma,
        test_nrmse,
        train_nrmse,
        success,
        out_dir,
        y_label=y_label,
        title_prefix=title_prefix,
    )
    _plot_E1_summaries(
        E1_vals,
        test_nrmse,
        train_nrmse,
        success,
        meas_noise,
        ou_sigma,
        out_dir,
        y_label=y_label,
        title_prefix=title_prefix,
    )

    # Additional DMA-focused summary plots (only if values exist)
    if np.any(np.isfinite(dma_moduli_rel_err)):
        _plot_noise_metric_summaries(meas_noise, ou_sigma, dma_moduli_rel_err, "DMA moduli rel. err", out_dir)
        _plot_E1_metric_summaries(E1_vals, dma_moduli_rel_err, "DMA moduli rel. err", meas_noise, ou_sigma, out_dir)
    if np.any(np.isfinite(dma_Gp_rel_err)):
        _plot_noise_metric_summaries(meas_noise, ou_sigma, dma_Gp_rel_err, "DMA G' rel. err", out_dir)
        _plot_E1_metric_summaries(E1_vals, dma_Gp_rel_err, "DMA G' rel. err", meas_noise, ou_sigma, out_dir)
    if np.any(np.isfinite(dma_Gpp_rel_err)):
        _plot_noise_metric_summaries(meas_noise, ou_sigma, dma_Gpp_rel_err, "DMA G'' rel. err", out_dir)
        _plot_E1_metric_summaries(E1_vals, dma_Gpp_rel_err, "DMA G'' rel. err", meas_noise, ou_sigma, out_dir)
    if np.any(np.isfinite(dma_last_cycles_nrmse)):
        _plot_noise_metric_summaries(meas_noise, ou_sigma, dma_last_cycles_nrmse, "DMA last-cycles nRMSE", out_dir)
        _plot_E1_metric_summaries(E1_vals, dma_last_cycles_nrmse, "DMA last-cycles nRMSE", meas_noise, ou_sigma, out_dir)

    if per_e1:
        E1_unique = np.unique(E1_vals)
        for e in E1_unique:
            mask = E1_vals == e
            sub_out = out_dir / f"E1_{e}"
            _plot_noise_summaries(
                meas_noise[mask],
                ou_sigma[mask],
                test_nrmse[mask],
                train_nrmse[mask],
                success[mask],
                sub_out,
                y_label=y_label,
                title_prefix=title_prefix,
            )
            _plot_E1_summaries(
                E1_vals[mask],
                test_nrmse[mask],
                train_nrmse[mask],
                success[mask],
                meas_noise[mask],
                ou_sigma[mask],
                sub_out,
                y_label=y_label,
                title_prefix=title_prefix,
            )
            if np.any(np.isfinite(dma_moduli_rel_err[mask])):
                _plot_noise_metric_summaries(meas_noise[mask], ou_sigma[mask], dma_moduli_rel_err[mask], "DMA moduli rel. err", sub_out)
                _plot_E1_metric_summaries(E1_vals[mask], dma_moduli_rel_err[mask], "DMA moduli rel. err", meas_noise[mask], ou_sigma[mask], sub_out)
            if np.any(np.isfinite(dma_Gp_rel_err[mask])):
                _plot_noise_metric_summaries(meas_noise[mask], ou_sigma[mask], dma_Gp_rel_err[mask], "DMA G' rel. err", sub_out)
                _plot_E1_metric_summaries(E1_vals[mask], dma_Gp_rel_err[mask], "DMA G' rel. err", meas_noise[mask], ou_sigma[mask], sub_out)
            if np.any(np.isfinite(dma_Gpp_rel_err[mask])):
                _plot_noise_metric_summaries(meas_noise[mask], ou_sigma[mask], dma_Gpp_rel_err[mask], "DMA G'' rel. err", sub_out)
                _plot_E1_metric_summaries(E1_vals[mask], dma_Gpp_rel_err[mask], "DMA G'' rel. err", meas_noise[mask], ou_sigma[mask], sub_out)
            if np.any(np.isfinite(dma_last_cycles_nrmse[mask])):
                _plot_noise_metric_summaries(meas_noise[mask], ou_sigma[mask], dma_last_cycles_nrmse[mask], "DMA last-cycles nRMSE", sub_out)
                _plot_E1_metric_summaries(E1_vals[mask], dma_last_cycles_nrmse[mask], "DMA last-cycles nRMSE", meas_noise[mask], ou_sigma[mask], sub_out)

