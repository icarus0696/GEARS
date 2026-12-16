import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from pathlib import Path
from typing import Dict, Any, Optional, Callable, List


def save_dataset_plots(data: Dict[str, np.ndarray], out_dir: Path, title_prefix: str = "",
                       amps: Optional[List[float]] = None, freqs: Optional[List[float]] = None,
                       E_inf: Optional[float] = None, E1: Optional[float] = None,
                       samples_list: Optional[List[tuple]] = None) -> None:
    """
    Save per-sample plots of strain and stress from a dataset dictionary.

    Creates one PNG file per sample showing strain ε(t) and stress σ(t) trajectories.
    Useful for visually inspecting generated or loaded datasets before training.

    Args:
        data: Dictionary containing:
            - 'time': (N,) time array
            - 'strain': (S, N) strain trajectories
            - 'stress_true': (S, N) ground-truth stress (optional)
            - 'stress_meas': (S, N) measured/noisy stress (optional)
        out_dir: Directory where PNG plots will be saved.
        title_prefix: Optional prefix for plot titles (e.g., potential name).
        amps: Optional list of amplitudes. If provided, included in filename and title.
        freqs: Optional list of frequencies. If provided, included in filename and title.
              Order assumed: for A in amps: for f in freqs (all freqs for each amp).

    Returns:
        None. Saves sample_XXX_A{amp}_f{freq}Hz.png files to out_dir.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    time_arr = data.get('time', None)
    strain = data.get('strain', None)
    stress_true = data.get('stress_true', None)
    stress_meas = data.get('stress_meas', None)
    mask = data.get('mask', None)

    z_true = data.get('z_true', None)

    time_list = data.get('time_list', None)
    strain_list = data.get('strain_list', None)
    stress_true_list = data.get('stress_true_list', None)
    stress_meas_list = data.get('stress_meas_list', None)
    z_true_list = data.get('z_true_list', None)

    # Helper function to get amp and freq for sample index j
    def get_amp_freq(j: int, amps_list: Optional[List[float]], freqs_list: Optional[List[float]]) -> tuple:
        """Calculate amplitude and frequency for sample index j."""
        # If samples_list is provided, use it directly (per-sample pairs)
        if samples_list is not None and j < len(samples_list):
            return float(samples_list[j][0]), float(samples_list[j][1])
        # Otherwise: Cartesian product order: for A in amps: for f in freqs
        if amps_list is None or freqs_list is None:
            return None, None
        n_freqs = len(freqs_list)
        amp_idx = j // n_freqs
        freq_idx = j % n_freqs
        if amp_idx < len(amps_list) and freq_idx < len(freqs_list):
            return amps_list[amp_idx], freqs_list[freq_idx]
        return None, None

    # Case 1: varlen lists available (no resampling)
    if time_list is not None and strain_list is not None:
        S = len(strain_list)
        for j in range(S):
            t = np.array(time_list[j])
            eps = np.array(strain_list[j])
            sig_true = np.array(stress_true_list[j]) if stress_true_list is not None else None
            sig_meas = np.array(stress_meas_list[j]) if stress_meas_list is not None else None

            # Get amplitude and frequency for this sample
            amp, freq = get_amp_freq(j, amps, freqs)

            # Compute driving force A(t) = E₁(ε − z) if z_true and E1 are available
            z_j = np.array(z_true_list[j]) if (z_true_list is not None and j < len(z_true_list)) else None
            A_j = E1 * (eps - z_j) if (z_j is not None and E1 is not None) else None
            n_rows = 3 if A_j is not None else 2

            fig, axs = plt.subplots(n_rows, 1, sharex=True, figsize=(8, 2.5 * n_rows))
            axs[0].plot(t, eps, color='tab:blue', lw=1.5)
            axs[0].set_ylabel('strain ε(t)')
            axs[0].grid(True, alpha=0.3)
            if sig_true is not None:
                axs[1].plot(t, sig_true, color='tab:green', lw=1.5, label='stress_true')
            if sig_meas is not None:
                axs[1].plot(t, sig_meas, color='tab:red', lw=1.0, alpha=0.7, label='stress_meas')
            axs[1].set_ylabel('stress σ(t)')
            axs[1].grid(True, alpha=0.3)
            if sig_true is not None or sig_meas is not None:
                axs[1].legend()
            if A_j is not None:
                axs[2].plot(t, A_j, color='tab:purple', lw=1.5, label='A = E₁(ε−z)')
                axs[2].set_ylabel('driving force A(t)')
                axs[2].grid(True, alpha=0.3)
                axs[2].legend()
            axs[-1].set_xlabel('time [s]')
            
            # Build title and filename with amp/freq info
            if amp is not None and freq is not None:
                title = f"{title_prefix} Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz)" if title_prefix else f"Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz)"
                filename = f"sample_{j:03d}_A{amp:.3f}_f{freq:.1f}Hz.png"
            else:
                title = f"{title_prefix} Sample {j:03d}" if title_prefix else f"Sample {j:03d}"
                filename = f"sample_{j:03d}.png"
            
            fig.suptitle(title)
            fig.tight_layout()
            fig.savefig(out_dir / filename, dpi=120)
            plt.close(fig)

            # Optional explicit hysteresis-loop plot: sigma vs epsilon
            if sig_true is not None or sig_meas is not None:
                fig2, ax2 = plt.subplots(figsize=(6.5, 5.0))
                if sig_true is not None:
                    ax2.plot(eps, sig_true, color='tab:green', lw=1.5, label='stress_true')
                if sig_meas is not None:
                    ax2.plot(eps, sig_meas, color='tab:red', lw=1.0, alpha=0.7, label='stress_meas')
                ax2.set_xlabel('strain ε')
                ax2.set_ylabel('stress σ')
                ax2.grid(True, alpha=0.3)
                ax2.legend()
                ax2.set_title(f"{title} – hysteresis loop")
                loop_name = filename.replace('.png', '_hloop.png')
                fig2.tight_layout()
                fig2.savefig(out_dir / loop_name, dpi=120)
                plt.close(fig2)
        return

    # Case 2: common grid (optionally with mask)
    if time_arr is None or strain is None:
        return
    S = strain.shape[0]
    # apply mask to hide invalid padded parts
    if mask is not None and mask.shape == strain.shape:
        strain = np.where(mask, strain, np.nan)
        if stress_true is not None:
            stress_true = np.where(mask, stress_true, np.nan)
        if stress_meas is not None:
            stress_meas = np.where(mask, stress_meas, np.nan)

    # Helper function to get amp and freq for sample index j
    def get_amp_freq(j: int, amps_list: Optional[List[float]], freqs_list: Optional[List[float]]) -> tuple:
        """Calculate amplitude and frequency for sample index j."""
        # If samples_list is provided, use it directly (per-sample pairs)
        if samples_list is not None and j < len(samples_list):
            return float(samples_list[j][0]), float(samples_list[j][1])
        # Otherwise: Cartesian product order: for A in amps: for f in freqs
        if amps_list is None or freqs_list is None:
            return None, None
        n_freqs = len(freqs_list)
        amp_idx = j // n_freqs
        freq_idx = j % n_freqs
        if amp_idx < len(amps_list) and freq_idx < len(freqs_list):
            return amps_list[amp_idx], freqs_list[freq_idx]
        return None, None

    for j in range(S):
        # Get amplitude and frequency for this sample
        amp, freq = get_amp_freq(j, amps, freqs)
        
        fig, axs = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
        axs[0].plot(time_arr, strain[j], color='tab:blue', lw=1.5)
        axs[0].set_ylabel('strain ε(t)')
        axs[0].grid(True, alpha=0.3)
        if stress_true is not None:
            axs[1].plot(time_arr, stress_true[j], color='tab:green', lw=1.5, label='stress_true')
        if stress_meas is not None:
            axs[1].plot(time_arr, stress_meas[j], color='tab:red', lw=1.0, alpha=0.7, label='stress_meas')
        axs[1].set_xlabel('time [s]')
        axs[1].set_ylabel('stress σ(t)')
        axs[1].grid(True, alpha=0.3)
        if stress_true is not None or stress_meas is not None:
            axs[1].legend()
        
        # Build title and filename with amp/freq info
        if amp is not None and freq is not None:
            title = f"{title_prefix} Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz)" if title_prefix else f"Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz)"
            filename = f"sample_{j:03d}_A{amp:.3f}_f{freq:.1f}Hz.png"
        else:
            title = f"{title_prefix} Sample {j:03d}" if title_prefix else f"Sample {j:03d}"
            filename = f"sample_{j:03d}.png"
        
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=120)
        plt.close(fig)

        # Optional explicit hysteresis-loop plot: sigma vs epsilon
        if stress_true is not None or stress_meas is not None:
            fig2, ax2 = plt.subplots(figsize=(6.5, 5.0))
            if stress_true is not None:
                ax2.plot(strain[j], stress_true[j], color='tab:green', lw=1.5, label='stress_true')
            if stress_meas is not None:
                ax2.plot(strain[j], stress_meas[j], color='tab:red', lw=1.0, alpha=0.7, label='stress_meas')
            ax2.set_xlabel('strain ε')
            ax2.set_ylabel('stress σ')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            ax2.set_title(f"{title} – hysteresis loop")
            loop_name = filename.replace('.png', '_hloop.png')
            fig2.tight_layout()
            fig2.savefig(out_dir / loop_name, dpi=120)
            plt.close(fig2)


def save_result_plots(
    out_dir: Path,
    time_arr,
    strain,
    stress_meas,
    stress_pred,
    z_recon,
    z_pred,
    A_recon,
    phi_expr: sp.Expr,
    E1: float,
    phi_true_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    sample_indices: Optional[List[int]] = None,
    title_prefix: str = "",
    phi_pop_final_expr: Optional[sp.Expr] = None,
    stress_pred_pop=None,
    z_pred_pop=None,
    A_pred_pop=None,
    amps: Optional[List[float]] = None,
    freqs: Optional[List[float]] = None,
    samples_list: Optional[List[tuple]] = None,
) -> None:
    """
    Save comparison plots after symbolic regression completes.

    Generates five types of plots:
      1. stress_comparison_*.png: Experimental vs predicted stress per sample
      2. z_comparison_*.png: Reconstructed vs predicted internal variable z per sample
      3. A_comparison_*.png: Reconstructed vs predicted driving force A per sample
      4. potential_comparison.png: Discovered φ*(A) vs true potential (global)
      5. flow_rule_comparison.png: Discovered dφ*/dA vs true flow rule (global)

    Both the "best overall" (best ever found) and "best final population" expressions
    are shown in the potential and flow rule plots for comparison.

    Args:
        out_dir: Directory where to save plots.
        time_arr: (N,) time array.
        strain: (S, N) strain trajectories.
        stress_meas: (S, N) measured/experimental stress.
        stress_pred: (S, N) predicted stress from rollout with best expression.
        z_recon: (S, N) reconstructed internal variable from data.
        z_pred: (S, N) predicted internal variable from rollout.
        A_recon: (S, N) reconstructed driving force A = E1*(ε - z_recon).
        phi_expr: SymPy expression for discovered φ*(A) - best overall.
        E1: Elastic modulus for computing A_pred = E1*(ε - z_pred).
        phi_true_fn: Optional callable for true φ*(A) for comparison.
        sample_indices: Which samples to plot (default: first 5).
        title_prefix: Prefix for plot titles (e.g., potential kind).
        phi_pop_final_expr: Optional SymPy expression for best of final population.

    Returns:
        None. Saves PNG files to out_dir.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Normalize inputs to list mode if needed
    is_list = isinstance(time_arr, list)
    if is_list:
        S = len(strain)
    else:
        S = strain.shape[0]
    if sample_indices is None:
        sample_indices = list(range(S))
    
    # Helper function to get amp and freq for sample index j
    def get_amp_freq(j: int, amps_list: Optional[List[float]], freqs_list: Optional[List[float]]) -> tuple:
        """Calculate amplitude and frequency for sample index j."""
        if samples_list is not None and j < len(samples_list):
            return float(samples_list[j][0]), float(samples_list[j][1])
        if amps_list is None or freqs_list is None:
            return None, None
        n_freqs = len(freqs_list)
        amp_idx = j // n_freqs
        freq_idx = j % n_freqs
        if amp_idx < len(amps_list) and freq_idx < len(freqs_list):
            return amps_list[amp_idx], freqs_list[freq_idx]
        return None, None

    # Compute A_pred from z_pred: A_pred = E1 * (ε - z_pred)
    A_pred = E1 * (strain - z_pred) if not is_list else [E1 * (strain[j] - z_pred[j]) for j in range(S)]

    # Create lambdified version of discovered potential
    A_sym = sp.Symbol('A', real=True)
    try:
        phi_discovered_fn = sp.lambdify(A_sym, phi_expr, modules=['numpy'])
    except Exception:
        phi_discovered_fn = lambda a: np.zeros_like(a)

    # --- Per-sample plots ---
    for j in sample_indices:
        # Get amplitude and frequency for this sample
        amp, freq = get_amp_freq(j, amps, freqs)
        
        t_j = time_arr[j] if is_list else time_arr
        
        # Build suffix for filename and title
        if amp is not None and freq is not None:
            suffix = f"_A{amp:.3f}_f{freq:.1f}Hz"
            title_suffix = f" (A={amp:.3f}, f={freq:.1f} Hz)"
        else:
            suffix = ""
            title_suffix = ""
        
        # 1. Stress comparison
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_j, stress_meas[j], 'b-', lw=1.5, label='Experimental σ')
        ax.plot(t_j, stress_pred[j], 'r--', lw=1.5, label='Predicted σ')
        if stress_pred_pop is not None:
            ax.plot(t_j, stress_pred_pop[j], 'm-.', lw=1.2, label='Predicted σ (final pop best)')
        ax.set_xlabel('time [s]')
        ax.set_ylabel('stress σ(t)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{title_prefix} Sample {j:03d}{title_suffix} - Stress Comparison')
        fig.tight_layout()
        fig.savefig(out_dir / f'stress_comparison_{j:03d}{suffix}.png', dpi=150)
        plt.close(fig)

        # 2. Internal variable z comparison
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_j, z_recon[j], 'b-', lw=1.5, label='Reconstructed z')
        ax.plot(t_j, z_pred[j], 'r--', lw=1.5, label='Predicted z')
        if z_pred_pop is not None:
            ax.plot(t_j, z_pred_pop[j], 'm-.', lw=1.2, label='Predicted z (final pop best)')
        ax.set_xlabel('time [s]')
        ax.set_ylabel('internal variable z(t)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{title_prefix} Sample {j:03d}{title_suffix} - Internal Variable z')
        fig.tight_layout()
        fig.savefig(out_dir / f'z_comparison_{j:03d}{suffix}.png', dpi=150)
        plt.close(fig)

        # 3. Driving force A comparison
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_j, A_recon[j], 'b-', lw=1.5, label='Reconstructed A')
        ax.plot(t_j, A_pred[j], 'r--', lw=1.5, label='Predicted A')
        if A_pred_pop is not None:
            ax.plot(t_j, A_pred_pop[j], 'm-.', lw=1.2, label='Predicted A (final pop best)')
        ax.set_xlabel('time [s]')
        ax.set_ylabel('driving force A(t)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{title_prefix} Sample {j:03d}{title_suffix} - Driving Force A')
        fig.tight_layout()
        fig.savefig(out_dir / f'A_comparison_{j:03d}{suffix}.png', dpi=150)
        plt.close(fig)

        # 4. Strain–stress hysteresis loop (same data as loaded + predicted)
        eps_j = np.asarray(strain[j])
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(eps_j, stress_meas[j], 'b-', lw=1.5, label='Experimental (from data)')
        ax.plot(eps_j, stress_pred[j], 'r--', lw=1.5, label='Predicted')
        if stress_pred_pop is not None:
            ax.plot(eps_j, stress_pred_pop[j], 'm-.', lw=1.2, label='Predicted (final pop best)')
        ax.set_xlabel('strain ε')
        ax.set_ylabel('stress σ')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title(f'{title_prefix} Sample {j:03d}{title_suffix} - Strain–stress hysteresis')
        fig.tight_layout()
        fig.savefig(out_dir / f'hysteresis_loop_{j:03d}{suffix}.png', dpi=150)
        plt.close(fig)

    # --- Global potential plot ---
    # Collect all A values to define range
    if is_list:
        A_all = np.concatenate([np.ravel(a) for a in A_recon])
    else:
        A_all = A_recon.flatten()
    A_min, A_max = np.percentile(A_all, [1, 99])
    A_range = np.linspace(A_min * 1.2, A_max * 1.2, 500)

    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Best Overall potential (solid red)
    try:
        phi_disc_vals = phi_discovered_fn(A_range)
        phi_disc_vals = phi_disc_vals - phi_discovered_fn(np.array([0.0]))[0]
        label_overall = str(sp.simplify(phi_expr))
        if len(label_overall) > 60:
            label_overall = label_overall[:57] + "..."
        ax.plot(A_range, phi_disc_vals, 'r-', lw=2.5, label=f'Best Overall: {label_overall}')
    except Exception as e:
        ax.text(0.5, 0.6, f'Error evaluating best overall φ*: {e}', transform=ax.transAxes)

    # Best of Final Population (dashed orange) - if different from best overall
    if phi_pop_final_expr is not None and str(phi_pop_final_expr) != str(phi_expr):
        try:
            phi_pop_fn = sp.lambdify(A_sym, phi_pop_final_expr, modules=['numpy'])
            phi_pop_vals = phi_pop_fn(A_range)
            phi_pop_vals = phi_pop_vals - phi_pop_fn(np.array([0.0]))[0]
            label_pop = str(sp.simplify(phi_pop_final_expr))
            if len(label_pop) > 60:
                label_pop = label_pop[:57] + "..."
            ax.plot(A_range, phi_pop_vals, 'orange', ls='--', lw=2, label=f'Final Pop Best: {label_pop}')
        except Exception:
            pass

    # True potential (if provided) - dashed blue
    if phi_true_fn is not None:
        try:
            phi_true_vals = phi_true_fn(A_range)
            phi_true_vals = phi_true_vals - phi_true_fn(np.array([0.0]))[0]
            ax.plot(A_range, phi_true_vals, 'b--', lw=2, label='True φ*(A)')
        except Exception:
            pass

    ax.set_xlabel('A (driving force)')
    ax.set_ylabel('φ*(A)')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title(f'{title_prefix} Dissipation Potential φ*(A)')
    fig.tight_layout()
    fig.savefig(out_dir / 'potential_comparison.png', dpi=150)
    plt.close(fig)

    # --- Flow rule comparison ---
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Best Overall flow rule (solid red)
    dphi_expr = sp.diff(phi_expr, A_sym)
    try:
        dphi_discovered_fn = sp.lambdify(A_sym, dphi_expr, modules=['numpy'])
        dphi_disc_vals = dphi_discovered_fn(A_range)
        label_flow = str(sp.simplify(dphi_expr))
        if len(label_flow) > 60:
            label_flow = label_flow[:57] + "..."
        ax.plot(A_range, dphi_disc_vals, 'r-', lw=2.5, label=f'Best Overall: ż = {label_flow}')
    except Exception as e:
        ax.text(0.5, 0.6, f'Error evaluating best overall dφ*/dA: {e}', transform=ax.transAxes)

    # Best of Final Population flow rule (dashed orange)
    if phi_pop_final_expr is not None and str(phi_pop_final_expr) != str(phi_expr):
        try:
            dphi_pop_expr = sp.diff(phi_pop_final_expr, A_sym)
            dphi_pop_fn = sp.lambdify(A_sym, dphi_pop_expr, modules=['numpy'])
            dphi_pop_vals = dphi_pop_fn(A_range)
            label_flow_pop = str(sp.simplify(dphi_pop_expr))
            if len(label_flow_pop) > 60:
                label_flow_pop = label_flow_pop[:57] + "..."
            ax.plot(A_range, dphi_pop_vals, 'orange', ls='--', lw=2, label=f'Final Pop Best: ż = {label_flow_pop}')
        except Exception:
            pass

    # True flow rule (numerical derivative of true potential)
    if phi_true_fn is not None:
        try:
            h = (A_range[1] - A_range[0])
            phi_true_vals = phi_true_fn(A_range)
            dphi_true_vals = np.gradient(phi_true_vals, h)
            ax.plot(A_range, dphi_true_vals, 'b--', lw=2, label='True dφ*/dA')
        except Exception:
            pass

    ax.set_xlabel('A (driving force)')
    ax.set_ylabel('dφ*/dA = ż')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_title(f'{title_prefix} Flow Rule dφ*/dA')
    fig.tight_layout()
    fig.savefig(out_dir / 'flow_rule_comparison.png', dpi=150)
    plt.close(fig)

    print(f"Saved result plots to: {out_dir}")


