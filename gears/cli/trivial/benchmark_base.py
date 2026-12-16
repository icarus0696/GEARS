"""
Base benchmark functionality shared across different potential types.

This module provides the core benchmark logic that can be reused for any
dissipation potential (quadratic, eyring_cosh, etc.) by passing the
appropriate phi_kind and phi_params.
"""
import json
import time
import multiprocessing
import signal
import sys
import random
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from contextlib import redirect_stdout, redirect_stderr
import numpy as np

# Configure multiprocessing for Windows compatibility
# On Windows, multiprocessing uses 'spawn' and needs to know the Python executable path
if sys.platform == 'win32':
    # Ensure multiprocessing uses the current Python executable
    # This fixes issues when running from Start-Process where the Python path might not be found correctly
    python_exe = None
    
    # First, try to use sys.executable
    if sys.executable:
        python_exe = os.path.abspath(sys.executable)
        if os.path.exists(python_exe):
            if hasattr(multiprocessing, 'set_executable'):
                multiprocessing.set_executable(python_exe)
    
    # If that didn't work, try to find python.exe in venv
    if not python_exe or not os.path.exists(python_exe):
        # Try to find .venv\Scripts\python.exe relative to current working directory
        cwd = os.getcwd()
        venv_python = os.path.join(cwd, '.venv', 'Scripts', 'python.exe')
        if os.path.exists(venv_python):
            python_exe = os.path.abspath(venv_python)
            if hasattr(multiprocessing, 'set_executable'):
                multiprocessing.set_executable(python_exe)
    
    # Also set environment variable as backup (multiprocessing may check this)
    if python_exe and os.path.exists(python_exe):
        os.environ['PYTHON_EXECUTABLE'] = python_exe

# Global variable to store the pool for signal handling
_current_pool = None

def _signal_handler(signum, frame):
    """Handle SIGTERM and SIGINT to gracefully terminate the pool."""
    global _current_pool
    if _current_pool is not None:
        print("\n[INTERRUPTED] Received signal. Terminating workers...", file=sys.stderr)
        _current_pool.terminate()
        _current_pool.join(timeout=5)
        print("[INTERRUPTED] Workers terminated.", file=sys.stderr)
    sys.exit(130 if signum == signal.SIGINT else 0)

from gears.data.generators import (
    generate_viscoelastic_data,
    generate_viscoelastic_data_varlen,
    generate_viscoelastic_data_varlen_list
)
from gears.data.dma_analysis import (
    extract_dma_moduli_fft,
    compute_relative_error,
    reconstruct_linear_stress,
    plot_dma_moduli,
)
from gears.train.sr_baseline import BaselineConfig, run_gplearn_baseline
from gears.utils.plotting import save_dataset_plots
from gears.utils.statistics import make_summary_plots
from gears.utils.expression_comparison import compare_expressions_across_runs
from gears.utils.run_signature import log_run_signature


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _resolve_dma_ppc(preset: Optional[Dict[str, Any]], integrator: str) -> int:
    """Resolve DMA points-per-cycle from preset, keyed by integrator.

    Defaults keep backward compatibility with the historical choice:
    - Euler: 256 points/cycle
    - RK4:   128 points/cycle

    If a legacy key `dma_ppc` is present it is used as a fallback.
    """
    preset = preset or {}
    integrator_norm = (integrator or 'rk4').lower()
    legacy = preset.get('dma_ppc', None)
    if integrator_norm == 'euler':
        return int(preset.get('dma_ppc_euler', legacy if legacy is not None else 256))
    return int(preset.get('dma_ppc_rk4', legacy if legacy is not None else 128))


def _resolve_dma_dt_max_tau_divisors(preset: Optional[Dict[str, Any]]) -> tuple[float, float]:
    """Resolve dt cap divisors for dt_max = tau/divisor.

    Defaults match historical conservative behavior:
    - Euler divisor: 8  => dt_max = tau/8
    - RK4 divisor:   4  => dt_max = tau/4
    """
    preset = preset or {}
    div_euler = float(preset.get('dma_dt_max_tau_divisor_euler', 8.0))
    div_rk4 = float(preset.get('dma_dt_max_tau_divisor_rk4', 4.0))
    if div_euler <= 0:
        div_euler = 8.0
    if div_rk4 <= 0:
        div_rk4 = 4.0
    return div_euler, div_rk4


def _generate_with_convergence(
    amps: List[float],
    freqs: List[float],
    E_inf: float,
    E1: float,
    phi_kind: str,
    phi_params: Dict[str, Any],
    meas_noise: float,
    ou_sigma: float,
    seed: int,
    offset: float,
    ppc: int = 128,
    integrator: str = 'rk4',
    dt_max_tau_divisor_euler: float = 8.0,
    dt_max_tau_divisor_rk4: float = 4.0,
    tol: float = 0.05,  # 5% relative error (aligned with DMAConfig.adaptive_tol)
    min_cycles: int = 3,
    max_cycles: int = 50  # Maximum cycles to try before giving up
) -> int:
    """
    Generate data iteratively, increasing cycles until moduli converge.
    
    For DMA analysis, we need steady-state conditions. This function generates
    a test sample with increasing cycles until the storage and loss moduli
    converge, then returns the number of cycles needed.
    
    The test uses the worst-case (amp, freq) pair: max amplitude and min
    frequency. Lower frequencies need more cycles because the transient
    decay time tau = eta/E1 is fixed while T = cycles/f must exceed tau.
    Higher amplitudes may need more cycles for nonlinear potentials.
    
    Args:
        amps: List of amplitudes
        freqs: List of frequencies
        E_inf, E1: Material parameters
        phi_kind: Potential type (e.g., 'quadratic', 'eyring_cosh')
        phi_params: Potential parameters (e.g., {'eta': eta} or {'c': c, 'a': a})
        meas_noise, ou_sigma: Noise parameters
        seed: Random seed
        offset: Strain offset
        tol: Convergence tolerance (default: 0.02 = 2%)
        min_cycles: Minimum cycles to start with (default: 3)
        max_cycles: Maximum cycles to try (default: 50)
    
    Returns:
        Number of cycles needed for convergence
    """
    # Use worst-case (amp, freq) pair for convergence testing:
    # - max(freqs): higher frequency requires more *cycles* to reach steady
    #   state because each cycle is shorter while the transient decay time
    #   tau_eff is fixed (T_total = cycles/f must exceed ~5·tau_eff).
    # - max(amps): for nonlinear potentials, larger amplitudes slow relaxation.
    test_amp = max(amps) if amps else 0.01
    test_freq = max(freqs) if freqs else 1.0
    ppc = int(ppc)
    # Cap dt for stability/accuracy.  For nonlinear potentials (e.g. abs_power
    # q<2) the effective tau is much smaller than eta/E1; _effective_tau
    # accounts for this.
    from gears.data.generators import _effective_tau
    eta = float(phi_params.get('eta', 1.0)) if phi_params else 1.0
    tau = _effective_tau(phi_kind, phi_params, E1, eta, amps)
    use_euler = (integrator or 'rk4').lower() == 'euler'
    div_euler = float(dt_max_tau_divisor_euler) if float(dt_max_tau_divisor_euler) > 0 else 8.0
    div_rk4 = float(dt_max_tau_divisor_rk4) if float(dt_max_tau_divisor_rk4) > 0 else 4.0
    dt_max = tau / div_euler if use_euler else tau / div_rk4

    n_cycles = min_cycles
    prev_G_prime, prev_G_double_prime = None, None
    prev_sigma_0 = None

    while n_cycles <= max_cycles:
        # Generate test data with n_cycles
        T_test = n_cycles / test_freq
        dt_test = 1.0 / (ppc * test_freq)
        dt_test = min(dt_test, dt_max)
        N_test = int(np.floor(T_test / dt_test)) + 1
        t_test = np.linspace(0.0, dt_test * (N_test - 1), N_test)
        strain_test = offset + test_amp * np.sin(2.0 * np.pi * test_freq * t_test)
        
        # Generate single sample
        data_test = generate_viscoelastic_data(
            T=T_test, num_time_points=N_test, num_samples=1,
            E_inf=E_inf, E1=E1, eta=1.0,
            phi_kind=phi_kind, phi_params=phi_params,
            strain_all=np.array([strain_test]),
            use_process_noise=(ou_sigma > 0.0), ou_rate=1.0, ou_sigma=ou_sigma,
            meas_stress_std=meas_noise, base_seed=seed,
            integrator=integrator
        )
        
        # Calculate moduli using last 2 cycles (match dma_use_last_cycles default)
        time_test = data_test['time']
        strain_test_arr = data_test['strain'][0]
        stress_test_arr = data_test['stress_meas'][0]
        
        sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
            time_test, strain_test_arr, stress_test_arr, test_freq,
            use_last_cycles=2, window='hanning'
        )
        
        # Check convergence: G', G'' AND sigma_0.
        # sigma_0 (DC offset) captures residual transient drift that the
        # first-harmonic moduli miss; without this check the cycle count can
        # be set too low for high-frequency samples with slow nonlinear
        # relaxation (q < 2, large amplitude).
        if prev_G_prime is not None:
            storage_error = compute_relative_error(G_prime, prev_G_prime)
            loss_error = compute_relative_error(G_double_prime, prev_G_double_prime)
            # For σ₀ use absolute tolerance relative to peak stress amplitude
            stress_peak = abs(E_inf * test_amp + E1 * test_amp)  # upper bound
            sigma_0_ok = abs(sigma_0 - prev_sigma_0) < tol * max(stress_peak, 1e-6)
            
            if storage_error < tol and loss_error < tol and sigma_0_ok:
                # Converged! Return this number of cycles
                return n_cycles
        
        # Not converged, try with more cycles
        prev_G_prime, prev_G_double_prime = G_prime, G_double_prime
        prev_sigma_0 = sigma_0
        n_cycles += 1
    
    # Reached max_cycles without convergence, return max_cycles
    return max_cycles


def save_npz_dataset(out_path: Path, data: dict, meta: dict):
    """Save dataset to compressed NPZ file with metadata as JSON string."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    if data.get('time') is not None:
        payload['time'] = data.get('time')
    if data.get('strain') is not None:
        payload['strain'] = data.get('strain')
    if data.get('stress_true') is not None:
        payload['stress_true'] = data.get('stress_true')
    if data.get('stress_meas') is not None:
        payload['stress_meas'] = data.get('stress_meas')
    if data.get('z_true') is not None:
        payload['z_true'] = data.get('z_true')
    if data.get('mask') is not None:
        payload['mask'] = data.get('mask')
    # Lists (object dtype) for varlen without resampling
    for key in ['time_list', 'strain_list', 'stress_true_list', 'stress_meas_list', 'z_true_list']:
        val = data.get(key)
        if val is not None:
            payload[key] = np.array(val, dtype=object)
    payload['meta'] = json.dumps(meta)
    np.savez_compressed(out_path, **payload)


def _plot_dma_from_saved(raw_ds_path: Path, dma_ds_path: Path):
    """
    Generate DMA storage/loss plots from the DMA-processed dataset, using
    the moduli already computed and stored in dma_processing. This avoids
    re-running DMA extraction and keeps plotting consistent with training.
    """
    try:
        data = np.load(dma_ds_path, allow_pickle=True)
        meta_raw = data['meta']
        if isinstance(meta_raw, np.ndarray):
            meta_raw = meta_raw.item()
        if isinstance(meta_raw, bytes):
            meta_raw = meta_raw.decode('utf-8')
        dma_meta = json.loads(meta_raw)
    except Exception as e:
        print(f"[DMA] WARNING: Failed to load DMA dataset for plotting: {e}")
        return

    dma_proc = dma_meta.get('dma_processing', {})
    freqs = dma_proc.get('freqs_hz', [])
    amps = dma_proc.get('amps', [])
    Gp = dma_proc.get('G_prime', [])
    Gpp = dma_proc.get('G_double_prime', [])

    if not (len(freqs) and len(amps) and len(Gp) and len(Gpp)):
        print("[DMA] WARNING: dma_processing missing or incomplete; skipping DMA moduli plots.")
        return

    freqs = np.array(freqs, dtype=float)
    amps = np.array(amps, dtype=float)
    Gp = np.array(Gp, dtype=float)
    Gpp = np.array(Gpp, dtype=float)

    # Match the original process_dataset_dma naming: <stem>_dma_plots under the
    # same output directory used for datasets.
    stem = raw_ds_path.stem
    dma_plots_dir = raw_ds_path.parent / f"{stem}_dma_plots"
    dma_plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        plot_dma_moduli(
            freqs=freqs.tolist(),
            amps=amps.tolist(),
            G_prime=Gp.tolist(),
            G_double_prime=Gpp.tolist(),
            output_path=dma_plots_dir / "moduli_vs_amplitude_frequency.png",
        )
    except Exception as e:
        print(f"[DMA] WARNING: Failed to generate DMA moduli plot from saved data: {e}")


def _build_dma_dataset_from_generated(
    ds_path: Path,
    data: dict,
    meta: dict,
    freqs: np.ndarray,
    amps: np.ndarray,
    E_inf: float,
    E1: float,
    use_last_cycles: int = 2,
) -> Path:
    """
    Build a DMA-processed dataset directly from the generated data,
    using the same local DMA extraction logic as in the adaptive
    generation step (extract_dma_moduli_fft on the last
    `use_last_cycles` cycles with a Hanning window), avoiding the
    additional 3/4/5-cycles steady-state analysis in process_dataset_dma.
    """
    sigma_0_list = []
    G_prime_list = []
    G_double_prime_list = []
    # Per-sample sinusoid parameters (same order as stored in the dataset arrays)
    freqs_per_sample = []
    amps_per_sample = []

    # Common-grid format
    if 'time' in data and 'strain' in data and 'stress_meas' in data:
        time = data['time']
        strain = data['strain']
        stress_meas = data['stress_meas']

        S = strain.shape[0]
        stress_dma = np.zeros_like(stress_meas)
        z_dma = np.zeros_like(stress_meas)

        for j in range(S):
            eps_j = strain[j]
            sig_j = stress_meas[j]

            # Map sample index to (freq, amp) pattern, consistent with meta['sinusoid']
            if len(freqs) == 1:
                freq_j = float(freqs[0])
                amp_j = float(amps[j] if j < len(amps) else amps[0])
            elif len(amps) == 1:
                amp_j = float(amps[0])
                freq_j = float(freqs[j] if j < len(freqs) else freqs[0])
            else:
                num_freqs = len(freqs)
                freq_idx = j % num_freqs
                amp_idx = j // num_freqs
                freq_j = float(freqs[freq_idx] if freq_idx < len(freqs) else freqs[0])
                amp_j = float(amps[amp_idx] if amp_idx < len(amps) else amps[0])

            if freq_j <= 0 or not np.isfinite(freq_j):
                freq_j = 1.0

            freqs_per_sample.append(float(freq_j))
            amps_per_sample.append(float(amp_j))

            try:
                sigma_0, Gp, Gpp = extract_dma_moduli_fft(
                    time, eps_j, sig_j, freq_j,
                    use_last_cycles=use_last_cycles,
                    window='hanning'
                )
                sigma_0_list.append(float(sigma_0))
                G_prime_list.append(float(Gp))
                G_double_prime_list.append(float(Gpp))

                stress_lin = reconstruct_linear_stress(
                    time, eps_j, sigma_0, Gp, Gpp, freq_j
                )
                if not np.all(np.isfinite(stress_lin)):
                    stress_lin = sig_j.copy()

                stress_dma[j] = stress_lin
                z_dma[j] = eps_j - (stress_lin - E_inf * eps_j) / E1
            except Exception:
                stress_dma[j] = sig_j.copy()
                z_dma[j] = eps_j.copy()
                sigma_0_list.append(float(np.mean(sig_j)))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)

        dma_data = {
            'time': time,
            'strain': strain,
            'stress_true': stress_dma,
            'stress_meas': stress_dma,
            'z_true': z_dma,
        }
        if 'mask' in data and data.get('mask') is not None:
            dma_data['mask'] = data['mask']

    # Varlen list format
    elif 'time_list' in data and 'strain_list' in data and 'stress_meas_list' in data:
        time_list = [np.asarray(row, dtype=float) for row in data['time_list']]
        strain_list = [np.asarray(row, dtype=float) for row in data['strain_list']]
        stress_meas_list = [np.asarray(row, dtype=float) for row in data['stress_meas_list']]

        S = len(strain_list)
        stress_dma_list = []
        z_dma_list = []

        for j in range(S):
            t_j = time_list[j]
            eps_j = strain_list[j]
            sig_j = stress_meas_list[j]

            if len(freqs) == 1:
                freq_j = float(freqs[0])
                amp_j = float(amps[j] if j < len(amps) else amps[0])
            elif len(amps) == 1:
                amp_j = float(amps[0])
                freq_j = float(freqs[j] if j < len(freqs) else freqs[0])
            else:
                num_freqs = len(freqs)
                freq_idx = j % num_freqs
                amp_idx = j // num_freqs
                freq_j = float(freqs[freq_idx] if freq_idx < len(freqs) else freqs[0])
                amp_j = float(amps[amp_idx] if amp_idx < len(amps) else amps[0])

            if freq_j <= 0 or not np.isfinite(freq_j):
                freq_j = 1.0

            freqs_per_sample.append(float(freq_j))
            amps_per_sample.append(float(amp_j))

            try:
                sigma_0, Gp, Gpp = extract_dma_moduli_fft(
                    t_j, eps_j, sig_j, freq_j,
                    use_last_cycles=use_last_cycles,
                    window='hanning'
                )
                sigma_0_list.append(float(sigma_0))
                G_prime_list.append(float(Gp))
                G_double_prime_list.append(float(Gpp))

                stress_lin = reconstruct_linear_stress(
                    t_j, eps_j, sigma_0, Gp, Gpp, freq_j
                )
                if not np.all(np.isfinite(stress_lin)):
                    stress_lin = sig_j.copy()

                stress_dma_list.append(stress_lin)
                z_dma = eps_j - (stress_lin - E_inf * eps_j) / E1
                z_dma_list.append(z_dma)
            except Exception:
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(float(np.mean(sig_j)))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)

        dma_data = {
            'time_list': np.array(time_list, dtype=object),
            'strain_list': np.array(strain_list, dtype=object),
            'stress_true_list': np.array(stress_dma_list, dtype=object),
            'stress_meas_list': np.array(stress_dma_list, dtype=object),
            'z_true_list': np.array(z_dma_list, dtype=object),
        }
    else:
        # Unknown format: fall back to original dataset
        print("[DMA] WARNING: Unknown data format for DMA conversion. Using original dataset.")
        return ds_path

    # Build DMA metadata mirroring process_dataset_dma, but using our moduli
    dma_meta = meta.copy()
    dma_meta['dma_processing'] = {
        'method': f'fft_last_{use_last_cycles}_cycles',
        'sigma_0': sigma_0_list,
        'G_prime': G_prime_list,
        'G_double_prime': G_double_prime_list,
        # IMPORTANT: store per-sample freq/amp (length == num_samples) so
        # downstream evaluation uses the correct frequency per trajectory.
        'freqs_hz': freqs_per_sample,
        'amps': amps_per_sample,
    }
    dma_meta['note'] = 'Linearized DMA data (first harmonic only, direct from generation)'

    # Choose output path: original stem + '_dma'
    stem = ds_path.stem
    output_path = ds_path.with_name(f"{stem}_dma.npz")
    save_npz_dataset(output_path, dma_data, dma_meta)

    return output_path


def run_single_config(
    phi_kind: str,
    phi_params: Dict[str, Any],
    potential_name: str,  # e.g., 'quadratic', 'eyring_cosh' - for file naming
    E_inf: float,
    E1: float,
    meas_noise: float,
    S: int,
    ts: str,
    run_id: str,
    seed: int = 42,
    preset: Optional[Dict[str, Any]] = None,
    amps_list: Optional[List[float]] = None,
    freqs_list: Optional[List[float]] = None,
    samples_list: Optional[List[tuple]] = None,  # [(amp, freq), ...] bypasses amps×freqs Cartesian product
    link_cycles_to_freq: bool = True,
    resample_common_grid: bool = False,
    ou_sigma_val: float = 0.0,
    base_results_dir: Optional[Path] = None,
    base_data_dir: Optional[Path] = None,
    trial_number: Optional[int] = None,
    dma: bool = False,
    force_hysteresis: bool = False,
    waveform: str = 'sin',
    trial_log_file: Optional[Path] = None,
    training_integrator: str = 'euler',
    data_integrator: str = 'rk4',
    plotting_integrator: str = 'rk4',
    fitness_timeout: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run a single benchmark configuration and return results.

    Args:
        phi_kind: Potential type (e.g., 'quadratic', 'eyring_cosh')
        phi_params: Potential parameters dict
        potential_name: Name for file naming (e.g., 'quadratic', 'eyring_cosh')
        preset: Optional dict of GP parameters from presets.py
        base_results_dir: Optional base directory for results. If provided, individual
                         run directories will be created inside this directory.
        trial_number: Optional trial number (for Monte Carlo mode). Added to results dict.
                      Data files are always saved in data/benchmarks/ (standard location).
        trial_log_file: Optional path to log file for this trial. If provided, all stdout/stderr
                       will be redirected to this file.
    """
    ou_sigma = float(ou_sigma_val)  # Process noise (OU)

    # Set random seed at the very beginning to ensure reproducibility
    # This is critical for Monte Carlo trials to have different results
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)

    # Redirect stdout/stderr to trial log file if provided
    if trial_log_file is not None:
        trial_log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file_handle = open(trial_log_file, 'w', encoding='utf-8')
        stdout_ctx = redirect_stdout(log_file_handle)
        stderr_ctx = redirect_stderr(log_file_handle)
        stdout_ctx.__enter__()
        stderr_ctx.__enter__()
    else:
        log_file_handle = None
        stdout_ctx = None
        stderr_ctx = None

    try:
        # Signature block: command + environment + resolved specs.
        # Printed after redirect so it lands in the per-trial log file.
        log_run_signature(
            print,
            title="TRIAL",
            items={
                'phi_kind': phi_kind,
                'potential_name': potential_name,
                'phi_params': phi_params,
                'seed': seed,
                'E_inf': E_inf,
                'E1': E1,
                'meas_noise': meas_noise,
                'ou_sigma': ou_sigma,
                'dma': dma,
                'training_integrator': training_integrator,
                'data_integrator': data_integrator,
                'plotting_integrator': plotting_integrator,
                'freqs_list': freqs_list,
                'amps_list': amps_list,
                'S': S,
                'link_cycles_to_freq': link_cycles_to_freq,
                'resample_common_grid': resample_common_grid,
                'fitness_timeout': fitness_timeout,
                'trial_number': trial_number,
                'run_id': run_id,
                'timestamp': ts,
                'preset': preset or {},
            },
        )

        # --- Strain design: support multiple amplitudes and frequencies ---
        # If samples_list is provided, use it directly (list of (amp, freq) pairs).
        # Otherwise, build Cartesian product from amps_list × freqs_list.
        if samples_list is not None:
            # Extract unique amps and freqs for metadata, but the actual per-sample
            # pairs are passed to the generator via the samples_list path.
            _amps_from_samples = [s[0] for s in samples_list]
            _freqs_from_samples = [s[1] for s in samples_list]
            amps = np.array(sorted(set(_amps_from_samples)), dtype=float)
            freqs = np.array(sorted(set(_freqs_from_samples)), dtype=float)
        else:
            # Default: keep backward-compatible values
            freqs = np.array(freqs_list if freqs_list is not None else [1.0], dtype=float)
            amps = np.array(amps_list if amps_list is not None else np.linspace(0.01, 0.05, S), dtype=float)

        # For DMA analysis, generate iteratively until moduli converge.
        # ppc and dt_max cap are preset-configurable.
        ppc = _resolve_dma_ppc(preset, data_integrator)
        div_euler, div_rk4 = _resolve_dma_dt_max_tau_divisors(preset)
        offset = 0.00  # strain bias to stay away from A≈0
        
        if dma or force_hysteresis:
            # Iterative generation: start with 3 cycles, increase until convergence
            cycles = _generate_with_convergence(
                amps=amps.tolist(), freqs=freqs.tolist(),
                E_inf=E_inf, E1=E1, phi_kind=phi_kind, phi_params=phi_params,
                meas_noise=meas_noise, ou_sigma=ou_sigma, seed=seed, offset=offset,
                ppc=ppc,
                integrator=data_integrator,
                dt_max_tau_divisor_euler=div_euler,
                dt_max_tau_divisor_rk4=div_rk4,
            )
        else:
            cycles = 5

        # --- Data generation: three strategies for handling multi-frequency DMA ---
        #
        # ACTIVE PATH (paper Sec. 4-5): varlen_list
        #   Each (amp, freq) sample gets its own independent time grid.
        #   Returns lists of variable-length arrays. Best for DMA: each
        #   frequency lives in its natural time scale, no wasted points.
        #
        # ALTERNATIVE 1 (not used): varlen → common grid with mask
        #   Generates per-frequency grids, then resamples onto a single
        #   common grid (dt from fastest freq, T from slowest). Uses a
        #   mask to mark valid points. Activate with resample_common_grid=True.
        #
        # ALTERNATIVE 2 (not used here): generate_viscoelastic_data
        #   Single shared time grid for all samples. Simple but inefficient
        #   for wide frequency ranges. Used by archived base_mode benchmarks.
        #
        if link_cycles_to_freq and not resample_common_grid:
            data = generate_viscoelastic_data_varlen_list(
                amps=amps.tolist(),
                freqs=freqs.tolist(),
                cycles=cycles,
                ppc=ppc,
                E_inf=E_inf,
                E1=E1,
                eta=1.0,
                phi_kind=phi_kind,
                phi_params=phi_params,
                use_process_noise=(ou_sigma > 0.0),
                ou_rate=1.0,
                ou_sigma=ou_sigma,
                meas_stress_std=meas_noise,
                base_seed=seed,
                integrator=data_integrator,
                offset=offset,
                dt_max_tau_divisor_euler=div_euler,
                dt_max_tau_divisor_rk4=div_rk4,
                waveform=waveform,
                samples_list=samples_list,
            )
            # No common grid; keep lists
            time_arr = None
            mask = None
            S_eff = len(data['strain_list'])
            N = None
        elif link_cycles_to_freq:
            data = generate_viscoelastic_data_varlen(
                amps=amps.tolist(),
                freqs=freqs.tolist(),
                cycles=cycles,
                ppc=ppc,
                E_inf=E_inf,
                E1=E1,
                eta=1.0,
                phi_kind=phi_kind,
                phi_params=phi_params,
                use_process_noise=(ou_sigma > 0.0),
                ou_rate=1.0,
                ou_sigma=ou_sigma,
                meas_stress_std=meas_noise,
                base_seed=seed,
                integrator=data_integrator,
                offset=offset,
                dt_max_tau_divisor_euler=div_euler,
                dt_max_tau_divisor_rk4=div_rk4,
            )
            time_arr = data['time']
            mask = data.get('mask', None)
            S_eff = data['strain'].shape[0]
            N = time_arr.shape[0]
        else:
            # Build a common time grid that is compatible with all frequencies:
            # - duration based on the slowest freq so it completes `cycles`
            # - timestep based on the fastest freq and dt_max = tau/divisor (aligned with generators)
            f_min = float(np.min(freqs))
            f_max = float(np.max(freqs))
            T = cycles / f_min
            dt = 1.0 / (ppc * f_max)
            eta = float(phi_params.get("eta", 1.0)) if phi_params else 1.0
            from gears.data.generators import _effective_tau
            tau = _effective_tau(phi_kind, phi_params, E1, eta, amps.tolist())
            use_euler = (data_integrator or "rk4").lower() == "euler"
            dt_max = tau / div_euler if use_euler else tau / div_rk4
            dt = min(dt, dt_max)
            N = int(np.round(T / dt))
            time_arr = np.linspace(0.0, T, N, endpoint=False)

            # Generate all amplitude-frequency combinations
            strain_all = np.array([offset + A * np.sin(2.0 * np.pi * f * time_arr) for A in amps for f in freqs])
            S_eff = strain_all.shape[0]

            data = generate_viscoelastic_data(
                T=T, num_time_points=N, num_samples=S_eff,
                E_inf=E_inf, E1=E1, eta=1.0,
                phi_kind=phi_kind, phi_params=phi_params,
                strain_all=strain_all,
                use_process_noise=(ou_sigma > 0.0), ou_rate=1.0, ou_sigma=ou_sigma,
                meas_stress_std=meas_noise, base_seed=seed,
                integrator=data_integrator
            )
            mask = None
        meta = {
            'phi_kind': phi_kind, 'phi_params': phi_params,
            'E_inf': E_inf, 'E1': E1,
            'T': (time_arr[-1] if (time_arr is not None and time_arr.size > 0) else 0.0),
            'time_points': (N if N is not None else None), 'samples': S_eff,
            'sinusoid': {
                'freqs_hz': freqs.tolist(), 'cycles': cycles, 'ppc': ppc,
                'amps': amps.tolist(), 'phase': 0.0, 'waveform': waveform,
                'samples_list': [(float(a), float(f)) for a, f in samples_list] if samples_list is not None else None,
            },
            'noise': {'ou_sigma': ou_sigma, 'meas_stress_std': meas_noise},
            'integrator': data_integrator,
            'offset': offset,
            'seed': seed,
            'run_id': run_id
        }
        if force_hysteresis:
            meta['source'] = 'synthetic_hysteresis'

        # Always save data in standard location (data/benchmarks/),
        # grouping all artifacts for a single experiment under a dedicated folder.
        # In Monte Carlo mode, base_data_dir = data/benchmarks/benchmark_<potential>_montecarlo_<ts>.
        data_dir = base_data_dir if base_data_dir is not None else Path("data/benchmarks")
        experiment_dir = data_dir / f"{potential_name}_{run_id}_{ts}"
        experiment_dir.mkdir(parents=True, exist_ok=True)

        ds_path = experiment_dir / f"{potential_name}_{run_id}_{ts}.npz"
        save_npz_dataset(ds_path, data, meta)
        try:
            print(
                f"[SIGNATURE] dataset_npz_sha256: {_sha256_file(ds_path)}  bytes={ds_path.stat().st_size}  path={ds_path}"
            )
        except Exception as e:
            print(f"[SIGNATURE] dataset_npz_sha256: N/A (error: {e})")
        
        # Save original plots (before DMA processing)
        # Extract amps and freqs from meta for plot titles/filenames
        amps_plot = None
        freqs_plot = None
        if 'sinusoid' in meta:
            sin_meta = meta['sinusoid']
            freqs_plot = sin_meta.get('freqs_hz', None)
            amps_plot = sin_meta.get('amps', None)
        
        save_dataset_plots(data, ds_path.with_suffix(''), title_prefix=f'{potential_name}_{run_id}',
                          amps=amps_plot, freqs=freqs_plot, E_inf=E_inf, E1=E1,
                          samples_list=samples_list)

        # Optionally perform DMA post-processing to keep only the first harmonic
        # (skipped when force_hysteresis: we want the raw multi-cycle stress, not first-harmonic)
        dma_ds_path = ds_path
        if dma and not force_hysteresis:
            print(f"[DMA] Building DMA dataset directly from generated data for run_id={run_id}")
            try:
                dma_ds_path = _build_dma_dataset_from_generated(
                    ds_path=ds_path,
                    data=data,
                    meta=meta,
                    freqs=freqs,
                    amps=amps,
                    E_inf=E_inf,
                    E1=E1,
                    use_last_cycles=2,
                )
                print(f"[DMA] Using DMA dataset for training: {dma_ds_path}")
            except Exception as e:
                print(f"[DMA] WARNING: DMA processing failed ({e}). Falling back to original dataset.")

            # Generate DMA storage/loss plots directly from the saved DMA metadata
            # (dma_processing) to ensure consistency with the training pipeline.
            print(f"[DMA] Generating DMA summary plots from saved moduli for run_id={run_id}")
            _plot_dma_from_saved(ds_path, Path(dma_ds_path))

        # Default GP parameters (trivial preset as baseline)
        gp_params = {
            'population_size': 100,
            'generations': 10,
            'parsimony_coefficient': 3e-3,
            'gp_max_depth': 3,
            'gp_max_nodes': 10,
            'gp_tournament_fraction': 0.05,
            'gp_elite_fraction': 0.1,
            'gp_cx_rate': 0.8,
            'gp_mut_rate': 0.5,
            'gp_tune_constants': True,
            'gp_tune_maxiter': 100,
            'gp_tune_exponents': True,
            'log_every': 1,
        }
        # Override with preset if provided
        if preset:
            gp_params.update(preset)
        # Final step only, on the final population of the same trial of a
        # previous run (--polish-from): resolve that trial's directory.
        if gp_params.get('gp_polish_from'):
            _prev = Path(gp_params['gp_polish_from'])
            _m = sorted(q for q in _prev.glob(f"{potential_name}_{run_id}_*")
                        if (q / 'final_population.json').exists())
            if len(_m) != 1:
                raise FileNotFoundError(f"--polish-from: expected one trial directory for {run_id} "
                                        f"in {_prev}, found {len(_m)}")
            gp_params['gp_polish_from'] = str(_m[0])
            gp_params['gp_polish_final'] = True

        # Determine plots directory: if base_results_dir is provided, use it as parent
        if base_results_dir is not None:
            plots_dir = base_results_dir / f"{potential_name}_{run_id}_{ts}"
        else:
            plots_dir = Path("results") / f"{potential_name}_{run_id}_{ts}"
        
        cfg = BaselineConfig(
            T=(time_arr[-1] if (time_arr is not None and time_arr.size > 0) else 0.0),
            num_time_points=(N if N is not None else 0),
            num_samples=S_eff,
            E_inf=E_inf, E1=E1, eta_true=1.0,
            ou_sigma=ou_sigma, meas_stress_std=meas_noise,
            train_fraction=0.7,
            random_state=seed,
            smooth_win=5, verbose=True,
            gp_tune_l2=1e-6, gp_tune_bound_abs=5.0,
            dataset_path=str(dma_ds_path),
            save_path=None,
            plots_dir=str(plots_dir),
            training_integrator=training_integrator,
            plotting_integrator=plotting_integrator,
            fitness_timeout=fitness_timeout,
            dma_mode=dma or force_hysteresis,  # DMA infrastructure for both DMA and hysteresis mode
            **gp_params
        )

        t0 = time.time()
        results = run_gplearn_baseline(cfg)
        elapsed = time.time() - t0

        # Save initial and final population to JSON in results directory
        if results.get('result_info'):
            results_dir = Path(cfg.plots_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            
            # Save initial population (before evolution)
            if results['result_info'].get('initial_population'):
                initial_path = results_dir / "initial_population.json"
                with open(initial_path, 'w') as f:
                    json.dump({
                        'run_id': run_id,
                        'timestamp': ts,
                        'population_size': len(results['result_info']['initial_population']),
                        'population': results['result_info']['initial_population']
                    }, f, indent=2)
                print(f"Saved initial population for {run_id} ({len(results['result_info']['initial_population'])} individuals) to: {initial_path}")
            
            # Save final population (after evolution)
            if results['result_info'].get('final_population'):
                population_path = results_dir / "final_population.json"
                with open(population_path, 'w') as f:
                    json.dump({
                        'run_id': run_id,
                        'timestamp': ts,
                        'population_size': len(results['result_info']['final_population']),
                        'population': results['result_info']['final_population']
                    }, f, indent=2)
                print(f"Saved final population for {run_id} ({len(results['result_info']['final_population'])} individuals) to: {population_path}")

            # Final polishing step: every polished structure and start, and the search best.
            if results['result_info'].get('polish'):
                polish_path = results_dir / "polish.json"
                with open(polish_path, 'w') as f:
                    json.dump({'run_id': run_id, 'timestamp': ts,
                               'search_best': results['result_info'].get('search_best'),
                               'polished': bool(results['result_info'].get('polished', False)),
                               'best': results['result_info']['polish'].get('best'),
                               'records': results['result_info']['polish'].get('records')},
                              f, indent=1, default=str)
                print(f"Saved final-step records for {run_id} to: {polish_path}")

            # Save per-generation population snapshots (full evolution history).
            # Each entry generations[g] is the population after generation g+1 (sorted by fitness).
            # File can be moderately large (~hundreds of KB per trial) but invaluable for
            # post-hoc diagnosis: track when a Macaulay first appears in top-K, how fitness
            # of specific structures evolves, whether good candidates were eliminated by selection.
            gen_pops = results['result_info'].get('generations_population')
            if gen_pops:
                gen_path = results_dir / "generations_population.json"
                with open(gen_path, 'w') as f:
                    json.dump({
                        'run_id': run_id,
                        'timestamp': ts,
                        'num_generations': len(gen_pops),
                        'population_size': len(gen_pops[0]) if gen_pops else 0,
                        'generations': gen_pops,  # List[List[{expression, fitness}]]
                    }, f, indent=2)
                print(f"Saved per-generation populations for {run_id} ({len(gen_pops)} generations × "
                      f"{len(gen_pops[0]) if gen_pops else 0} individuals) to: {gen_path}")

        # Build config dict for return (include potential-specific params)
        config_dict = {
            'E_inf': E_inf, 'E1': E1, 'meas_noise': meas_noise, 'S': S_eff, 'dma': dma
        }
        config_dict.update(phi_params)  # Add potential-specific params (eta, c, a, etc.)

        result_dict = {
            'run_id': run_id,
            'config': config_dict,
            'dataset_path': str(dma_ds_path),
            'dataset_meta': meta,
            'train_config': {k: v for k, v in vars(cfg).items() if not k.endswith('_path')},
            'results': results,
            'elapsed_sec': elapsed
        }
        
        # Add trial_number if provided (Monte Carlo mode)
        if trial_number is not None:
            result_dict['trial_number'] = trial_number
    
    finally:
        # Restore stdout/stderr if redirected
        if stdout_ctx is not None:
            stdout_ctx.__exit__(None, None, None)
        if stderr_ctx is not None:
            stderr_ctx.__exit__(None, None, None)
        if log_file_handle is not None:
            log_file_handle.close()
    
    return result_dict


def _run_single_task_wrapper(args):
    """Wrapper for run_single_config to be used with multiprocessing.
    Must be defined at module level (not inside a function) for pickling.
    """
    (phi_k, phi_p, pot_name, E_inf_val, E1_val, meas_n, S_val, ts_val,
     run_id_val, seed_val, preset_val, freqs, amps, ou_sig,
     base_res_dir, base_data_dir_val, trial_num, dma_val, force_hyst_val, waveform_val, samples_list_val,
     trial_log_file, training_integrator_val, data_integrator_val, plotting_integrator_val, fitness_timeout_val) = args

    return run_single_config(
        phi_kind=phi_k,
        phi_params=phi_p,
        potential_name=pot_name,
        E_inf=E_inf_val, E1=E1_val,
        meas_noise=meas_n, S=S_val,
        ts=ts_val, run_id=run_id_val, seed=seed_val,
        preset=preset_val,
        freqs_list=freqs,
        amps_list=amps,
        samples_list=samples_list_val,
        ou_sigma_val=ou_sig,
        base_results_dir=base_res_dir,
        base_data_dir=base_data_dir_val,
        trial_number=trial_num,
        dma=dma_val,
        force_hysteresis=force_hyst_val,
        waveform=waveform_val,
        trial_log_file=trial_log_file,
        training_integrator=training_integrator_val,
        data_integrator=data_integrator_val,
        plotting_integrator=plotting_integrator_val,
        fitness_timeout=fitness_timeout_val,
    )


def run_advanced_mode(
    phi_kind: str,
    phi_params: Dict[str, Any],
    potential_name: str,
    ts: str,
    preset: Optional[Dict[str, Any]] = None,
    dma: bool = False,
    force_hysteresis: bool = False,
    waveform: str = 'sin',
    samples_list: Optional[List[tuple]] = None,
    E_inf: float = 1.0,
    E1_values: Optional[List[float]] = None,
    meas_noise_values: Optional[List[float]] = None,
    ou_sigma_values: Optional[List[float]] = None,
    default_S: int = 10,
    freqs_list: Optional[List[float]] = None,
    amps_list: Optional[List[float]] = None,
    num_trials: int = 1,
    base_seed: int = 42,
    training_integrator: str = 'euler',
    data_integrator: str = 'rk4',
    plotting_integrator: str = 'rk4',
    fitness_timeout: Optional[float] = None,
    num_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    ADVANCED MODE: Sweep E1 with varying noise levels.
    Supports Monte Carlo trials: if num_trials > 1, runs multiple independent trials per configuration.
    
    Args:
        phi_kind: Potential type
        phi_params: Potential parameters dict
        potential_name: Name for file naming
        ts: Timestamp string
        preset: Optional GP preset
        dma: Whether to use DMA processing
        E_inf: E_inf value
        E1_values: List of E1 values to sweep (default: [50.0, 20.0, 10.0, 1.0] for quadratic, [2.0, 4.0, 8.0, 16.0] for eyring_cosh)
        meas_noise_values: List of measurement noise values
        ou_sigma_values: List of process noise values
        default_S: Default number of samples
        freqs_list: List of frequencies
        amps_list: List of amplitudes
        num_trials: Number of independent Monte Carlo trials per configuration (default: 1)
        base_seed: Base seed for random number generation (default: 42)
    """
    if E1_values is None:
        E1_values = [50.0, 20.0, 10.0, 1.0]  # Default for quadratic
    if meas_noise_values is None:
        meas_noise_values = [0.0, 0.005, 0.01]
    if ou_sigma_values is None:
        ou_sigma_values = [0.0, 0.002, 0.005]
    if freqs_list is None:
        freqs_list = [0.1, 1.0, 10.0, 20.0, 50.0]  # 0.1 Hz for glass transition; 100 Hz removed
    if amps_list is None:
        amps_list = [0.01, 0.03, 0.05]

    print("=" * 60)
    print(f"{potential_name.upper().replace('_', '-')} BENCHMARK - ADVANCED MODE")
    if num_trials > 1:
        print(f"Monte Carlo mode: {num_trials} trials per configuration")
    else:
        print("Sweep E1 with varying noise levels")
    if preset:
        print(f"Using preset configuration")
    print("=" * 60)

    results = []
    
    # Create Monte Carlo directory structure if num_trials > 1
    if num_trials > 1:
        summary_dir = Path("results") / f"montecarlo_{potential_name}_{ts}"
    else:
        summary_dir = Path("results") / f"{potential_name}_advanced_{ts}"
    
    # Create directory for incremental result JSON files (to avoid OOM)
    results_json_dir = summary_dir / "results_json"
    results_json_dir.mkdir(parents=True, exist_ok=True)
    
    # Create log directory structure
    mode_str = "montecarlo" if num_trials > 1 else "advanced"
    log_dir = Path("logs") / f"benchmark_{potential_name}_{mode_str}_{ts}"
    log_dir.mkdir(parents=True, exist_ok=True)
    main_log_file = log_dir / "main.log"

    # In Monte Carlo mode, group data under same naming as logs: data/benchmarks/benchmark_<potential>_montecarlo_<ts>
    base_data_dir = None
    if num_trials > 1:
        base_data_dir = Path("data/benchmarks") / f"benchmark_{potential_name}_montecarlo_{ts}"
        base_data_dir.mkdir(parents=True, exist_ok=True)
    
    # Open main log file for writing
    main_log = open(main_log_file, 'w', encoding='utf-8')
    
    def log_main(msg, end='\n'):
        """Write to both stdout and main log file.
        
        Args:
            msg: Message to write
            end: End character for print (default: '\n'). 
                 Note: file always gets '\n' appended for proper line breaks.
        """
        print(msg, end=end)
        # Always add newline to file for proper formatting
        main_log.write(msg + '\n')
        main_log.flush()

    # Signature block: command + environment + resolved sweep specs.
    log_run_signature(
        log_main,
        title="EXPERIMENT",
        items={
            'phi_kind': phi_kind,
            'potential_name': potential_name,
            'phi_params': phi_params,
            'base_seed': base_seed,
            'E_inf': E_inf,
            'E1_values': E1_values,
            'meas_noise_values': meas_noise_values,
            'ou_sigma_values': ou_sigma_values,
            'num_trials': num_trials,
            'num_workers': num_workers,
            'training_integrator': training_integrator,
            'data_integrator': data_integrator,
            'plotting_integrator': plotting_integrator,
            'dma': dma,
            'freqs_list': freqs_list,
            'amps_list': amps_list,
            'S': default_S,
            'preset': preset or {},
            'fitness_timeout': fitness_timeout,
            'timestamp': ts,
        },
    )
    
    run_count = 0
    total_configs = len(E1_values) * len(meas_noise_values) * len(ou_sigma_values)
    total_runs = total_configs * num_trials

    log_main(f"\n--- Sweep: E1 × noise (meas, process) × {num_trials} trial(s) ---")
    log_main(f"Total configurations: {total_configs}, Total runs: {total_runs}")
    log_main(f"Log directory: {log_dir}")
    
    # Prepare all tasks
    tasks = []
    for E1 in E1_values:
        for meas_noise in meas_noise_values:
            for ou_sigma in ou_sigma_values:
                for trial in range(1, num_trials + 1):
                    # Create unique run_id with trial number if multiple trials
                    if num_trials > 1:
                        run_id = f"E1_{E1:.1f}_m{meas_noise:.3f}_ou{ou_sigma:.3f}_trial{trial:02d}"
                    else:
                        run_id = f"E1_{E1:.1f}_m{meas_noise:.3f}_ou{ou_sigma:.3f}"
                    
                    # Add training integrator to run_id for distinction
                    run_id = f"{run_id}_train{training_integrator}"
                    
                    # Generate unique seed for each trial (deterministic)
                    # Use larger multiplier to ensure seeds are more different
                    config_hash = int(abs(hash((E1, meas_noise, ou_sigma)))) % (2**20)
                    trial_seed = (base_seed + config_hash * 10000 + trial * 1000) % (2**31)
                    
                    # Create trial log file if num_trials > 1
                    # Include sweep parameters in filename to avoid overwriting when parameters change
                    trial_log_file = None
                    if num_trials > 1:
                        # Format: trial_E1_50.0_m0.000_ou0.005_01.log
                        trial_log_file = log_dir / f"trial_E1_{E1:.1f}_m{meas_noise:.3f}_ou{ou_sigma:.3f}_{trial:02d}.log"
                    
                    tasks.append((
                        phi_kind, phi_params, potential_name,
                        E_inf, E1, meas_noise, default_S, ts, run_id, trial_seed,
                        preset, freqs_list, amps_list, ou_sigma,
                        summary_dir, base_data_dir, trial if num_trials > 1 else None, dma, force_hysteresis, waveform, samples_list,
                        trial_log_file, training_integrator, data_integrator, plotting_integrator, fitness_timeout
                    ))
    
    # Execute tasks: parallel if num_trials > 1, sequential otherwise
    if num_trials > 1 and len(tasks) > 1:
        # Parallel execution for Monte Carlo
        if num_workers is None:
            try:
                # Limit workers to reasonable number (max 16) to avoid overhead
                num_workers = min(16, max(1, multiprocessing.cpu_count() - 1))
            except NotImplementedError:
                num_workers = 1
        else:
            # Use provided num_workers, but ensure it's at least 1
            num_workers = max(1, int(num_workers))
        log_main(f"\nParallelizing {len(tasks)} runs across {num_workers} worker processes...")
        log_main("=" * 60)
        log_main("Each trial writes to its own log file (trialXX.log)")
        log_main("=" * 60)
        
        # Progress tracking for parallel execution using imap_unordered
        global _current_pool
        pool = None
        try:
            # Set up signal handlers for graceful termination
            signal.signal(signal.SIGTERM, _signal_handler)
            signal.signal(signal.SIGINT, _signal_handler)
            
            pool = multiprocessing.Pool(processes=num_workers)
            _current_pool = pool  # Store for signal handler
            completed = 0
            async_results = pool.imap_unordered(_run_single_task_wrapper, tasks)
            
            for result in async_results:
                # Save result to disk immediately to avoid OOM
                result_file = results_json_dir / f"{result['run_id']}.json"
                result_file.parent.mkdir(parents=True, exist_ok=True)  # defensive: ensure dir exists (e.g. Docker cwd)
                with open(result_file, 'w') as f:
                    json.dump(result, f, indent=2)
                
                results.append(result)
                completed += 1
                progress = (completed / len(tasks)) * 100
                bar_length = 40
                filled = int(bar_length * completed / len(tasks))
                bar = '=' * filled + '-' * (bar_length - filled)
                log_main(f"\rProgress: [{bar}] {completed}/{len(tasks)} ({progress:.1f}%)", end='')
            
            log_main("")  # New line after progress bar
            log_main(f"\nAll {len(tasks)} runs completed.")
            
            # Reload results from disk if process was interrupted and restarted
            # This allows recovery even if the main process was killed
            if len(results) < len(tasks):
                log_main(f"\n[RECOVERY] Only {len(results)}/{len(tasks)} results in memory. Reloading from disk...")
                results = []
                for result_file in sorted(results_json_dir.glob("*.json")):
                    try:
                        with open(result_file, 'r') as f:
                            results.append(json.load(f))
                    except Exception as e:
                        log_main(f"[WARN] Failed to load {result_file}: {e}")
                log_main(f"[RECOVERY] Loaded {len(results)} results from disk.")
        except KeyboardInterrupt:
            log_main("\n\n[INTERRUPTED] Received interrupt signal. Terminating workers...")
            if pool is not None:
                pool.terminate()  # Terminate immediately (don't wait for current tasks)
                # Note: multiprocessing.Pool.join(timeout=...) is only available in Python 3.12+
                # For compatibility with Python 3.10 (Docker base image), use join() without timeout.
                pool.join()
            log_main("[INTERRUPTED] Workers terminated. Exiting.")
            raise  # Re-raise to exit the function
        finally:
            _current_pool = None  # Clear global reference
            if pool is not None:
                pool.close()
                pool.join()
            # Restore default signal handlers
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
    else:
        # Sequential execution (for num_trials=1 or single task)
        results = []
        try:
            for i, task in enumerate(tasks, 1):
                (phi_k, phi_p, pot_name, E_inf_val, E1_val, meas_n, S_val, ts_val,
                 run_id_val, seed_val, preset_val, freqs, amps, ou_sig,
                 base_res_dir, base_data_dir_val, trial_num, dma_val, trial_log_file, training_integrator_val, data_integrator_val, plotting_integrator_val, fitness_timeout_val) = task

                log_main(f"\n[Run {i}/{len(tasks)}] {run_id_val}")

                result = run_single_config(
                    phi_kind=phi_k,
                    phi_params=phi_p,
                    potential_name=pot_name,
                    E_inf=E_inf_val, E1=E1_val,
                    meas_noise=meas_n, S=S_val,
                    ts=ts_val, run_id=run_id_val, seed=seed_val,
                    preset=preset_val,
                    freqs_list=freqs,
                    amps_list=amps,
                    ou_sigma_val=ou_sig,
                    training_integrator=training_integrator_val,
                    data_integrator=data_integrator_val,
                    plotting_integrator=plotting_integrator_val,
                    fitness_timeout=fitness_timeout_val,
                    base_results_dir=base_res_dir,
                    base_data_dir=base_data_dir_val,
                    trial_number=trial_num,
                    dma=dma_val,
                    trial_log_file=trial_log_file,
                )
                # Save result to disk immediately to avoid OOM
                result_file = results_json_dir / f"{result['run_id']}.json"
                result_file.parent.mkdir(parents=True, exist_ok=True)  # defensive: ensure dir exists
                with open(result_file, 'w') as f:
                    json.dump(result, f, indent=2)
                results.append(result)
        except KeyboardInterrupt:
            log_main("\n\n[INTERRUPTED] Received interrupt signal. Exiting.")
            raise  # Re-raise to exit the function

    # Summary (text)
    log_main("\n" + "=" * 60)
    log_main("ADVANCED MODE SUMMARY")
    log_main("=" * 60)
    dma_g_prime = "DMA G' err"
    dma_g_double_prime = "DMA G'' err"
    log_main(f"{'Run ID':<35} {'Train nRMSE':<15} {'DMA nRMSE':<12} {dma_g_prime:<12} {dma_g_double_prime:<12}")
    log_main("-" * 70)
    for r in results:
        train_err = r['results'].get('train_nrmse', float('nan'))
        # In DMA runs, prefer the steady-state DMA metric; fall back to test_nrmse for hysteresis mode
        dma_nrmse = r['results'].get('dma_last_cycles_nrmse') or r['results'].get('test_nrmse', float('nan'))
        dma_gp = r['results'].get('dma_Gp_rel_err', float('nan'))
        dma_gpp = r['results'].get('dma_Gpp_rel_err', float('nan'))
        # Handle None values (e.g. hysteresis mode without DMA extraction)
        train_err = float('nan') if train_err is None else train_err
        dma_nrmse = float('nan') if dma_nrmse is None else dma_nrmse
        dma_gp = float('nan') if dma_gp is None else dma_gp
        dma_gpp = float('nan') if dma_gpp is None else dma_gpp
        log_main(f"{r['run_id']:<35} {train_err:<15.4f} {dma_nrmse:<12.4f} {dma_gp:<12.4f} {dma_gpp:<12.4f}")

    # Summary plots (noise/E1)
    # If results list is incomplete, reload from disk
    if len(results) < total_runs:
        log_main(f"\n[RECOVERY] Reloading results from disk ({len(results)}/{total_runs} in memory)...")
        results = []
        for result_file in sorted(results_json_dir.glob("*.json")):
            try:
                with open(result_file, 'r') as f:
                    results.append(json.load(f))
            except Exception as e:
                log_main(f"[WARN] Failed to load {result_file}: {e}")
        log_main(f"[RECOVERY] Loaded {len(results)} results from disk.")
    
    try:
        make_summary_plots(results, summary_dir, per_e1=True)
        log_main(f"\nSaved summary plots to: {summary_dir} (including per-E1 subfolders)")
    except Exception as e:
        log_main(f"\n[WARN] Failed to generate summary plots: {e}")
        import traceback
        traceback.print_exc()

    # Expression comparison across runs
    try:
        log_main("\n" + "=" * 60)
        log_main("EXPRESSION COMPARISON ACROSS RUNS")
        log_main("=" * 60)
        log_main("NOTE: Different GP parameters may find equivalent expressions in different forms.")
        log_main("This comparison groups mathematically equivalent expressions together.\n")
        
        comparison = compare_expressions_across_runs(
            [{'expression': r['results'].get('expression', ''), 'run_id': r['run_id'], 'config': r['config']} 
             for r in results]
        )
        log_main(f"Total runs: {comparison['total_runs']}")
        log_main(f"Unique expressions found: {comparison['unique_expressions']}")
        
        if comparison['summary'].get('most_common_type'):
            log_main(f"Most common structure type: {comparison['summary']['most_common_type']}")
        
        if comparison['equivalence_groups']:
            log_main(f"\nEquivalence groups:")
            for i, group in enumerate(comparison['equivalence_groups']):
                log_main(f"  Group {i+1} ({len(group['expressions'])} runs): {group['canonical_form']}")
                for expr_info in group['expressions']:
                    log_main(f"    - {expr_info['run_id']}")
        
        # Save comparison to JSON
        comparison_path = summary_dir / "expression_comparison.json"
        with open(comparison_path, 'w') as f:
            json.dump({
                'summary': comparison['summary'],
                'equivalence_groups': [
                    {
                        'group_id': g['group_id'],
                        'canonical_form': g['canonical_form'],
                        'run_ids': [e['run_id'] for e in g['expressions']]
                    }
                    for g in comparison['equivalence_groups']
                ],
                'structure_classification': comparison['structure_classification']
            }, f, indent=2)
        log_main(f"\nSaved expression comparison to: {comparison_path}")
        log_main("See CONSISTENCY_GUIDE.md for interpretation guidelines.")
    except Exception as e:
        import traceback
        log_main(f"\n[WARN] Failed to compare expressions: {e}")
        if preset:  # Only show traceback in verbose mode or if using custom preset
            traceback.print_exc()

    # Close main log file
    log_main(f"\nMain log saved to: {main_log_file}")
    main_log.close()
    print(f"Main log saved to: {main_log_file}")  # Also print to stdout after closing

    # On Linux, the shell wrapper used to capture stdout/stderr into
    # logs/benchmark_<potential>_advanced_dma_<ts>.log, which many analysis
    # scripts expect. On Windows (and in the PowerShell wrapper), that outer
    # log may remain mostly empty. To keep behavior consistent and portable,
    # mirror the main Monte Carlo log into the legacy advanced-DMA log name.
    #
    # This is only meaningful for DMA Monte Carlo runs
    if dma and num_trials > 1:
        advanced_dma_log = Path("logs") / f"benchmark_{potential_name}_advanced_dma_{ts}.log"
        try:
            with open(main_log_file, "r", encoding="utf-8") as src, open(advanced_dma_log, "w", encoding="utf-8") as dst:
                dst.write(src.read())
            print(f"Saved DMA benchmark log to: {advanced_dma_log}")
        except Exception as e:
            # Don't fail the whole benchmark if this mirroring step fails
            print(f"[WARN] Failed to mirror main log to {advanced_dma_log}: {e}", file=sys.stderr)

    return results

