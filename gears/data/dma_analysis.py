"""gears.data.dma_analysis

Utilities for DMA-style (first-harmonic) analysis.

Given time-domain stress–strain signals (typically sinusoidal strain), this module
extracts the DC component σ₀ and the first-harmonic moduli (G′, G″), and provides
helpers to reconstruct a linearized stress signal:

        σ_lin(t) = σ₀ + G′·A·sin(ωt) + G″·A·cos(ωt)

In this codebase it is primarily used in two places:
- DMA-mode fitness and reporting (extract G′/G″ from predicted/target signals)
- Post-processing datasets into a consistent “DMA-processed” representation.

Key entry points
----------------
- `extract_dma_moduli_fft(time, strain, stress, freq_hz, use_last_cycles, window)`
    Main extractor used by benchmarks: returns (σ₀, G′, G″). The `use_last_cycles`
    option is used to discard transients and focus on steady-state.

- `reconstruct_linear_stress(time, strain, sigma_0, G_prime, G_double_prime, freq_hz)`
    Rebuilds a first-harmonic stress time series for consistent comparisons.

- `process_dataset_dma(npz_path, ...)`
    Processes an NPZ dataset (common-grid or varlen) and writes a DMA-processed
    version with linearized stress and DMA metadata.

Other helpers (used internally)
-------------------------------
- Harmonic coefficient extraction via FFT or least-squares (`extract_harmonic_coefficients`).
- Relative-error utilities used for convergence checks.
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import matplotlib.pyplot as plt
from numpy.fft import fft, fftfreq


### -----------------------------------------------------------------------
### ALTERNATIVE EXTRACTION METHODS
###
### The fitness path (gp_potential.evaluate_fitness → rollout_candidate_dma)
### calls extract_dma_moduli_fft() directly for speed.
###
### The preprocessing path (benchmark_base → process_dataset_dma) uses the
### dispatcher extract_dma_moduli(method='fft_steady_state'), which adds a
### convergence check via extract_dma_moduli_steady_state() on top of the
### same extract_dma_moduli_fft().
###
### The following are never activated in the paper pipeline:
###   - extract_harmonic_coefficients (used only by method='fit')
###   - extract_dma_moduli_phase_fit (used only by method='phase_fit')
### -----------------------------------------------------------------------

def extract_harmonic_coefficients(
    time: np.ndarray,
    signal: np.ndarray,
    freq_hz: float,
    method: str = 'fft'
) -> Tuple[float, float, float]:
    """
    Extract harmonic coefficients from a periodic signal.
    
    For a signal σ(t) with strain ε(t) = A·sin(2πft), we fit:
        σ(t) = σ₀ + G'·sin(2πft) + G''·cos(2πft)
    
    Args:
        time: (N,) time array
        signal: (N,) signal array (stress)
        freq_hz: Frequency in Hz
        method: 'fft' or 'fit' (least squares fitting)
    
    Returns:
        Tuple of (σ₀, G', G'') where:
            - σ₀: DC offset (mean stress)
            - G': Storage modulus coefficient (in-phase with strain)
            - G'': Loss modulus coefficient (out-of-phase with strain)
    """
    dt = time[1] - time[0] if len(time) > 1 else 1.0
    omega = 2.0 * np.pi * freq_hz
    
    if method == 'fft':
        # FFT-based extraction
        N = len(signal)
        fft_vals = fft(signal)
        freqs = fftfreq(N, dt)
        
        # Find the bin closest to the target frequency
        idx = np.argmin(np.abs(freqs - freq_hz))
        if idx == 0:
            # DC component
            sigma_0 = np.real(fft_vals[0]) / N
            G_prime = 0.0
            G_double_prime = 0.0
        else:
            # DC component
            sigma_0 = np.real(fft_vals[0]) / N
            
            # First harmonic (fundamental frequency)
            # FFT gives complex amplitude: A = 2*|fft_vals[idx]|/N
            # Phase: φ = angle(fft_vals[idx])
            # Signal: A*sin(ωt + φ) = A*cos(φ)*sin(ωt) + A*sin(φ)*cos(ωt)
            # So: G' = A*cos(φ), G'' = A*sin(φ)
            A_complex = fft_vals[idx] * 2.0 / N  # Factor 2 for single-sided
            A_mag = np.abs(A_complex)
            A_phase = np.angle(A_complex)
            
            G_prime = A_mag * np.cos(A_phase)
            G_double_prime = A_mag * np.sin(A_phase)
    else:
        # Least squares fitting
        # σ(t) = σ₀ + G'·sin(ωt) + G''·cos(ωt)
        sin_term = np.sin(omega * time)
        cos_term = np.cos(omega * time)
        ones = np.ones_like(time)
        
        # Design matrix: [1, sin(ωt), cos(ωt)]
        A_mat = np.column_stack([ones, sin_term, cos_term])
        
        # Solve: A_mat @ [σ₀, G', G'']^T = signal
        coeffs, _, _, _ = np.linalg.lstsq(A_mat, signal, rcond=None)
        sigma_0 = coeffs[0]
        G_prime = coeffs[1]
        G_double_prime = coeffs[2]
    
    return float(sigma_0), float(G_prime), float(G_double_prime)


def compute_relative_error(current: float, previous: float, absolute_threshold: float = 1e-10) -> float:
    """
    Compute relative error between current and previous values.
    
    Used for convergence checking in moduli calculation.
    
    Args:
        current: Current value
        previous: Previous value
        absolute_threshold: Minimum threshold to avoid division by zero
    
    Returns:
        Relative error
    """
    denominator = max(abs(current), abs(previous), absolute_threshold)
    return abs(current - previous) / denominator


def extract_dma_moduli_fft(
    time: np.ndarray,
    strain: np.ndarray,
    stress: np.ndarray,
    freq_hz: float,
    use_last_cycles: Optional[int] = None,
    window: str = 'hanning'
) -> Tuple[float, float, float]:
    """
    Extract storage and loss moduli using FFT-based method (more robust).
    
    Uses FFT with windowing to extract complex modulus G* = G' + iG''
    from the ratio of stress and strain FFTs at the dominant frequency.
    
    Args:
        time: (N,) time array
        strain: (N,) strain array
        stress: (N,) stress array
        freq_hz: Expected frequency in Hz (used for filtering last cycles)
        use_last_cycles: If provided, use only last N cycles (default: use all data)
        window: Windowing function ('hanning', 'hamming', 'blackman', or None)
    
    Returns:
        Tuple of (σ₀, G', G'') where G' and G'' are normalized moduli
    """
    # Optionally filter to last N cycles to avoid transients
    if use_last_cycles is not None and freq_hz > 0:
        period = 1.0 / freq_hz
        t_start = time[-1] - use_last_cycles * period
        mask = time >= t_start
        if np.sum(mask) < 10:  # Need at least 10 points
            mask = np.ones_like(time, dtype=bool)
    else:
        mask = np.ones_like(time, dtype=bool)
    
    time_filt = time[mask]
    strain_filt = strain[mask]
    stress_filt = stress[mask]
    
    if len(time_filt) < 10:
        return 0.0, 0.0, 0.0
    
    # Calculate time step
    dt = time_filt[1] - time_filt[0] if len(time_filt) > 1 else 1.0
    
    # Apply windowing to reduce spectral leakage
    if window == 'hanning':
        win = np.hanning(len(strain_filt))
    elif window == 'hamming':
        win = np.hamming(len(strain_filt))
    elif window == 'blackman':
        win = np.blackman(len(strain_filt))
    else:
        win = np.ones(len(strain_filt))
    
    strain_windowed = strain_filt * win
    stress_windowed = stress_filt * win
    
    # Compute FFT
    N = len(strain_windowed)
    fft_strain = fft(strain_windowed)
    fft_stress = fft(stress_windowed)
    
    # Frequency axis (only positive frequencies)
    freqs_fft = fftfreq(N, dt)[:N//2]
    fft_strain_pos = fft_strain[:N//2]
    fft_stress_pos = fft_stress[:N//2]
    
    # Find peak in strain FFT (dominant frequency)
    # Exclude DC component (index 0)
    if len(fft_strain_pos) > 1:
        peak_idx = np.argmax(np.abs(fft_strain_pos[1:])) + 1
    else:
        peak_idx = 0
    
    if peak_idx == 0 or np.abs(fft_strain_pos[peak_idx]) < 1e-10:
        # Fallback: use provided frequency to find closest bin
        if freq_hz > 0:
            peak_idx = np.argmin(np.abs(freqs_fft - freq_hz))
            if peak_idx == 0:
                peak_idx = 1
        else:
            return 0.0, 0.0, 0.0
    
    # Calculate complex modulus: G* = σ(ω) / ε(ω)
    G_star = fft_stress_pos[peak_idx] / fft_strain_pos[peak_idx]
    
    # Extract real and imaginary parts
    G_prime = float(np.real(G_star))
    G_double_prime = float(np.imag(G_star))
    
    # DC offset (mean stress)
    sigma_0 = float(np.mean(stress_filt))
    
    return sigma_0, G_prime, G_double_prime


def extract_dma_moduli_steady_state(
    time: np.ndarray,
    strain: np.ndarray,
    stress: np.ndarray,
    freq_hz: float,
    tol: float = 0.05,
    avg_cycles: int = 2,
    window: str = 'hanning'
) -> Tuple[float, float, float]:
    """
    Extract storage and loss moduli with convergence check and averaging.
    
    Verifies steady-state by computing moduli using different numbers of last cycles
    (2, 3, 4) and checking convergence. If converged, returns result (or average) over last N cycles.
    
    Standard practice: G' and G'' are computed on the last 2 cycles (avg_cycles=2).
    
    Args:
        time: (N,) time array
        strain: (N,) strain array
        stress: (N,) stress array
        freq_hz: Frequency in Hz
        tol: Convergence tolerance (relative error, default: 0.05 = 5%)
        avg_cycles: Number of last cycles for extraction (default: 2, standard for storage/loss moduli)
        window: Windowing function for FFT ('hanning', 'hamming', 'blackman', or None)
    
    Returns:
        Tuple of (σ₀, G', G'') where G' and G'' are moduli from steady-state
    """
    if freq_hz <= 0 or len(time) < 10:
        return 0.0, 0.0, 0.0
    
    period = 1.0 / freq_hz
    total_duration = time[-1] - time[0]
    total_cycles_available = int(total_duration / period)
    
    # Need at least avg_cycles + 2 to check convergence (e.g. 2,3,4 when avg_cycles=2)
    min_cycles_needed = avg_cycles + 2
    if total_cycles_available < min_cycles_needed:
        # Not enough cycles, use what we have
        return extract_dma_moduli_fft(
            time, strain, stress, freq_hz,
            use_last_cycles=min(avg_cycles, total_cycles_available),
            window=window
        )
    
    # Check convergence: compute moduli with last 2, 3, 4 cycles (when avg_cycles=2)
    results = []
    for n_cycles in [avg_cycles, avg_cycles + 1, avg_cycles + 2]:
        if n_cycles <= total_cycles_available:
            res = extract_dma_moduli_fft(
                time, strain, stress, freq_hz,
                use_last_cycles=n_cycles,
                window=window
            )
            results.append((n_cycles, res))
    
    if len(results) < 2:
        # Not enough data for convergence check
        return extract_dma_moduli_fft(
            time, strain, stress, freq_hz,
            use_last_cycles=avg_cycles,
            window=window
        )
    
    # Check convergence between consecutive cycle counts
    converged = True
    for i in range(len(results) - 1):
        _, (_, G1_prev, G2_prev) = results[i]
        _, (_, G1_curr, G2_curr) = results[i + 1]
        
        storage_error = compute_relative_error(G1_curr, G1_prev)
        loss_error = compute_relative_error(G2_curr, G2_prev)
        
        if storage_error >= tol or loss_error >= tol:
            converged = False
            break
    
    # Use average over last avg_cycles cycles
    # If avg_cycles is in results, use that; otherwise use closest
    final_result = None
    for n_cycles, res in results:
        if n_cycles == avg_cycles:
            final_result = res
            break
    
    if final_result is None:
        # Use the result with most cycles (closest to avg_cycles)
        final_result = results[-1][1]
    
    # Optionally average multiple results if converged
    if converged and len(results) >= 2:
        # Average over results (e.g. 2, 3, 4 cycles when avg_cycles=2)
        sigma_0_avg = np.mean([r[1][0] for r in results])
        G_prime_avg = np.mean([r[1][1] for r in results])
        G_double_prime_avg = np.mean([r[1][2] for r in results])
        return float(sigma_0_avg), float(G_prime_avg), float(G_double_prime_avg)
    else:
        # Not converged or not enough data, use single result
        return final_result


def extract_dma_moduli_phase_fit(
    time: np.ndarray,
    strain: np.ndarray,
    stress: np.ndarray,
    freq_hz: float
) -> Tuple[float, float, float]:
    """
    Extract storage and loss moduli using phase-based fitting.
    
    Fits strain and stress as: A·sin(ωt + φ), then computes:
        G' = (B/A)·cos(φ_σ - φ_ε)
        G'' = (B/A)·sin(φ_σ - φ_ε)
    
    Args:
        time: (N,) time array
        strain: (N,) strain array
        stress: (N,) stress array
        freq_hz: Frequency in Hz
    
    Returns:
        Tuple of (σ₀, G', G'') where G' and G'' are normalized moduli
    """
    from scipy.optimize import curve_fit
    
    omega = 2.0 * np.pi * freq_hz
    
    def sin_phase_func(t, amplitude, phase):
        """Sine function with phase shift."""
        return amplitude * np.sin(omega * t + phase)
    
    try:
        # Fit strain: ε(t) = A·sin(ωt + φ_ε)
        strain_params, _ = curve_fit(
            sin_phase_func, time, strain,
            p0=[np.std(strain), 0.0],
            bounds=([0, -np.pi], [10*np.std(strain), np.pi])
        )
        strain_amplitude, phase_strain = strain_params
        
        # Fit stress: σ(t) = B·sin(ωt + φ_σ)
        stress_params, _ = curve_fit(
            sin_phase_func, time, stress,
            p0=[np.std(stress), phase_strain],
            bounds=([0, -np.pi], [10*np.std(stress), np.pi])
        )
        stress_amplitude, phase_stress = stress_params
        
        # Calculate moduli from phase difference
        phase_diff = phase_stress - phase_strain
        G_prime = (stress_amplitude / strain_amplitude) * np.cos(phase_diff)
        G_double_prime = (stress_amplitude / strain_amplitude) * np.sin(phase_diff)
        
        # DC offset
        sigma_0 = float(np.mean(stress))
        
        return sigma_0, float(G_prime), float(G_double_prime)
    except Exception:
        # Fallback to simple method
        return extract_dma_moduli(time, strain, stress, freq_hz, method='fit')


def extract_dma_moduli(
    time: np.ndarray,
    strain: np.ndarray,
    stress: np.ndarray,
    freq_hz: float,
    method: str = 'fft_steady_state'
) -> Tuple[float, float, float]:
    """
    Extract storage and loss moduli from stress-strain data.
    
    Supports multiple methods:
        - 'fft_steady_state': FFT on last 2 cycles with convergence check (recommended; G', G'' standard)
        - 'fft_robust': FFT-based with windowing and fixed last 5 cycles
        - 'fft_simple': Simple FFT without windowing
        - 'phase_fit': Phase-based curve fitting
        - 'fit': Least squares sin/cos fitting (original method)
    
    Note: For steady-state analysis, ensure data is generated with sufficient cycles
    (typically 10-20). This function uses only the last N cycles to avoid transients.
    
    Args:
        time: (N,) time array
        strain: (N,) strain array
        stress: (N,) stress array
        freq_hz: Frequency in Hz
        method: Extraction method
    
    Returns:
        Tuple of (σ₀, G', G'') where G' and G'' are normalized moduli
    """
    if method == 'fft_steady_state':
        return extract_dma_moduli_steady_state(time, strain, stress, freq_hz, 
                                               tol=0.05, avg_cycles=2, window='hanning')
    elif method == 'fft_robust':
        return extract_dma_moduli_fft(time, strain, stress, freq_hz, use_last_cycles=5, window='hanning')
    elif method == 'fft_simple':
        return extract_dma_moduli_fft(time, strain, stress, freq_hz, use_last_cycles=None, window=None)
    elif method == 'phase_fit':
        return extract_dma_moduli_phase_fit(time, strain, stress, freq_hz)
    else:
        # Original least squares method
        omega = 2.0 * np.pi * freq_hz
        sin_term = np.sin(omega * time)
        cos_term = np.cos(omega * time)
        
        # Fit strain to extract amplitude: ε(t) = ε₀ + A·sin(ωt) + B·cos(ωt)
        ones = np.ones_like(time)
        A_strain = np.column_stack([ones, sin_term, cos_term])
        coeffs_strain, _, _, _ = np.linalg.lstsq(A_strain, strain, rcond=None)
        strain_amp = np.sqrt(coeffs_strain[1]**2 + coeffs_strain[2]**2)
        
        if strain_amp < 1e-10:
            # Fallback: use max-min range
            strain_amp = (np.max(strain) - np.min(strain)) / 2.0
        
        # Extract stress harmonic coefficients
        sigma_0, G_prime_raw, G_double_prime_raw = extract_harmonic_coefficients(
            time, stress, freq_hz, method='fit'
        )
        
        # Normalize by strain amplitude to get moduli
        if strain_amp > 1e-10:
            G_prime = G_prime_raw / strain_amp
            G_double_prime = G_double_prime_raw / strain_amp
        else:
            G_prime = 0.0
            G_double_prime = 0.0
        
        return float(sigma_0), float(G_prime), float(G_double_prime)


def reconstruct_linear_stress(
    time: np.ndarray,
    strain: np.ndarray,
    sigma_0: float,
    G_prime: float,
    G_double_prime: float,
    freq_hz: float
) -> np.ndarray:
    """
    Reconstruct stress using linear viscoelastic model with only first harmonic.
    
    σ(t) = σ₀ + G'·sin(2πft) + G''·cos(2πft)
    
    where the strain is ε(t) = A·sin(2πft) and we use the extracted moduli.
    
    Args:
        time: (N,) time array
        strain: (N,) strain array (used to extract amplitude)
        sigma_0: DC stress offset
        G_prime: Storage modulus
        G_double_prime: Loss modulus
        freq_hz: Frequency in Hz
    
    Returns:
        (N,) reconstructed stress array
    """
    # Ensure time is a numpy array
    time = np.asarray(time, dtype=float)
    if time.ndim == 0:
        raise ValueError(f"time must be an array, got scalar: {time}")
    
    # Ensure strain is a numpy array of floats
    strain = np.asarray(strain, dtype=float)
    
    # Ensure freq_hz is a scalar float
    freq_hz = float(freq_hz)
    
    omega = 2.0 * np.pi * freq_hz
    
    # Extract strain amplitude
    sin_term = np.sin(omega * time)
    cos_term = np.cos(omega * time)
    ones = np.ones_like(time)
    A_strain = np.column_stack([ones, sin_term, cos_term])
    coeffs_strain, _, _, _ = np.linalg.lstsq(A_strain, strain, rcond=None)
    strain_amp = np.sqrt(coeffs_strain[1]**2 + coeffs_strain[2]**2)
    
    if strain_amp < 1e-10:
        strain_amp = (np.max(strain) - np.min(strain)) / 2.0
    
    # Reconstruct: σ(t) = σ₀ + G'·A·sin(ωt) + G''·A·cos(ωt)
    stress_recon = sigma_0 + G_prime * strain_amp * sin_term + G_double_prime * strain_amp * cos_term
    
    return stress_recon


def process_dataset_dma(
    npz_path: Path,
    output_dir: Optional[Path] = None,
    method: str = 'fft_steady_state',
    plot: bool = True
) -> Dict[str, Any]:
    """
    Process a dataset to extract DMA moduli and generate linearized data.
    
    Note: Assumes data was generated with sufficient cycles to reach steady-state.
    Default method uses the last 2 cycles for G', G'' (standard practice).
    
    Args:
        npz_path: Path to input NPZ file
        output_dir: Directory to save output (default: same as input)
        method: Extraction method:
            - 'fft_steady_state': FFT on last 2 cycles with convergence check (recommended)
            - 'fft_robust': FFT with Hanning window + last 5 cycles
            - 'fft_simple': Simple FFT without windowing
            - 'phase_fit': Phase-based curve fitting
            - 'fit': Least squares sin/cos fitting (original)
        plot: Whether to generate plots
    
    Returns:
        Dictionary with extracted moduli and metadata
    """
    # Load data (support both common-grid and varlen-list formats)
    data = np.load(npz_path, allow_pickle=True)
    files = set(data.files)
    
    # Load metadata first (needed for both formats)
    meta_str = data['meta'].item() if isinstance(data['meta'], np.ndarray) else data['meta']
    if isinstance(meta_str, bytes):
        meta_str = meta_str.decode('utf-8')
    meta = json.loads(meta_str)
    
    # Determine output path
    if output_dir is None:
        output_dir = npz_path.parent
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract timestamp from filename
    stem = npz_path.stem
    output_path = output_dir / f"{stem}_dma.npz"
    
    # Create subdirectory for DMA plots (more organized)
    dma_plots_dir = output_dir / f"{stem}_dma_plots"
    dma_plots_dir.mkdir(parents=True, exist_ok=True)
    
    # --- Helper: build per-sample frequency/amplitude lists from metadata or data ---
    def _build_freq_amp_lists_from_meta(num_samples: int) -> (List[float], List[float]):
        freqs_meta: List[float] = []
        amps_meta: List[float] = []
        if 'sinusoid' in meta:
            sin_meta = meta['sinusoid']
            freqs_u = sin_meta.get('freqs_hz', [])
            amps_u = sin_meta.get('amps', [])
            freqs_u = list(map(float, freqs_u))
            amps_u = list(map(float, amps_u))
            if freqs_u and amps_u and num_samples == len(freqs_u) * len(amps_u):
                # Grid: all (A, f) combinations in the same order as generators.py
                for A in amps_u:
                    for f in freqs_u:
                        freqs_meta.append(float(f))
                        amps_meta.append(float(A))
            elif freqs_u and len(freqs_u) == num_samples and amps_u:
                # One frequency per sample, shared amplitude or per-sample amp
                freqs_meta = freqs_u
                if len(amps_u) == num_samples:
                    amps_meta = amps_u
                else:
                    amps_meta = [float(amps_u[0])] * num_samples
        elif 'sinusoid_grid' in meta:
            grid_meta = meta['sinusoid_grid']
            used_pairs = grid_meta.get('used_pairs', [])
            if used_pairs:
                for a, f in used_pairs:
                    amps_meta.append(float(a))
                    freqs_meta.append(float(f))
        return freqs_meta, amps_meta
    
    # Branch on dataset format: common-grid vs varlen-list
    is_varlen = 'time_list' in files and 'strain_list' in files and 'stress_meas_list' in files
    
    sigma_0_list: List[float] = []
    G_prime_list: List[float] = []
    G_double_prime_list: List[float] = []
    freqs: List[float] = []
    amps: List[float] = []
    
    E_inf = meta.get('E_inf', 1.0)
    E1 = meta.get('E1', 2.0)
    
    if not is_varlen:
        # --- Common uniform time grid (time, strain, stress_meas) ---
        time = data['time']
        strain = data['strain']
        stress_meas = data['stress_meas']
        
        S, N = strain.shape
        
        # Try metadata first
        freqs, amps = _build_freq_amp_lists_from_meta(S)
        
        # If metadata doesn't fully specify freqs/amps, estimate from strain
        if not freqs or len(freqs) != S:
            freqs = []
            amps = []
            for j in range(S):
                eps_j = strain[j]
                dt = time[1] - time[0] if len(time) > 1 else 1.0
                fft_vals = fft(eps_j)
                freqs_fft = fftfreq(len(eps_j), dt)
                pos_freqs = freqs_fft[1:len(freqs_fft)//2]
                pos_fft = np.abs(fft_vals[1:len(fft_vals)//2])
                if len(pos_fft) > 0:
                    idx_peak = np.argmax(pos_fft)
                    freq_est = float(pos_freqs[idx_peak])
                else:
                    freq_est = 1.0
                freqs.append(freq_est)
                amp_est = (np.max(eps_j) - np.min(eps_j)) / 2.0
                amps.append(amp_est)
        
        stress_dma_list: List[np.ndarray] = []
        z_dma_list: List[np.ndarray] = []
        
        for j in range(S):
            freq_j = freqs[j % len(freqs)] if freqs else 1.0
            eps_j = strain[j]
            sig_j = stress_meas[j]
            
            # Validate inputs before processing
            stress_range = np.max(sig_j) - np.min(sig_j)
            stress_std = np.std(sig_j)
            stress_mean = np.mean(sig_j)
            if stress_range < 1e-6 or stress_std < 1e-6:
                print(f"[DMA] WARNING: Sample {j} has constant stress:")
                print(f"  - Range: {stress_range:.2e}, Std: {stress_std:.2e}, Mean: {stress_mean:.4f}")
                print(f"  - Time range: [{np.min(time):.4f}, {np.max(time):.4f}] s, {len(time)} points")
                print(f"  - Strain range: [{np.min(eps_j):.4f}, {np.max(eps_j):.4f}], range={np.max(eps_j)-np.min(eps_j):.4f}")
                print(f"  - Frequency: {freq_j:.4f} Hz")
                print(f"  - This suggests data generation issue. Skipping DMA processing.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(stress_mean)
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            strain_range = np.max(eps_j) - np.min(eps_j)
            if strain_range < 1e-6:
                print(f"[DMA] WARNING: Sample {j} has constant strain (range={strain_range:.2e}). Skipping.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            # Check for NaN or Inf in stress (indicates numerical issues)
            if not np.all(np.isfinite(sig_j)):
                nan_count = np.sum(~np.isfinite(sig_j))
                print(f"[DMA] WARNING: Sample {j} has {nan_count}/{len(sig_j)} non-finite stress values (NaN/Inf). "
                      f"This suggests numerical overflow in potential calculation. Using original stress as fallback.")
                # Replace NaN/Inf with mean of finite values, or 0 if all are invalid
                finite_mask = np.isfinite(sig_j)
                if np.any(finite_mask):
                    sig_j_clean = sig_j.copy()
                    sig_j_clean[~finite_mask] = np.mean(sig_j[finite_mask])
                    stress_dma_list.append(sig_j_clean)
                else:
                    stress_dma_list.append(np.zeros_like(sig_j))
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j[finite_mask]) if np.any(finite_mask) else 0.0)
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            if freq_j <= 0 or not np.isfinite(freq_j):
                print(f"[DMA] WARNING: Sample {j} has invalid frequency {freq_j}. Using default 1.0 Hz.")
                freq_j = 1.0
            
            try:
                sigma_0, G_prime, G_double_prime = extract_dma_moduli(
                    time, eps_j, sig_j, freq_j, method=method
                )
                
                # Check for invalid moduli
                if not np.isfinite(sigma_0) or not np.isfinite(G_prime) or not np.isfinite(G_double_prime):
                    print(f"[DMA] WARNING: Sample {j} has invalid moduli: σ₀={sigma_0:.4f}, G'={G_prime:.4f}, G''={G_double_prime:.4f}. "
                          f"Using original stress as fallback.")
                    stress_dma_list.append(sig_j.copy())
                    z_dma_list.append(eps_j.copy())
                    sigma_0_list.append(np.mean(sig_j))
                    G_prime_list.append(0.0)
                    G_double_prime_list.append(0.0)
                    continue
                
                # Check if moduli are unreasonably large
                if abs(G_prime) > 1e6 or abs(G_double_prime) > 1e6:
                    print(f"[DMA] WARNING: Sample {j} has unreasonably large moduli: G'={G_prime:.2e}, G''={G_double_prime:.2e}. "
                          f"Using original stress as fallback.")
                    stress_dma_list.append(sig_j.copy())
                    z_dma_list.append(eps_j.copy())
                    sigma_0_list.append(np.mean(sig_j))
                    G_prime_list.append(0.0)
                    G_double_prime_list.append(0.0)
                    continue
                
                sigma_0_list.append(sigma_0)
                G_prime_list.append(G_prime)
                G_double_prime_list.append(G_double_prime)
                
                stress_dma = reconstruct_linear_stress(
                    time, eps_j, sigma_0, G_prime, G_double_prime, freq_j
                )
                
                # Validate reconstructed stress
                if not np.all(np.isfinite(stress_dma)):
                    print(f"[DMA] WARNING: Sample {j} has invalid reconstructed stress. Using original stress.")
                    stress_dma = sig_j.copy()
                
                stress_dma_list.append(stress_dma)
                z_dma = eps_j - (stress_dma - E_inf * eps_j) / E1
                z_dma_list.append(z_dma)
                
            except Exception as e:
                print(f"[DMA] ERROR: Sample {j} failed during DMA processing: {e}. Using original stress as fallback.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
        
        stress_dma_arr = np.array(stress_dma_list)
        z_dma_arr = np.array(z_dma_list)
        
        # Prepare output data structure
        output_data = {
            'time': time,
            'strain': strain,
            'stress_true': stress_dma_arr,
            'stress_meas': stress_dma_arr,
            'z_true': z_dma_arr,
        }
        
        if plot:
            # Extract unique amps and freqs from metadata for plotting
            amps_unique = None
            freqs_unique = None
            if 'sinusoid' in meta:
                sin_meta = meta['sinusoid']
                freqs_unique = sin_meta.get('freqs_hz', None)
                amps_unique = sin_meta.get('amps', None)
                if freqs_unique:
                    freqs_unique = list(map(float, freqs_unique))
                if amps_unique:
                    amps_unique = list(map(float, amps_unique))
            
            # Plot 1: Moduli vs frequency and amplitude
            plot_dma_moduli(
                freqs, amps, G_prime_list, G_double_prime_list,
                dma_plots_dir / "moduli_vs_amplitude_frequency.png"
            )
            
            # Plot 2: Time history comparison (original vs DMA)
            # Prepare original data dict for comparison
            data_original_dict = {
                'time': time,
                'strain': strain,
                'stress_meas': stress_meas,
                'stress_true': data.get('stress_true', None)
            }
            if 'mask' in data:
                data_original_dict['mask'] = data['mask']
            
            save_dma_time_history_plots(
                data_original_dict, output_data,
                dma_plots_dir / "time_history_comparison",
                title_prefix=stem,
                amps=amps_unique,
                freqs=freqs_unique
            )
        if 'mask' in data:
            output_data['mask'] = data['mask']
        
        payload = {
            'time': output_data['time'],
            'strain': output_data['strain'],
            'stress_true': output_data['stress_true'],
            'stress_meas': output_data['stress_meas'],
            'z_true': output_data['z_true'],
        }
        if 'mask' in output_data:
            payload['mask'] = output_data['mask']
    else:
        # --- Varlen format: lists of arrays with individual time grids ---
        # Stored as object arrays; convert each row to a float ndarray
        time_list = [np.asarray(row, dtype=float) for row in data['time_list']]
        strain_list = [np.asarray(row, dtype=float) for row in data['strain_list']]
        stress_meas_list = [np.asarray(row, dtype=float) for row in data['stress_meas_list']]
        
        S = len(strain_list)
        
        freqs, amps = _build_freq_amp_lists_from_meta(S)
        
        # If metadata doesn't fully specify, estimate per sample
        if not freqs or len(freqs) != S:
            freqs = []
            amps = []
            for j in range(S):
                t_j = time_list[j]
                eps_j = strain_list[j]
                dt = t_j[1] - t_j[0] if len(t_j) > 1 else 1.0
                fft_vals = fft(eps_j)
                freqs_fft = fftfreq(len(eps_j), dt)
                pos_freqs = freqs_fft[1:len(freqs_fft)//2]
                pos_fft = np.abs(fft_vals[1:len(fft_vals)//2])
                if len(pos_fft) > 0:
                    idx_peak = np.argmax(pos_fft)
                    freq_est = float(pos_freqs[idx_peak])
                else:
                    freq_est = 1.0
                freqs.append(freq_est)
                amp_est = (np.max(eps_j) - np.min(eps_j)) / 2.0
                amps.append(amp_est)
        
        stress_dma_list: List[np.ndarray] = []
        z_dma_list: List[np.ndarray] = []
        
        for j in range(S):
            t_j = np.asarray(time_list[j], dtype=float)
            eps_j = np.asarray(strain_list[j], dtype=float)
            sig_j = np.asarray(stress_meas_list[j], dtype=float)
            freq_j = freqs[j % len(freqs)] if freqs else 1.0
            
            # Validate inputs before processing
            if len(t_j) == 0 or len(eps_j) == 0 or len(sig_j) == 0:
                print(f"[DMA] WARNING: Sample {j} has empty arrays. Skipping.")
                stress_dma_list.append(np.zeros_like(t_j) if len(t_j) > 0 else np.array([0.0]))
                z_dma_list.append(np.zeros_like(eps_j) if len(eps_j) > 0 else np.array([0.0]))
                sigma_0_list.append(0.0)
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            # Check if stress is constant (indicates problem with data generation)
            stress_range = np.max(sig_j) - np.min(sig_j)
            stress_std = np.std(sig_j)
            stress_mean = np.mean(sig_j)
            if stress_range < 1e-6 or stress_std < 1e-6:
                print(f"[DMA] WARNING: Sample {j} has constant stress:")
                print(f"  - Range: {stress_range:.2e}, Std: {stress_std:.2e}, Mean: {stress_mean:.4f}")
                print(f"  - Time range: [{np.min(t_j):.4f}, {np.max(t_j):.4f}] s, {len(t_j)} points")
                print(f"  - Strain range: [{np.min(eps_j):.4f}, {np.max(eps_j):.4f}], range={np.max(eps_j)-np.min(eps_j):.4f}")
                print(f"  - Frequency: {freq_j:.4f} Hz")
                print(f"  - This suggests data generation issue. Skipping DMA processing.")
                # Use original stress as fallback
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(stress_mean)
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            # Check if strain is constant
            strain_range = np.max(eps_j) - np.min(eps_j)
            if strain_range < 1e-6:
                print(f"[DMA] WARNING: Sample {j} has constant strain (range={strain_range:.2e}). Skipping.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            # Check for NaN or Inf in stress (indicates numerical issues)
            if not np.all(np.isfinite(sig_j)):
                nan_count = np.sum(~np.isfinite(sig_j))
                print(f"[DMA] WARNING: Sample {j} has {nan_count}/{len(sig_j)} non-finite stress values (NaN/Inf). "
                      f"This suggests numerical overflow in potential calculation. Using original stress as fallback.")
                # Replace NaN/Inf with mean of finite values, or 0 if all are invalid
                finite_mask = np.isfinite(sig_j)
                if np.any(finite_mask):
                    sig_j_clean = sig_j.copy()
                    sig_j_clean[~finite_mask] = np.mean(sig_j[finite_mask])
                    stress_dma_list.append(sig_j_clean)
                else:
                    stress_dma_list.append(np.zeros_like(sig_j))
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j[finite_mask]) if np.any(finite_mask) else 0.0)
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            # Validate frequency
            if freq_j <= 0 or not np.isfinite(freq_j):
                print(f"[DMA] WARNING: Sample {j} has invalid frequency {freq_j}. Using default 1.0 Hz.")
                freq_j = 1.0
            
            # Check time array is valid
            if len(t_j) < 10:
                print(f"[DMA] WARNING: Sample {j} has too few time points ({len(t_j)}). Skipping.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
                continue
            
            try:
                sigma_0, G_prime, G_double_prime = extract_dma_moduli(
                    t_j, eps_j, sig_j, freq_j, method=method
                )
                
                # Check for invalid moduli
                if not np.isfinite(sigma_0) or not np.isfinite(G_prime) or not np.isfinite(G_double_prime):
                    print(f"[DMA] WARNING: Sample {j} has invalid moduli: σ₀={sigma_0:.4f}, G'={G_prime:.4f}, G''={G_double_prime:.4f}. "
                          f"Using original stress as fallback.")
                    stress_dma_list.append(sig_j.copy())
                    z_dma_list.append(eps_j.copy())
                    sigma_0_list.append(np.mean(sig_j))
                    G_prime_list.append(0.0)
                    G_double_prime_list.append(0.0)
                    continue
                
                # Check if moduli are unreasonably large (might indicate numerical issues)
                if abs(G_prime) > 1e6 or abs(G_double_prime) > 1e6:
                    print(f"[DMA] WARNING: Sample {j} has unreasonably large moduli: G'={G_prime:.2e}, G''={G_double_prime:.2e}. "
                          f"Using original stress as fallback.")
                    stress_dma_list.append(sig_j.copy())
                    z_dma_list.append(eps_j.copy())
                    sigma_0_list.append(np.mean(sig_j))
                    G_prime_list.append(0.0)
                    G_double_prime_list.append(0.0)
                    continue
                
                sigma_0_list.append(sigma_0)
                G_prime_list.append(G_prime)
                G_double_prime_list.append(G_double_prime)
                
                stress_dma = reconstruct_linear_stress(
                    t_j, eps_j, sigma_0, G_prime, G_double_prime, freq_j
                )
                
                # Validate reconstructed stress
                if not np.all(np.isfinite(stress_dma)):
                    print(f"[DMA] WARNING: Sample {j} has invalid reconstructed stress. Using original stress.")
                    stress_dma = sig_j.copy()
                
                stress_dma_list.append(stress_dma)
                z_dma = eps_j - (stress_dma - E_inf * eps_j) / E1
                z_dma_list.append(z_dma)
                
            except Exception as e:
                print(f"[DMA] ERROR: Sample {j} failed during DMA processing: {e}. Using original stress as fallback.")
                stress_dma_list.append(sig_j.copy())
                z_dma_list.append(eps_j.copy())
                sigma_0_list.append(np.mean(sig_j))
                G_prime_list.append(0.0)
                G_double_prime_list.append(0.0)
        
        if plot:
            # Extract unique amps and freqs from metadata for plotting
            amps_unique = None
            freqs_unique = None
            if 'sinusoid' in meta:
                sin_meta = meta['sinusoid']
                freqs_unique = sin_meta.get('freqs_hz', None)
                amps_unique = sin_meta.get('amps', None)
                if freqs_unique:
                    freqs_unique = list(map(float, freqs_unique))
                if amps_unique:
                    amps_unique = list(map(float, amps_unique))
            
            # Plot 1: Moduli vs frequency and amplitude
            plot_dma_moduli(
                freqs, amps, G_prime_list, G_double_prime_list,
                dma_plots_dir / "moduli_vs_amplitude_frequency.png"
            )
            
            # Plot 2: Time history comparison (original vs DMA) for varlen format
            data_original_dict = {
                'time_list': time_list,
                'strain_list': strain_list,
                'stress_meas_list': stress_meas_list,
                'stress_true_list': data.get('stress_true_list', None)
            }
            data_dma_dict = {
                'time_list': time_list,
                'strain_list': strain_list,
                'stress_meas_list': stress_dma_list,
                'stress_true_list': stress_dma_list
            }
            
            save_dma_time_history_plots(
                data_original_dict, data_dma_dict,
                dma_plots_dir / "time_history_comparison",
                title_prefix=stem,
                amps=amps_unique,
                freqs=freqs_unique
            )
        
        # For varlen, keep list-of-arrays structure (object arrays in NPZ)
        payload = {
            'time_list': np.array(time_list, dtype=object),
            'strain_list': np.array(strain_list, dtype=object),
            'stress_true_list': np.array(stress_dma_list, dtype=object),
            'stress_meas_list': np.array(stress_dma_list, dtype=object),
            'z_true_list': np.array(z_dma_list, dtype=object),
        }
    
    # Prepare metadata (common for both formats)
    dma_meta = meta.copy()
    dma_meta['dma_processing'] = {
        'method': method,
        'sigma_0': sigma_0_list,
        'G_prime': G_prime_list,
        'G_double_prime': G_double_prime_list,
        'freqs_hz': freqs,
        'amps': amps,
    }
    dma_meta['note'] = 'Linearized DMA data (first harmonic only)'
    
    payload['meta'] = json.dumps(dma_meta)
    
    np.savez_compressed(output_path, **payload)
    print(f"Saved DMA dataset to: {output_path}")
    
    return {
        'output_path': output_path,
        'G_prime': G_prime_list,
        'G_double_prime': G_double_prime_list,
        'freqs': freqs,
        'amps': amps,
        'meta': dma_meta
    }


def save_dma_time_history_plots(
    data_original: Dict[str, Any],
    data_dma: Dict[str, Any],
    output_dir: Path,
    title_prefix: str = "DMA",
    amps: Optional[List[float]] = None,
    freqs: Optional[List[float]] = None
):
    """
    Save time history plots comparing original and DMA-processed data.
    
    Creates per-sample plots showing:
    - Original stress vs DMA linearized stress
    - Original strain (same for both)
    
    Args:
        data_original: Original dataset dictionary
        data_dma: DMA-processed dataset dictionary
        output_dir: Directory to save plots
        title_prefix: Prefix for plot titles
        amps: Optional list of amplitudes. If provided, included in filename and title.
        freqs: Optional list of frequencies. If provided, included in filename and title.
              Order assumed: for A in amps: for f in freqs (all freqs for each amp).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Helper function to get amp and freq for sample index j
    def get_amp_freq(j: int, amps_list: Optional[List[float]], freqs_list: Optional[List[float]]) -> tuple:
        """Calculate amplitude and frequency for sample index j. Order: for A in amps: for f in freqs."""
        if amps_list is None or freqs_list is None:
            return None, None
        n_freqs = len(freqs_list)
        amp_idx = j // n_freqs
        freq_idx = j % n_freqs
        if amp_idx < len(amps_list) and freq_idx < len(freqs_list):
            return amps_list[amp_idx], freqs_list[freq_idx]
        return None, None
    
    # Handle varlen format
    if 'time_list' in data_original:
        time_list_orig = [np.asarray(row, dtype=float) for row in data_original['time_list']]
        strain_list_orig = [np.asarray(row, dtype=float) for row in data_original['strain_list']]
        stress_list_orig = [np.asarray(row, dtype=float) for row in data_original['stress_meas_list']]
        
        time_list_dma = [np.asarray(row, dtype=float) for row in data_dma['time_list']]
        stress_list_dma = [np.asarray(row, dtype=float) for row in data_dma['stress_meas_list']]
        
        S = len(strain_list_orig)
        for j in range(S):
            # Get amplitude and frequency for this sample
            amp, freq = get_amp_freq(j, amps, freqs)
            
            fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
            
            t = time_list_orig[j]
            eps = strain_list_orig[j]
            sig_orig = stress_list_orig[j]
            sig_dma = stress_list_dma[j]
            
            # Top: strain (same for both)
            axs[0].plot(t, eps, color='tab:blue', lw=1.5, label='strain ε(t)')
            axs[0].set_ylabel('Strain ε(t)')
            axs[0].grid(True, alpha=0.3)
            axs[0].legend()
            
            # Bottom: stress comparison
            axs[1].plot(t, sig_orig, color='tab:red', lw=1.5, alpha=0.7, label='Original stress')
            axs[1].plot(t, sig_dma, color='tab:green', lw=1.5, linestyle='--', label='DMA (1st harmonic)')
            axs[1].set_xlabel('Time [s]')
            axs[1].set_ylabel('Stress σ(t)')
            axs[1].grid(True, alpha=0.3)
            axs[1].legend()
            
            # Build title and filename with amp/freq info
            if amp is not None and freq is not None:
                title = f"{title_prefix} - Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz): Original vs DMA"
                filename = f"dma_comparison_sample_{j:03d}_A{amp:.3f}_f{freq:.1f}Hz.png"
            else:
                title = f"{title_prefix} - Sample {j:03d}: Original vs DMA"
                filename = f"dma_comparison_sample_{j:03d}.png"
            
            fig.suptitle(title, fontsize=12)
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
    else:
        # Common grid format
        time_arr = data_original['time']
        strain = data_original['strain']
        stress_orig = data_original['stress_meas']
        stress_dma = data_dma['stress_meas']
        
        S = strain.shape[0]
        for j in range(S):
            # Get amplitude and frequency for this sample
            amp, freq = get_amp_freq(j, amps, freqs)
            
            fig, axs = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
            
            # Top: strain
            axs[0].plot(time_arr, strain[j], color='tab:blue', lw=1.5, label='strain ε(t)')
            axs[0].set_ylabel('Strain ε(t)')
            axs[0].grid(True, alpha=0.3)
            axs[0].legend()
            
            # Bottom: stress comparison
            axs[1].plot(time_arr, stress_orig[j], color='tab:red', lw=1.5, alpha=0.7, label='Original stress')
            axs[1].plot(time_arr, stress_dma[j], color='tab:green', lw=1.5, linestyle='--', label='DMA (1st harmonic)')
            axs[1].set_xlabel('Time [s]')
            axs[1].set_ylabel('Stress σ(t)')
            axs[1].grid(True, alpha=0.3)
            axs[1].legend()
            
            # Build title and filename with amp/freq info
            if amp is not None and freq is not None:
                title = f"{title_prefix} - Sample {j:03d} (A={amp:.3f}, f={freq:.1f} Hz): Original vs DMA"
                filename = f"dma_comparison_sample_{j:03d}_A{amp:.3f}_f{freq:.1f}Hz.png"
            else:
                title = f"{title_prefix} - Sample {j:03d}: Original vs DMA"
                filename = f"dma_comparison_sample_{j:03d}.png"
            
            fig.suptitle(title, fontsize=12)
            fig.tight_layout()
            fig.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
            plt.close(fig)
    
    print(f"Saved DMA comparison plots to: {output_dir}")


def plot_dma_moduli(
    freqs: List[float],
    amps: List[float],
    G_prime: List[float],
    G_double_prime: List[float],
    output_path: Path
):
    """
    Plot storage and loss moduli vs frequency and amplitude.
    
    Creates structured plots showing:
    - G' and G'' vs amplitude at different frequencies (main plots)
    - G' and G'' vs frequency at different amplitudes (secondary plots)
    
    Args:
        freqs: List of frequencies (Hz)
        amps: List of amplitudes
        G_prime: List of storage moduli
        G_double_prime: List of loss moduli
        output_path: Path to save plot
    """
    # Convert to arrays
    freqs_arr = np.array(freqs)
    amps_arr = np.array(amps)
    G_prime_arr = np.array(G_prime)
    G_double_prime_arr = np.array(G_double_prime)
    
    # Get unique frequencies and amplitudes
    unique_freqs = np.unique(freqs_arr)
    unique_amps = np.unique(amps_arr)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # === MAIN PLOTS: G' and G'' vs Amplitude at different frequencies ===
    ax1 = fig.add_subplot(gs[0:2, 0])  # G' vs amplitude (takes 2 rows)
    ax2 = fig.add_subplot(gs[0:2, 1])  # G'' vs amplitude (takes 2 rows)
    
    # Plot G' vs amplitude, one curve per frequency
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_freqs)))
    for i, freq in enumerate(unique_freqs):
        mask = freqs_arr == freq
        if np.sum(mask) > 0:
            amps_f = amps_arr[mask]
            G_prime_f = G_prime_arr[mask]
            # Sort by amplitude for clean line plot
            idx_sort = np.argsort(amps_f)
            ax1.plot(amps_f[idx_sort], G_prime_f[idx_sort], 
                    'o-', color=colors[i], label=f'f={freq:.2f} Hz', 
                    linewidth=2, markersize=6, alpha=0.8)
    
    ax1.set_xlabel('Amplitude', fontsize=12)
    ax1.set_ylabel("G' (Storage Modulus)", fontsize=12)
    ax1.set_title("Storage Modulus vs Amplitude\n(at different frequencies)", fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best', fontsize=9)
    
    # Plot G'' vs amplitude, one curve per frequency
    for i, freq in enumerate(unique_freqs):
        mask = freqs_arr == freq
        if np.sum(mask) > 0:
            amps_f = amps_arr[mask]
            G_double_prime_f = G_double_prime_arr[mask]
            idx_sort = np.argsort(amps_f)
            ax2.plot(amps_f[idx_sort], G_double_prime_f[idx_sort], 
                    's-', color=colors[i], label=f'f={freq:.2f} Hz', 
                    linewidth=2, markersize=6, alpha=0.8)
    
    ax2.set_xlabel('Amplitude', fontsize=12)
    ax2.set_ylabel("G'' (Loss Modulus)", fontsize=12)
    ax2.set_title("Loss Modulus vs Amplitude\n(at different frequencies)", fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best', fontsize=9)
    
    # === SECONDARY PLOTS: G' and G'' vs Frequency at different amplitudes ===
    ax3 = fig.add_subplot(gs[2, 0])  # G' vs frequency
    ax4 = fig.add_subplot(gs[2, 1])  # G'' vs frequency
    
    # Plot G' vs frequency, one curve per amplitude
    colors_amp = plt.cm.viridis(np.linspace(0, 1, len(unique_amps)))
    for i, amp in enumerate(unique_amps):
        mask = amps_arr == amp
        if np.sum(mask) > 0:
            freqs_a = freqs_arr[mask]
            G_prime_a = G_prime_arr[mask]
            idx_sort = np.argsort(freqs_a)
            ax3.plot(freqs_a[idx_sort], G_prime_a[idx_sort], 
                    'o-', color=colors_amp[i], label=f'A={amp:.3f}', 
                    linewidth=1.5, markersize=4, alpha=0.7)
    
    ax3.set_xlabel('Frequency (Hz)', fontsize=11)
    ax3.set_ylabel("G'", fontsize=11)
    ax3.set_title("Storage Modulus vs Frequency\n(at different amplitudes)", fontsize=11)
    ax3.grid(True, alpha=0.3)
    if len(unique_amps) <= 5:  # Only show legend if not too many curves
        ax3.legend(loc='best', fontsize=8, ncol=2)
    
    # Plot G'' vs frequency, one curve per amplitude
    for i, amp in enumerate(unique_amps):
        mask = amps_arr == amp
        if np.sum(mask) > 0:
            freqs_a = freqs_arr[mask]
            G_double_prime_a = G_double_prime_arr[mask]
            idx_sort = np.argsort(freqs_a)
            ax4.plot(freqs_a[idx_sort], G_double_prime_a[idx_sort], 
                    's-', color=colors_amp[i], label=f'A={amp:.3f}', 
                    linewidth=1.5, markersize=4, alpha=0.7)
    
    ax4.set_xlabel('Frequency (Hz)', fontsize=11)
    ax4.set_ylabel("G''", fontsize=11)
    ax4.set_title("Loss Modulus vs Frequency\n(at different amplitudes)", fontsize=11)
    ax4.grid(True, alpha=0.3)
    if len(unique_amps) <= 5:
        ax4.legend(loc='best', fontsize=8, ncol=2)
    
    plt.suptitle('DMA Moduli Analysis', fontsize=14, fontweight='bold', y=0.995)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved DMA moduli plot to: {output_path}")


def main():
    """CLI entry point for DMA processing."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Extract DMA moduli and generate linearized datasets"
    )
    parser.add_argument('input', type=str, help='Input NPZ file path')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory (default: same as input)')
    parser.add_argument('--method', 
                       choices=['fft_steady_state', 'fft_robust', 'fft_simple', 'phase_fit', 'fit', 'fft'],
                       default='fft_steady_state',
                       help='Method for harmonic extraction: fft_steady_state (last 2 cycles, recommended), fft_robust, fft_simple, phase_fit, or fit')
    parser.add_argument('--no-plot', action='store_true',
                       help='Skip plotting')
    
    args = parser.parse_args()
    
    npz_path = Path(args.input)
    if not npz_path.exists():
        print(f"Error: File not found: {npz_path}")
        return
    
    output_dir = Path(args.output_dir) if args.output_dir else None
    
    # Map legacy 'fft' to 'fft_steady_state' for backward compatibility
    method = args.method
    if method == 'fft':
        method = 'fft_steady_state'
    
    result = process_dataset_dma(
        npz_path,
        output_dir=output_dir,
        method=method,
        plot=not args.no_plot
    )
    
    print(f"\nDMA processing complete!")
    print(f"  Output: {result['output_path']}")
    print(f"  Samples processed: {len(result['G_prime'])}")


if __name__ == "__main__":
    main()

