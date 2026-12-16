import numpy as np
from typing import Callable, Optional, Dict, Any, Tuple
from dataclasses import dataclass


def effective_ppc_for_plot(
    ppc_base: int,
    freq_hz: float,
    E1: float,
    eta: float = 1.0,
    integrator: str = "rk4",
    dt_max_tau_divisor_euler: float = 8.0,
    dt_max_tau_divisor_rk4: float = 4.0,
) -> int:
    """
        Return ppc >= ppc_base such that dt = 1/(ppc*freq) <= dt_max.

        We use a conservative cap based on the material time scale tau = eta/E1:
            dt_max = tau / divisor
        with separate divisors for Euler vs RK4.

        Smaller divisor => larger dt_max => fewer points per cycle (faster) but less conservative.
    """
    if E1 <= 0:
        return max(ppc_base, 2)
    tau = eta / E1
    integ = (integrator or "rk4").lower()
    if integ == "euler":
        divisor = float(dt_max_tau_divisor_euler) if float(dt_max_tau_divisor_euler) > 0 else 8.0
    else:
        divisor = float(dt_max_tau_divisor_rk4) if float(dt_max_tau_divisor_rk4) > 0 else 4.0
    dt_max = tau / divisor
    ppc_min = max(2, int(np.ceil(1.0 / (float(freq_hz) * dt_max))))
    return max(ppc_base, ppc_min)


def rollout_candidate(
    derivative_func: Callable[[float], float],
    time_arr: np.ndarray,
    strain: np.ndarray,
    E_inf: float,
    E1: float,
    integrator: str = 'euler',
    z0: float = 0.0,
    n_substeps: int = 1,
) -> Optional[np.ndarray]:
    """
    Simulate viscoelastic response using a candidate flow rule.

    Performs integration of:
        ż = dφ*/dA(A)  where  A = E₁(ε - z)
        σ = E∞ε + E₁(ε - z) = E∞ε + A

    Args:
        derivative_func: Callable returning dφ*/dA given A.
        time_arr: (N,) time array.
        strain: (N,) strain trajectory for one sample.
        E_inf: Equilibrium modulus.
        E1: Branch modulus.
        integrator: Integration scheme:
            - 'euler': Explicit Euler (1st order) - fast, use for fitness evaluation
            - 'rk4': Runge-Kutta 4th order - accurate, use for final plotting
        z0: Initial value of internal variable z. Use 0 for virgin material; for
            protocols with a pre-step phase (e.g. staggered step strain), set z0
            from data so that A_pred(0) matches A_recon(0): z0 = ε(0) - (σ(0) - E∞ε(0))/E1.

    Returns:
        (N,) predicted stress trajectory, or None if simulation fails
        (e.g., divergence, NaN values).
    """
    try:
        num_time = len(time_arr)
        dt = time_arr[1] - time_arr[0]
        z = float(z0)
        stress_pred = np.zeros(num_time)

        # Physics-based bound on z (inelastic strain): same order as applied strain.
        # Prevents blow-up that yields finite but huge stress and nRMSE (e.g. 243e6).
        max_strain = float(np.nanmax(np.abs(np.asarray(strain, dtype=float))))
        z_bound = max(100.0 * max_strain, 100.0)
        # Reject only truly explosive dynamics (1e9); 1e6 was too restrictive for stiff expressions
        stress_bound = 1e9
        z_dot_bound = 1e9

        use_rk4 = integrator.lower() == 'rk4'

        # Helper: compute ż given z and strain index (suppress overflow; we treat inf/nan as failure)
        def _z_dot(z_val: float, k_idx: int) -> float:
            eps_k = strain[k_idx]
            A_k = E1 * (eps_k - z_val)
            with np.errstate(over="ignore", invalid="ignore"):
                zd = derivative_func(A_k)
            return float(np.real(zd))

        # Helper: ż given z and epsilon value (for RK4 midpoint stages: ε(t + dt/2))
        def _z_dot_eps(z_val: float, eps_val: float) -> float:
            A_k = E1 * (eps_val - z_val)
            with np.errstate(over="ignore", invalid="ignore"):
                zd = derivative_func(A_k)
            return float(np.real(zd))

        for k in range(num_time):
            eps_k = strain[k]
            A_k = E1 * (eps_k - z)
            stress_pred[k] = E_inf * eps_k + A_k

            if not np.isfinite(stress_pred[k]) or abs(stress_pred[k]) > stress_bound:
                return None

            if k < num_time - 1:
                # Sub-stepping: if n_substeps > 1, decompose the [k, k+1] window
                # into n_substeps inner integration steps with γ linearly
                # interpolated between strain[k] and strain[k+1]. Used to keep
                # Euler/RK4 stable when the candidate is stiff (small τ_eff)
                # without paying the cost of resampling the data grid.
                sub_dt = dt / n_substeps
                eps_a = float(strain[k])
                eps_b = float(strain[k + 1])
                for s in range(n_substeps):
                    frac_a = s / n_substeps
                    frac_b = (s + 1) / n_substeps
                    eps_sa = eps_a + (eps_b - eps_a) * frac_a
                    eps_sm = eps_a + (eps_b - eps_a) * (0.5 * (frac_a + frac_b))
                    eps_sb = eps_a + (eps_b - eps_a) * frac_b
                    if use_rk4:
                        k1 = _z_dot_eps(z, eps_sa)
                        k2 = _z_dot_eps(z + 0.5 * sub_dt * k1, eps_sm)
                        k3 = _z_dot_eps(z + 0.5 * sub_dt * k2, eps_sm)
                        k4 = _z_dot_eps(z + sub_dt * k3, eps_sb)
                        z_dot = (k1 + 2*k2 + 2*k3 + k4) / 6.0
                    else:
                        z_dot = _z_dot_eps(z, eps_sa)
                    if not np.isfinite(z_dot) or abs(z_dot) > z_dot_bound:
                        return None
                    z = z + sub_dt * z_dot
                    if not np.isfinite(z) or abs(z) > z_bound:
                        return None

        if not np.all(np.isfinite(stress_pred)):
            return None
        return stress_pred
    except Exception:
        return None


@dataclass
class DMAConfig:
    """Configuration for DMA-mode fitness evaluation.
    
    When DMA mode is enabled, the fitness is computed by:
    1. Running a longer rollout with burn-in cycles to reach steady state
    2. Extracting G' and G'' from the rollout using FFT on the last cycles
    3. Reconstructing linear stress from G' and G''
    4. Comparing the reconstructed stress with the target DMA stress
    
    This ensures that both the target data and the candidate rollout are
    compared in the same representation (linear viscoelastic first harmonic).
    
    Two modes are available:
    - Fixed mode (adaptive=False): Uses fixed burn_in_cycles
    - Adaptive mode (adaptive=True): Iteratively increases cycles until G', G'' converge
    """
    freq_hz: float  # Frequency in Hz
    amplitude: float  # Strain amplitude for this sample
    offset: float = 0.0  # Strain offset
    use_last_cycles: int = 2  # Number of last cycles for G', G'' extraction (standard: last 2 cycles)
    burn_in_cycles: int = 4  # Additional cycles for burn-in (fixed mode only)
    ppc: int = 128  # Points per cycle
    # Adaptive mode parameters
    adaptive: bool = True  # If True, adaptively find cycles for convergence
    adaptive_min_cycles: int = 5  # Minimum cycles to start with (need 5 to compare 4 vs 4)
    adaptive_max_cycles: int = 15  # Maximum cycles to try (reduced from 30 for speed)
    adaptive_tol: float = 0.05  # Convergence tolerance (5% relative error, was 2%)
    # Pre-computed target moduli (optional, for efficiency)
    G_prime_target: Optional[float] = None  # If provided, skip extraction from target
    G_double_prime_target: Optional[float] = None
    sigma_0_target: Optional[float] = None
    # Hysteresis (full-stress) mode: compare all harmonics, not just first
    full_stress_mode: bool = False
    stress_target: Optional[np.ndarray] = None  # Target stress for one steady-state cycle
    # When set (experimental_sin + --fitness-mode hysteresis_meas), the rollout
    # uses *this measured strain history* as input instead of generating a
    # pure sinusoid. Eliminates the "input mismatch" between A·sin(ωt) and the
    # real (slightly non-sinusoidal) measured γ(t). Same length as stress_target.
    strain_target: Optional[np.ndarray] = None
    # Hysteresis loop-area penalty (--fitness-mode hysteresis_loop).
    # When loop_area_weight > 0 and loop_area_target is set, the fitness adds
    # a term: λ · |area(σ_pred, γ_rollout) − loop_area_target| / |loop_area_target|.
    # Captures dissipation per cycle (∮ σ dγ), which a small NRMSE on σ(t)
    # may *not* reflect because most of σ(t) is elastic backbone.
    loop_area_target: Optional[float] = None
    loop_area_weight: float = 0.0
    waveform: str = 'sin'  # 'sin' or 'triangle'
    # Optional dt cap (seconds). When set, ppc is increased so that
    # dt = 1/(ppc*freq) <= dt_max.  This allows propagating _effective_tau
    # constraints from data generation into candidate evaluation.
    dt_max: Optional[float] = None


def _run_rollout_n_cycles(
    derivative_func: Callable[[float], float],
    n_cycles: int,
    freq_hz: float,
    amplitude: float,
    offset: float,
    ppc: int,
    E_inf: float,
    E1: float,
    integrator: str,
    waveform: str = 'sin',
    dt_max: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Helper: run rollout for n_cycles and return (time, strain, stress)."""
    T_total = n_cycles / freq_hz
    dt = 1.0 / (ppc * freq_hz)
    if dt_max is not None and dt_max > 0 and dt > dt_max:
        ppc = max(ppc, int(np.ceil(1.0 / (freq_hz * dt_max))))
        dt = 1.0 / (ppc * freq_hz)
    N_total = int(np.floor(T_total / dt)) + 1
    time_full = np.linspace(0.0, dt * (N_total - 1), N_total)

    omega = 2.0 * np.pi * freq_hz
    if waveform == 'triangle':
        from scipy.signal import sawtooth
        strain_full = offset + amplitude * sawtooth(omega * time_full + np.pi / 2, width=0.5)
    else:
        strain_full = offset + amplitude * np.sin(omega * time_full)
    
    stress_full = rollout_candidate(
        derivative_func, time_full, strain_full, E_inf, E1, integrator
    )
    
    if stress_full is None:
        return None
    
    return time_full, strain_full, stress_full


def rollout_candidate_dma(
    derivative_func: Callable[[float], float],
    dma_config: DMAConfig,
    E_inf: float,
    E1: float,
    integrator: str = 'euler'
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float]]:
    """
    Simulate viscoelastic response with DMA extraction for fitness evaluation.
    
    This function:
    1. Generates sinusoidal strain with burn-in + evaluation cycles
    2. Runs the rollout to reach steady state
    3. Extracts G' and G'' from the last cycles using FFT
    4. Reconstructs linear stress using the extracted moduli
    
    Two modes are available:
    - Fixed mode (adaptive=False): Uses fixed burn_in_cycles + use_last_cycles
    - Adaptive mode (adaptive=True): Iteratively increases cycles until G', G'' converge
    
    This ensures that the candidate rollout is compared in the same
    representation as the DMA-processed target data.
    
    Args:
        derivative_func: Callable returning dφ*/dA given A.
        dma_config: DMA configuration (frequency, amplitude, cycles, etc.)
        E_inf: Equilibrium modulus.
        E1: Branch modulus.
        integrator: Integration scheme ('euler' or 'rk4').
    
    Returns:
        Tuple of (time_eval, stress_recon, sigma_0, G_prime, G_double_prime)
        where stress_recon is the linear stress on the evaluation time window,
        or None if simulation fails.
    """
    # Import DMA functions here to avoid circular imports
    from gears.data.dma_analysis import extract_dma_moduli_fft, reconstruct_linear_stress
    
    try:
        cfg = dma_config
        omega = 2.0 * np.pi * cfg.freq_hz
        
        if cfg.adaptive:
            # Adaptive mode: iteratively increase cycles until convergence
            G_prime_prev = None
            G_double_prime_prev = None
            
            for n_cycles in range(cfg.adaptive_min_cycles, cfg.adaptive_max_cycles + 1):
                result = _run_rollout_n_cycles(
                    derivative_func, n_cycles, cfg.freq_hz, cfg.amplitude,
                    cfg.offset, cfg.ppc, E_inf, E1, integrator,
                    waveform=cfg.waveform,
                    dt_max=cfg.dt_max,
                )
                
                if result is None:
                    return None
                
                time_full, strain_full, stress_full = result
                
                # Extract G' and G'' from the last N cycles (default: 4, matches fft_steady_state)
                sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
                    time_full, strain_full, stress_full, cfg.freq_hz,
                    use_last_cycles=cfg.use_last_cycles, window='hanning'
                )
                
                # Check convergence
                if G_prime_prev is not None and G_double_prime_prev is not None:
                    # Compute relative errors
                    if abs(G_prime_prev) > 1e-10:
                        rel_err_G_prime = abs(G_prime - G_prime_prev) / abs(G_prime_prev)
                    else:
                        rel_err_G_prime = abs(G_prime - G_prime_prev)
                    
                    if abs(G_double_prime_prev) > 1e-10:
                        rel_err_G_double = abs(G_double_prime - G_double_prime_prev) / abs(G_double_prime_prev)
                    else:
                        rel_err_G_double = abs(G_double_prime - G_double_prime_prev)
                    
                    # Check if converged
                    if rel_err_G_prime < cfg.adaptive_tol and rel_err_G_double < cfg.adaptive_tol:
                        # Converged! Use current values
                        break
                
                G_prime_prev = G_prime
                G_double_prime_prev = G_double_prime
            
            # Use the final converged (or max cycles) values
            
        else:
            # Fixed mode: use burn_in_cycles + use_last_cycles
            total_cycles = cfg.burn_in_cycles + cfg.use_last_cycles
            
            result = _run_rollout_n_cycles(
                derivative_func, total_cycles, cfg.freq_hz, cfg.amplitude,
                cfg.offset, cfg.ppc, E_inf, E1, integrator,
                dt_max=cfg.dt_max,
            )
            
            if result is None:
                return None
            
            time_full, strain_full, stress_full = result
            
            # Extract G' and G'' from the last cycles
            sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
                time_full, strain_full, stress_full, cfg.freq_hz,
                use_last_cycles=cfg.use_last_cycles, window='hanning'
            )
        
        # Time array for evaluation (only last cycles - same as target data)
        # Use effective dt consistent with dt_max cap
        dt_eff = 1.0 / (cfg.ppc * cfg.freq_hz)
        if cfg.dt_max is not None and cfg.dt_max > 0 and dt_eff > cfg.dt_max:
            dt_eff = 1.0 / (max(cfg.ppc, int(np.ceil(1.0 / (cfg.freq_hz * cfg.dt_max)))) * cfg.freq_hz)
        T_eval = cfg.use_last_cycles / cfg.freq_hz
        N_eval = int(np.floor(T_eval / dt_eff)) + 1
        time_eval = np.linspace(0.0, dt_eff * (N_eval - 1), N_eval)
        
        # Generate strain for evaluation window
        strain_eval = cfg.offset + cfg.amplitude * np.sin(omega * time_eval)
        
        # Reconstruct linear stress using extracted moduli
        stress_recon = reconstruct_linear_stress(
            time_eval, strain_eval, sigma_0, G_prime, G_double_prime, cfg.freq_hz
        )
        
        if not np.all(np.isfinite(stress_recon)):
            return None
        
        return time_eval, stress_recon, sigma_0, G_prime, G_double_prime
        
    except Exception:
        return None


def rollout_candidate_hysteresis(
    derivative_func: Callable[[float], float],
    dma_config: DMAConfig,
    E_inf: float,
    E1: float,
    integrator: str = 'euler'
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """
    Simulate viscoelastic response with adaptive G'/G'' convergence, returning
    the FULL (nonlinear) stress for the last steady-state cycle.

    Same convergence criterion as rollout_candidate_dma (relative change of
    G' and G'' below adaptive_tol between successive window sizes), but the
    returned stress contains all harmonics -- not the linearized first-harmonic
    reconstruction.

    Returns:
        Tuple of (time_last_cycle, strain_last_cycle, stress_full_last_cycle,
                  G_prime, G_double_prime) or None on failure.
    """
    from gears.data.dma_analysis import extract_dma_moduli_fft

    try:
        cfg = dma_config
        dt = 1.0 / (cfg.ppc * cfg.freq_hz)
        # Effective ppc and dt respecting dt_max cap
        ppc_eff = cfg.ppc
        if cfg.dt_max is not None and cfg.dt_max > 0 and dt > cfg.dt_max:
            ppc_eff = max(cfg.ppc, int(np.ceil(1.0 / (cfg.freq_hz * cfg.dt_max))))
        dt_eff = 1.0 / (ppc_eff * cfg.freq_hz)

        # --- adaptive or fixed convergence (identical logic to rollout_candidate_dma) ---
        if cfg.adaptive:
            G_prime_prev = None
            G_double_prime_prev = None

            for n_cycles in range(cfg.adaptive_min_cycles, cfg.adaptive_max_cycles + 1):
                result = _run_rollout_n_cycles(
                    derivative_func, n_cycles, cfg.freq_hz, cfg.amplitude,
                    cfg.offset, cfg.ppc, E_inf, E1, integrator,
                    waveform=cfg.waveform,
                    dt_max=cfg.dt_max,
                )
                if result is None:
                    return None

                time_full, strain_full, stress_full = result

                sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
                    time_full, strain_full, stress_full, cfg.freq_hz,
                    use_last_cycles=cfg.use_last_cycles, window='hanning'
                )

                if G_prime_prev is not None and G_double_prime_prev is not None:
                    rel_Gp = (abs(G_prime - G_prime_prev) /
                              max(abs(G_prime_prev), 1e-10))
                    rel_Gpp = (abs(G_double_prime - G_double_prime_prev) /
                               max(abs(G_double_prime_prev), 1e-10))
                    if rel_Gp < cfg.adaptive_tol and rel_Gpp < cfg.adaptive_tol:
                        break

                G_prime_prev = G_prime
                G_double_prime_prev = G_double_prime
        else:
            total_cycles = cfg.burn_in_cycles + cfg.use_last_cycles
            result = _run_rollout_n_cycles(
                derivative_func, total_cycles, cfg.freq_hz, cfg.amplitude,
                cfg.offset, cfg.ppc, E_inf, E1, integrator,
                dt_max=cfg.dt_max,
            )
            if result is None:
                return None

            time_full, strain_full, stress_full = result

            sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
                time_full, strain_full, stress_full, cfg.freq_hz,
                use_last_cycles=cfg.use_last_cycles, window='hanning'
            )

        # --- extract the last full cycle of the NONLINEAR stress ---
        N_last_cycle = ppc_eff
        if len(stress_full) < N_last_cycle:
            return None

        stress_last = stress_full[-N_last_cycle:]
        strain_last = strain_full[-N_last_cycle:]
        time_last = np.linspace(0.0, dt_eff * (N_last_cycle - 1), N_last_cycle)

        # If dt_max bumped ppc_eff above cfg.ppc, downsample back so that the
        # returned arrays match the target discretisation (cfg.ppc points).
        if ppc_eff > cfg.ppc:
            t_coarse = np.linspace(time_last[0], time_last[-1], cfg.ppc)
            stress_last = np.interp(t_coarse, time_last, stress_last)
            strain_last = np.interp(t_coarse, time_last, strain_last)
            time_last = t_coarse

        if not np.all(np.isfinite(stress_last)):
            return None

        return time_last, strain_last, stress_last, G_prime, G_double_prime

    except Exception:
        return None


### UNUSED — replaced by pre-computed G'/G'' targets in sr_baseline.py (lines 399-407).
### Target moduli are now extracted once and stored in DMAConfig.G_prime_target / G_double_prime_target,
### so per-evaluation re-extraction is no longer needed. Kept for reference.
#
# def extract_dma_from_target(
#     time_arr: np.ndarray,
#     strain: np.ndarray,
#     stress_target: np.ndarray,
#     freq_hz: float,
#     use_last_cycles: int = 2
# ) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, float]]:
#     """
#     Extract DMA moduli and reconstruct linear stress from target data.
#     """
#     from gears.data.dma_analysis import extract_dma_moduli_fft, reconstruct_linear_stress
#
#     try:
#         sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
#             time_arr, strain, stress_target, freq_hz,
#             use_last_cycles=use_last_cycles, window='hanning'
#         )
#         stress_recon = reconstruct_linear_stress(
#             time_arr, strain, sigma_0, G_prime, G_double_prime, freq_hz
#         )
#         if not np.all(np.isfinite(stress_recon)):
#             return None
#         return time_arr, stress_recon, sigma_0, G_prime, G_double_prime
#     except Exception:
#         return None




def rollout_candidate_hysteresis_measured(
    derivative_func: Callable[[float], float],
    dma_config: DMAConfig,
    E_inf: float,
    E1: float,
    integrator: str = 'rk4',
    n_burn: int = 8,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]]:
    """
    Variant of ``rollout_candidate_hysteresis`` that uses the **measured**
    strain history (``dma_config.strain_target``) as the rollout input,
    instead of regenerating a pure sinusoid ``A·sin(ωt)``.

    Rationale: the experimental γ(t) is not a perfect sinusoid (rig
    compliance, control loop, slack → small 2nd/3rd harmonics in γ).
    Feeding the model the *actual* measured γ history eliminates the
    input-mismatch bias in the fitness comparison.

    Periodic burn-in: the single measured cycle is replicated ``n_burn + 1``
    times back-to-back. The ODE is integrated through all of them; only the
    *last* cycle (steady state) is returned for comparison with the target.

    Returns (time_last_cycle, strain_last_cycle, stress_last_cycle,
             G_prime, G_double_prime) or None on failure.
    """
    from gears.data.dma_analysis import extract_dma_moduli_fft

    cfg = dma_config
    strain_cycle = cfg.strain_target
    if strain_cycle is None:
        return None
    strain_cycle = np.asarray(strain_cycle, dtype=float)
    ppc = len(strain_cycle)
    if ppc < 8:
        return None
    T = 1.0 / cfg.freq_hz
    dt = T / ppc

    # Build a long strain history: (n_burn + 1) replicas of the measured cycle.
    n_total = n_burn + 1
    strain_full = np.tile(strain_cycle, n_total)
    time_full = np.arange(strain_full.size) * dt

    # Integrate σ via the SLS ODE: dz/dt = ∂φ*/∂A, A = E1·(ε − z)
    z = np.zeros(strain_full.size)
    for k in range(1, strain_full.size):
        A_k = E1 * (strain_full[k - 1] - z[k - 1])
        try:
            dphi = float(derivative_func(A_k))
        except Exception:
            return None
        if not np.isfinite(dphi):
            return None
        if integrator == 'rk4':
            def f(zk, eps):
                return float(derivative_func(E1 * (eps - zk)))
            k1 = f(z[k - 1], strain_full[k - 1])
            k2 = f(z[k - 1] + 0.5 * dt * k1, 0.5 * (strain_full[k - 1] + strain_full[k]))
            k3 = f(z[k - 1] + 0.5 * dt * k2, 0.5 * (strain_full[k - 1] + strain_full[k]))
            k4 = f(z[k - 1] + dt * k3, strain_full[k])
            z[k] = z[k - 1] + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            z[k] = z[k - 1] + dt * dphi

    stress_full = E_inf * strain_full + E1 * (strain_full - z)
    if not np.all(np.isfinite(stress_full)):
        return None

    # Last cycle only.
    strain_last = strain_full[-ppc:]
    stress_last = stress_full[-ppc:]
    time_last = np.arange(ppc) * dt

    try:
        sigma_0, G_prime, G_double_prime = extract_dma_moduli_fft(
            time_full[-ppc * 2:], strain_full[-ppc * 2:], stress_full[-ppc * 2:],
            cfg.freq_hz, use_last_cycles=1, window='hanning',
        )
    except Exception:
        sigma_0 = float(np.mean(stress_last))
        G_prime = G_double_prime = 0.0

    return time_last, strain_last, stress_last, G_prime, G_double_prime
