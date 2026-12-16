"""gears.data.generators

Synthetic data generation for the 1-branch Maxwell/GSM model.

This module has two responsibilities:

1) Define **ground-truth dissipation potentials** φ*(A) used to generate data.
     The flow rule is ż = dφ*/dA(A) with A = E1(ε - z).

2) Generate synthetic datasets (sinusoidal protocols) for benchmarks and debugging.

High-level entry points
----------------------
- `get_phi_star(kind, params)`
    Returns (phi_star, dphi_star) as NumPy-vectorized callables for supported
    potentials (e.g. quadratic, abs_power, eyring_cosh, ...).

- `generate_viscoelastic_data(...)`
    Generates a **common-grid** dataset: one time array and matrices of shape (S, N).

- `generate_viscoelastic_data_varlen_list(...)`
    Generates a **varlen** dataset: lists of per-sample arrays (time/strain/stress/z).
    This is the preferred format for benchmarks that sweep amplitudes/frequencies
    without resampling.

- `generate_viscoelastic_data_varlen(...)`
    Builds variable-length trajectories and maps them back onto a common grid,
    returning (time, strain(S,N), stress(S,N), mask(S,N)).

Numerical notes (important)
---------------------------
- RK4 uses midpoint strain approximated from the discrete strain array
    via `eps_mid = 0.5*(eps[k] + eps[k+1])` (sufficient for dense sampling).

- The effective time step is capped using τ = η/E1:
    dt_max = τ/8 (Euler) and dt_max = τ/4 (RK4). If 1/(ppc*f) is larger, dt is
    reduced (equivalently, effective ppc increases) to keep the integration stable.

- Optional OU process noise is added with an Euler–Maruyama-style update on top
    of the deterministic dynamics.
"""

import numpy as np
from typing import Dict, Optional, Callable, List, Tuple, Any

# Known material parameters used by the generator (can be passed/overridden)
E_INFINITY_DEFAULT = 1.0
E1_DEFAULT = 2.0
ETA_TRUE_DEFAULT = 1.0

# Noise defaults
OU_RATE_DEFAULT = 1.0
OU_SIGMA_DEFAULT = 0.05
MEAS_STRESS_STD_DEFAULT = 0.02

# Small epsilon for numerical guards
_EPS = 1e-12


def _resample_to_common_grid(time_list: List[np.ndarray],
                             series_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resample a list of trajectories onto a common uniform time grid.

    - The common dt is the minimum dt among all inputs.
    - The common duration is the maximum final time.
    - Values are interpolated; a mask marks valid portions (before each sample's final time).

    Args:
        time_list: List of time arrays (N_i,) per sample.
        series_list: List of series arrays (N_i,) per sample (same length as time_list).

    Returns:
        time_common: (N,) common time grid.
        series_common: (S, N) resampled trajectories.
        mask: (S, N) boolean mask, True where data are valid (before t_end of that sample).
    """
    dt_min = min(float(np.min(np.diff(t))) for t in time_list)
    t_max = max(float(t[-1]) for t in time_list)
    N_common = int(np.floor(t_max / dt_min)) + 1
    time_common = np.linspace(0.0, dt_min * (N_common - 1), N_common)
    series_common = np.zeros((len(series_list), N_common), dtype=float)
    mask = np.zeros_like(series_common, dtype=bool)

    for i, (t_i, s_i) in enumerate(zip(time_list, series_list)):
        t_end = float(t_i[-1])
        valid = time_common <= (t_end + _EPS)
        mask[i, valid] = True
        if np.sum(valid) > 0:
            series_common[i, valid] = np.interp(time_common[valid], t_i, s_i)
    return time_common, series_common, mask


# ---------------------------------------------------------------------------
# Ground-truth dissipation potentials (phi_star) and their derivatives
# ---------------------------------------------------------------------------

def _sgn(a: np.ndarray) -> np.ndarray:
    """Compute element-wise sign of array, returning -1, 0, or +1."""
    return np.sign(a)


def _effective_tau(phi_kind: str, phi_params: Optional[Dict[str, Any]],
                   E1: float, eta: float,
                   amps: Optional[List[float]] = None) -> float:
    """Compute an effective relaxation time accounting for nonlinear potentials.

    For Newtonian viscosity (quadratic φ*), τ = η/E₁ is exact.
    For power-law potentials φ* = (c/q)|A|^q with q < 2, the flow rule
    dφ*/dA = c|A|^{q−1}sgn(A) has infinite stiffness at A = 0
    (the linearised rate is λ = c(q−1)|A|^{q−2}E₁ → ∞).  A fixed-step
    integrator must resolve this; otherwise z overshoots ε at the first
    zero-crossing, locking in a spurious DC offset.

    We estimate the *fastest* local relaxation from the smallest expected
    |A|.  Rather than the zero-crossing itself (which gives τ_eff = 0),
    we use A_char = E₁ · amp_min · δ with δ = 0.01 — i.e. 1 % of the
    minimum peak driving force — as a representative "closest approach."

    Returns min(τ_linear, τ_eff) so that the standard cap
    dt_max = τ_eff / divisor respects both the linear and nonlinear regimes.
    """
    tau_linear = eta / E1 if E1 > 0 else 0.01
    phi_params = phi_params or {}
    kind = (phi_kind or '').lower()

    if kind == 'perzyna' and amps:
        # Same hazard as the abs_power branch below, but located at the yield
        # point rather than at the origin: the flow rule
        # c <|A| - sigma_y>^(q-1) diverges as |A| -> sigma_y+ when q < 2, so a
        # fixed-step integrator must resolve it or z overshoots and locks in a
        # spurious offset. The characteristic overstress is taken as 1% of the
        # largest available one, mirroring the abs_power estimate.
        q = float(phi_params.get('q', 2.0))
        sigma_y = float(phi_params.get('sigma_y', 0.5))
        c = 1.0 / float(phi_params.get('eta', 1.0))
        if q < 2.0 and c > 0 and E1 > 0:
            over_max = max((E1 * abs(a) - sigma_y) for a in amps) if amps else 0.0
            m_char = max(over_max, 0.0) * 0.01
            if m_char > 0:
                lam = c * max(q - 1.0, 1e-3) * (m_char ** (q - 2.0)) * E1
                if lam > 0 and np.isfinite(lam):
                    return min(tau_linear, 1.0 / lam)
        return tau_linear

    if kind == 'abs_power' and amps:
        q = float(phi_params.get('q', 2.0))
        c = float(phi_params.get('c', 1.0))
        if q < 2.0 and c > 0 and E1 > 0:
            amp_min = min(abs(a) for a in amps if a != 0) if amps else 0.01
            A_char = E1 * amp_min * 0.01          # 1% of smallest|A|_peak
            if A_char > 0:
                lam = c * max(q - 1.0, 1e-3) * (A_char ** (q - 2.0)) * E1
                if lam > 0 and np.isfinite(lam):
                    tau_eff = 1.0 / lam
                    return min(tau_linear, tau_eff)
    return tau_linear


def get_phi_star(kind: str, params: Dict[str, Any]) -> Tuple[Callable[[np.ndarray], np.ndarray],
                                                             Callable[[np.ndarray], np.ndarray]]:
    """
    Return (phi_star, dphi_star) callables for the requested 'kind'.
    All functions are vectorized over numpy arrays.
    Available kinds and parameters:
      - 'quadratic': eta>0
            phi*(A) = A^2/(2*eta),       dphi = A/eta
      - 'abs_power': c>0, q>=1
            phi*(A) = c * |A|^q / q,     dphi = c * |A|^{q-1} * sgn(A)
      - 'eyring_cosh': c>0, a>0
            phi*(A) = c*(cosh(aA)-1),    dphi = c*a*sinh(aA)
      - 'logcosh': c>0, a>0
            phi*(A) = c*log(cosh(aA)),   dphi = c*a*tanh(aA)
      - 'pseudo_huber': c>0, delta>0
            phi*(A) = c*delta^2 (sqrt(1+(A/delta)^2)-1), dphi = c*A/sqrt(A^2+delta^2)
      - 'sinh2': c>0, a>0
            phi*(A) = c*sinh(aA)^2,      dphi = c*a*sinh(2aA)
      - 'exp_abs': a>0, c>0
            phi*(A) = c*(exp(a|A|)-1-a|A|)/a^2, dphi = c*(exp(a|A|)-1)/a * sgn(A)
      - 'exp_A2': a>0, c>0
            phi*(A) = c*(exp(aA^2)-1)/a, dphi = c*2A*exp(aA^2)
      - 'bingham': eta>0, sigma_y>=0
            phi*(A) = A^2/(2*eta) + sigma_y*|A|, dphi = A/eta + sigma_y*sgn(A)
    """
    k = kind.lower()

    if k == 'quadratic':
        eta = float(params.get('eta', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return (a*a) / (2.0*eta)
        def dphi(a: np.ndarray) -> np.ndarray:
            return a / eta
        return phi, dphi

    if k == 'abs_power':
        c = float(params.get('c', 1.0))
        q = float(params.get('q', 2.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * np.power(np.abs(a), q) / q
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * np.power(np.abs(a), max(q-1.0, 0.0)) * _sgn(a)
        return phi, dphi

    if k == 'eyring_cosh':
        c = float(params.get('c', 1.0))
        a0 = float(params.get('a', 1.0))
        # Clamp argument to prevent overflow in sinh/cosh
        # sinh(x) overflows around x ~ 710, so we clamp a0*a to reasonable range
        MAX_ARG =30.0  # sinh(50) ~ 2.6e21, which is still manageable
        
        def phi(a: np.ndarray) -> np.ndarray:
            arg_raw = a0 * a
            # Check for overflow before clamping
            if np.any(np.abs(arg_raw) > MAX_ARG):
                arg = np.clip(arg_raw, -MAX_ARG, MAX_ARG)
            else:
                arg = arg_raw  # No clamping needed
            return c * (np.cosh(arg) - 1.0)
        
        def dphi(a: np.ndarray) -> np.ndarray:
            arg_raw = a0 * a
            # Check for overflow - only clamp if needed
            overflow_detected = np.any(np.abs(arg_raw) > MAX_ARG)
            
            if overflow_detected:
                # Warn if overflow detected (only once per function instance)
                if not hasattr(dphi, '_clamp_warned'):
                    dphi._clamp_warned = False
                if not dphi._clamp_warned:
                    max_exceeded = np.max(np.abs(arg_raw))
                    print(f"[eyring_cosh] OVERFLOW DETECTED: Argument {max_exceeded:.2f} exceeds clamp limit ±{MAX_ARG}. "
                          f"This may indicate E1 is too high or strain amplitude too large. "
                          f"Consider reducing E1 or using smaller amplitudes.")
                    import warnings
                    warnings.warn(
                        f"[eyring_cosh] Argument {max_exceeded:.2f} exceeds clamp limit ±{MAX_ARG}. "
                        f"This may indicate E1 is too high or strain amplitude too large. "
                        f"Consider reducing E1 or using smaller amplitudes.",
                        RuntimeWarning,
                        stacklevel=3
                    )
                    dphi._clamp_warned = True
                # Clamp to prevent overflow
                arg = np.clip(arg_raw, -MAX_ARG, MAX_ARG)
            else:
                # No overflow, use original value
                arg = arg_raw
            
            return c * a0 * np.sinh(arg)
        
        return phi, dphi

    if k == 'logcosh':
        c = float(params.get('c', 1.0))
        a0 = float(params.get('a', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * np.log(np.cosh(a0*a))
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * a0 * np.tanh(a0*a)
        return phi, dphi

    if k == 'pseudo_huber':
        c = float(params.get('c', 1.0))
        delta = float(params.get('delta', 0.5))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * (delta**2) * (np.sqrt(1.0 + (a/delta)**2) - 1.0)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * a / np.sqrt(a*a + delta*delta)
        return phi, dphi

    if k == 'sinh2':
        c = float(params.get('c', 1.0))
        a0 = float(params.get('a', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            s = np.sinh(a0*a)
            return c * (s*s)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * a0 * np.sinh(2.0*a0*a)
        return phi, dphi

    if k == 'exp_abs':
        c = float(params.get('c', 1.0))
        a0 = float(params.get('a', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            aa = np.abs(a)
            return c * (np.exp(a0*aa) - 1.0 - a0*aa) / (a0*a0)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * (np.exp(a0*np.abs(a)) - 1.0) / a0 * _sgn(a)
        return phi, dphi

    if k == 'exp_a2':
        c = float(params.get('c', 1.0))
        a0 = float(params.get('a', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * (np.exp(a0*a*a) - 1.0) / a0
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * 2.0 * a * np.exp(a0*a*a)
        return phi, dphi

    if k == 'bingham_sum':
        # Legacy: φ*(A) = A²/(2η) + σ_y|A|  (sum of Newtonian + rate-independent, no elastic domain)
        eta = float(params.get('eta', 1.0))
        sigma_y = float(params.get('sigma_y', 0.2))
        def phi(a: np.ndarray) -> np.ndarray:
            return (a*a)/(2.0*eta) + sigma_y*np.abs(a)
        def dphi(a: np.ndarray) -> np.ndarray:
            return a/eta + sigma_y*_sgn(a)
        return phi, dphi

    if k == 'perzyna':
        # phi*(A) = (c/q) <|A| - sigma_y>^q  -- Perzyna overstress family.
        #
        # USED ONLY BY THE E4 BENCHMARK (Table 11). It exists to
        # vary the post-yield KINETICS at a FIXED threshold, which no existing
        # ground truth can do: 'bingham' has the threshold but its exponent is
        # hardcoded at 2, and 'abs_power' has a free exponent but no threshold.
        #
        # It is deliberately a separate kind rather than a generalisation of
        # 'bingham', because 'bingham' is the published E3 ground truth: leaving
        # it byte-identical means the E3 results in the paper stay reproducible.
        # Nothing selects 'perzyna' unless it is asked for by name.
        eta = float(params.get('eta', 1.0))
        sigma_y = float(params.get('sigma_y', 0.5))
        q = float(params.get('q', 2.0))
        if q < 1.0:
            raise ValueError(f"perzyna requires q >= 1 for convexity, got {q}")
        c = 1.0 / eta
        def phi(a: np.ndarray) -> np.ndarray:
            m = np.maximum(np.abs(a) - sigma_y, 0.0)
            return (c / q) * m ** q
        def dphi(a: np.ndarray) -> np.ndarray:
            m = np.maximum(np.abs(a) - sigma_y, 0.0)
            # np.where guards the q = 1 case: there the exponent is 0 and numpy
            # evaluates 0**0 as 1, so without this the flow rate is c EVERYWHERE
            # and the yield threshold is silently inoperative -- the material
            # flows from the first instant. For q > 1 the branch is a no-op
            # since m**(q-1) already vanishes at m = 0.
            return c * np.where(m > 0.0, m ** (q - 1.0), 0.0) * _sgn(a)
        return phi, dphi

    if k == 'bingham':
        # φ*(A) = (1/2η)⟨|A| - σ_Y⟩²  -- Bingham viscoplastic (genuine elastic domain)
        # Exact Macaulay bracket: ⟨x⟩ = max(x, 0)
        # Flow rule: ż = (1/η)⟨|A| - σ_Y⟩·sgn(A)  (zero when |A| ≤ σ_Y)
        eta = float(params.get('eta', 1.0))
        sigma_y = float(params.get('sigma_y', 0.5))
        def phi(a: np.ndarray) -> np.ndarray:
            macaulay = np.maximum(np.abs(a) - sigma_y, 0.0)
            return macaulay**2 / (2.0 * eta)
        def dphi(a: np.ndarray) -> np.ndarray:
            abs_a = np.abs(a)
            macaulay = np.maximum(abs_a - sigma_y, 0.0)
            return (macaulay / eta) * _sgn(a)
        return phi, dphi

    if k == 'rate_independent':
        # φ*(A) = σ_y·|A|  -- rate-independent plasticity (von Mises-type)
        # Flow rule: ż = σ_y·sgn(A) (constant magnitude, direction follows A)
        sigma_y = float(params.get('sigma_y', 0.5))
        def phi(a: np.ndarray) -> np.ndarray:
            return sigma_y * np.abs(a)
        def dphi(a: np.ndarray) -> np.ndarray:
            return sigma_y * _sgn(a)
        return phi, dphi

    # --- COMPOSITION POTENTIALS (non-trivial tests) ---

    if k == 'exp_compose':
        # φ*(A) = c·(exp(A²) - 1)  -- composition: (exp(·)-1) ∘ A²
        c = float(params.get('c', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * (np.exp(a*a) - 1.0)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * 2.0 * a * np.exp(a*a)
        return phi, dphi

    if k == 'cosh_compose':
        # φ*(A) = c·(cosh(A²) - 1)  -- composition: (cosh(·)-1) ∘ A²
        c = float(params.get('c', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * (np.cosh(a*a) - 1.0)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * 2.0 * a * np.sinh(a*a)
        return phi, dphi

    if k == 'power_compose':
        # φ*(A) = c·(A²)^(3/2) = c·|A|³  -- composition: (·)^(3/2) ∘ A²
        c = float(params.get('c', 1.0))
        def phi(a: np.ndarray) -> np.ndarray:
            return c * np.power(np.abs(a), 3.0)
        def dphi(a: np.ndarray) -> np.ndarray:
            return c * 3.0 * np.power(np.abs(a), 2.0) * _sgn(a)
        return phi, dphi

    if k == 'multi_mechanism':
        # φ*(A) = c·(|A|^p + |A|^q)^r  -- nested composition: multi-mechanism coupling
        # Flow rule: ż = c·r·(|A|^p + |A|^q)^(r-1)·(p|A|^(p-1) + q|A|^(q-1))·sgn(A)
        c = float(params.get('c', 1.0))
        p = float(params.get('p', 2.0))
        q = float(params.get('q', 3.0))
        r = float(params.get('r', 1.5))
        def phi(a: np.ndarray) -> np.ndarray:
            inner = np.power(np.abs(a), p) + np.power(np.abs(a), q)
            return c * np.power(inner, r)
        def dphi(a: np.ndarray) -> np.ndarray:
            aa = np.abs(a)
            inner = np.power(aa, p) + np.power(aa, q)
            # d/dA of inner = p|A|^(p-1)·sgn(A) + q|A|^(q-1)·sgn(A)
            d_inner = (p * np.power(aa, max(p-1, 0.0)) + q * np.power(aa, max(q-1, 0.0))) * _sgn(a)
            # d/dA of outer = c·r·inner^(r-1)·d_inner
            return c * r * np.power(inner + 1e-12, r - 1) * d_inner  # +eps for numerical stability
        return phi, dphi

    # Default fallback: quadratic
    return get_phi_star('quadratic', params)


def generate_strain_protocol(t: np.ndarray, seed: Optional[int] = None) -> np.ndarray:
    """
    Generate a randomized sinusoidal strain protocol: ε(t) = A * sin(ω t + φ).

    NOTE: This function is only used as a FALLBACK when no explicit strain_all
    is passed to generate_viscoelastic_data(). In benchmark scripts, strains are
    typically constructed manually (e.g., with np.linspace for amplitudes) and
    passed via strain_all, so this function is NOT called. To change amplitude
    ranges in benchmarks, modify the benchmark script directly, not here.

    Randomly samples amplitude A ∈ [0.01, 0.05], angular frequency ω ∈ [0.5, 2.0],
    and phase φ ∈ [-π, π] to create diverse loading histories for training.

    Args:
        t: Time array of shape (N,).
        seed: Optional random seed for reproducibility.

    Returns:
        Strain array of shape (N,).
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    amplitude = rng.uniform(0.01, 0.05)
    omega = rng.uniform(0.5, 2.0)
    phase = rng.uniform(-np.pi, np.pi)
    return amplitude * np.sin(omega * t + phase)


def generate_viscoelastic_data(
    T: float,
    num_time_points: int,
    num_samples: int,
    E_inf: float = E_INFINITY_DEFAULT,
    E1: float = E1_DEFAULT,
    eta: float = ETA_TRUE_DEFAULT,
    # Ground-truth dissipation potential selector
    phi_kind: str = 'quadratic',
    phi_params: Optional[Dict[str, Any]] = None,
    # Optional explicit strains: shape (num_samples, num_time_points)
    strain_all: Optional[np.ndarray] = None,
    use_process_noise: bool = True,
    ou_rate: float = OU_RATE_DEFAULT,
    ou_sigma: float = OU_SIGMA_DEFAULT,
    meas_stress_std: float = MEAS_STRESS_STD_DEFAULT,
    base_seed: int = 42,
    integrator: str = 'euler'
) -> Dict:
    """
    Generate synthetic viscoelastic data from a single-branch Maxwell model.

    True model:
        ψ(ε, z) = 0.5 E∞ ε² + 0.5 E₁ (ε - z)²
        φ*(A) chosen by (phi_kind, phi_params); evolution ż = dφ*/dA(A)

    Args:
        T: Total simulation time.
        num_time_points: Number of time samples.
        num_samples: Number of strain trajectories.
        E_inf, E1, eta: Material parameters.
        phi_kind: Type of dissipation potential.
        phi_params: Parameters for the potential.
        strain_all: Optional explicit strain trajectories (S, N).
        use_process_noise: Whether to add OU process noise.
        ou_rate, ou_sigma: OU noise parameters.
        meas_stress_std: Measurement noise standard deviation.
        base_seed: Random seed.
        integrator: Integration scheme for z evolution:
            - 'euler': Explicit Euler (1st order, same as fitting - may cause inverse crime)
            - 'rk4': Runge-Kutta 4th order (more accurate, avoids inverse crime)

    Returns:
        dict with keys:
          - time: (N,) time array
          - strain: (S, N) strain trajectories
          - stress_true: (S, N)
          - stress_meas: (S, N)
          - z_true: (S, N)
          - strain_funcs: List[Callable[[float], float]]
          - params: dict of parameters for reference
    """
    time_arr = np.linspace(0.0, T, num_time_points)
    dt = time_arr[1] - time_arr[0]

    user_strain = strain_all is not None
    if not user_strain:
        strain_all = np.zeros((num_samples, num_time_points))
    z_true_all = np.zeros((num_samples, num_time_points))
    stress_true_all = np.zeros((num_samples, num_time_points))
    stress_meas_all = np.zeros((num_samples, num_time_points))
    strain_funcs: List[Callable[[float], float]] = []

    # Prepare ground-truth dissipation potential
    # All potential parameters must be passed via phi_params dict.
    # Example: phi_kind='quadratic', phi_params={'eta': 1.0}
    if phi_params is None:
        phi_params = {}
    phi_func, dphi_func = get_phi_star(phi_kind, phi_params)

    for j in range(num_samples):
        # Strain protocol
        if not user_strain:
            sample_seed = base_seed + j * 1000
            eps = generate_strain_protocol(time_arr, seed=sample_seed)
            strain_all[j] = eps
        else:
            eps = strain_all[j]

        # Callable strain function via interpolation.
        # NOTE: Currently unused since we use fixed-step Euler integration which only
        # accesses eps[k]. Retained for future compatibility with adaptive integrators
        # (e.g., scipy.integrate.solve_ivp) that may query ε(t) at arbitrary times.
        def _make_strain_func(eps_arr, t_arr):
            def _f(t):
                return np.interp(t, t_arr, eps_arr)
            return _f
        strain_funcs.append(_make_strain_func(eps, time_arr))

        # Internal variable evolution: ż = dφ*/dA(A) where A = E1*(ε - z)
        # Choice of integrator affects accuracy. Using RK4 for generation while
        # Euler is used in fitting avoids "inverse crime" (same discretization bias).
        z = 0.0
        xi = 0.0  # OU state
        z_arr = np.zeros(num_time_points)
        z_arr[0] = z

        # Helper: compute ż given z and strain at index k
        def _z_dot(z_val: float, k_idx: int) -> float:
            eps_k = eps[k_idx]
            A_k = E1 * (eps_k - z_val)
            return float(dphi_func(np.array([A_k]))[0])

        # Helper: ż given z and epsilon value (for RK4 midpoint stages: ε(t + dt/2))
        def _z_dot_eps(z_val: float, eps_val: float) -> float:
            A_k = E1 * (eps_val - z_val)
            return float(dphi_func(np.array([A_k]))[0])

        for k in range(num_time_points - 1):
            # OU noise update (same for both integrators)
            if use_process_noise and ou_sigma > 0.0:
                dW = np.sqrt(dt) * np.random.randn()
                xi = xi - ou_rate * xi * dt + ou_sigma * np.sqrt(2.0 * ou_rate) * dW
            else:
                xi = 0.0

            if integrator.lower() == 'rk4':
                # Runge-Kutta 4th order: ε at t, t+dt/2, t+dt (classical RK4)
                k1 = _z_dot(z, k)
                eps_mid = 0.5 * (eps[k] + eps[k + 1])
                k2 = _z_dot_eps(z + 0.5 * dt * k1, eps_mid)
                k3 = _z_dot_eps(z + 0.5 * dt * k2, eps_mid)
                k4 = _z_dot(z + dt * k3, k + 1)
                z_dot_rk4 = (k1 + 2*k2 + 2*k3 + k4) / 6.0
                # OU noise after deterministic RK4 step (Euler–Maruyama style). For a proper SDE
                # one would use a stochastic RK4 with noise in the stages; this is an approximation,
                # fine for small ou_sigma but worth keeping in mind.
                z = z + dt * (z_dot_rk4 + xi)
            else:
                # Explicit Euler (1st order) - default, matches fitting integrator
                z_dot_true = _z_dot(z, k)
                z = z + dt * (z_dot_true + xi)

            # Check for NaN/Inf during integration
            if not np.isfinite(z):
                print(f"[WARNING] generate_viscoelastic_data: Sample {j}, step {k+1}: z became non-finite (z={z})", flush=True)
                print(f"  - eps_k={eps[k]}, z_prev={z_arr[k]}, dt={dt}", flush=True)
                break  # Stop integration for this sample
            
            z_arr[k + 1] = z

        z_true_all[j] = z_arr
        stress_true = E_inf * eps + E1 * (eps - z_arr)
        stress_true_all[j] = stress_true
        
        # Check for NaN in stress
        if np.any(~np.isfinite(stress_true)):
            nan_count = np.sum(~np.isfinite(stress_true))
            print(f"[WARNING] generate_viscoelastic_data: Sample {j}: Found {nan_count} NaN/Inf in stress_true", flush=True)
            print(f"  - z_arr has NaN: {np.any(~np.isfinite(z_arr))}", flush=True)
            print(f"  - eps has NaN: {np.any(~np.isfinite(eps))}", flush=True)
        
        if meas_stress_std > 0.0:
            stress_meas = stress_true + meas_stress_std * np.random.randn(num_time_points)
        else:
            stress_meas = stress_true.copy()
        stress_meas_all[j] = stress_meas
        
        # Check for NaN in stress_meas
        if np.any(~np.isfinite(stress_meas)):
            nan_count = np.sum(~np.isfinite(stress_meas))
            print(f"[WARNING] generate_viscoelastic_data: Sample {j}: Found {nan_count} NaN/Inf in stress_meas", flush=True)

    return {
        'time': time_arr,
        'strain': strain_all,
        'stress_true': stress_true_all,
        'stress_meas': stress_meas_all,
        'z_true': z_true_all,
        'strain_funcs': strain_funcs,
        'params': {
            'E_inf': E_inf,
            'E1': E1,
            'eta': eta,
            'phi_kind': phi_kind,
            'phi_params': phi_params,
            'ou_sigma': ou_sigma,
            'meas_stress_std': meas_stress_std,
            'integrator': integrator
        }
    }


def generate_viscoelastic_data_varlen(
    amps: List[float],
    freqs: List[float],
    cycles: int = 5,
    ppc: int = 128,
    E_inf: float = E_INFINITY_DEFAULT,
    E1: float = E1_DEFAULT,
    eta: float = ETA_TRUE_DEFAULT,
    phi_kind: str = 'quadratic',
    phi_params: Optional[Dict[str, Any]] = None,
    use_process_noise: bool = True,
    ou_rate: float = OU_RATE_DEFAULT,
    ou_sigma: float = OU_SIGMA_DEFAULT,
    meas_stress_std: float = MEAS_STRESS_STD_DEFAULT,
    base_seed: int = 42,
    integrator: str = 'euler',
    offset: float = 0.0,
    dt_max_tau_divisor_euler: float = 8.0,
    dt_max_tau_divisor_rk4: float = 4.0,
) -> Dict:
    """
    Generate viscoelastic data with per-sample time grids (variable lengths).

    Each (A, f) pair gets its own time grid:
        T_i = cycles / f
        dt_i = 1 / (ppc * f)
    The resulting trajectories are resampled onto a common uniform grid with
    dt = min(dt_i) and T = max(T_i). A mask marks valid time points per sample.
    """
    phi_params = {} if phi_params is None else phi_params
    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_true_list: List[np.ndarray] = []
    stress_meas_list: List[np.ndarray] = []
    z_true_list: List[np.ndarray] = []

    # Cap dt for stability and accuracy.
    # For nonlinear potentials (e.g. abs_power q<2), τ_eff can be much smaller
    # than the linear τ = η/E₁ because the stiffness diverges near A = 0.
    tau = _effective_tau(phi_kind, phi_params, E1, eta, amps)
    use_euler = (integrator or "rk4").lower() == "euler"
    div_euler = float(dt_max_tau_divisor_euler) if float(dt_max_tau_divisor_euler) > 0 else 8.0
    div_rk4 = float(dt_max_tau_divisor_rk4) if float(dt_max_tau_divisor_rk4) > 0 else 4.0
    dt_max = tau / div_euler if use_euler else tau / div_rk4

    sample_idx = 0
    for A in amps:
        for f in freqs:
            T_i = cycles / float(f)
            dt_i = 1.0 / (ppc * float(f))
            dt_i = min(dt_i, dt_max)
            N_i = int(np.floor(T_i / dt_i)) + 1
            t_i = np.linspace(0.0, dt_i * (N_i - 1), N_i)
            strain_i = offset + A * np.sin(2.0 * np.pi * f * t_i)

            data_i = generate_viscoelastic_data(
                T=T_i,
                num_time_points=N_i,
                num_samples=1,
                E_inf=E_inf,
                E1=E1,
                eta=eta,
                phi_kind=phi_kind,
                phi_params=phi_params,
                strain_all=np.array([strain_i]),
                use_process_noise=use_process_noise,
                ou_rate=ou_rate,
                ou_sigma=ou_sigma,
                meas_stress_std=meas_stress_std,
                base_seed=base_seed + sample_idx * 1000,
                integrator=integrator
            )
            time_list.append(t_i)
            strain_list.append(strain_i)
            stress_true_list.append(data_i['stress_true'][0])
            stress_meas_list.append(data_i['stress_meas'][0])
            z_true_list.append(data_i['z_true'][0])
            sample_idx += 1

    # Resample all trajectories onto a common grid, keep mask
    time_common, strain_common, mask = _resample_to_common_grid(time_list, strain_list)
    _, stress_true_common, _ = _resample_to_common_grid(time_list, stress_true_list)
    _, stress_meas_common, _ = _resample_to_common_grid(time_list, stress_meas_list)
    _, z_true_common, _ = _resample_to_common_grid(time_list, z_true_list)

    return {
        'time': time_common,
        'strain': strain_common,
        'stress_true': stress_true_common,
        'stress_meas': stress_meas_common,
        'z_true': z_true_common,
        'mask': mask,
        'params': {
            'E_inf': E_inf,
            'E1': E1,
            'eta': eta,
            'phi_kind': phi_kind,
            'phi_params': phi_params,
            'ou_sigma': ou_sigma,
            'meas_stress_std': meas_stress_std,
            'integrator': integrator,
            'cycles': cycles,
            'ppc': ppc,
            'amps': amps,
            'freqs': freqs
        }
    }


def generate_viscoelastic_data_varlen_list(
    amps: List[float],
    freqs: List[float],
    cycles: int = 5,
    ppc: int = 128,
    E_inf: float = E_INFINITY_DEFAULT,
    E1: float = E1_DEFAULT,
    eta: float = ETA_TRUE_DEFAULT,
    phi_kind: str = 'quadratic',
    phi_params: Optional[Dict[str, Any]] = None,
    use_process_noise: bool = True,
    ou_rate: float = OU_RATE_DEFAULT,
    ou_sigma: float = OU_SIGMA_DEFAULT,
    meas_stress_std: float = MEAS_STRESS_STD_DEFAULT,
    base_seed: int = 42,
    integrator: str = 'euler',
    offset: float = 0.0,
    dt_max_tau_divisor_euler: float = 8.0,
    dt_max_tau_divisor_rk4: float = 4.0,
    waveform: str = 'sin',
    samples_list: Optional[List[tuple]] = None,
) -> Dict:
    """
    Generate viscoelastic data per-sample (no resampling, no mask).

    Returns lists of arrays, one per (amp, freq) pair, each with its own time grid.

    Args:
        waveform: 'sin' (default) or 'triangle'. Triangle wave uses constant
            strain rate ±4·A·f, natural for rate-independent plasticity.
        samples_list: Optional list of (amp, freq) tuples. If provided, these
            pairs are used directly instead of the Cartesian product amps × freqs.
    """
    phi_params = {} if phi_params is None else phi_params
    time_list: List[np.ndarray] = []
    strain_list: List[np.ndarray] = []
    stress_true_list: List[np.ndarray] = []
    stress_meas_list: List[np.ndarray] = []
    z_true_list: List[np.ndarray] = []

    # Cap dt for stability and accuracy.
    # For nonlinear potentials (e.g. abs_power q<2), τ_eff can be much smaller
    # than the linear τ = η/E₁ because the stiffness diverges near A = 0.
    _amps_for_tau = [a for a, _ in samples_list] if samples_list else amps
    tau = _effective_tau(phi_kind, phi_params, E1, eta, _amps_for_tau)
    use_euler = (integrator or "rk4").lower() == "euler"
    div_euler = float(dt_max_tau_divisor_euler) if float(dt_max_tau_divisor_euler) > 0 else 8.0
    div_rk4 = float(dt_max_tau_divisor_rk4) if float(dt_max_tau_divisor_rk4) > 0 else 4.0
    dt_max = tau / div_euler if use_euler else tau / div_rk4

    # Build sample pairs: either from explicit list or Cartesian product
    if samples_list is not None:
        _sample_pairs = list(samples_list)
    else:
        _sample_pairs = [(A, f) for A in amps for f in freqs]

    sample_idx = 0
    for A, f in _sample_pairs:
        T_i = cycles / float(f)
        dt_i = 1.0 / (ppc * float(f))
        dt_i = min(dt_i, dt_max)
        N_i = int(np.floor(T_i / dt_i)) + 1
        t_i = np.linspace(0.0, dt_i * (N_i - 1), N_i)
        if waveform == 'triangle':
            from scipy.signal import sawtooth
            # Phase-shifted so ε(0)=0, like sin but with constant strain rate
            strain_i = offset + A * sawtooth(2.0 * np.pi * f * t_i + np.pi / 2, width=0.5)
        else:
            strain_i = offset + A * np.sin(2.0 * np.pi * f * t_i)

        data_i = generate_viscoelastic_data(
            T=T_i,
            num_time_points=N_i,
            num_samples=1,
            E_inf=E_inf,
            E1=E1,
            eta=eta,
            phi_kind=phi_kind,
            phi_params=phi_params,
            strain_all=np.array([strain_i]),
            use_process_noise=use_process_noise,
            ou_rate=ou_rate,
            ou_sigma=ou_sigma,
            meas_stress_std=meas_stress_std,
            base_seed=base_seed + sample_idx * 1000,
            integrator=integrator
        )
        time_list.append(t_i)
        strain_list.append(strain_i)
        stress_true_list.append(data_i['stress_true'][0])
        stress_meas_list.append(data_i['stress_meas'][0])
        z_true_list.append(data_i['z_true'][0])
        sample_idx += 1

    return {
        'time_list': time_list,
        'strain_list': strain_list,
        'stress_true_list': stress_true_list,
        'stress_meas_list': stress_meas_list,
        'z_true_list': z_true_list,
        'params': {
            'E_inf': E_inf,
            'E1': E1,
            'eta': eta,
            'phi_kind': phi_kind,
            'phi_params': phi_params,
            'ou_sigma': ou_sigma,
            'meas_stress_std': meas_stress_std,
            'integrator': integrator,
            'cycles': cycles,
            'ppc': ppc,
            'amps': amps,
            'freqs': freqs
        }
    }


