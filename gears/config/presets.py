"""
Pre-configured parameter presets for different problem classes.

Usage:
    from gears.config.presets import get_preset, PRESETS
    
    # Get a preset by name
    preset = get_preset('composition')
    
    # Use in BaselineConfig
    cfg = BaselineConfig(
        **preset,
        # Override specific values if needed
        E_inf=1.0,
        E1=2.0,
        ...
    )
"""

from typing import Dict, Any, Optional

# =============================================================================
# PRESET DEFINITIONS
# =============================================================================

# ---------------------------------------------------------------------------
# Ultra-fast presets for debug / smoke test
# ---------------------------------------------------------------------------
PRESET_DUMMY: Dict[str, Any] = {
    # Goal: run fast, even at poor quality.
    # Meant for light debugging and smoke tests, NOT for scientific results.
    'population_size': 50,
    'generations': 15,
    'gp_max_depth': 2,
    'gp_max_nodes': 8,
    'parsimony_coefficient': 3e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 50,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.1,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 5,
    # DMA temporal resolution (points per cycle) used in advanced benchmark data generation.
    # Kept explicit per-integrator because Euler typically needs more points for similar accuracy.
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

# Even simpler than dummy: meant for very fast smoke tests
# (checking that the whole pipeline runs, not judging the quality
#  of the expressions found).
PRESET_MICRO_DUMMY: Dict[str, Any] = {
    # Small population and few generations
    'population_size': 30, #20,
    'generations': 10, #5,
    # Very limited depth and nodes
    'gp_max_depth': 5, #2,
    'gp_max_nodes': 15, #7,
    # Parsimony as in dummy
    'parsimony_coefficient': 0., #3e-3,
    # Lighter tuning
    'gp_tune_constants': True,
    'gp_tune_maxiter': 500, #20
    'gp_tune_exponents': True,
    # More exploration (small tournaments), small elite
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.05,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.6,
    # Logging frequency
    'log_every': 1,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
}

PRESET_TRIVIAL: Dict[str, Any] = {
    # Tuned after 20260306 Diab et al. analysis:
    #   - depth/nodes increased: best φ* (log(cosh(cA))^p + |A|^q) needs depth 4-5
    #   - parsimony zeroed: composite structures were killed by 3e-3
    #   - maxiter raised: better constant tuning = lower nRMSE
    #   - ppc lowered: 128 was sufficient in all successful runs, halves runtime
    'population_size': 200,
    'generations': 60,
    'gp_max_depth': 7,        # was 3 — best φ* needs depth 6 (log(cosh(c*A))^p)
    'gp_max_nodes': 25,       # was 12 — allow composite sums
    'parsimony_coefficient': 0.,  # was 3e-3 — let structure emerge freely
    'gp_tune_constants': True,
    'gp_tune_maxiter': 300,   # was 120 — more L-BFGS-B budget
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.55,      # was 0.5 — slightly more diversity
    'log_every': 5,
    'dma_ppc_euler': 128,     # was 256 — sufficient and 2× faster
    'dma_ppc_rk4': 64,        # was 128
}

# Cheaper "trivial": meant for DMA/advanced runs, whose cost is
# dominated by (points-per-cycle × cycles × configs × trials).
# Keeps the bias towards simple solutions but cuts the runtime.
PRESET_TRIVIAL_LITE: Dict[str, Any] = {
    # Same keys as micro_dummy, with a slightly larger budget
    # for non-trivial runs.
    'population_size': 60,
    'generations': 10,
    'gp_max_depth': 6,
    'gp_max_nodes': 20,
    'parsimony_coefficient': 0.,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 200,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 2,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
}

PRESET_TRIVIAL_LITE_NM_RESTART: Dict[str, Any] = {
    # Counterpart of trivial_synthetic_v2_nm_restart for experimental data
    # (used for the PDMS data of Section 5 of the paper). Inherits all the
    # "wide" GP hyperparameters of trivial_lite (pop=60, gen=10, depth=6,
    # nodes=20, maxiter=200, parsimony=0) which are necessary to capture
    # complex experimental potentials, but adopts the same robust tuner
    # configuration discovered while debugging the synthetic Bingham case:
    #
    #   • method='neldermead_selective' → N-M for Macaulay-bearing exprs
    #     (gradient-free, navigates the C⁰ kink at |A|=c), L-BFGS-B for
    #     smooth primitives.
    #   • n_restarts=3 → 3 N-M runs (perturbed x0 + last fully random) to
    #     escape local optima where k saturates the upper bound to
    #     compensate an off-target c.
    #   • gp_inner_sum_prob=0.05 → small chance of intra-block sums, same
    #     as the synthetic v2 preset.
    #
    # NOTE: All code-level fixes (25/25/50 init split, k_init ∈ [0.05, 0.5],
    # c_init ∈ [0.01, max|A|], p ∈ {1, 2} as sp.Integer, macaulay_k_bound=1)
    # are global — they apply automatically to this preset too without
    # additional configuration.
    **PRESET_TRIVIAL_LITE,
    'gp_tune_method': 'neldermead_selective',
    'gp_tune_n_restarts': 3,
    'gp_inner_sum_prob': 0.05,
    # DMA / hysteresis numerical settings, aligned with trivial_synthetic_v2:
    # finer dt cap (divisor 4/2 vs default 8/4) for better time resolution,
    # tighter adaptive convergence (max 15 cycles, tol 0.05) on the rollout.
    'dma_adaptive_max_cycles': 15,
    'dma_adaptive_tol': 0.05,
    'dma_dt_max_tau_divisor_euler': 4.0,
    'dma_dt_max_tau_divisor_rk4': 2.0,
}

PRESET_TRIVIAL_LITE_EXPLORATORY: Dict[str, Any] = {
    # More exploratory variant of trivial_lite_nm_restart, aimed at
    # experimental cases where the dissipation potential is genuinely
    # unknown and the GP needs broader search to find a good basin.
    # Trade-off: ~3× wall-clock, but much higher chance of escaping
    # the linear-|A|^p attractor.
    **PRESET_TRIVIAL_LITE_NM_RESTART,
    'population_size': 150,        # was 60: 2.5× more candidates per generation
    'generations': 20,             # was 10: 2× more iterations
    'gp_max_depth': 7,             # was 6: allow one more nesting level
    'gp_max_nodes': 30,            # was 20: longer expressions
    'gp_tune_maxiter': 100,        # was 200: faster per-individual tuning to
                                   # offset the larger pop+gen budget
    'gp_tournament_fraction': 0.07,# was 0.05: slightly stronger selection
    'gp_mut_rate': 0.7,            # was 0.5: more mutation → more exploration
    'gp_inner_sum_prob': 0.15,     # was 0.05: more multi-block individuals
    'parsimony_coefficient': 1e-3, # was 0: light parsimony to avoid bloat
                                   # without crushing complex expressions
}

# ---------------------------------------------------------------------------
# Debug presets for the experimental-SIN benchmark (May 2026)
# ---------------------------------------------------------------------------
# Two lightweight presets for a quick head-to-head comparison of the
# constant-tuning optimizer on smooth (non-Macaulay) expressions.
#
# Rationale for the changes vs trivial_lite_nm_restart:
#
#  • gp_tune_bound_abs 12.0 → 25.0
#      Coefficients in the May 2026 runs were saturating at ~9.6 and ~11.8,
#      hitting the 12.0 ceiling. Widening gives the GP room to find larger
#      frequency/amplitude scale factors.
#
#  • generations 10 → 5
#      Fast feedback loop: only 5 GP iterations, enough to observe optimizer
#      behaviour differences without committing to a full 15 h run.
#
#  • gp_tune_method 'neldermead_selective' → 'lbfgsb' / 'neldermead'
#      'neldermead_selective' silently falls back to L-BFGS-B×1 for any
#      expression that does NOT contain a Macaulay bracket (sp.Max).
#      Since every expression found so far is smooth (sinh/cosh/log/|A|^p),
#      n_restarts=3 was being overridden to 1 every time — the multi-start
#      was NOT running.  The debug presets use explicit methods so the
#      n_restarts setting actually takes effect.
#
#  Preset A – lbfgsb:  gradient-based, fast per call, 3 restarts for all.
#  Preset B – neldermead: gradient-free simplex, 3 restarts for all.
#      Expected outcome: N-M should be more robust on the rough fitness
#      landscape (numerical ODE, finite-difference artefacts) but slower
#      per call; L-BFGS-B×3 is faster and sufficient if the landscape is
#      smooth enough.

_EXPERIMENTAL_SIN_DEBUG_BASE: Dict[str, Any] = {
    **PRESET_TRIVIAL_LITE_NM_RESTART,
    'generations': 5,             # was 10: halved for fast debug iterations
    'gp_tune_bound_abs': 25.0,    # was 12.0: prevent coefficient saturation
    'gp_tune_n_restarts': 3,      # explicit: 3 restarts for ALL expressions
}

PRESET_EXPERIMENTAL_SIN_DEBUG_LBFGSB: Dict[str, Any] = {
    # Preset A: multi-restart L-BFGS-B for all expressions (gradient-based).
    # n_restarts=3 is honoured for every expression type (no selective override).
    **_EXPERIMENTAL_SIN_DEBUG_BASE,
    'gp_tune_method': 'lbfgsb',
}

PRESET_EXPERIMENTAL_SIN_DEBUG_NM: Dict[str, Any] = {
    # Preset B: multi-restart Nelder-Mead for all expressions (gradient-free).
    # Slower per call (~3× L-BFGS-B) but more robust to kinks and flat plateaus
    # introduced by the numerical ODE rollout.
    **_EXPERIMENTAL_SIN_DEBUG_BASE,
    'gp_tune_method': 'neldermead',
}

PRESET_EXPERIMENTAL_SIN_DEBUG_DMA: Dict[str, Any] = {
    # Preset C: DMA scalar fitness (G'/G'' NRMSE via FFT on the ODE rollout).
    # Use with --fitness-mode dma_scalars.
    # More generous maxiter because scalar fitness is cheaper per call than
    # the full-waveform rollout, so NM can afford more iterations.
    **_EXPERIMENTAL_SIN_DEBUG_BASE,
    'gp_tune_method': 'neldermead',
    'gp_tune_maxiter': 400,
    'gp_tune_n_restarts': 5,
    'generations': 10,
}


PRESET_TRIVIAL_SYNTHETIC: Dict[str, Any] = {
    # Frozen snapshot of the old trivial_lite preset used for the paper's
    # synthetic Monte Carlo benchmarks (quadratic + abs_power, Feb 2026).
    # DO NOT modify — these values must match the published results.
    'population_size': 50,
    'generations': 15,
    'gp_max_depth': 3,
    'gp_max_nodes': 12,
    'parsimony_coefficient': 3e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 160,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 5,
    # DMA: doubled from 128/64 to reduce chattering near q→1 (|A|^{q-2} singularity).
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
    # dt cap for low-frequency DMA (dt_max = tau/divisor). Smaller divisor => fewer points.
    # Historical defaults were Euler=8, RK4=4 (very conservative). These are less conservative.
    'dma_dt_max_tau_divisor_euler': 4.0,
    'dma_dt_max_tau_divisor_rk4': 2.0,
    # DMA adaptive convergence: fewer cycles and slightly looser tolerance.
    'dma_adaptive_max_cycles': 15,
    'dma_adaptive_tol': 0.05,
}

PRESET_TRIVIAL_SYNTHETIC_V2: Dict[str, Any] = {
    # Lighter version: original ppc and tune_maxiter for faster runs.
    **PRESET_TRIVIAL_SYNTHETIC,
    'population_size': 50,
    'generations': 15,
    'parsimony_coefficient': 0.01,
    'gp_tune_maxiter': 120,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
    'gp_inner_sum_prob': 0.05,  # 5% probability of an intra-block sum
}

PRESET_TRIVIAL_SYNTHETIC_V2_RESTART: Dict[str, Any] = {
    # V2 + multi-restart L-BFGS-B: 3 perturbed restarts to escape local
    # optima (e.g. a Macaulay threshold stuck at an intermediate c).
    # Total budget: 3 × 60 = 180 iterations (1.5× the V2 base).
    **PRESET_TRIVIAL_SYNTHETIC_V2,
    'gp_tune_method': 'lbfgsb',
    'gp_tune_maxiter': 60,
    'gp_tune_n_restarts': 3,
}

PRESET_TRIVIAL_SYNTHETIC_V2_BH: Dict[str, Any] = {
    # V2 + SELECTIVE basin hopping: BH only for individuals that contain
    # a Macaulay bracket (where the landscape is non-convex in the
    # threshold c). The others use standard L-BFGS-B.
    # Much cheaper than global BH, because only a small fraction of the
    # population contains Max().
    **PRESET_TRIVIAL_SYNTHETIC_V2,
    'gp_tune_method': 'basinhopping_selective',
    'gp_tune_maxiter': 60,
    'gp_tune_bh_niter': 5,
    'gp_tune_bh_temperature': 1.0,
    'gp_tune_bh_stepsize': 0.5,
}

PRESET_TRIVIAL_SYNTHETIC_V2_NM: Dict[str, Any] = {
    # V2 + SELECTIVE Nelder-Mead: identical to v2, except that expressions
    # with a Macaulay bracket use gradient-free N-M instead of L-BFGS-B.
    # L-BFGS-B stalls at the kink |A|=c (zero numerical gradient); N-M
    # uses no gradient and gets past the kink.
    # For smooth expressions (no Max) the pipeline is identical to v2.
    **PRESET_TRIVIAL_SYNTHETIC_V2,
    'gp_tune_method': 'neldermead_selective',
    # gp_tune_maxiter inherited from v2 (120). For N-M the code uses
    # maxiter*3 as a safety cap (360), but N-M usually converges much
    # earlier thanks to the tolerances xatol=1e-3, fatol=1e-4.
}

PRESET_TRIVIAL_SYNTHETIC_V2_NM_HIGHITER: Dict[str, Any] = {
    # V2_NM with a larger iteration budget: tests whether convergence is
    # limited by iterations or by local optima. If recovery does NOT
    # improve, the problem is the local basins, not the budget.
    **PRESET_TRIVIAL_SYNTHETIC_V2_NM,
    'gp_tune_maxiter': 240,  # 2× v2 (N-M cap 480 iterations)
}

PRESET_TRIVIAL_SYNTHETIC_V2_NM_RESTART: Dict[str, Any] = {
    # V2_NM + 3 restarts ONLY for Macaulay expressions: escapes local
    # optima (a compensating k with an off-target c).
    # For smooth expressions (no Max) the code forces n_restarts=1, so the
    # pipeline is identical to v2 (single-shot L-BFGS-B, maxiter=120).
    # For Macaulay: 3 N-M runs from x0 perturbed by ±40%, the last fully random.
    # Preset of the published synthetic benchmarks (E1-E4, out of library).
    **PRESET_TRIVIAL_SYNTHETIC_V2_NM,
    'gp_tune_n_restarts': 3,
    'generations': 5,
}

# Preset strongly biased towards very simple forms (e.g. quadratic), for
# benchmarks such as 'quadratic' where an A**2 structure is expected and
# functions such as cosh/logcosh should not win on a small improvement of
# fit at equal complexity.
PRESET_QUADRATIC_BIASED: Dict[str, Any] = {
    'population_size': 120,
    'generations': 20,
    # Small depth and node count: favour polynomials/monomials but leave
    # some room for constants and additive terms.
    'gp_max_depth': 2,
    'gp_max_nodes': 8,
    # Parsimony as in the trivial preset: at equal fit, a small difference
    # in nodes (e.g. 5 vs 6) does not favour logcosh over A**2. The winner
    # is the one that best approximates G'(A), G''(A).
    'parsimony_coefficient': 3e-3,
    # Keep tuning constants and exponents, to centre the coefficient and the exponent ~2
    'gp_tune_constants': True,
    'gp_tune_maxiter': 150,
    'gp_tune_exponents': True,
    # Slightly more exploitative: larger tournaments, less mutation
    'gp_tournament_fraction': 0.07,
    'gp_elite_fraction': 0.12,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.3,
    'log_every': 2,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_STANDARD: Dict[str, Any] = {
    # For primitives with parameters: eyring_cosh, logcosh, exp_abs, exp_a2
    # Expected: moderate convergence, needs parameter tuning
    'population_size': 150,
    'generations': 20,
    'gp_max_depth': 3,
    'gp_max_nodes': 10,
    'parsimony_coefficient': 1e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 100,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 5,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_COMPOSITION: Dict[str, Any] = {
    # For composed potentials: exp_compose, cosh_compose, power_compose
    # Expected: needs to discover nested structure f(g(A))
    'population_size': 400,
    'generations': 40,
    'gp_max_depth': 4,
    'gp_max_nodes': 20,
    'parsimony_coefficient': 1e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 150,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 5,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_NESTED: Dict[str, Any] = {
    # For deeply nested compositions: multi_mechanism
    # Expected: slow convergence, complex structure discovery
    'population_size': 700,
    'generations': 60,
    'gp_max_depth': 5,
    'gp_max_nodes': 30,
    'parsimony_coefficient': 5e-4,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 200,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.15,  # Higher elite for complex problems
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 5,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_EXPLORATION: Dict[str, Any] = {
    # For initial exploration: find structure, ignore constants
    # Use this for quick structure search before refinement
    'population_size': 500,
    'generations': 15,
    'gp_max_depth': 4,
    'gp_max_nodes': 20,
    'parsimony_coefficient': 1e-4,  # Almost zero: allow complexity
    'gp_tune_constants': False,     # Skip tuning for speed
    'gp_tune_maxiter': 50,
    'gp_tune_exponents': False,
    'gp_tournament_fraction': 0.03,  # Smaller tournament = more diversity
    'gp_elite_fraction': 0.05,
    'gp_cx_rate': 0.7,
    'gp_mut_rate': 0.6,  # Higher mutation = more exploration
    'log_every': 1,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_REFINEMENT: Dict[str, Any] = {
    # For parameter refinement after structure is known
    # Use after exploration phase
    'population_size': 150,
    'generations': 25,
    'gp_max_depth': 4,
    'gp_max_nodes': 20,
    'parsimony_coefficient': 2e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 300,  # More iterations for constants
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.07,  # Larger tournament = more exploitation
    'gp_elite_fraction': 0.15,
    'gp_cx_rate': 0.85,
    'gp_mut_rate': 0.3,  # Lower mutation = more exploitation
    'log_every': 5,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_FAST: Dict[str, Any] = {
    # For quick tests and debugging
    # Not for production: may not converge
    'population_size': 50,
    'generations': 10,
    'gp_max_depth': 3,
    'gp_max_nodes': 10,
    'parsimony_coefficient': 1e-3,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 50,
    'gp_tune_exponents': False,
    'gp_tournament_fraction': 0.1,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.4,
    'log_every': 2,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_ROBUST: Dict[str, Any] = {
    # For noisy data or uncertain problems
    # Higher population, more conservative convergence
    'population_size': 600,
    'generations': 50,
    'gp_max_depth': 4,
    'gp_max_nodes': 18,
    'parsimony_coefficient': 2e-3,  # Prefer simpler models
    'gp_tune_constants': True,
    'gp_tune_maxiter': 150,
    'gp_tune_exponents': True,
    'gp_tune_l2': 1e-5,  # Regularization for noisy data
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.12,
    'gp_cx_rate': 0.75,
    'gp_mut_rate': 0.45,
    'log_every': 5,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

PRESET_EXPERIMENTAL_DIAB: Dict[str, Any] = {
    # For Diab et al. hysteresis loops: intermediate between trivial_lite and
    # experimental.  Starts from auto-estimated E_inf/E1 (no E1 sweep).
    # More capable than trivial_lite (noisy experimental data) but much cheaper
    # than the full experimental preset (pop=400, gen=60).
    'population_size': 50,
    'generations': 15,
    'gp_max_depth': 5,
    'gp_max_nodes': 20,
    'parsimony_coefficient': 0.,  # between trivial_lite (3e-3) and experimental (5e-4)
    'gp_tune_constants': True,
    'gp_tune_maxiter': 150,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.12,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 2,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
}

PRESET_EXPERIMENTAL_DIAB_2: Dict[str, Any] = {
    # For Diab et al. hysteresis loops: intermediate between trivial_lite and
    # experimental.  Starts from auto-estimated E_inf/E1 (no E1 sweep).
    # More capable than trivial_lite (noisy experimental data) but much cheaper
    # than the full experimental preset (pop=400, gen=60).
    'population_size': 200,
    'generations': 20,
    'gp_max_depth': 5,
    'gp_max_nodes': 25,
    'parsimony_coefficient': 0.,  # between trivial_lite (3e-3) and experimental (5e-4)
    'gp_tune_constants': True,
    'gp_tune_maxiter': 300,
    'gp_tune_exponents': True,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 3,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
}

PRESET_EXPERIMENTAL_DIAB_3: Dict[str, Any] = {
    # Diab v3: iteration/debug oriented, still exploratory and scientifically useful.
    # Target use-case: many quick runs with tune-E1 enabled, without collapsing
    # to trivial expressions or exploding runtime.
    'population_size': 100,
    'generations': 12,
    'gp_max_depth': 5,
    'gp_max_nodes': 20,
    # Keep some structure control (v2 had 0.0 and tended to overfit-heavy forms).
    'parsimony_coefficient': 0.,
    'gp_tune_constants': True,
    'gp_tune_maxiter': 200,
    'gp_tune_bound_abs': 12.0,
    'gp_tune_exponents': True,
    # Slightly stronger regularization than global default (1e-6): stabilizes
    # early iterations on noisy loops while keeping enough flexibility.
    'gp_tune_l2': 1e-6,
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.1,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.55,
    'log_every': 2,
    'dma_ppc_euler': 128,
    'dma_ppc_rk4': 64,
}


PRESET_EXPERIMENTAL: Dict[str, Any] = {
    # For experimental DMA data: unknown potential structure, noisy measurements
    # Higher depth and complexity to discover unknown structures
    # Increased exploration: higher population and more generations for better convergence
    'population_size': 400,  # Increased from 200: more exploration for unknown structures
    'generations': 60,  # Increased from 50: more time to converge on noisy/uncertain data
    'gp_max_depth': 5,  # Higher depth to capture complex structures
    'gp_max_nodes': 25,  # More nodes for elaborate expressions
    'parsimony_coefficient': 5e-4,  # Lower than trivial (3e-3): allow complex forms since structure complexity is already limited by max_depth/max_nodes
    'gp_tune_constants': True,
    'gp_tune_maxiter': 200,  # More iterations for fine-tuning on noisy data
    'gp_tune_exponents': True,
    # Note: gp_tune_l2 is not included here - use BaselineConfig default (1e-6)
    # to avoid conflicts when preset is merged with explicit config values
    'gp_tournament_fraction': 0.05,  # Standard tournament size
    'gp_elite_fraction': 0.15,  # Higher elite to preserve good solutions
    'gp_cx_rate': 0.8,  # Standard crossover
    'gp_mut_rate': 0.5,  # Balanced mutation for exploration/exploitation
    'log_every': 3,  # More frequent logging to monitor progress
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

# Preset specialized for Amin et al. step-relaxation (Fig. 6(b)) experimental data.
# Goal: slightly more exploration than 'trivial', but cheaper than full 'experimental'.
PRESET_EXPERIMENTAL_AMIN: Dict[str, Any] = {
    # Moderate-high exploration for unknown φ*(A) with dense, but short, histories.
    'population_size': 300,
    'generations': 30,
    'gp_max_depth': 4,
    'gp_max_nodes': 15,
    # Allow some structural complexity but still penalize monsters.
    'parsimony_coefficient': 1e-3,
    # Keep constant/exponent tuning, but not excessively heavy.
    'gp_tune_constants': True,
    'gp_tune_maxiter': 150,
    'gp_tune_exponents': True,
    # Default regularization (BaselineConfig.gp_tune_l2) is kept.
    'gp_tournament_fraction': 0.05,
    'gp_elite_fraction': 0.12,
    'gp_cx_rate': 0.8,
    'gp_mut_rate': 0.5,
    'log_every': 2,
    'dma_ppc_euler': 256,
    'dma_ppc_rk4': 128,
}

# =============================================================================
# PRESET REGISTRY
# =============================================================================

PRESETS: Dict[str, Dict[str, Any]] = {
    'dummy': PRESET_DUMMY,
    'micro_dummy': PRESET_MICRO_DUMMY,
    'trivial': PRESET_TRIVIAL,
    'trivial_lite': PRESET_TRIVIAL_LITE,
    'trivial_lite_nm_restart': PRESET_TRIVIAL_LITE_NM_RESTART,
    'trivial_lite_exploratory': PRESET_TRIVIAL_LITE_EXPLORATORY,
    'experimental_sin_debug_lbfgsb': PRESET_EXPERIMENTAL_SIN_DEBUG_LBFGSB,
    'experimental_sin_debug_nm': PRESET_EXPERIMENTAL_SIN_DEBUG_NM,
    'experimental_sin_debug_dma': PRESET_EXPERIMENTAL_SIN_DEBUG_DMA,
    'trivial_synthetic': PRESET_TRIVIAL_SYNTHETIC,
    'trivial_synthetic_v2': PRESET_TRIVIAL_SYNTHETIC_V2,
    'trivial_synthetic_v2_restart': PRESET_TRIVIAL_SYNTHETIC_V2_RESTART,
    'trivial_synthetic_v2_bh': PRESET_TRIVIAL_SYNTHETIC_V2_BH,
    'trivial_synthetic_v2_nm': PRESET_TRIVIAL_SYNTHETIC_V2_NM,
    'trivial_synthetic_v2_nm_highiter': PRESET_TRIVIAL_SYNTHETIC_V2_NM_HIGHITER,
    'trivial_synthetic_v2_nm_restart': PRESET_TRIVIAL_SYNTHETIC_V2_NM_RESTART,
    'quadratic_biased': PRESET_QUADRATIC_BIASED,
    'standard': PRESET_STANDARD,
    'composition': PRESET_COMPOSITION,
    'nested': PRESET_NESTED,
    'exploration': PRESET_EXPLORATION,
    'refinement': PRESET_REFINEMENT,
    'fast': PRESET_FAST,
    'robust': PRESET_ROBUST,
    'experimental': PRESET_EXPERIMENTAL,
    'experimental_amin': PRESET_EXPERIMENTAL_AMIN,
    'experimental_diab': PRESET_EXPERIMENTAL_DIAB,
    'experimental_diab_2': PRESET_EXPERIMENTAL_DIAB_2,
    'experimental_diab_3': PRESET_EXPERIMENTAL_DIAB_3,
    # Alias to make CLI usage friendlier (hyphens instead of underscores)
    'experimental-diab-2': PRESET_EXPERIMENTAL_DIAB_2,
    'experimental-diab-3': PRESET_EXPERIMENTAL_DIAB_3,
}

# Mapping from benchmark names to recommended presets
BENCHMARK_TO_PRESET: Dict[str, str] = {
    # Trivial benchmarks
    'quadratic': 'trivial_synthetic',
    'abs_power': 'trivial_synthetic',
    'rate_independent': 'trivial_synthetic',
    
    # Standard benchmarks (primitives with parameters)
    'eyring_cosh': 'standard',
    'logcosh': 'standard',
    'pseudo_huber': 'standard',
    'sinh2': 'standard',
    'exp_abs': 'standard',
    'exp_a2': 'standard',
    'bingham': 'trivial_synthetic',
    
    # Composition benchmarks
    'cosh_compose': 'composition',
    'power_compose': 'composition',
    
    # Nested composition benchmarks
    'multi_mechanism': 'nested',
    
    # Experimental data (unknown potential)
    'experimental_dma': 'experimental',
    'experimental_amin_et_al': 'experimental_amin',
    'experimental_diab_et_al': 'trivial_lite_nm_restart',
    'experimental_sin': 'trivial_lite_nm_restart',
}


# =============================================================================
# API FUNCTIONS
# =============================================================================

def get_preset(name: str) -> Dict[str, Any]:
    """
    Get a preset configuration by name.
    
    Args:
        name: Preset name ('trivial', 'standard', 'composition', 'nested',
              'exploration', 'refinement', 'fast', 'robust', 'experimental')
    
    Returns:
        Dictionary of configuration parameters.
    
    Raises:
        ValueError: If preset name is unknown.
    
    Example:
        >>> preset = get_preset('composition')
        >>> cfg = BaselineConfig(**preset, E_inf=1.0, E1=2.0, ...)
    """
    if name not in PRESETS:
        available = ', '.join(sorted(PRESETS.keys()))
        raise ValueError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[name].copy()


def get_preset_for_benchmark(benchmark_name: str) -> Dict[str, Any]:
    """
    Get the recommended preset for a specific benchmark.
    
    Args:
        benchmark_name: Name of the benchmark (e.g., 'sinh2', 'cosh_compose')
    
    Returns:
        Dictionary of configuration parameters.
    
    Example:
        >>> preset = get_preset_for_benchmark('cosh_compose')
        >>> # Returns PRESET_COMPOSITION
    """
    preset_name = BENCHMARK_TO_PRESET.get(benchmark_name, 'standard')
    return get_preset(preset_name)


def list_presets() -> None:
    """Print a summary of all available presets."""
    print("=" * 70)
    print("AVAILABLE PRESETS")
    print("=" * 70)
    
    for name, preset in PRESETS.items():
        pop = preset.get('population_size', '?')
        gens = preset.get('generations', '?')
        depth = preset.get('gp_max_depth', '?')
        pars = preset.get('parsimony_coefficient', '?')
        print(f"\n{name.upper()}")
        print(f"  population={pop}, generations={gens}, "
              f"max_depth={depth}, parsimony={pars}")


def describe_preset(name: str) -> None:
    """Print detailed information about a preset."""
    preset = get_preset(name)
    print(f"\n{'=' * 50}")
    print(f"PRESET: {name.upper()}")
    print(f"{'=' * 50}")
    for key, value in sorted(preset.items()):
        print(f"  {key}: {value}")


# =============================================================================
# PRESET MODIFICATION HELPERS
# =============================================================================

def make_faster(preset: Dict[str, Any], factor: float = 0.5) -> Dict[str, Any]:
    """
    Create a faster version of a preset (for quick tests).
    
    Reduces population_size and generations by the given factor.
    """
    result = preset.copy()
    result['population_size'] = max(50, int(preset['population_size'] * factor))
    result['generations'] = max(5, int(preset['generations'] * factor))
    result['gp_tune_maxiter'] = max(30, int(preset.get('gp_tune_maxiter', 100) * factor))
    return result


def make_more_exploratory(preset: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a more exploratory version of a preset.
    
    Increases mutation, decreases parsimony, smaller tournaments.
    """
    result = preset.copy()
    result['gp_mut_rate'] = min(0.7, preset.get('gp_mut_rate', 0.5) + 0.1)
    result['parsimony_coefficient'] = preset.get('parsimony_coefficient', 1e-3) / 5
    result['gp_tournament_fraction'] = max(0.02, preset.get('gp_tournament_fraction', 0.05) - 0.02)
    result['gp_elite_fraction'] = max(0.03, preset.get('gp_elite_fraction', 0.1) - 0.03)
    return result


def make_more_exploitative(preset: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a more exploitative version of a preset.
    
    Decreases mutation, increases parsimony, larger tournaments.
    """
    result = preset.copy()
    result['gp_mut_rate'] = max(0.2, preset.get('gp_mut_rate', 0.5) - 0.15)
    result['parsimony_coefficient'] = preset.get('parsimony_coefficient', 1e-3) * 3
    result['gp_tournament_fraction'] = min(0.1, preset.get('gp_tournament_fraction', 0.05) + 0.02)
    result['gp_elite_fraction'] = min(0.2, preset.get('gp_elite_fraction', 0.1) + 0.05)
    return result


# =============================================================================
# MAIN (for testing)
# =============================================================================

if __name__ == "__main__":
    list_presets()
    print("\n")
    describe_preset('composition')

