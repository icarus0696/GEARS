import random
import sys
import signal
import numpy as np
import sympy as sp
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from dataclasses import dataclass

from gears.simulate.rollout import (
    rollout_candidate, rollout_candidate_dma, rollout_candidate_hysteresis,
    rollout_candidate_hysteresis_measured, DMAConfig,
)
from gears.eval.metrics import compute_nrmse
from scipy.optimize import minimize, basinhopping, Bounds

A = sp.Symbol('A', real=True)

# Global flag for exponent optimization (set by search_potential_gp before generation)
_TUNE_EXPONENTS: bool = True

# Probability of generating an intra-block sum (set by search_potential_gp; 0.0 = disabled)
_INNER_SUM_PROB: float = 0.0

# When False, the grammar is restricted to positive linear combinations of
# primitives: the "outer" branch of _generate_convex_expr is removed, so no
# composition f(g(A)) is ever generated (neither at initialization nor by
# mutation). Used for the composition-extension ablation; default True keeps
# the published behaviour bit-identical. Set by search_potential_gp.
_ALLOW_COMPOSITION: bool = True

# Names in _EXCLUDED_PRIMITIVES are removed from the primitive library. The
# library is sampled at exactly one place, _generate_convex_base(), which every
# path reaches -- the "base" branch, the inner expression of a composition, the
# pure-base slot of the initial population, and mutation via
# _generate_convex_term -- so filtering there covers the whole search.
#
# _PRIMITIVE_COUNTS tallies how many times each primitive is actually
# constructed. An exclusion that silently failed to take effect on some path
# would produce a plausible result rather than an error, so the ablation is
# only worth reporting once this counter shows zero for the excluded names.
_PRIMITIVE_NAMES: frozenset = frozenset({
    'abs_p', 'cosh_minus1', 'logcosh', 'pseudo_huber', 'sinh2',
    'exp_abs_variant', 'exp_A2_variant', 'macaulay_softplus'})
_EXCLUDED_PRIMITIVES: frozenset = frozenset()
_PRIMITIVE_COUNTS: Dict[str, int] = {}

# Upper bound for initial Macaulay threshold c sampling (set by search_potential_gp).
# Physically c = σ_y must lie in (0, max|A|_observed], otherwise no yield is seen
# in the data and σ_y is unidentifiable. Callers should pass max|A|_training so that
# initial Macaulay primitives cover the full physical range. Defaults to 1.0 (legacy).
_MACAULAY_C_INIT_MAX: Optional[float] = None

# When False (default): Macaulay exponent p is emitted as sp.Integer so the
# tuner leaves it fixed at its sampled value {1, 2}. This enforces the physical
# constraint that p has only two classical regimes and prevents non-physical
# drift to intermediate values (e.g. p=1.24) that overfit noise.
# When True: p is emitted as sp.Float so the tuner treats it as a continuous
# parameter. Enable only when the physical prior {1, 2} is not desired.
_TUNE_MACAULAY_P: bool = False

# Integer exponents available to the Macaulay primitive. Kept integer on
# purpose: the flow rule is <|A|-sigma_Y>^(p-1), so p names a classical model
# rather than a fitted number --- p=1 rate-independent (Coulomb) plasticity,
# p=2 Bingham, p=3 Perzyna with overstress exponent 2 --- whereas a continuous
# exponent has no established interpretation for yield-type potentials and, in
# the tuner, drifts to non-physical values on noisy landscapes.
#
# The default {1, 2} is the published library and must stay that way, or every
# published synthetic result changes. {1, 2, 3} is used by the post-yield
# kinetics benchmark E4 (Table 11), whose ground truths need p=3.
_MACAULAY_P_SET: Tuple[float, ...] = (1.0, 2.0)


def _fix_abs_power(expr: sp.Expr) -> sp.Expr:
    """
    Fix SymPy's simplification of Abs(A)**p derivatives.
    
    SymPy simplifies d/dA[Abs(A)**p] to p*Abs(A**(p-1))*sign(A), which is
    numerically unstable for negative A when p-1 is not an integer.
    This function replaces Abs(A**(exp)) with Abs(A)**exp, which is
    mathematically equivalent but numerically stable.
    
    Also removes Abs(A) from denominators to avoid division by zero issues.
    
    Only applies when the base is A (not other expressions), ensuring we don't
    modify other Abs forms that may be correct.
    
    Recursively applies to all function arguments (not just Mul/Add) to handle
    nested cases like sinh(Abs(A**(c0-1))).
    """
    # Base case 1: Abs(A**(exp)) -> Abs(A)**exp
    if isinstance(expr, sp.Abs) and isinstance(expr.args[0], sp.Pow):
        base, exp = expr.args[0].args
        if base == A:
            return sp.Abs(A)**exp
    
    # Base case 2: Division by Abs(A) - remove denominator
    # Handle Mul that contains Abs(A)**(-1) or 1/Abs(A)
    if isinstance(expr, sp.Mul):
        # First, recursively fix all arguments
        fixed_args = [_fix_abs_power(arg) for arg in expr.args]
        
        # Check if any argument is Abs(A)**(-1) or contains it
        has_abs_denom = False
        abs_denom_idx = None
        
        for i, arg in enumerate(fixed_args):
            if isinstance(arg, sp.Pow) and isinstance(arg.args[0], sp.Abs):
                if arg.args[0].args[0] == A and arg.args[1] == -1:
                    has_abs_denom = True
                    abs_denom_idx = i
                    break
        
        if has_abs_denom:
            # Remove Abs(A)**(-1) from args
            new_args = [arg for i, arg in enumerate(fixed_args) if i != abs_denom_idx]
            
            # Rebuild expression
            if len(new_args) == 0:
                # This shouldn't happen, but handle it
                return expr
            
            new_expr = sp.Mul(*new_args)
            
            # Now handle different cases based on what's in the numerator
            # Case 1: A / Abs(A) -> sign(A)
            if new_expr == A:
                return sp.sign(A)
            
            # Case 2: expr * A / Abs(A) -> expr * sign(A)
            if isinstance(new_expr, sp.Mul) and A in new_expr.args:
                new_factors = []
                for factor in new_expr.args:
                    if factor == A:
                        new_factors.append(sp.sign(A))
                    else:
                        new_factors.append(factor)
                return sp.Mul(*new_factors)
            
            # Case 3: Abs(A)**p / Abs(A) -> Abs(A)**(p-1)
            if isinstance(new_expr, sp.Pow) and isinstance(new_expr.args[0], sp.Abs):
                if new_expr.args[0].args[0] == A:
                    exp = new_expr.args[1]
                    return sp.Abs(A)**(exp - 1)
            
            # Case 4: (expr1 + expr2) / Abs(A) -> simplify each term
            if isinstance(new_expr, sp.Add):
                new_terms = []
                for term in new_expr.args:
                    # Recursively fix the term first
                    term_fixed = _fix_abs_power(term)
                    # If term is Abs(A)**p, simplify to Abs(A)**(p-1)
                    if isinstance(term_fixed, sp.Pow) and isinstance(term_fixed.args[0], sp.Abs):
                        if term_fixed.args[0].args[0] == A:
                            exp = term_fixed.args[1]
                            new_terms.append(sp.Abs(A)**(exp - 1))
                        else:
                            # Recursively handle term / Abs(A)
                            new_terms.append(_fix_abs_power(term_fixed / sp.Abs(A)))
                    elif isinstance(term_fixed, sp.Mul):
                        # Check if term contains Abs(A)**p
                        has_abs_power = False
                        abs_power_exp = None
                        other_factors = []
                        for factor in term_fixed.args:
                            if isinstance(factor, sp.Pow) and isinstance(factor.args[0], sp.Abs):
                                if factor.args[0].args[0] == A:
                                    has_abs_power = True
                                    abs_power_exp = factor.args[1]
                                else:
                                    other_factors.append(factor)
                            else:
                                other_factors.append(factor)
                        
                        if has_abs_power:
                            # Simplify: Abs(A)**p * other / Abs(A) -> Abs(A)**(p-1) * other
                            new_terms.append(sp.Mul(*other_factors) * sp.Abs(A)**(abs_power_exp - 1))
                        elif A in term_fixed.args:
                            # If term contains A, replace A with sign(A)
                            new_factors = []
                            for factor in term_fixed.args:
                                if factor == A:
                                    new_factors.append(sp.sign(A))
                                else:
                                    new_factors.append(factor)
                            new_terms.append(sp.Mul(*new_factors))
                        else:
                            # Recursively handle term / Abs(A)
                            new_terms.append(_fix_abs_power(term_fixed / sp.Abs(A)))
                    else:
                        # For other cases, recursively handle term / Abs(A)
                        new_terms.append(_fix_abs_power(term_fixed / sp.Abs(A)))
                return sp.Add(*new_terms)
            
            # For other cases, return the expression without Abs(A) in denominator
            # and let recursion handle further simplification
            return _fix_abs_power(new_expr)
        
        # No Abs(A) in denominator, check for Abs(A)**(exp)*A pattern where exp could be negative
        # This handles cases like Abs(A)**(c0-2)*A -> Abs(A)**(c0-1)*sign(A)
        # Check if we have both A and Abs(A)**(exp) in the Mul
        has_A = False
        abs_power_idx = None
        abs_power_exp = None
        
        def _could_be_negative(exp):
            """Check if exp could be negative."""
            if isinstance(exp, (sp.Float, sp.Integer, int, float)):
                return float(exp) < 0
            elif isinstance(exp, sp.Add):
                # For Add, check if it's something like c0 - 2 (could be negative)
                # We'll be conservative: if it contains a negative term, it could be negative
                for term in exp.args:
                    if isinstance(term, (sp.Float, sp.Integer, int, float)) and float(term) < 0:
                        return True
                    elif isinstance(term, sp.Mul):
                        # Check if any factor is negative
                        for factor in term.args:
                            if isinstance(factor, (sp.Float, sp.Integer, int, float)) and float(factor) < 0:
                                return True
                # If it's like c0 - 2, we can't be sure, but it's safer to handle it
                # if there's a subtraction pattern
                if len(exp.args) == 2:
                    # Check if one term is negative (like c0 + (-2) or c0 - 2)
                    if any(isinstance(term, sp.Mul) and any(
                        isinstance(f, (sp.Float, sp.Integer, int, float)) and float(f) < 0
                        for f in term.args
                    ) for term in exp.args):
                        return True
                return False
            elif isinstance(exp, sp.Symbol):
                # For a bare Symbol, we can't know, but in our context (exponents),
                # they're usually positive, so we'll be conservative
                return False
            # For other cases, be conservative and don't assume negative
            return False
        
        for i, arg in enumerate(fixed_args):
            if arg == A:
                has_A = True
            elif isinstance(arg, sp.Pow) and isinstance(arg.args[0], sp.Abs):
                if arg.args[0].args[0] == A:
                    exp = arg.args[1]
                    if _could_be_negative(exp):
                        abs_power_idx = i
                        abs_power_exp = exp
        
        if has_A and abs_power_idx is not None:
            # We have A * Abs(A)**(exp) where exp could be negative
            # Rewrite as Abs(A)**(exp+1) * sign(A)
            new_factors = []
            for i, factor in enumerate(fixed_args):
                if i == abs_power_idx:
                    # Replace Abs(A)**(exp) with Abs(A)**(exp+1)
                    new_factors.append(sp.Abs(A)**(abs_power_exp + 1))
                elif factor == A:
                    # Replace A with sign(A)
                    new_factors.append(sp.sign(A))
                else:
                    new_factors.append(factor)
            return _fix_abs_power(sp.Mul(*new_factors))
        
        # No special pattern found, return fixed expression
        return sp.Mul(*fixed_args)
    
    # Recursive case: apply to all arguments of any function
    if hasattr(expr, 'args') and len(expr.args) > 0:
        new_args = [_fix_abs_power(arg) for arg in expr.args]
        return expr.func(*new_args)
    
    return expr


@dataclass
class TuneConfig:
    """
    Configuration for local constant tuning via L-BFGS-B optimization.

    When enabled, Float constants in the expression tree are optimized to
    minimize rollout MSE (or DMA G'/G'' error when dma_configs is provided).
    """
    enable: bool = False  # Whether to enable constant tuning
    maxiter: int = 100  # Max L-BFGS-B iterations per individual
    l2: float = 1e-6  # L2 regularization on constants
    bound_abs: float = 5.0  # Upper bound for constant magnitudes
    # Upper bound for Macaulay yield threshold |c|. Physically σ_y ∈ (0, max|A|],
    # so this should be ≥ max|A|_training. The caller (sr_baseline.py) sets this
    # to (E_inf + E1)*max|ε|. Default 6.0 is a legacy value kept only as fallback
    # when no data-driven estimate is provided.
    macaulay_c_bound: float = 6.0
    # Upper bound for the Macaulay coefficient k (the Float that multiplies
    # k * Max(|A| - c, 0)**p). Physically k = 1/(2η), so k ≤ 1 for viscosities
    # η ≥ 0.5. Restricting k prevents the tuner from drifting to k=bound_abs=5
    # as a compensation for off-target c, a known local-optimum pathology.
    macaulay_k_bound: float = 1.0
    tune_exponents: bool = True  # If True, exponents are Float and optimized; if False, Integer (fixed)
    # Optional: tune E1 jointly with constants (very expensive; can overfit)
    tune_E1: bool = False
    E1_min_factor: float = 0.5
    E1_max_factor: float = 2.0
    # Optional: tune E_inf jointly with constants
    tune_Einf: bool = False
    Einf_min_factor: float = 0.5
    Einf_max_factor: float = 2.0
    ftol: float = 1e-9  # L-BFGS-B stop when f change is below this (convergence)
    gtol: float = 1e-6  # L-BFGS-B stop when gradient norm is below this
    n_restarts: int = 1  # Number of restarts from perturbed x0 (1 = no restarts, 2+ = multi-restart)
    # Tuning method: 'lbfgsb' (default, fast local), 'basinhopping' (global, escapes local minima)
    method: str = 'lbfgsb'
    # Basin-hopping parameters (only used when method='basinhopping')
    bh_niter: int = 10  # Number of basin-hopping iterations
    bh_temperature: float = 1.0  # Temperature for Metropolis acceptance
    bh_stepsize: float = 0.5  # Step size for random displacement
    # Adaptive sub-stepping for full-history rollout: when True, the
    # number of internal ODE sub-steps per data point is computed per sample
    # from τ_eff = 1/(|g(A_max)|·E1) so stiff candidates get more sub-steps
    # without resampling the data grid. Mirrors the dma_dt_max_tau_divisor_*
    # protection that the DMA path already had.
    adaptive_substep: bool = False
    adaptive_substep_divisor_euler: float = 4.0
    adaptive_substep_divisor_rk4: float = 2.0
    adaptive_substep_max: int = 200  # safety cap (~20× oversampling)


class Individual:
    """
    Represents a candidate dissipation potential φ*(A) in the GP population.

    Stores the potential as a list of *primitive blocks* (terms) whose sum
    gives φ*(A).  Each block is an opaque SymPy expression produced by the
    grammar (base, scale, outer) and is **never decomposed** by SymPy's
    Add-flattening.  This prevents crossover/mutation from ripping apart
    structural offsets like the ``-1`` in ``cosh(aA) - 1``.

    The property ``expr`` returns the full SymPy sum for differentiation,
    evaluation, and display — all existing call-sites are unchanged.
    """

    def __init__(self, expr: Optional[sp.Expr] = None, *,
                 terms: Optional[List[sp.Expr]] = None):
        """Create from a full expression (legacy) or from a list of blocks."""
        if terms is not None:
            self.terms: List[sp.Expr] = list(terms)
        elif expr is not None:
            # Legacy path: wrap the whole expression as a single block.
            self.terms = [expr]
        else:
            raise ValueError("Provide either expr or terms")
        self.fitness: float = float('inf')
        self._deriv_func: Optional[Callable[[float], float]] = None
        self._last_tuned: bool = False
        self._last_E1: Optional[float] = None

    @property
    def expr(self) -> sp.Expr:
        """Full φ*(A) expression (sum of all blocks)."""
        if len(self.terms) == 1:
            return self.terms[0]
        return sp.Add(*self.terms, evaluate=False)

    @expr.setter
    def expr(self, value: sp.Expr):
        """Allow ``ind.expr = tuned_expr`` from the constant-tuner."""
        self.terms = [value]
        self._deriv_func = None

    def derivative_func(self) -> Optional[Callable[[float], float]]:
        """
        Get or create a callable for dφ*/dA.

        Computes the symbolic derivative, lambdifies it, and caches the result.
        Returns None if differentiation or lambdification fails.
        """
        if self._deriv_func is not None:
            return self._deriv_func
        try:
            dphi = sp.diff(self.expr, A)
            # Expand and simplify to avoid division by zero issues (e.g., Abs(A)**p -> p*Abs(A)**(p-1)*sign(A))
            # expand() helps remove Abs(A) from denominator in complex expressions
            dphi = sp.expand(dphi)
            dphi = sp.simplify(dphi)
            # Fix SymPy's Abs(A**(p-1)) -> Abs(A)**(p-1) for numerical stability
            dphi = _fix_abs_power(dphi)
            f = sp.lambdify(A, dphi, modules=['numpy'])
            # quick sanity
            _ = f(0.0)
            def g(a: float) -> float:
                v = f(a)
                if isinstance(v, np.ndarray):
                    v = float(v.reshape(-1)[0])
                return float(np.real(v))
            self._deriv_func = g
            return self._deriv_func
        except Exception:
            self._deriv_func = None
            return None


#def _protected_log1p_sq(x):
#    """Compute log(1 + x²) in a numerically stable way."""
#    return np.log1p(x * x)


#UNARY_OPS = [
#    lambda x: x,
#    lambda x: sp.log(1 + x**2),
#]

#BINARY_OPS = [
#    sp.Add,
#    sp.Mul,
#]

# Positive constants range (to preserve convexity/non-negativity in the grammar)
CONST_RANGE = (0.05, 3.0)


def _rand_pos_const(low_high: Tuple[float, float] = CONST_RANGE) -> sp.Expr:
    """Generate a random positive Float constant within the given range."""
    return sp.Float(random.uniform(*low_high))


def sample_macaulay_params(c_max: Optional[float] = None) -> Tuple[float, float, float]:
    """Physics-motivated initial parameters for the Macaulay bracket primitive
    ``k * Max(|A| - c, 0)**p``.

    Returns (k, c, p) as plain Python floats.

    Sampling rationale:
      - k ∈ (0.05, 1.0]: the pre-factor absorbs 1/(2η) for Bingham. Physically
        k is typically O(0.1-1) for reasonable viscosities η ∈ [0.5, 10]. The
        broader CONST_RANGE=(0.05, 3.0) used for other primitives is too wide
        here: large k values (≥2) lie in a broad local-optimum basin where
        the tuner drives k up to the upper bound bound_abs=5 (compensating
        an off-target c with a larger coefficient) and fails to recover the
        true (k, c). Restricting k to physical range biases the initial
        population toward the global optimum basin.
      - c ∈ (0.01, c_max]; σ_y physically cannot exceed max|A| without
        violating identifiability (no yield observed). When c_max is None,
        falls back to the module global ``_MACAULAY_C_INIT_MAX`` (used by the
        GP loop) or the legacy 1.0.
      - p ∈ {1, 2}: the two classical regimes — rate-independent plasticity
        (p=1) and Bingham viscoplastic (p=2). Non-integer exponents have no
        established physical interpretation for yield-type potentials.

    External callers (e.g. diagnostic scripts) can pass ``c_max`` explicitly
    without relying on the global, keeping this function the single source
    of truth for Macaulay initialization.
    """
    # Macaulay-specific k range: very narrow [0.05, 0.5]. Physically k = 1/(2η)
    # for Bingham; with η ≥ 1 (typical) we have k ≤ 0.5. Restricting init below
    # 0.5 protects p=2 candidates from rollout explosions: a Macaulay with c far
    # from the target and large k produces enormous (|A|-c)**2 forces that make
    # the ODE diverge → fitness = inf → individual culled BEFORE the tuner can
    # move c toward the truth. Small k keeps the rollout numerically stable.
    k = random.uniform(0.05, 0.5)
    if c_max is None:
        c_max = _MACAULAY_C_INIT_MAX if _MACAULAY_C_INIT_MAX is not None else 1.0
    c = random.uniform(0.01, max(0.02, c_max))
    # Physically exact discrete sampling over the two classical regimes:
    #   p = 1  → rate-independent plasticity (Coulomb)
    #   p = 2  → Bingham viscoplastic
    # Note: gradient-based tuners (L-BFGS-B) can stall at p=1 because it sits
    # on the lower bound; for those cases the upstream pipeline should use a
    # gradient-free method (Nelder-Mead) which explores above the bound freely.
    p = random.choice(list(_MACAULAY_P_SET))
    return k, c, p


def _softplus(u: sp.Expr) -> sp.Expr:
    """Compute the softplus function: log(1 + exp(u))."""
    return sp.log(1 + sp.exp(u))


def _generate_convex_base() -> sp.Expr:
    """
    Generate a primitive convex base function g(A) from the grammar.

    DESIGN PHILOSOPHY: This is physics-informed model selection among known
    classes of dissipation potentials, NOT free-form symbolic discovery.
    
    The primitives correspond to established potential forms in mechanics:
      - A², |A|^p         : viscous flow (Newtonian, power-law)
      - cosh(aA)-1        : Eyring activated flow (thermal activation)
      - sinh²(aA)         : Eyring-type with different asymptotics
      - log(cosh(aA))     : smooth approximation to rate-independent |A|
      - exp(a|A|) variant : strongly nonlinear rate-dependent
      - exp(aA²) variant  : Gaussian-like activation
      - pseudo-Huber      : smooth L1-L2 transition (yield-like behavior)
    
    Including these primitives is NOT "template matching" in a pejorative sense.
    Each primitive represents a physically distinct class with different:
      - Small-A behavior (quadratic vs linear vs higher-order)
      - Large-A asymptotics (polynomial vs exponential)
      - Physical interpretation (viscosity, thermal activation, yield)
    
    The GP performs model selection + parameter optimization + composition.
    This is the appropriate approach when the goal is to identify which known
    potential class best describes experimental data.

    All generated bases are:
      - Convex in A
      - Symmetric: g(-A) = g(A)
      - Non-negative: g(A) ≥ 0
      - Normalized: g(0) = 0
    """
    library = [
        # 'A2' removed: redundant with abs_p at p=2. Keeping |A|^p as the
        # single power-law primitive eliminates structural non-uniqueness.
        'abs_p', 'cosh_minus1', 'logcosh', 'pseudo_huber', 'sinh2',
        'exp_abs_variant', 'exp_A2_variant', 'macaulay_softplus'
    ]
    if _EXCLUDED_PRIMITIVES:
        library = [c for c in library if c not in _EXCLUDED_PRIMITIVES]
        if not library:
            raise ValueError(
                "exclude_primitives removed every primitive from the library")
    choice = random.choice(library)
    _PRIMITIVE_COUNTS[choice] = _PRIMITIVE_COUNTS.get(choice, 0) + 1
    if choice == 'abs_p':
        c = _rand_pos_const()
        if _TUNE_EXPONENTS:
            # Exponent as Float so it can be tuned continuously (p >= 1 for convexity)
            p = sp.Float(random.uniform(1.0, 3.0))
        else:
            # Fixed integer exponents
            p = random.choice([1, 2, 3])
        return c * sp.Abs(A)**p
    if choice == 'cosh_minus1':
        a = _rand_pos_const()
        return sp.cosh(a*A) - 1
    if choice == 'logcosh':
        a = _rand_pos_const()
        return sp.log(sp.cosh(a*A))
    if choice == 'pseudo_huber':
        # δ^2( sqrt(1 + (A/δ)^2) - 1 )
        delta = _rand_pos_const((0.05, 1.5))
        return (delta**2) * (sp.sqrt(1 + (A/delta)**2) - 1)
    if choice == 'sinh2':
        a = _rand_pos_const()
        return sp.sinh(a*A)**2
    if choice == 'exp_abs_variant':
        # (exp(a|A|) - 1 - a|A|) / a^2
        a = _rand_pos_const()
        return (sp.exp(a*sp.Abs(A)) - 1 - a*sp.Abs(A)) / (a**2)
    if choice == 'exp_A2_variant':
        # (exp(a A^2) - 1) / a
        a = _rand_pos_const()
        return (sp.exp(a*A**2) - 1) / a
    if choice == 'macaulay_softplus':
        k, c, p = sample_macaulay_params()
        # Emit p as Integer when tuning is disabled (default) or Float when enabled.
        # Fixed p (Integer): _parameterize_constants won't extract it → the tuner
        # optimizes only (k, c) and p stays at its physical value {1, 2}.
        # Tunable p (Float): the tuner treats p as continuous in [1, bound_abs],
        # which can drift to non-physical values on noisy landscapes.
        p_node = sp.Float(p) if _TUNE_MACAULAY_P else sp.Integer(int(p))
        return sp.Float(k) * sp.Max(sp.Abs(A) - sp.Float(c), 0) ** p_node
    # Fallback: c*A**2
    c = _rand_pos_const()
    return c * A**2


def _apply_outer(u: sp.Expr) -> sp.Expr:
    """
    Apply an outer convex function f(u) to a base expression.

    The outer function is convex, non-decreasing, non-negative, and normalized
    so that f(0) = 0. This preserves convexity when composed with a convex base.

    Choices: u^q, exp(u)-1, cosh(u)-1, softplus(u)-log(2).
    """
    choice = random.choice(['u_pow', 'exp_minus1', 'cosh_minus1', 'softplus_shift'])
    if choice == 'u_pow':
        if _TUNE_EXPONENTS:
            # Exponent as Float so it can be tuned continuously (q >= 1 for convexity)
            q = sp.Float(random.uniform(1.0, 3.0))
        else:
            # Fixed integer exponents
            q = random.choice([1, 2, 3])
        return u**q
    if choice == 'exp_minus1':
        return sp.exp(u) - 1
    if choice == 'cosh_minus1':
        return sp.cosh(u) - 1
    if choice == 'softplus_shift':
        return _softplus(u) - sp.log(2)
    return u


def adaptive_n_substeps(
    deriv_fn,
    strain_j,
    E1: float,
    dt_native: float,
    integrator: str = 'euler',
    divisor_euler: float = 4.0,
    divisor_rk4: float = 2.0,
    n_max: int = 200,
) -> int:
    """
    Sub-steps needed to integrate one candidate stably on a grid of step
    ``dt_native``, from the stiffness of its own flow rule.

    Shared between the GP fitness evaluation and the post-search re-evaluation
    in sr_baseline: those two used to disagree, the fitness sub-stepping
    adaptively and the re-evaluation not at all, so a stiff-but-valid candidate
    selected by the search could blow up when its reported error was recomputed
    (observed: a candidate scored 0.0840 during the search whose recomputed
    nRMSE came out as the 1e6 failure sentinel on every sample).

    Returns 1 when the estimate cannot be formed, i.e. plain single-step
    integration.
    """
    try:
        A_max = float(E1) * float(np.max(np.abs(np.asarray(strain_j, dtype=float))))
        g_val = float(np.real(deriv_fn(A_max)))
        stiffness = abs(g_val) / max(abs(A_max), 1e-12)
        tau_eff = 1.0 / max(stiffness * float(E1), 1e-12)
        divisor = divisor_euler if str(integrator).lower() == 'euler' else divisor_rk4
        n_sub = max(1, int(np.ceil(float(dt_native) / (tau_eff / divisor))))
        return min(n_sub, int(n_max))
    except Exception:
        return 1


def _generate_convex_expr(depth: int, max_depth: int) -> sp.Expr:
    """
    Recursively generate a convex, non-negative expression.

    Building blocks (all convex, non-negative, normalized):
      - Primitives: _generate_convex_base()
      - Positive scaling: c * expr, c > 0
      - Sum: expr + expr
      - Composition: outer(expr) with outer convex/non-decreasing, expr >= 0

    Convexity and non-negativity are preserved by:
      - Primitives are convex/non-negative
      - Positive scaling preserves convexity/non-negativity
      - Sum of convex/non-negative stays convex/non-negative
      - Composition f∘g with f convex/non-dec and g convex/non-neg stays convex/non-neg
    """
    if depth >= max_depth:
        return _generate_convex_base()

    # With probability _INNER_SUM_PROB, generate an intra-block sum;
    # otherwise choose uniformly among base/outer/scale.
    if _INNER_SUM_PROB > 0 and random.random() < _INNER_SUM_PROB:
        left = _generate_convex_expr(depth + 1, max_depth)
        right = _generate_convex_expr(depth + 1, max_depth)
        return sp.Add(left, right, evaluate=False)

    # With _ALLOW_COMPOSITION False the "outer" branch is dropped, restricting
    # the grammar to positively scaled sums of primitives (ablation mode).
    ops = ["base", "outer", "scale"] if _ALLOW_COMPOSITION else ["base", "scale"]
    op = random.choice(ops)

    if op == "base":
        return _generate_convex_base()

    if op == "outer":
        inner = _generate_convex_expr(depth + 1, max_depth)
        return _apply_outer(inner)

    # op == "scale"
    inner = _generate_convex_expr(depth + 1, max_depth)
    c = _rand_pos_const((0.01, 3.0))
    return sp.Mul(c, inner, evaluate=False)


def _generate_convex_term(max_depth: int) -> sp.Expr:
    """
    Generate a complete convex term via recursive construction.
    """
    return _generate_convex_expr(0, max_depth)


def _decompose_sum(expr: sp.Expr) -> List[sp.Expr]:
    """Decompose an expression into its additive terms. Returns [expr] if not a sum."""
    if isinstance(expr, sp.Add):
        return list(expr.args)
    return [expr]


def _build_sum(terms: List[sp.Expr]) -> sp.Expr:
    """Build a sum expression from a list of terms. Returns 0 if empty, term[0] if single."""
    if not terms:
        return sp.Integer(0)
    if len(terms) == 1:
        return terms[0]
    return sp.Add(*terms)


def generate_random_expr(max_depth: int) -> sp.Expr:
    """
    Generate a random convex potential φ*(A) via recursive construction.

    Root is decided by the recursive generator (no forced top-level sum).
    """
    return _generate_convex_term(max_depth)


def generate_random_terms(max_depth: int, max_init_terms: int = 3) -> List[sp.Expr]:
    """Generate a random list of 1..max_init_terms primitive blocks."""
    n = random.randint(1, max_init_terms)
    return [_generate_convex_term(max_depth) for _ in range(n)]


def get_subexpr_positions(expr: sp.Expr, path=()):
    """
    Recursively collect all subexpressions with their tree paths.

    Returns a list of (path_tuple, subexpr) pairs where path_tuple
    indicates the position in the expression tree (sequence of arg indices).
    """
    pos = [(path, expr)]
    for i, a in enumerate(expr.args):
        pos.extend(get_subexpr_positions(a, path + (i,)))
    return pos


def replace_at_path(expr: sp.Expr, target_path, new_sub: sp.Expr) -> sp.Expr:
    """
    Replace a subexpression at the given path with a new subexpression.

    Traverses the expression tree according to target_path (sequence of arg indices)
    and substitutes new_sub at that location.
    """
    if not target_path:
        return new_sub
    i = target_path[0]
    args = list(expr.args)
    args[i] = replace_at_path(args[i], target_path[1:], new_sub)
    return expr.func(*args)


def _normalize_phi_zero(expr: sp.Expr) -> sp.Expr:
    """Enforce φ*(0) = 0 by subtracting the constant offset.

    SymPy distributes products: c*(cosh(aA) - 1) → c*cosh(aA) - c.
    After crossover/mutation splice terms, the offset may be lost or
    a stray constant may appear.  This restores the invariant.
    """
    try:
        val = expr.subs(A, 0)
        if val.is_number and val != 0:
            return sp.expand(expr - val)
    except Exception:
        pass
    return expr


def crossover_terms(t1: List[sp.Expr], t2: List[sp.Expr],
                    max_terms: int = 8) -> List[sp.Expr]:
    """
    Block-level crossover between two parents' term lists.

    Picks a random block from t2 and either inserts it into t1 or
    replaces a random block in t1.  Operates on opaque primitive blocks
    so structural offsets (e.g. the -1 in cosh(aA)-1) are never split.
    """
    t1 = list(t1)
    if not t2:
        return t1
    term_in = random.choice(t2)
    if not t1 or random.random() < 0.5:
        t1.append(term_in)
    else:
        idx = random.randrange(len(t1))
        t1[idx] = term_in
    if len(t1) > max_terms:
        t1 = random.sample(t1, max_terms)
    return t1


def mutate_terms(terms: List[sp.Expr], max_depth: int,
                 max_terms: int = 8) -> List[sp.Expr]:
    """
    Block-level mutation on a term list.

    Randomly replaces, adds, or removes a primitive block.
    """
    terms = list(terms)
    op = random.choice(['replace', 'add', 'remove'])
    if op == 'replace' and terms:
        idx = random.randrange(len(terms))
        terms[idx] = _generate_convex_term(max_depth)
    elif op == 'add' and len(terms) < max_terms:
        terms.append(_generate_convex_term(max_depth))
    elif op == 'remove' and len(terms) > 1:
        idx = random.randrange(len(terms))
        terms.pop(idx)
    return terms


# --- Legacy wrappers (used by external callers, if any) ---


def crossover_expr(e1: sp.Expr, e2: sp.Expr, max_terms: int = 8) -> sp.Expr:
    """
    Perform term-level crossover between two parent expressions.

    Randomly selects a term from e2 and either inserts it into e1 or
    replaces a random term in e1. Limits total terms to max_terms.
    """
    t1 = _decompose_sum(e1)
    t2 = _decompose_sum(e2)
    if not t2:
        return e1
    term_in = random.choice(t2)
    if not t1 or random.random() < 0.5:
        # insert
        t1.append(term_in)
    else:
        idx = random.randrange(len(t1))
        t1[idx] = term_in
    if len(t1) > max_terms:
        t1 = random.sample(t1, max_terms)
    return _build_sum(t1)


def mutate_expr(expr: sp.Expr, max_depth: int, max_terms: int = 8) -> sp.Expr:
    """
    Mutate an expression via term-level operations.

    Randomly chooses one of: replace a term, add a new term, or remove a term.
    Ensures at least one term remains and respects max_terms limit.
    """
    terms = _decompose_sum(expr)
    op = random.choice(['replace', 'add', 'remove'])
    if op == 'replace' and terms:
        idx = random.randrange(len(terms))
        terms[idx] = _generate_convex_term(max_depth)
    elif op == 'add' and len(terms) < max_terms:
        terms.append(_generate_convex_term(max_depth))
    elif op == 'remove' and len(terms) > 1:
        idx = random.randrange(len(terms))
        terms.pop(idx)
    return _build_sum(terms)


def simplify_expr(expr: sp.Expr) -> sp.Expr:
    """Attempt to simplify expression; return original if simplification fails."""
    try:
        return sp.simplify(expr)
    except Exception:
        return expr


def expr_node_count(expr: sp.Expr) -> int:
    """Count total nodes in the expression tree. Returns large value on error."""
    try:
        return len(get_subexpr_positions(expr))
    except Exception:
        return 10**9


def _is_allowed_log(arg: sp.Expr) -> bool:
    """
    Check if a log argument is in the allowed set for numerical stability.

    Allowed forms: log(1 + u²), log(cosh(h)), log(1 + exp(h)).
    These ensure the argument is always positive.
    """
    try:
        # log(1 + u^2)
        if isinstance(arg, sp.Add) and len(arg.args) == 2:
            a1, a2 = arg.args
            if (a1 == 1 and isinstance(a2, sp.Pow) and a2.exp == 2) or (a2 == 1 and isinstance(a1, sp.Pow) and a1.exp == 2):
                return True
            # log(1 + exp(h))
            if (a1 == 1 and getattr(a2, 'func', None) == sp.exp) or (a2 == 1 and getattr(a1, 'func', None) == sp.exp):
                return True
        # log(cosh(h))
        if getattr(arg, 'func', None) == sp.cosh:
            return True
    except Exception:
        return False
    return False


def expr_has_forbidden_nodes(expr: sp.Expr) -> bool:
    """
    Check if expression contains forbidden constructs.

    Forbidden: sin, cos, Pow with non-integer exp or exp > 4, log with unsafe args.
    These rules ensure numerical stability and physical plausibility.
    """
    for _, sub in get_subexpr_positions(expr):
        if isinstance(sub, sp.Pow):
            base, exp = sub.as_base_exp()
            if isinstance(exp, (sp.Integer, sp.Rational, sp.Float)):
                val = float(exp)
                if val < 0 or val > 4:
                    return True
            else:
                # Unknown/variable exponent: disallow to keep convexity guarantees
                return True
        # Disallow trigonometric sin/cos entirely
        try:
            if getattr(sub, 'func', None) in (sp.sin, sp.cos):
                return True
        except Exception:
            return True
        if isinstance(sub, sp.log) or getattr(sub, 'func', None) == sp.log:
            # sub is a function class; compare with its func
            try:
                arg = sub.args[0]
            except Exception:
                return True
            if not _is_allowed_log(arg):
                return True
    return False


def flow_is_admissible(g: Callable[[float], float], A_lim: float, n: int = 60,
                       rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    """True if the flow rule g = dφ*/dA is non-decreasing (φ* convex) and
    A·g(A) >= 0 (minimum at A = 0, non-negative dissipation) on [-A_lim, A_lim].

    The grammar guarantees both for the constants it generates. The tuner
    frees every Float of the expression after SymPy has distributed it, so
    constants the grammar ties become independent: the Arrhenius primitive
    (e^{a|A|} - 1 - a|A|)/a^2 becomes c1 e^{a|A|} - c2 |A| - c3, which has a
    negative slope at 0+ once c1*a < c2 (2026-10-08); a scaled pseudo-Huber
    inside cosh(.) - 1 loses its offset and the inner argument turns negative.
    The check rejects such tuned candidates. The grid is geometric towards 0 so
    that a wrong slope at the origin is seen whatever the data range, and the
    tolerances are local (rtol on adjacent values) or tiny against the largest
    value (atol), so that a steep potential does not hide a small violation."""
    x = float(A_lim) * np.geomspace(1e-6, 1.0, n)
    x = np.concatenate([-x[::-1], [0.0], x])
    try:
        v = np.array([g(a) for a in x], dtype=float)
    except Exception:
        return False
    if not np.all(np.isfinite(v)):
        return False
    floor = atol * float(np.max(np.abs(v)))
    local = rtol * np.maximum(np.abs(v[:-1]), np.abs(v[1:]))
    return bool(np.all(np.diff(v) >= -(local + floor)) and np.all(np.sign(x) * v >= -floor))


class TimeoutError(BaseException):
    """Custom timeout exception.

    NB: inherits from BaseException (NOT Exception) so it bypasses any
    `except Exception:` blocks inside the constant tuner / scipy wrappers.
    Those blocks were silently swallowing the SIGALRM signal and the
    fitness eval would continue indefinitely (multi-hour runs that should
    have been timed-out after fitness_timeout seconds).
    """
    pass


def _timeout_handler(signum, frame):
    """Signal handler for timeout."""
    raise TimeoutError("Fitness evaluation timed out")


def evaluate_fitness_with_timeout(
    ind: Individual,
    time_arr: np.ndarray,
    strain_train: np.ndarray,
    stress_train: np.ndarray,
    E_inf: float,
    E1: float,
    max_nodes: int,
    tune: Optional[TuneConfig] = None,
    parsimony: float = 0.0,
    mask_train: Optional[np.ndarray] = None,
    integrator: str = 'rk4',
    dma_configs: Optional[List[DMAConfig]] = None,
    timeout_seconds: Optional[float] = None,
    z0_list: Optional[List[float]] = None,
) -> float:
    """
    Evaluate fitness with optional timeout.

    Args:
        timeout_seconds: Maximum time in seconds for evaluation. If None, no timeout.
        z0_list: Optional per-sample initial z for varlen (aligns A_pred(0) with data).
        Other args: same as evaluate_fitness.
    
    Returns:
        Fitness value or 1e6 if timeout occurs.
    """
    # On Windows, signal.alarm / SIGALRM are not available.
    # Fallback: run without POSIX signal-based timeout (still safe, but long evaluations won't be preempted).
    if sys.platform == "win32" or timeout_seconds is None or timeout_seconds <= 0:
        return evaluate_fitness(
            ind,
            time_arr,
            strain_train,
            stress_train,
            E_inf,
            E1,
            max_nodes,
            tune,
            parsimony,
            mask_train,
            integrator,
            dma_configs,
            z0_list,
        )

    # Set up timeout using signal.alarm (POSIX only)
    try:
        # Save old handler
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(max(1, int(timeout_seconds)))
        try:
            result = evaluate_fitness(ind, time_arr, strain_train, stress_train, E_inf, E1, max_nodes, tune, parsimony, mask_train, integrator, dma_configs, z0_list)
        finally:
            # Cancel alarm and restore old handler
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
        return result
    except TimeoutError:
        # Timeout occurred - cancel alarm and restore handler
        signal.alarm(0)
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except:
            pass
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: Timeout after {timeout_seconds}s for expr={expr_str}...", file=sys.stderr, flush=True)
        return 1e6
    except Exception as e:
        # Other exception - cancel alarm and restore handler, then re-raise
        signal.alarm(0)
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except:
            pass
        raise


def evaluate_fitness(
    ind: Individual,
    time_arr: np.ndarray,
    strain_train: np.ndarray,
    stress_train: np.ndarray,
    E_inf: float,
    E1: float,
    max_nodes: int,
    tune: Optional[TuneConfig] = None,
    parsimony: float = 0.0,
    mask_train: Optional[np.ndarray] = None,
    integrator: str = 'rk4',
    dma_configs: Optional[List[DMAConfig]] = None,
    z0_list: Optional[List[float]] = None,
) -> float:
    """
    Evaluate fitness of a candidate potential via rollout simulation.

    Performs:
      1. Complexity check (max nodes)
      2. Structural check (forbidden nodes)
      3. Optional constant tuning via L-BFGS-B
      4. Numeric stability pre-screening on a grid of A values
      5. Rollout simulation to compute nRMSE on training data
      6. Parsimony penalty addition
      
    DMA Mode (when dma_configs is provided):
      For each sample, instead of directly comparing rollout stress with target:
      1. Run rollout with burn-in cycles to reach steady state
      2. Extract G' and G'' from rollout using FFT on last cycles
      3. Reconstruct linear stress from the extracted moduli
      4. Compare the reconstructed stress with the target DMA stress
      
      This ensures both target and candidate are compared in the same
      representation (linear viscoelastic first harmonic).

    Returns:
        Fitness value (lower is better). Returns 1e6 for invalid candidates.
    """
    # Debug: log first few calls to see if function is being called
    if not hasattr(evaluate_fitness, '_call_count'):
        evaluate_fitness._call_count = 0
    evaluate_fitness._call_count += 1
    if evaluate_fitness._call_count <= 3:
        expr_str = str(ind.expr)[:50]
        print(f"[DEBUG] evaluate_fitness: Call #{evaluate_fitness._call_count}, expr={expr_str}...", file=sys.stderr, flush=True)
    
    # complexity guard
    if expr_node_count(ind.expr) > max_nodes:
        return 1e6
    # structural guard
    if expr_has_forbidden_nodes(ind.expr):
        return 1e6
    g = ind.derivative_func()
    if g is None:
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: derivative_func returned None for expr={expr_str}...", file=sys.stderr, flush=True)
        return 1e6
    # Optional local constant tuning (same objective as fitness: stress MSE or DMA loss when dma_configs given)
    E1_eff = float(E1)
    Einf_eff = float(E_inf)
    ind._last_E1 = E1_eff
    ind._last_Einf = Einf_eff
    if tune is not None and tune.enable:
        tuned = _tune_constants_for_expr(
            ind.expr, time_arr, strain_train, stress_train, E_inf, E1, tune,
            mask_train, integrator, z0_list=z0_list, dma_configs=dma_configs,
            terms=ind.terms,
        )
        if tuned is not None:
            tuned_expr, tuned_g, tuned_E1, tuned_Einf, tuned_terms = tuned
            if tuned_terms is not None:
                ind.terms = tuned_terms
            else:
                ind.expr = tuned_expr
            ind._deriv_func = tuned_g
            ind._last_tuned = True
            g = tuned_g
            if tuned_E1 is not None and np.isfinite(tuned_E1) and tuned_E1 > 0:
                E1_eff = float(tuned_E1)
                ind._last_E1 = E1_eff
            if tuned_Einf is not None and np.isfinite(tuned_Einf) and tuned_Einf > 0:
                Einf_eff = float(tuned_Einf)
                ind._last_Einf = Einf_eff
    # numeric pre-screen of g(A) over a safe domain estimated from data
    try:
        if mask_train is not None and not isinstance(time_arr, list):
            mask_flat = mask_train.astype(bool).ravel()
            if not np.any(mask_flat):
                return 1e6
            strain_abs = np.abs(strain_train.ravel()[mask_flat])
            # Filter out NaN/Inf values explicitly
            finite_mask = np.isfinite(strain_abs)
            nan_count = np.sum(~finite_mask)
            if nan_count > 0:
                # Warning: NaN values found in strain_train (after mask filtering)
                print(f"[WARNING] evaluate_fitness: Found {nan_count}/{len(strain_abs)} NaN/Inf in strain_train after mask filtering", file=sys.stderr, flush=True)
                print(f"  - strain_train shape: {strain_train.shape}, mask shape: {mask_train.shape}", file=sys.stderr, flush=True)
            strain_abs = strain_abs[finite_mask]
            if len(strain_abs) == 0:
                print(f"[WARNING] evaluate_fitness: All strain values are NaN/Inf after filtering", file=sys.stderr, flush=True)
                return 1e6
            # Use nanmax to ignore any remaining NaN values (defensive)
            max_strain = np.nanmax(strain_abs)
            if not np.isfinite(max_strain):
                print(f"[WARNING] evaluate_fitness: max_strain is not finite after filtering NaN", file=sys.stderr, flush=True)
                return 1e6
            A_lim = float(E1_eff) * float(max_strain) + 0.1
        else:
            # Handle both varlen (list) and common-grid (array) formats
            if isinstance(strain_train, list):
                # Varlen format: concatenate all samples
                strain_abs_all = np.concatenate([np.abs(np.asarray(s, dtype=float)) for s in strain_train])
            else:
                # Common-grid format: 2D array
                strain_abs_all = np.abs(strain_train)
            # Filter out NaN/Inf values explicitly
            finite_mask = np.isfinite(strain_abs_all)
            nan_count = np.sum(~finite_mask)
            if nan_count > 0:
                # Warning: NaN values found in strain_train
                print(f"[WARNING] evaluate_fitness: Found {nan_count}/{strain_abs_all.size} NaN/Inf in strain_train", file=sys.stderr, flush=True)
                if isinstance(strain_train, list):
                    print(f"  - strain_train is list with {len(strain_train)} samples (varlen format)", file=sys.stderr, flush=True)
                    # Check which samples have NaN
                    samples_with_nan = []
                    for j in range(len(strain_train)):
                        s_arr = np.asarray(strain_train[j], dtype=float)
                        if np.any(~np.isfinite(s_arr)):
                            nan_in_sample = np.sum(~np.isfinite(s_arr))
                            samples_with_nan.append((j, nan_in_sample))
                    if len(samples_with_nan) > 0:
                        print(f"  - Samples with NaN (first 10): {samples_with_nan[:10]}", file=sys.stderr, flush=True)
                else:
                    print(f"  - strain_train shape: {strain_train.shape}", file=sys.stderr, flush=True)
                    # Check which samples have NaN
                    if len(strain_train.shape) == 2:
                        samples_with_nan = []
                        for j in range(strain_train.shape[0]):
                            if np.any(~np.isfinite(strain_train[j])):
                                nan_in_sample = np.sum(~np.isfinite(strain_train[j]))
                                samples_with_nan.append((j, nan_in_sample))
                        if len(samples_with_nan) > 0:
                            print(f"  - Samples with NaN (first 10): {samples_with_nan[:10]}", file=sys.stderr, flush=True)
            strain_abs_all = strain_abs_all[finite_mask]
            if strain_abs_all.size == 0:
                print(f"[WARNING] evaluate_fitness: All strain values are NaN/Inf", file=sys.stderr, flush=True)
                return 1e6
            # Use nanmax to ignore any remaining NaN values (defensive)
            max_strain = np.nanmax(strain_abs_all)
            if not np.isfinite(max_strain):
                print(f"[WARNING] evaluate_fitness: max_strain is not finite after filtering NaN", file=sys.stderr, flush=True)
                return 1e6
            A_lim = float(E1_eff) * float(max_strain) + 0.1
        A_lim = max(A_lim, 0.2)
        if not np.isfinite(A_lim):
            return 1e6
        grid = np.linspace(-A_lim, A_lim, 41)
        vals = np.array([g(a) for a in grid], dtype=float)
        if not np.all(np.isfinite(vals)) or np.max(np.abs(vals)) > 1e6:
            nan_count = np.sum(~np.isfinite(vals))
            nan_indices = np.where(~np.isfinite(vals))[0]
            max_val = np.nanmax(np.abs(vals)) if np.any(np.isfinite(vals)) else float('inf')
            expr_str = str(ind.expr)[:50]  # First 50 chars of expression
            print(f"[WARNING] evaluate_fitness: Pre-screening failed for expr={expr_str}...", file=sys.stderr, flush=True)
            print(f"  - NaN count: {nan_count}/{len(vals)}, NaN indices (first 5): {nan_indices[:5].tolist()}", file=sys.stderr, flush=True)
            print(f"  - Max |val|: {max_val}, A_lim: {A_lim:.4f}, grid[20] (center): {grid[20]:.6f}", file=sys.stderr, flush=True)
            # Check if NaN is at A=0 (common issue)
            if 20 in nan_indices and abs(grid[20]) < 1e-10:
                print(f"  - NOTE: NaN at A=0 (grid center), likely division by zero in expression", file=sys.stderr, flush=True)
            return 1e6
        # admissibility of the tuned constants (see flow_is_admissible)
        if not flow_is_admissible(g, A_lim):
            return 1e6
    except Exception as e:
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: Exception during pre-screening for expr={expr_str}...", file=sys.stderr, flush=True)
        print(f"  - Exception type: {type(e).__name__}, message: {str(e)}", file=sys.stderr, flush=True)
        import traceback
        print(f"  - Traceback (first 3 lines):", file=sys.stderr, flush=True)
        for line in traceback.format_exc().split('\n')[:4]:
            if line.strip():
                print(f"    {line}", file=sys.stderr, flush=True)
        return 1e6
    
    errs = []
    rollout_failures = 0
    
    # Determine number of samples
    if isinstance(strain_train, list):
        n_samples = len(strain_train)
    else:
        n_samples = strain_train.shape[0]
    
    # DMA mode: use DMA-based comparison (compare G', G'' directly)
    if dma_configs is not None and len(dma_configs) == n_samples:
        for j in range(n_samples):
            dma_cfg = dma_configs[j]

            # ----- Hysteresis (full-stress) mode -----
            if dma_cfg.full_stress_mode:
                # If a measured strain target is provided, use it as the
                # rollout input (eliminates pure-sinusoid input-mismatch bias).
                if dma_cfg.strain_target is not None:
                    result = rollout_candidate_hysteresis_measured(
                        g, dma_cfg, Einf_eff, E1_eff, integrator=integrator,
                    )
                else:
                    result = rollout_candidate_hysteresis(
                        g, dma_cfg, Einf_eff, E1_eff, integrator=integrator
                    )
                if result is None:
                    rollout_failures += 1
                    errs.append(1e6)
                    continue
                _, strain_last, stress_pred_last, _, _ = result
                stress_tgt = dma_cfg.stress_target
                if stress_tgt is None:
                    errs.append(1e6)
                    continue
                err = compute_nrmse(stress_pred_last, np.asarray(stress_tgt, dtype=float))
                if err is None or not np.isfinite(err):
                    err = 1e6
                # Optional loop-area penalty (--fitness-mode hysteresis_loop).
                if (dma_cfg.loop_area_weight > 0
                        and dma_cfg.loop_area_target is not None
                        and strain_last is not None):
                    try:
                        # Trapezoidal ∮ σ dγ on the predicted last cycle.
                        # Pad with first point so the loop closes for trapz.
                        eps_closed = np.concatenate([strain_last, strain_last[:1]])
                        sig_closed = np.concatenate([stress_pred_last,
                                                     stress_pred_last[:1]])
                        area_pred = abs(float((getattr(np, "trapezoid", None) or np.trapz)(sig_closed, eps_closed)))
                        area_tgt = abs(float(dma_cfg.loop_area_target))
                        if area_tgt > 1e-12:
                            rel = abs(area_pred - area_tgt) / area_tgt
                        else:
                            rel = abs(area_pred - area_tgt)
                        err = float(err) + float(dma_cfg.loop_area_weight) * rel
                    except Exception:
                        pass
                errs.append(err)
                continue

            # ----- Standard DMA mode (first-harmonic G'/G'') -----
            result = rollout_candidate_dma(g, dma_cfg, Einf_eff, E1_eff, integrator=integrator)
            
            if result is None:
                rollout_failures += 1
                errs.append(1e6)
                continue
            
            # Get G', G'' from rollout
            _, _, sigma_0_pred, G_prime_pred, G_double_prime_pred = result
            
            # Get target G', G'' (use pre-computed if available, otherwise extract)
            if dma_cfg.G_prime_target is not None and dma_cfg.G_double_prime_target is not None:
                G_prime_target = dma_cfg.G_prime_target
                G_double_prime_target = dma_cfg.G_double_prime_target
            else:
                from gears.data.dma_analysis import extract_dma_moduli_fft
                
                if isinstance(stress_train, list):
                    stress_target = stress_train[j]
                    strain_target = strain_train[j]
                    time_target = time_arr[j] if isinstance(time_arr, list) else time_arr
                else:
                    stress_target = stress_train[j]
                    strain_target = strain_train[j]
                    time_target = time_arr
                
                _, G_prime_target, G_double_prime_target = extract_dma_moduli_fft(
                    time_target, strain_target, stress_target, dma_cfg.freq_hz,
                    use_last_cycles=dma_cfg.use_last_cycles, window='hanning'
                )
            
            if abs(G_prime_target) > 1e-10:
                rel_err_G_prime = abs(G_prime_pred - G_prime_target) / abs(G_prime_target)
            else:
                rel_err_G_prime = abs(G_prime_pred - G_prime_target)
            
            if abs(G_double_prime_target) > 1e-10:
                rel_err_G_double = abs(G_double_prime_pred - G_double_prime_target) / abs(G_double_prime_target)
            else:
                rel_err_G_double = abs(G_double_prime_pred - G_double_prime_target)
            
            err = 0.5 * (rel_err_G_prime + rel_err_G_double)
            
            if not np.isfinite(err) or err >= 1e6:
                expr_str = str(ind.expr)[:50]
                print(f"[WARNING] evaluate_fitness (DMA): Sample {j} produced error={err} for expr={expr_str}...", file=sys.stderr, flush=True)
                print(f"  - G'_pred={G_prime_pred:.4f}, G'_target={G_prime_target:.4f}", file=sys.stderr, flush=True)
                print(f"  - G''_pred={G_double_prime_pred:.4f}, G''_target={G_double_prime_target:.4f}", file=sys.stderr, flush=True)
            errs.append(err)
    
    # Standard mode: direct comparison
    elif isinstance(strain_train, list):
        for j in range(n_samples):
            z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
            # Adaptive sub-stepping (opt-in, off by default).
            # Estimates τ_eff from the current candidate at A_max and forces
            # at least `divisor` integration sub-steps per τ_eff to keep
            # Euler/RK4 stable on stiff candidates.
            n_sub = 1
            if tune is not None and getattr(tune, 'adaptive_substep', False):
                n_sub = adaptive_n_substeps(
                    g, strain_train[j], E1_eff,
                    float(time_arr[j][1] - time_arr[j][0]),
                    integrator=integrator,
                    divisor_euler=tune.adaptive_substep_divisor_euler,
                    divisor_rk4=tune.adaptive_substep_divisor_rk4,
                    n_max=tune.adaptive_substep_max,
                )
            pred = rollout_candidate(g, time_arr[j], strain_train[j], Einf_eff, E1_eff, integrator=integrator, z0=z0_j, n_substeps=n_sub)
            if pred is None:
                rollout_failures += 1
            # mask_train can be a list of per-sample masks (e.g. hold-only comparison after ramp)
            m_j = mask_train[j] if (mask_train is not None and isinstance(mask_train, list) and j < len(mask_train)) else None
            err = compute_nrmse(pred, stress_train[j], mask=m_j)
            if not np.isfinite(err) or err >= 1e6:
                expr_str = str(ind.expr)[:50]
                print(f"[WARNING] evaluate_fitness: Sample {j} produced error={err} for expr={expr_str}...", file=sys.stderr, flush=True)
                print(f"  - pred is None: {pred is None}, pred shape: {pred.shape if pred is not None else 'N/A'}", file=sys.stderr, flush=True)
                if pred is not None:
                    nan_in_pred = np.sum(~np.isfinite(pred))
                    print(f"  - NaN in pred: {nan_in_pred}/{len(pred)}", file=sys.stderr, flush=True)
            errs.append(err)
    else:
        for j in range(n_samples):
            pred = rollout_candidate(g, time_arr, strain_train[j], Einf_eff, E1_eff, integrator=integrator)
            if pred is None:
                rollout_failures += 1
            m_j = mask_train[j] if mask_train is not None else None
            err = compute_nrmse(pred, stress_train[j], mask=m_j)
            if not np.isfinite(err) or err >= 1e6:
                expr_str = str(ind.expr)[:50]
                print(f"[WARNING] evaluate_fitness: Sample {j} produced error={err} for expr={expr_str}...", file=sys.stderr, flush=True)
                print(f"  - pred is None: {pred is None}, pred shape: {pred.shape if pred is not None else 'N/A'}", file=sys.stderr, flush=True)
                if pred is not None:
                    nan_in_pred = np.sum(~np.isfinite(pred))
                    print(f"  - NaN in pred: {nan_in_pred}/{len(pred)}", file=sys.stderr, flush=True)
            errs.append(err)
    
    # Log if all rollouts failed
    if rollout_failures == len(errs):
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: ALL {rollout_failures}/{len(errs)} rollouts failed (returned None) for expr={expr_str}...", file=sys.stderr, flush=True)
    # Check if any errors are NaN/Inf
    errs_array = np.array(errs, dtype=float)
    if not np.all(np.isfinite(errs_array)):
        nan_err_count = np.sum(~np.isfinite(errs_array))
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: {nan_err_count}/{len(errs)} errors are NaN/Inf for expr={expr_str}...", file=sys.stderr, flush=True)
        # Replace NaN/Inf with 1e6
        errs_array = np.where(np.isfinite(errs_array), errs_array, 1e6)
    base = float(np.mean(errs_array))
    # parsimony penalty
    nodes = expr_node_count(ind.expr)
    fit = base + parsimony * float(nodes)
    # Log if final fitness is 1e6
    if fit >= 1e6:
        expr_str = str(ind.expr)[:50]
        print(f"[WARNING] evaluate_fitness: Final fitness={fit:.1f} for expr={expr_str}...", file=sys.stderr, flush=True)
        print(f"  - rollout_failures: {rollout_failures}/{len(errs)}, base error: {base:.6f}, parsimony: {parsimony}, nodes: {nodes}", file=sys.stderr, flush=True)
        print(f"  - Error stats: min={np.min(errs_array):.6f}, max={np.max(errs_array):.6f}, mean={np.mean(errs_array):.6f}", file=sys.stderr, flush=True)
        if rollout_failures == len(errs):
            print(f"  - ALL rollouts failed (returned None)", file=sys.stderr, flush=True)
        elif rollout_failures > 0:
            print(f"  - {rollout_failures}/{len(errs)} rollouts failed", file=sys.stderr, flush=True)
    return fit


def search_potential_gp(
    time_arr: np.ndarray,
    strain_train: np.ndarray,
    stress_train: np.ndarray,
    E_inf: float,
    E1: float,
    pop_size: int = 400,
    gens: int = 30,
    max_depth: int = 3,
    max_nodes: int = 25,
    tournament_fraction: float = 0.05,
    elite_fraction: float = 0.1,
    cx_rate: float = 0.8,
    mut_rate: float = 0.5,
    random_state: int = 42,
    tune_constants: bool = False,
    tune_maxiter: int = 100,
    tune_l2: float = 1e-6,
    tune_bound_abs: float = 5.0,
    tune_exponents: bool = True,
    tune_E1: bool = False,
    tune_E1_min_factor: float = 0.5,
    tune_E1_max_factor: float = 2.0,
    tune_Einf: bool = False,
    tune_Einf_min_factor: float = 0.5,
    tune_Einf_max_factor: float = 2.0,
    verbose: bool = False,
    log_every: int = 5,
    parsimony: float = 0.0,
    parsimony_warmup_frac: float = 0.5,
    mask_train: Optional[np.ndarray] = None,
    integrator: str = 'euler',
    dma_configs: Optional[List[DMAConfig]] = None,
    fitness_timeout: Optional[float] = None,  # Timeout in seconds for each fitness evaluation (None = no timeout)
    z0_list: Optional[List[float]] = None,  # Per-sample initial z for varlen (aligns A_pred(0) with data)
    inner_sum_prob: float = 0.0,  # Probability of intra-block sum at each recursion level (0.0 = disabled)
    allow_composition: bool = True,
    exclude_primitives: Optional[Sequence[str]] = None,
    macaulay_p_set: Optional[Sequence[float]] = None,  # integer exponents for the Macaulay primitive (default (1,2))  # names removed from the primitive library (out-of-library ablation)
    macaulay_c_init_max: Optional[float] = None,  # Upper bound for random c init (None = legacy 1.0)
    macaulay_c_bound: Optional[float] = None,  # Upper bound for tuner c (None = legacy 6.0)
    macaulay_k_bound: Optional[float] = None,  # Upper bound for tuner k (None = legacy 1.0, may be too tight for non-Bingham datasets like MRE)
    monotone_best: bool = True,  # only for best_tracker='latch': keep the latched min (de3e7ff6); False = overwrite, diagnostic only
    best_tracker: str = 'rescore',  # 'rescore' (2026-10-10): as 'copy', and the tracked best is scored each generation with the current parsimony coefficient (its error + parsimony_curr * nodes), like the population it is compared with; 'copy': re-evaluate a COPY of the tracked best and adopt it only if it improves (expression, moduli and fitness stay together), but the tracked best keeps the score of the generation it was found in -- reproduces the runs of 2026-10-04..10; 'latch': pre-2026-09-30 behaviour, re-tunes the tracked best in place and keeps min(old, new) fitness -- reproduces the published runs, whose saved best can pair the old fitness with a worse expression and moduli
    tune_macaulay_p: bool = False,  # Whether to tune p continuously (False = keep {1,2} fixed)
    tune_method: str = 'lbfgsb',  # 'lbfgsb' (fast local) or 'basinhopping' (global)
    tune_n_restarts: int = 1,  # Multi-restart count for lbfgsb (1 = no restarts)
    tune_bh_niter: int = 10,  # Basin-hopping iterations
    tune_bh_temperature: float = 1.0,  # Basin-hopping temperature
    tune_bh_stepsize: float = 0.5,  # Basin-hopping step size
    adaptive_substep: bool = False,  # Opt-in adaptive ODE sub-stepping (full-history stiff candidates)
    progress_save_path: Optional[str] = None,  # If set, dump generations_population.json after every generation (live progress)
    debug_fix_expr: Optional[str] = None,  # Debug-only: force ALL initial individuals to this SymPy expression string. Crossover/mutation should be disabled by the caller (cx_rate=0, mut_rate=0) to truly isolate the constant tuner.
) -> Tuple[sp.Expr, Callable[[float], float], List[float], List[str]]:
    """
    Search for the best dissipation potential φ*(A) using genetic programming.

    Evolves a population of convex symbolic expressions, evaluating fitness via
    rollout simulation. Supports hybrid optimization with L-BFGS-B constant tuning.

    Args:
        time_arr: (N,) training time array.
        strain_train: (S, N) training strain trajectories.
        stress_train: (S, N) training stress trajectories.
        E_inf: Equilibrium modulus.
        E1: Branch modulus.
        pop_size: Population size.
        gens: Number of generations.
        max_depth: Max depth for random expression generation.
        max_nodes: Max nodes per expression.
        tournament_fraction: Fraction of population for tournament selection.
        elite_fraction: Fraction of population preserved as elite.
        cx_rate: Crossover probability.
        mut_rate: Mutation probability.
        random_state: Random seed for reproducibility.
        tune_constants: Whether to enable L-BFGS-B constant tuning.
        tune_maxiter: Max iterations for constant tuning.
        tune_l2: L2 regularization for constant tuning.
        tune_bound_abs: Upper bound for tuned constants.
        tune_exponents: If True, exponents are optimizable Floats; if False, fixed Integers.
        verbose: Whether to print progress logs.
        log_every: Log every N generations when verbose.
        parsimony: Complexity penalty coefficient.
        parsimony_warmup_frac: Fraction of generations before full parsimony is applied.
        integrator: Integration scheme for rollout simulation ('euler' or 'rk4').
                   Default 'euler' to avoid inverse crime (data generated with rk4).
        dma_configs: Optional list of DMAConfig objects for DMA-mode fitness evaluation.
                    When provided, fitness is computed by:
                    1. Running rollout with burn-in to reach steady state
                    2. Extracting G' and G'' using FFT on last cycles
                    3. Reconstructing linear stress from extracted moduli
                    4. Comparing with target DMA stress

    Returns:
        Tuple of:
            - best_expr: SymPy expression for best φ*(A)
            - deriv_fn: Callable for dφ*/dA
            - history: List of best fitness per generation
            - top5: List of top-5 expression strings from final population
            - result_info: Dict with best_overall and best_pop_final expressions
    """
    global _TUNE_EXPONENTS, _INNER_SUM_PROB, _MACAULAY_C_INIT_MAX, _TUNE_MACAULAY_P
    global _ALLOW_COMPOSITION, _EXCLUDED_PRIMITIVES, _PRIMITIVE_COUNTS
    global _MACAULAY_P_SET
    _TUNE_EXPONENTS = tune_exponents
    _INNER_SUM_PROB = inner_sum_prob
    _MACAULAY_C_INIT_MAX = macaulay_c_init_max
    _TUNE_MACAULAY_P = bool(tune_macaulay_p)
    _ALLOW_COMPOSITION = bool(allow_composition)
    if best_tracker not in ('rescore', 'copy', 'latch'):
        raise ValueError(f"best_tracker must be 'rescore', 'copy' or 'latch', got {best_tracker!r}")
    if macaulay_p_set:
        _MACAULAY_P_SET = tuple(float(x) for x in macaulay_p_set)
        if any(x < 1.0 for x in _MACAULAY_P_SET):
            raise ValueError(f"Macaulay exponents must be >= 1 for convexity, got {_MACAULAY_P_SET}")
        print(f"[LIBRARY] Macaulay exponent set = {_MACAULAY_P_SET}", flush=True)
    else:
        _MACAULAY_P_SET = (1.0, 2.0)
    _EXCLUDED_PRIMITIVES = frozenset(exclude_primitives or ())
    _PRIMITIVE_COUNTS = {}
    if _EXCLUDED_PRIMITIVES:
        unknown = _EXCLUDED_PRIMITIVES - _PRIMITIVE_NAMES
        if unknown:
            raise ValueError(f"unknown primitive name(s) to exclude: {sorted(unknown)}; "
                             f"valid names are {sorted(_PRIMITIVE_NAMES)}")
        print(f"[ABLATION] primitive library restricted, excluding "
              f"{sorted(_EXCLUDED_PRIMITIVES)}", flush=True)
    
    random.seed(random_state)
    np.random.seed(random_state & 0xFFFFFFFF)

    # Tri-modal initial population (25 / 25 / 50 split) for diversity AND
    # protection of fragile primitives:
    #
    #   25%  pure base (no outer/scale wrapper) — single primitive directly
    #        from _generate_convex_base. Guarantees Macaulay-p=2 candidates
    #        are present in the initial pop without being hidden inside
    #        explosive composite expressions like exp(Max(...)**2) that the
    #        pre-screening would kill.
    #
    #   25%  single-block via _generate_convex_term: may include outer
    #        composition (cosh, exp) and scaling. Adds expressiveness while
    #        keeping the block atomic.
    #
    #   50%  multi-block (1-3 terms) via generate_random_terms: full grammar.
    #
    # Tunable bug context: before this split, ~75-100% of Macaulay candidates
    # ended up wrapped in outer functions or paired with explosive companions,
    # leading to fitness=1e6 at gen 0. With the 25% pure-base slot, ~3 pure
    # Macaulay per population are guaranteed each run, of which ~1.5 with p=2.
    if debug_fix_expr:
        # Debug mode: every individual is a clone of the user-specified
        # SymPy expression. With cx_rate=0 and mut_rate=0 the GP loop
        # collapses to N rounds of pure constant tuning on this fixed form
        # — useful to validate end-to-end pipeline against an analytical
        # baseline (e.g. φ*=c·A² for a Newtonian SLS).
        A_sym = sp.Symbol('A', real=True)
        try:
            forced_expr = sp.sympify(str(debug_fix_expr), locals={'A': A_sym})
        except Exception as e:
            raise ValueError(f"debug_fix_expr could not be parsed as SymPy: {e}")
        population: List[Individual] = [
            Individual(terms=[forced_expr]) for _ in range(pop_size)
        ]
        if verbose:
            print(f"[DEBUG-FIX] All {pop_size} initial individuals = "
                  f"{forced_expr}", flush=True)
    else:
        n_pure = pop_size // 4
        n_single = pop_size // 4
        n_multi = pop_size - n_pure - n_single
        population: List[Individual] = (
            [Individual(terms=[_generate_convex_base()]) for _ in range(n_pure)]
            + [Individual(terms=generate_random_terms(max_depth, max_init_terms=1)) for _ in range(n_single)]
            + [Individual(terms=generate_random_terms(max_depth)) for _ in range(n_multi)]
        )
    
    # Save initial population (before any evolution or tuning)
    initial_population = []
    for ind in population:
        try:
            expr_str = str(simplify_expr(ind.expr))
        except Exception:
            expr_str = str(ind.expr)
        initial_population.append({
            'expression': expr_str,
            'fitness': float('inf'),  # Not yet evaluated
        })
    
    tour_size = max(2, int(tournament_fraction * pop_size))
    elite_size = max(2, int(elite_fraction * pop_size))
    history: List[float] = []
    history_best_expr: List[str] = []  # best-so-far expression string per generation (for postprocessing)
    # Per-generation snapshot of the population (after fitness eval, sorted ascending).
    # Each entry is List[Dict] with keys: expression, fitness. Useful for tracking
    # how individuals (e.g. Macaulay candidates) evolve and when they emerge in the
    # top-ranked positions. May be heavy in size for long runs.
    generations_population: List[List[Dict[str, object]]] = []
    best: Optional[Individual] = None
    # Macaulay c bound: default 6.0 (legacy), but when a data-driven c_init_max
    # is provided we widen the tuner bound to match so that large initial c values
    # are not clipped down to 6 on entry (which would prevent tuning in either
    # direction for yield thresholds > 6).
    _mc_bound = 6.0
    if macaulay_c_bound is not None:
        _mc_bound = float(macaulay_c_bound)
    elif macaulay_c_init_max is not None:
        _mc_bound = max(6.0, float(macaulay_c_init_max))

    _mk_bound = 1.0  # default
    if macaulay_k_bound is not None:
        _mk_bound = float(macaulay_k_bound)
    tune_cfg = TuneConfig(
        enable=tune_constants,
        maxiter=tune_maxiter,
        l2=tune_l2,
        bound_abs=tune_bound_abs,
        macaulay_c_bound=_mc_bound,
        macaulay_k_bound=_mk_bound,
        tune_exponents=tune_exponents,
        tune_E1=bool(tune_E1),
        E1_min_factor=float(tune_E1_min_factor),
        E1_max_factor=float(tune_E1_max_factor),
        tune_Einf=bool(tune_Einf),
        Einf_min_factor=float(tune_Einf_min_factor),
        Einf_max_factor=float(tune_Einf_max_factor),
        method=tune_method,
        n_restarts=tune_n_restarts,
        bh_niter=tune_bh_niter,
        bh_temperature=tune_bh_temperature,
        bh_stepsize=tune_bh_stepsize,
        adaptive_substep=bool(adaptive_substep),
    )

    def tournament_select(pop):
        return min(random.sample(pop, tour_size), key=lambda p: p.fitness)

    for gen in range(1, gens + 1):
        # parsimony schedule: start low, ramp to 'parsimony' after warmup
        if gens > 1:
            alpha = min(1.0, max(0.0, (gen - parsimony_warmup_frac * gens) / max(1, (1 - parsimony_warmup_frac) * gens)))
        else:
            alpha = 1.0
        parsimony_curr = parsimony * alpha
        # evaluate
        for ind in population:
            try:
                ind.fitness = evaluate_fitness_with_timeout(ind, time_arr, strain_train, stress_train, E_inf, E1, max_nodes, tune_cfg, parsimony_curr, mask_train, integrator=integrator, dma_configs=dma_configs, timeout_seconds=fitness_timeout, z0_list=z0_list)
            except Exception as e:
                # If evaluation fails, assign worst fitness and log the error
                import traceback
                expr_str = str(ind.expr)[:50] if hasattr(ind, 'expr') else 'unknown'
                print(f"[ERROR] evaluate_fitness raised exception for expr={expr_str}...: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                ind.fitness = 1e6  # Assign worst fitness so evolution can continue
        population.sort(key=lambda x: x.fitness)
        # Re-evaluate the historical best with the current parsimony_curr so scores stay comparable.
        # CRITICAL: at a fixed parsimony coefficient, keep `best.fitness` MONOTONE
        # NON-INCREASING. Without this, the random multi-restart in the constant tuner
        # can yield a *worse* fitness for the same expression on a later generation,
        # and "BEST OVERALL" would appear to regress.
        if best is not None:
            old_best_fitness = best.fitness
            # 'rescore': the population is scored with parsimony_curr, which rises
            # from zero during the warm-up, so the tracked best is rescored with it
            # too: its error is fixed, only the charge changes. Without this
            # ('copy', 'latch') a state found during the warm-up keeps a score
            # with a smaller or zero charge and can outrank a better individual
            # to the end of the run. Its score may then rise with the charge,
            # never because of the tuner.
            if best_tracker == 'rescore' and getattr(best, '_err', None) is not None:
                old_best_fitness = best._err + parsimony_curr * float(expr_node_count(best.expr))
                best.fitness = old_best_fitness
            # evaluate_fitness re-tunes constants and moduli IN PLACE. With
            # 'copy' the re-evaluation runs on a copy, which replaces the tracked
            # best only if it scores better, so the tracked expression, moduli and
            # fitness always belong to one evaluated state and never regress.
            # 'latch' is the old behaviour (in-place re-tune, fitness kept at
            # min(old, new) or, with monotone_best=False, overwritten); kept only
            # to reproduce the published runs.
            target = best
            if best_tracker in ('copy', 'rescore'):
                target = Individual(terms=list(best.terms))
                target._last_E1 = getattr(best, '_last_E1', None)
                target._last_Einf = getattr(best, '_last_Einf', None)
            try:
                new_fit = evaluate_fitness_with_timeout(
                    target, time_arr, strain_train, stress_train, E_inf, E1,
                    max_nodes, tune_cfg, parsimony_curr, mask_train, integrator=integrator,
                    dma_configs=dma_configs, timeout_seconds=fitness_timeout, z0_list=z0_list
                )
            except Exception:
                new_fit = 1e6
            if best_tracker in ('copy', 'rescore'):
                if new_fit < old_best_fitness:
                    target.fitness = new_fit
                    target._err = new_fit - parsimony_curr * float(expr_node_count(target.expr))
                    best = target
                # else: the tracked best is left as it was ('rescore': with its rescored fitness)
            else:
                best.fitness = min(old_best_fitness, new_fit) if monotone_best else new_fit

        # Select the best between the re-evaluated historical best and the current population best
        if best is None or population[0].fitness < best.fitness:
            ## best = Individual(terms=[simplify_expr(t) for t in population[0].terms])
            best = Individual(terms=list(population[0].terms))
            best.fitness = population[0].fitness
            best._err = population[0].fitness - parsimony_curr * float(expr_node_count(best.expr))
            best._last_E1 = getattr(population[0], '_last_E1', float(E1))
            best._last_Einf = getattr(population[0], '_last_Einf', float(E_inf))
        history.append(best.fitness)
        try:
            history_best_expr.append(str(simplify_expr(best.expr)))
        except Exception:
            history_best_expr.append(str(best.expr))
        # Snapshot the entire population (post-fitness-eval, sorted) for this generation.
        # Stored expressions are simplified for readability; raw .expr can be reconstructed
        # from terms if needed for downstream analysis. Truncate at len 400 chars to bound size.
        gen_snapshot: List[Dict[str, object]] = []
        for ind in population:
            try:
                expr_str = str(simplify_expr(ind.expr))
            except Exception:
                expr_str = str(ind.expr)
            gen_snapshot.append({
                'expression': expr_str[:400],
                'fitness': float(ind.fitness),
                # the moduli this fitness was computed with, so every recorded
                # state can be rebuilt and checked (absent before 2026-09-30)
                'E1': float(ind._last_E1) if getattr(ind, '_last_E1', None) is not None else float(E1),
                'Einf': float(ind._last_Einf) if getattr(ind, '_last_Einf', None) is not None else float(E_inf),
            })
        generations_population.append(gen_snapshot)

        # Live save: dump the partial generations_population.json after EACH generation
        # (atomic write to avoid races with readers). Allows real-time monitoring of how
        # the population evolves (e.g. tail -f equivalent for the JSON via re-reads).
        if progress_save_path:
            try:
                import json as _json
                import os as _os
                from pathlib import Path as _Path
                _save_path = _Path(progress_save_path)
                # Ensure parent directory exists (may not have been created yet)
                _save_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = str(_save_path) + '.tmp'
                with open(tmp_path, 'w') as _fp:
                    _json.dump({
                        'completed_generations': gen,
                        'total_generations': gens,
                        'population_size': len(population),
                        'generations': generations_population,
                    }, _fp, indent=2)
                # Atomic rename so readers always see a consistent file
                _os.replace(tmp_path, str(_save_path))
            except Exception as _e:
                # Don't let progress-save errors break the run
                print(f"[WARN] progress_save_path write failed: {_e}", file=sys.stderr, flush=True)
        if verbose and (gen % max(1, log_every) == 0 or gen == 1):
            # Best overall expression (may not be in current population)
            try:
                best_expr_str = str(simplify_expr(best.expr))
            except Exception:
                best_expr_str = str(best.expr)
            if len(best_expr_str) > 80:
                best_expr_str = best_expr_str[:77] + "..."
            
            # Top-5 of current population
            top5 = population[: min(5, len(population))]
            lines = []
            for rank, indv in enumerate(top5, 1):
                e = indv.expr
                try:
                    e = simplify_expr(e)
                except Exception:
                    pass
                s = str(e)
                if len(s) > 80:
                    s = s[:77] + "..."
                lines.append(f"  #{rank}  fit={indv.fitness:.4f}  nodes={expr_node_count(indv.expr)}  {s}")
            
            # Show tuned E1 / E_inf if joint fitting is active
            _e1_info = ""
            if tune_E1 and best is not None:
                _best_E1 = getattr(best, '_last_E1', None)
                if _best_E1 is not None:
                    _e1_info = f"  E1={_best_E1:.6g}"
            if tune_Einf and best is not None:
                _best_Einf = getattr(best, '_last_Einf', None)
                if _best_Einf is not None:
                    _e1_info += f"  E_inf={_best_Einf:.6g}"
            print(f"[GP] Gen {gen}/{gens}", flush=True)
            print(f"  >>> BEST OVERALL: fit={best.fitness:.6f}{_e1_info}  {best_expr_str}", flush=True)
            print("  --- Population top-5 ---")
            print("\n".join(lines), flush=True)

        # reproduce
        ## new_pop: List[Individual] = [Individual(terms=[simplify_expr(t) for t in p.terms]) for p in population[:elite_size]]
        new_pop: List[Individual] = [Individual(terms=list(p.terms)) for p in population[:elite_size]]
        while len(new_pop) < pop_size:
            p1 = tournament_select(population)
            child_terms = list(p1.terms)
            if random.random() < cx_rate:
                p2 = tournament_select(population)
                try:
                    child_terms = crossover_terms(p1.terms, p2.terms)
                except Exception:
                    child_terms = list(p1.terms)
            if random.random() < mut_rate:
                try:
                    child_terms = mutate_terms(child_terms, max_depth)
                except Exception:
                    pass
            ## child_terms = [simplify_expr(t) for t in child_terms]
            new_pop.append(Individual(terms=child_terms))
        population = new_pop

    # final best (evaluate using the same integrator as the rest of the run)
    for ind in population:
        ind.fitness = evaluate_fitness(
            ind, time_arr, strain_train, stress_train, E_inf, E1,
            max_nodes, tune_cfg, parsimony, mask_train, integrator=integrator,
            dma_configs=dma_configs
        )
    population.sort(key=lambda x: x.fitness)
    
    # best_overall = best ever seen during evolution
    # best_pop_final = best of final population (may differ from best_overall)
    best_overall = best
    best_pop_final = population[0]
    
    # Use best_overall as primary if it's better
    best_final = best_overall if (best_overall is not None and best_overall.fitness <= best_pop_final.fitness) else best_pop_final
    
    g_best = best_final.derivative_func()
    if g_best is None:
        g_best = lambda a: 0.0
    
    # collect final top-5 expressions
    top5_list = []
    for indv in population[: min(5, len(population))]:
        try:
            e = simplify_expr(indv.expr)
        except Exception:
            e = indv.expr
        top5_list.append(str(e))
    
    # Return both expressions for comparison plotting (derivatives are computed in plotting.py via sp.diff)
    # Also store GP history (best-so-far fitness per generation) for post-hoc analysis.
    result_info = {
        'best_overall_expr': best_overall.expr if best_overall else best_pop_final.expr,
        'best_overall_fitness': best_overall.fitness if best_overall else best_pop_final.fitness,
        'best_overall_E1': getattr(best_overall, '_last_E1', float(E1)) if best_overall else float(E1),
        'best_overall_Einf': getattr(best_overall, '_last_Einf', float(E_inf)) if best_overall else float(E_inf),
        'best_pop_final_expr': best_pop_final.expr,
        'best_pop_final_fitness': best_pop_final.fitness,
        'best_pop_final_E1': getattr(best_pop_final, '_last_E1', float(E1)),
        'best_pop_final_Einf': getattr(best_pop_final, '_last_Einf', float(E_inf)),
        # history[g] = best-so-far fitness after generation g+1
        'history': history,
        # history_best_expr[g] = best-so-far expression string after generation g+1 (for postprocessing plots)
        'history_best_expr': history_best_expr,
    }
    
    # Prepare final population sorted by fitness (already sorted at line 651)
    final_population = []
    for ind in population:
        try:
            expr_str = str(simplify_expr(ind.expr))
        except Exception:
            expr_str = str(ind.expr)
        final_population.append({
            'expression': expr_str,
            'fitness': float(ind.fitness),
        })
    
    result_info['initial_population'] = initial_population
    result_info['final_population'] = final_population
    # Per-generation population snapshots (after fitness eval, sorted ascending).
    # generations_population[g] = pop after generation g+1 (g indexed from 0).
    result_info['generations_population'] = generations_population

    return best_final.expr, g_best, history, top5_list, result_info


def _parameterize_constants(expr: sp.Expr, start_idx: int = 0) -> Tuple[sp.Expr, List[sp.Symbol], List[float], List[bool], List[bool]]:
    """
    Replace Float constants with symbolic parameters for optimization.

    Traverses the expression tree, replacing each sp.Float with a distinct
    symbol c0, c1, ... while recording initial values and per-constant flags.

    Args:
        expr: SymPy expression with Float constants.
        start_idx: Starting index for parameter symbols (to avoid collisions
            when parametrizing multiple terms separately).

    Returns:
        Tuple of:
            - Parameterized expression with symbols instead of Floats
            - List of parameter symbols
            - List of initial values
            - List of booleans: True iff constant is in an exponent position
              (requires lower bound ≥ 1 for convexity).
            - List of booleans: True iff constant is the *coefficient k of a
              Macaulay bracket* (positive Float that multiplies a sp.Max(...)
              or sp.Pow(sp.Max, ...)). These get a tighter upper bound
              (TuneConfig.macaulay_k_bound) to prevent the k → bound_abs
              compensation pathology.
    """
    symbols: List[sp.Symbol] = []
    values: List[float] = []
    is_exponent: List[bool] = []
    is_macaulay_k: List[bool] = []
    idx = start_idx

    def _is_max_factor(node: sp.Expr) -> bool:
        """True iff node is sp.Max(...) or sp.Pow(sp.Max(...), p)."""
        if isinstance(node, sp.Max):
            return True
        if isinstance(node, sp.Pow) and len(node.args) >= 1 and isinstance(node.args[0], sp.Max):
            return True
        return False

    def _recur(e: sp.Expr, in_exponent_position: bool = False, in_macaulay_k_position: bool = False):
        nonlocal idx
        if isinstance(e, sp.Float):
            s = sp.Symbol(f'c{idx}', real=True, positive=(float(e) >= 0))
            symbols.append(s)
            values.append(float(e))
            is_exponent.append(in_exponent_position)
            # Macaulay-k flag: only positive Floats can be coefficients
            is_macaulay_k.append(in_macaulay_k_position and float(e) >= 0)
            idx += 1
            return s
        if not e.args:
            return e
        # Pow: second argument is the exponent (no Macaulay-k context for either)
        if isinstance(e, sp.Pow) and len(e.args) == 2:
            base_new = _recur(e.args[0], in_exponent_position=False, in_macaulay_k_position=False)
            exp_new = _recur(e.args[1], in_exponent_position=True, in_macaulay_k_position=False)
            try:
                return sp.Pow(base_new, exp_new)
            except Exception:
                return e
        # Mul: detect if this multiplication has a Macaulay (Max) factor;
        # if so, the Float factors are the "k" of that Macaulay
        if isinstance(e, sp.Mul):
            has_max_factor = any(_is_max_factor(a) for a in e.args)
            new_args = tuple(
                _recur(arg, in_exponent_position=False, in_macaulay_k_position=has_max_factor)
                for arg in e.args
            )
            try:
                return e.func(*new_args)
            except Exception:
                return e
        # Other compound nodes: recurse without flags
        new_args = tuple(_recur(arg, in_exponent_position=False, in_macaulay_k_position=False) for arg in e.args)
        try:
            return e.func(*new_args)
        except Exception:
            return e

    new_expr = _recur(expr)
    return new_expr, symbols, values, is_exponent, is_macaulay_k


def _tune_constants_for_expr(
    expr: sp.Expr,
    time_arr: np.ndarray,
    strain_train: np.ndarray,
    stress_train: np.ndarray,
    E_inf: float,
    E1: float,
    tune: TuneConfig,
    mask_train: Optional[np.ndarray] = None,
    integrator: str = 'rk4',
    z0_list: Optional[List[float]] = None,
    dma_configs: Optional[List[DMAConfig]] = None,
    terms: Optional[List[sp.Expr]] = None,
) -> Optional[Tuple[sp.Expr, Callable[[float], float], Optional[float], Optional[float], Optional[List[sp.Expr]]]]:
    """
    Tune Float constants in the expression via L-BFGS-B optimization.

    When dma_configs is provided and matches the number of samples, minimizes
    the same DMA loss as fitness (mean of relative errors on G', G''). Otherwise
    minimizes rollout stress MSE. Exponents are bounded [1, bound_abs] for
    convexity; coefficients [0, bound_abs].

    When *terms* is provided, constants are parametrized per-term (with
    non-colliding symbol names) so that after optimization the substitution
    can be applied to each term individually, preserving the block structure.

    Returns (tuned_expr, tuned_g, E1_opt_or_None, Einf_opt_or_None, tuned_terms_or_None).
    """
    # --- Per-term parametrization (preserves block structure) ---------
    if terms is not None and len(terms) > 1:
        p_terms: List[sp.Expr] = []
        all_syms: List[sp.Symbol] = []
        all_vals: List[float] = []
        all_is_exp: List[bool] = []
        all_is_mk: List[bool] = []
        term_ranges: List[Tuple[int, int]] = []  # (start, end) per term
        offset = 0
        for t in terms:
            pt, ps, pv, pe, pmk = _parameterize_constants(t, start_idx=offset)
            p_terms.append(pt)
            term_ranges.append((offset, offset + len(ps)))
            all_syms.extend(ps)
            all_vals.extend(pv)
            all_is_exp.extend(pe)
            all_is_mk.extend(pmk)
            offset += len(ps)
        if len(p_terms) == 1:
            p_expr = p_terms[0]
        else:
            p_expr = sp.Add(*p_terms, evaluate=False)
        p_syms = all_syms
        p_vals = all_vals
        is_exp = all_is_exp
        is_mk = all_is_mk
    else:
        p_expr, p_syms, p_vals, is_exp, is_mk = _parameterize_constants(expr)
        p_terms = None
        term_ranges = None
    tune_E1 = bool(getattr(tune, 'tune_E1', False))
    tune_Einf = bool(getattr(tune, 'tune_Einf', False))

    # If there are no constants and neither E1 nor E_inf is tunable, nothing to do
    if len(p_syms) == 0 and not tune_E1 and not tune_Einf:
        return None

    # Build derivative function g(a, params...) for constant tuning, or g(a) when no constants
    if len(p_syms) > 0:
        try:
            dphi = sp.diff(p_expr, A)
            dphi = sp.expand(dphi)
            dphi = sp.simplify(dphi)
            dphi = _fix_abs_power(dphi)
            g_param = sp.lambdify((A, *p_syms), dphi, modules=['numpy'])
        except Exception:
            return None

        def make_g(cvec: np.ndarray) -> Callable[[float], float]:
            def g(a: float) -> float:
                v = g_param(a, *list(cvec))
                if isinstance(v, np.ndarray):
                    v = float(v.reshape(-1)[0])
                return float(np.real(v))
            return g
    else:
        try:
            dphi0 = sp.diff(expr, A)
            dphi0 = sp.expand(dphi0)
            dphi0 = sp.simplify(dphi0)
            dphi0 = _fix_abs_power(dphi0)
            f0 = sp.lambdify(A, dphi0, modules=['numpy'])

            def make_g(_cvec_unused: np.ndarray) -> Callable[[float], float]:
                def g(a: float) -> float:
                    v = f0(a)
                    if isinstance(v, np.ndarray):
                        v = float(v.reshape(-1)[0])
                    return float(np.real(v))
                return g
        except Exception:
            return None

    S = len(strain_train) if isinstance(strain_train, list) else strain_train.shape[0]
    n_c = len(p_vals)  # number of symbolic constants
    # Bounds:
    #   exponents:                       [1, bound_abs]
    #   positive coefficients (general): [0, bound_abs]
    #   positive coefficients (Macaulay k): [0, macaulay_k_bound]  ← tighter
    #   negative coefficients:           [-macaulay_c_bound, 0]    ← Macaulay -c
    def _ub_for(i):
        if is_exp[i]:
            return tune.bound_abs
        if p_vals[i] < 0:
            return 0.0
        if i < len(is_mk) and is_mk[i]:
            return tune.macaulay_k_bound
        return tune.bound_abs

    lb_c = np.array([
        1.0 if is_exp[i] else (-tune.macaulay_c_bound if p_vals[i] < 0 else 0.0)
        for i in range(n_c)
    ], dtype=float)
    ub_c = np.array([_ub_for(i) for i in range(n_c)], dtype=float)

    # --- build extra parameter slots for E1 / E_inf ---
    extra_lb: List[float] = []
    extra_ub: List[float] = []
    extra_x0: List[float] = []
    idx_E1: Optional[int] = None
    idx_Einf: Optional[int] = None

    if tune_E1:
        min_fac = float(getattr(tune, 'E1_min_factor', 0.5))
        max_fac = float(getattr(tune, 'E1_max_factor', 2.0))
        if not np.isfinite(min_fac) or min_fac <= 0:
            min_fac = 0.5
        if not np.isfinite(max_fac) or max_fac <= min_fac:
            max_fac = max(2.0, min_fac * 2.0)
        E1_lb = float(E1) * min_fac
        E1_ub = float(E1) * max_fac
        if not np.isfinite(E1_lb) or E1_lb <= 0:
            E1_lb = 1e-6
        if not np.isfinite(E1_ub) or E1_ub <= E1_lb:
            E1_ub = max(E1_lb * 10.0, 1.0)
        idx_E1 = n_c + len(extra_lb)
        extra_lb.append(E1_lb)
        extra_ub.append(E1_ub)
        extra_x0.append(float(E1))

    if tune_Einf:
        min_fac_ei = float(getattr(tune, 'Einf_min_factor', 0.5))
        max_fac_ei = float(getattr(tune, 'Einf_max_factor', 2.0))
        if not np.isfinite(min_fac_ei) or min_fac_ei <= 0:
            min_fac_ei = 0.5
        if not np.isfinite(max_fac_ei) or max_fac_ei <= min_fac_ei:
            max_fac_ei = max(2.0, min_fac_ei * 2.0)
        Einf_lb = float(E_inf) * min_fac_ei
        Einf_ub = float(E_inf) * max_fac_ei
        if not np.isfinite(Einf_lb) or Einf_lb <= 0:
            Einf_lb = 1e-6
        if not np.isfinite(Einf_ub) or Einf_ub <= Einf_lb:
            Einf_ub = max(Einf_lb * 10.0, 0.1)
        idx_Einf = n_c + len(extra_lb)
        extra_lb.append(Einf_lb)
        extra_ub.append(Einf_ub)
        extra_x0.append(float(E_inf))

    if extra_lb:
        lb = np.concatenate([lb_c, np.array(extra_lb, dtype=float)])
        ub = np.concatenate([ub_c, np.array(extra_ub, dtype=float)])
    else:
        lb = lb_c
        ub = ub_c

    # Helper to extract (c_consts, E1_var, Einf_var) from the flat vector
    def _unpack(c: np.ndarray):
        c_consts = c[:n_c]
        E1_var = float(c[idx_E1]) if idx_E1 is not None else float(E1)
        Einf_var = float(c[idx_Einf]) if idx_Einf is not None else float(E_inf)
        return c_consts, E1_var, Einf_var

    use_dma = dma_configs is not None and len(dma_configs) == S
    # Check if ANY sample uses full_stress_mode (hysteresis)
    use_hysteresis = use_dma and any(getattr(cfg, 'full_stress_mode', False) for cfg in dma_configs)

    if use_dma and use_hysteresis:
        def objective(c: np.ndarray) -> float:
            c = np.clip(c, lb, ub)
            c_consts, E1_var, Einf_var = _unpack(c)
            g = make_g(c_consts)
            errs_list = []
            for j in range(S):
                dma_cfg = dma_configs[j]
                result = rollout_candidate_hysteresis(g, dma_cfg, Einf_var, E1_var, integrator=integrator)
                if result is None:
                    return 1e9
                _, _, stress_pred_last, _, _ = result
                stress_tgt = dma_cfg.stress_target
                if stress_tgt is None:
                    return 1e9
                err = compute_nrmse(stress_pred_last, np.asarray(stress_tgt, dtype=float))
                if err is None or not np.isfinite(err):
                    return 1e9
                errs_list.append(err)
            # Important: keep L2 regularization on symbolic constants only.
            # Physical parameters (E1, E_inf) are excluded from the penalty
            # to avoid biasing the optimizer toward the lower bound.
            reg_vec = c_consts
            loss = float(np.mean(errs_list)) + tune.l2 * float(np.sum(reg_vec * reg_vec))
            return loss
    elif use_dma:
        def objective(c: np.ndarray) -> float:
            c = np.clip(c, lb, ub)
            c_consts, E1_var, Einf_var = _unpack(c)
            g = make_g(c_consts)
            errs_list = []
            for j in range(S):
                dma_cfg = dma_configs[j]
                result = rollout_candidate_dma(g, dma_cfg, Einf_var, E1_var, integrator=integrator)
                if result is None:
                    return 1e9
                _, _, _, Gp_pred, Gpp_pred = result
                Gp_t = dma_cfg.G_prime_target if dma_cfg.G_prime_target is not None else 0.0
                Gpp_t = dma_cfg.G_double_prime_target if dma_cfg.G_double_prime_target is not None else 0.0
                if abs(Gp_t) > 1e-10:
                    rel_Gp = abs(Gp_pred - Gp_t) / abs(Gp_t)
                else:
                    rel_Gp = abs(Gp_pred - Gp_t)
                if abs(Gpp_t) > 1e-10:
                    rel_Gpp = abs(Gpp_pred - Gpp_t) / abs(Gpp_t)
                else:
                    rel_Gpp = abs(Gpp_pred - Gpp_t)
                errs_list.append(0.5 * (rel_Gp + rel_Gpp))
            reg_vec = c_consts
            loss = float(np.mean(errs_list)) + tune.l2 * float(np.sum(reg_vec * reg_vec))
            return loss
    else:
        y_true = stress_train

        def objective(c: np.ndarray) -> float:
            c = np.clip(c, lb, ub)
            c_consts, E1_var, Einf_var = _unpack(c)
            g = make_g(c_consts)
            err_sum = 0.0
            count = 0
            for j in range(S):
                if isinstance(strain_train, list):
                    z0_j = z0_list[j] if (z0_list is not None and j < len(z0_list)) else 0.0
                    pred = rollout_candidate(g, time_arr[j], strain_train[j], Einf_var, E1_var, integrator=integrator, z0=z0_j)
                    if pred is None or not np.all(np.isfinite(pred)):
                        return 1e9
                    m_j = mask_train[j] if (isinstance(mask_train, list) and j < len(mask_train)) else None
                    if m_j is not None and np.any(m_j):
                        diff = pred[m_j] - np.asarray(y_true[j], dtype=float)[m_j]
                    else:
                        diff = pred - y_true[j]
                else:
                    pred = rollout_candidate(g, time_arr, strain_train[j], Einf_var, E1_var, integrator=integrator)
                    if pred is None or not np.all(np.isfinite(pred)):
                        return 1e9
                    m_j = mask_train[j] if mask_train is not None else None
                    if m_j is not None:
                        m_j = m_j.astype(bool)
                        if not np.any(m_j):
                            return 1e9
                        diff = pred[m_j] - y_true[j][m_j]
                    else:
                        diff = pred - y_true[j]
                err_sum += float(np.mean(diff * diff))
                count += 1
            mse = err_sum / max(1, count)
            reg_vec = c_consts
            reg = tune.l2 * float(np.sum(reg_vec * reg_vec))
            return mse + reg

    x0_consts = np.array(p_vals, dtype=float)
    if extra_x0:
        x0 = np.concatenate([x0_consts, np.array(extra_x0, dtype=float)])
    else:
        x0 = x0_consts
    x0 = np.clip(x0, lb, ub)
    bounds = Bounds(lb=lb, ub=ub)
    opts = {
        'maxiter': tune.maxiter,
        'ftol': getattr(tune, 'ftol', 1e-9),
        'gtol': getattr(tune, 'gtol', 1e-6),
    }

    tune_method = getattr(tune, 'method', 'lbfgsb')

    # n_restarts is read from TuneConfig but may be locally overridden when a
    # selective method falls back to L-BFGS-B (the multi-restart budget is
    # justified only by the non-smooth landscape of Macaulay; smooth primitives
    # don't need it and would just pay the cost).
    n_restarts_eff = max(1, getattr(tune, 'n_restarts', 1))

    # Selective basin-hopping: apply BH only to expressions containing a
    # Macaulay bracket (where the landscape is non-convex in the threshold c).
    # Other primitives have smooth landscapes where L-BFGS-B (single shot) is
    # sufficient — no multi-restart wasted on them.
    if tune_method == 'basinhopping_selective':
        has_macaulay = expr.has(sp.Max)
        if has_macaulay:
            tune_method = 'basinhopping'
        else:
            tune_method = 'lbfgsb'
            n_restarts_eff = 1  # single shot for smooth primitives

    # Selective Nelder-Mead: gradient-free simplex method, ideal for non-smooth
    # objectives (Macaulay bracket has a C⁰-but-not-C¹ kink at |A|=c, causing
    # L-BFGS-B to stall when the finite-difference gradient is numerically zero).
    if tune_method == 'neldermead_selective':
        has_macaulay = expr.has(sp.Max)
        if has_macaulay:
            tune_method = 'neldermead'
        else:
            tune_method = 'lbfgsb'
            n_restarts_eff = 1  # single shot for smooth primitives

    if tune_method == 'neldermead':
        # Nelder-Mead simplex — gradient-free, robust to non-smoothness.
        # Scipy >= 1.7 supports bounds natively in Nelder-Mead.
        # Note: N-M stops early when xatol/fatol are met; maxiter is a safety cap,
        # not a target. Tolerances are intentionally loose (1e-3, 1e-4) because
        # on non-smooth rollouts the fitness plateau is wider than for smooth ones.
        nm_opts = {
            'maxiter': tune.maxiter * 3,  # 3× L-BFGS-B budget (cap, not target)
            'xatol': 1e-3,
            'fatol': 1e-4,
            'adaptive': True,  # Gao & Han 2012 adaptive simplex scaling
        }
        best_res = None
        best_f = np.inf
        try:
            res = minimize(objective, x0, method='Nelder-Mead', bounds=bounds, options=nm_opts)
            if np.all(np.isfinite(res.x)):
                best_f = res.fun
                best_res = res
        except Exception:
            pass
        # Optional multi-restart with random x0 (covers multi-modality)
        n_restarts = n_restarts_eff
        if n_restarts > 1:
            rng = np.random.default_rng(42)
            for restart in range(1, n_restarts):
                if restart == n_restarts - 1 and n_restarts >= 3:
                    x0_run = lb + rng.random(len(x0)) * (ub - lb)
                else:
                    scale = (ub - lb) * 0.40
                    x0_run = np.clip(x0 + scale * (rng.random(len(x0)) * 2 - 1), lb, ub)
                try:
                    res = minimize(objective, x0_run, method='Nelder-Mead', bounds=bounds, options=nm_opts)
                    if res.fun < best_f and np.all(np.isfinite(res.x)):
                        best_f = res.fun
                        best_res = res
                except Exception:
                    continue
    elif tune_method == 'basinhopping':
        # Basin-hopping: global optimization with L-BFGS-B as local minimizer.
        # Escapes local minima via random perturbations + Metropolis acceptance.
        bh_niter = getattr(tune, 'bh_niter', 10)
        bh_temperature = getattr(tune, 'bh_temperature', 1.0)
        bh_stepsize = getattr(tune, 'bh_stepsize', 0.5)
        minimizer_kwargs = {
            'method': 'L-BFGS-B',
            'bounds': bounds,
            'options': opts,
        }

        class _BoundsEnforcer:
            """Ensure basin-hopping steps stay within bounds."""
            def __call__(self, **kwargs):
                x = kwargs['x_new']
                return bool(np.all(x >= lb) and np.all(x <= ub))

        try:
            res = basinhopping(
                objective, x0,
                niter=bh_niter,
                T=bh_temperature,
                stepsize=bh_stepsize,
                minimizer_kwargs=minimizer_kwargs,
                accept_test=_BoundsEnforcer(),
                seed=42,
            )
            best_res = res if np.all(np.isfinite(res.x)) else None
        except Exception:
            best_res = None
    else:
        # Multi-restart L-BFGS-B (default)
        # Strategy:
        #   - restart 0: from x0 (initial values)
        #   - restart k (k>0): mix of perturbed x0 and uniform random in bounds.
        #     Last restart is fully random to cover disconnected basins (e.g.
        #     Macaulay threshold c needs large jumps 0.5 -> 5.0).
        n_restarts = n_restarts_eff
        best_res = None
        best_f = np.inf
        rng = np.random.default_rng(42)
        for restart in range(n_restarts):
            if restart == 0:
                x0_run = x0.copy()
            elif restart == n_restarts - 1 and n_restarts >= 3:
                # Fully random start within bounds (escape disconnected basins)
                x0_run = lb + rng.random(len(x0)) * (ub - lb)
            else:
                # Perturb x0 within bounds (±40% of range, was ±8% which was too small)
                scale = (ub - lb) * 0.40
                x0_run = np.clip(x0 + scale * (rng.random(len(x0)) * 2 - 1), lb, ub)
            try:
                res = minimize(objective, x0_run, method='L-BFGS-B', bounds=bounds, options=opts)
                if res.fun < best_f and np.all(np.isfinite(res.x)):
                    best_f = res.fun
                    best_res = res
            except Exception:
                continue

    if best_res is None:
        return None
    c_opt = np.clip(best_res.x, lb, ub)
    c_consts_opt, E1_final, Einf_final = _unpack(c_opt)
    E1_opt = E1_final if tune_E1 else None
    Einf_opt = Einf_final if tune_Einf else None

    if len(p_syms) > 0:
        tuned_expr = p_expr.subs({s: float(v) for s, v in zip(p_syms, c_consts_opt)})
    else:
        tuned_expr = expr

    # Per-term substitution: preserve block structure
    tuned_terms_out: Optional[List[sp.Expr]] = None
    if p_terms is not None and term_ranges is not None and len(p_syms) > 0:
        tuned_terms_out = []
        for pt, (start, end) in zip(p_terms, term_ranges):
            mapping = {p_syms[j]: float(c_consts_opt[j]) for j in range(start, end)}
            tuned_terms_out.append(pt.subs(mapping))

    tuned_g = make_g(c_consts_opt)
    return tuned_expr, tuned_g, E1_opt, Einf_opt, tuned_terms_out
