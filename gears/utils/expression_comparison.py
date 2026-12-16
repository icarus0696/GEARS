"""
Utilities for comparing and normalizing symbolic expressions.

Handles comparison of GP-discovered expressions against expected analytical forms:
- Structural equivalence (same form, different Float coefficients)
- Integer exponents and additive constants must match exactly
- Constitutive equivalence (same derivative) as fallback
"""
import sympy as sp
from typing import Optional, Tuple, Dict, Any
import numpy as np

from gears.models.symbolic.gp_potential import _parameterize_constants


# =============================================================================
# Structural Comparison
# =============================================================================

def get_parameterized_structure(expr: sp.Expr) -> sp.Expr:
    """
    Get the parameterized structure using _parameterize_constants.
    
    - Float coefficients → replaced with c0, c1, ...
    - Integer exponents → preserved (must match exactly)
    - Integer additive constants (-1) → preserved (for φ(0)=0)
    """
    param_expr, _, _, _ = _parameterize_constants(expr)
    return param_expr


def _normalize_param_names(expr: sp.Expr, A_sym: sp.Symbol) -> sp.Expr:
    """
    Replace all parameter symbols (c0, c1, ...) with a single 'k' for comparison.
    """
    all_symbols = expr.free_symbols
    param_symbols = [s for s in all_symbols if s != A_sym and str(s).startswith('c')]
    
    if not param_symbols:
        return expr
    
    k = sp.Symbol('k', real=True)
    subs_dict = {s: k for s in param_symbols}
    return expr.subs(subs_dict)


def structures_match(expr1: sp.Expr, expr2: sp.Expr, A_sym: sp.Symbol) -> Tuple[bool, str]:
    """
    Check if two expressions have the same structural form.
    
    Match requires:
    - Same functions (cosh ↔ cosh ✓, cosh ↔ sinh ✗)
    - Same Integer exponents (A**2 ↔ A**2 ✓, A**2 ↔ A**3 ✗)
    - Same additive Integer constants (cosh(x)-1 ↔ cosh(x)-1 ✓)
    - Float coefficients can differ (0.5*cosh(2.0*A) ↔ 0.3*cosh(1.5*A) ✓)
    """
    try:
        # Parameterize (Float → symbols, Integer preserved)
        param1 = get_parameterized_structure(expr1)
        param2 = get_parameterized_structure(expr2)
        
        # Normalize parameter names to 'k'
        norm1 = _normalize_param_names(param1, A_sym)
        norm2 = _normalize_param_names(param2, A_sym)
        
        # Compare after simplification
        simp1 = sp.simplify(norm1)
        simp2 = sp.simplify(norm2)
        
        if simp1.equals(simp2):
            return True, "parameterized_match"
        
        if str(simp1) == str(simp2):
            return True, "parameterized_string_match"
        
        # Try expand + simplify
        exp1 = sp.simplify(sp.expand(norm1))
        exp2 = sp.simplify(sp.expand(norm2))
        
        if exp1.equals(exp2) or str(exp1) == str(exp2):
            return True, "parameterized_expanded_match"
        
        return False, "different_structure"
        
    except Exception as e:
        return False, f"comparison_error: {e}"


# =============================================================================
# Normalization
# =============================================================================

def normalize_expression(expr: sp.Expr, A_sym: Optional[sp.Symbol] = None) -> sp.Expr:
    """
    Normalize expression: simplify and enforce φ(0) = 0.
    """
    if A_sym is None:
        A_sym = sp.Symbol('A', real=True)
    
    try:
        expr_simplified = sp.simplify(expr)
        
        # Enforce φ(0) = 0
        try:
            phi_at_zero = expr_simplified.subs(A_sym, 0)
            if phi_at_zero != 0 and phi_at_zero.is_number:
                expr_simplified = sp.simplify(expr_simplified - phi_at_zero)
        except Exception:
            pass
        
        return expr_simplified
    except Exception:
        return expr


# =============================================================================
# Full Equivalence Check
# =============================================================================

def expressions_are_equivalent(
    expr1: sp.Expr,
    expr2: sp.Expr,
    A_sym: Optional[sp.Symbol] = None,
    tolerance: float = 1e-6,
    use_structural_comparison: bool = True,
    use_derivative_comparison: bool = False
) -> Tuple[bool, str]:
    """
    Check if two expressions are equivalent.
    
    Methods (in order):
    1. Structural match (same form, Float coefficients can differ)
    2. Symbolic equality after normalization
    3. Derivative equivalence (constitutive equivalence) - disabled by default
    
    Args:
        expr1, expr2: Expressions to compare
        A_sym: Variable symbol
        tolerance: Numerical tolerance for derivative comparison
        use_structural_comparison: Enable structural comparison (default: True)
        use_derivative_comparison: Enable derivative comparison (default: False)
    """
    if A_sym is None:
        A_sym = sp.Symbol('A', real=True)
    
    try:
        # Method 1: Structural comparison
        if use_structural_comparison:
            match, reason = structures_match(expr1, expr2, A_sym)
            if match:
                return True, f"structural_{reason}"
        
        # Method 2: Symbolic comparison after normalization
        norm1 = normalize_expression(expr1, A_sym)
        norm2 = normalize_expression(expr2, A_sym)
        
        if norm1.equals(norm2):
            return True, "symbolically_equal"
        
        diff = sp.simplify(norm1 - norm2)
        if diff.is_zero or diff == 0:
            return True, "simplify_to_zero"
        if diff.is_constant():
            return True, "differ_by_constant"
        
        # Method 3: Derivative equivalence (disabled by default)
        if not use_derivative_comparison:
            return False, "different"
        
        d1 = sp.simplify(sp.diff(norm1, A_sym))
        d2 = sp.simplify(sp.diff(norm2, A_sym))
        
        if d1.equals(d2):
            return True, "derivatives_equal"
        
        # Numerical derivative check
        try:
            d1_fn = sp.lambdify(A_sym, d1, modules=['numpy'])
            d2_fn = sp.lambdify(A_sym, d2, modules=['numpy'])
            
            test_points = np.linspace(-1.0, 1.0, 21)
            vals1 = np.array([float(d1_fn(x)) for x in test_points])
            vals2 = np.array([float(d2_fn(x)) for x in test_points])
            
            if np.allclose(vals1, vals2, atol=tolerance, rtol=tolerance):
                return True, "derivatives_numerically_equal"
        except Exception:
            pass
        
        return False, "different"
        
    except Exception as e:
        return False, f"comparison_failed: {str(e)}"


# =============================================================================
# Expected Expression Generation
# =============================================================================

def get_expected_expression_symbolic(phi_kind: str, phi_params: Dict[str, Any]) -> Optional[sp.Expr]:
    """Generate the expected symbolic expression for a potential type."""
    A = sp.Symbol('A', real=True)
    k = phi_kind.lower()
    
    try:
        if k == 'quadratic':
            eta = float(phi_params.get('eta', 1.0))
            return A**2 / (2.0 * eta)
        
        elif k == 'abs_power':
            c = float(phi_params.get('c', 1.0))
            q = float(phi_params.get('q', 2.0))
            return c * sp.Abs(A)**q / q
        
        elif k == 'eyring_cosh':
            c = float(phi_params.get('c', 1.0))
            a = float(phi_params.get('a', 1.0))
            return c * (sp.cosh(a * A) - 1)
        
        elif k == 'logcosh':
            c = float(phi_params.get('c', 1.0))
            a = float(phi_params.get('a', 1.0))
            return c * sp.log(sp.cosh(a * A))
        
        elif k == 'pseudo_huber':
            c = float(phi_params.get('c', 1.0))
            delta = float(phi_params.get('delta', 0.5))
            return c * (delta**2) * (sp.sqrt(1 + (A/delta)**2) - 1)
        
        elif k == 'sinh2':
            c = float(phi_params.get('c', 1.0))
            a = float(phi_params.get('a', 1.0))
            return c * sp.sinh(a * A)**2
        
        elif k == 'exp_abs':
            c = float(phi_params.get('c', 1.0))
            a = float(phi_params.get('a', 1.0))
            return c * (sp.exp(a * sp.Abs(A)) - 1 - a * sp.Abs(A)) / (a**2)
        
        elif k == 'exp_a2':
            c = float(phi_params.get('c', 1.0))
            a = float(phi_params.get('a', 1.0))
            return c * (sp.exp(a * A**2) - 1) / a
        
        elif k == 'bingham':
            eta = float(phi_params.get('eta', 1.0))
            sigma_y = float(phi_params.get('sigma_y', 0.2))
            return A**2 / (2.0 * eta) + sigma_y * sp.Abs(A)
        
        elif k == 'rate_independent':
            sigma_y = float(phi_params.get('sigma_y', 0.5))
            return sigma_y * sp.Abs(A)
        
        elif k == 'exp_compose':
            c = float(phi_params.get('c', 1.0))
            return c * (sp.exp(A**2) - 1)
        
        elif k == 'cosh_compose':
            c = float(phi_params.get('c', 1.0))
            return c * (sp.cosh(A**2) - 1)
        
        elif k == 'power_compose':
            c = float(phi_params.get('c', 1.0))
            return c * sp.Abs(A)**3
        
        else:
            return None
    except Exception:
        return None


# =============================================================================
# Classification (for debugging/analysis)
# =============================================================================

def classify_expression_structure(expr: sp.Expr, A_sym: Optional[sp.Symbol] = None) -> Dict[str, Any]:
    """Classify the structural form of an expression."""
    if A_sym is None:
        A_sym = sp.Symbol('A', real=True)
    
    result = {
        'primitive_type': 'unknown',
        'num_terms': 1,
        'has_abs': False,
        'has_hyperbolic': False,
        'has_exponential': False,
        'string_repr': str(expr)
    }
    
    try:
        expr_str = str(expr).lower()
        
        result['has_abs'] = 'abs' in expr_str
        result['has_hyperbolic'] = any(f in expr_str for f in ['cosh', 'sinh', 'tanh'])
        result['has_exponential'] = 'exp' in expr_str
        
        if result['has_hyperbolic']:
            result['primitive_type'] = 'hyperbolic'
        elif result['has_exponential']:
            result['primitive_type'] = 'exponential'
        elif 'a**2' in expr_str and not result['has_abs']:
            result['primitive_type'] = 'quadratic'
        elif result['has_abs']:
            result['primitive_type'] = 'power_law'
        
        if isinstance(expr, sp.Add):
            result['num_terms'] = len(expr.args)
            
    except Exception as e:
        result['error'] = str(e)
    
    return result

def compare_expressions_across_runs(
    results_list: list,
    expression_key: str = 'expression'
) -> Dict[str, Any]:
    """
    Compare expressions found across multiple benchmark runs.
    
    Useful for understanding how GP parameters affect the discovered expressions.
    
    Args:
        results_list: List of result dictionaries from benchmark runs
        expression_key: Key in results dict containing the expression string
    
    Returns:
        Dictionary with comparison results:
        - unique_expressions: List of unique (normalized) expressions
        - equivalence_groups: Groups of equivalent expressions
        - structure_classification: Classification for each expression
    """
    A_sym = sp.Symbol('A', real=True)
    
    # Extract and normalize expressions
    expressions = []
    for i, result in enumerate(results_list):
        expr_str = result.get(expression_key, '')
        # Extract expression from string like "phi_star(A) = ..."
        if '=' in expr_str:
            expr_str = expr_str.split('=', 1)[1].strip()
        
        try:
            expr = sp.sympify(expr_str)
            norm_expr = normalize_expression(expr, A_sym)
            expressions.append({
                'index': i,
                'original': expr_str,
                'normalized': str(norm_expr),
                'expr': norm_expr,
                'run_id': result.get('run_id', f'run_{i}'),
                'config': result.get('config', {})
            })
        except Exception as e:
            expressions.append({
                'index': i,
                'original': expr_str,
                'normalized': None,
                'error': str(e),
                'run_id': result.get('run_id', f'run_{i}')
            })
    
    # Group equivalent expressions
    equivalence_groups = []
    used_indices = set()
    
    for i, expr_info in enumerate(expressions):
        if i in used_indices or expr_info.get('normalized') is None:
            continue
        
        group = [expr_info]
        used_indices.add(i)
        
        for j, other_info in enumerate(expressions[i+1:], start=i+1):
            if j in used_indices or other_info.get('normalized') is None:
                continue
            
            is_eq, reason = expressions_are_equivalent(
                expr_info['expr'],
                other_info['expr'],
                A_sym
            )
            
            if is_eq:
                group.append(other_info)
                used_indices.add(j)
        
        equivalence_groups.append({
            'group_id': len(equivalence_groups),
            'expressions': group,
            'canonical_form': group[0]['normalized']
        })
    
    # Classify structures
    structure_classification = []
    for expr_info in expressions:
        if expr_info.get('expr') is not None:
            classification = classify_expression_structure(expr_info['expr'], A_sym)
            classification['run_id'] = expr_info['run_id']
            structure_classification.append(classification)
    
    return {
        'total_runs': len(results_list),
        'unique_expressions': len(equivalence_groups),
        'equivalence_groups': equivalence_groups,
        'structure_classification': structure_classification,
        'summary': {
            'num_unique_structures': len(set(
                c.get('primitive_type', 'unknown') 
                for c in structure_classification
            )),
            'most_common_type': max(
                (c.get('primitive_type', 'unknown') for c in structure_classification),
                key=lambda x: sum(1 for c in structure_classification if c.get('primitive_type') == x),
                default='unknown'
            ) if structure_classification else None
        }
    }