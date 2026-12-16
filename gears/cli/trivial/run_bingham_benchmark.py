"""
Bingham viscoplastic benchmark (E3): φ*(A) = (1/2η)⟨|A| - σ_Y⟩².

This potential features a genuine elastic domain (|A| ≤ σ_Y → ż = 0)
and Newtonian viscous flow above the yield threshold. The Macaulay
bracket is regularised with softplus (β = 50).

Uses triangular wave protocol (LP2) with σ_Y-dependent amplitudes
to ensure sub-yield, near-yield, and supra-yield regimes are probed
for every σ_Y value. No equilibrium spring (E_inf = 0, pure Maxwell).

Loading grid: 3 amplitudes × 4 strain rates = 12 samples per σ_Y.
Each sample has its own frequency f = γ̇₀/(4·A) via samples_list.

Supports two modes:
  - BASE: Quick validation with fixed σ_Y (default)
  - ADVANCED: Single σ_Y, noise-free, 5 trials (use sweep script for T2)

Usage:
  python -m gears.cli.trivial.run_bingham_benchmark
  python -m gears.cli.trivial.run_bingham_benchmark --mode advanced --hysteresis --sigma-y 0.5
  ./scripts/run_bingham_sweep_sy.sh  # full T2 sweep
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from gears.cli.trivial.benchmark_base import run_single_config, run_advanced_mode
from gears.config.presets import get_preset, PRESETS

# --- Material parameters (paper Sec. 4.4, E3) ---
ETA = 1.0
E_INF = 0.0       # no equilibrium spring (paper eq. ψ_{E3})
E1 = 30.0
BETA = 50.0
SIGMA_Y_DEFAULT = 0.5

# Strain rates (LP2 protocol)
STRAIN_RATES = [0.1, 1.0, 10.0, 50.0]  # γ̇₀ [s⁻¹]


def _build_samples(sigma_y: float, G1: float, rates: List[float]) -> Tuple[List[tuple], List[float], List[float]]:
    """Build per-sample (amp, freq) pairs from LP2 protocol.

    Amplitudes (σ_Y-dependent, paper eq. LP2):
      σ_Y/(2G₁)  — sub-yield
      2σ_Y/G₁    — supra-yield
      10σ_Y/G₁   — well above yield

    Frequency per sample: f = γ̇₀/(4·A) (triangle wave).
    """
    amps = [sigma_y / (2 * G1), 2 * sigma_y / G1, 10 * sigma_y / G1]
    samples = []
    for A in amps:
        for rate in rates:
            f = rate / (4.0 * A)
            samples.append((A, f))
    unique_amps = sorted(set(s[0] for s in samples))
    unique_freqs = sorted(set(s[1] for s in samples))
    return samples, unique_amps, unique_freqs


def run_base_mode(ts: str, preset: Optional[Dict[str, Any]] = None,
                  force_hysteresis: bool = False, sigma_y: float = SIGMA_Y_DEFAULT) -> List[Dict[str, Any]]:
    """BASE MODE: Quick validation with fixed σ_Y."""
    samples, unique_amps, unique_freqs = _build_samples(sigma_y, E1, STRAIN_RATES)

    print("=" * 60)
    print("BINGHAM VISCOPLASTIC BENCHMARK (E3) - BASE MODE")
    print(f"  φ*(A) = (1/2η)⟨|A| - σ_Y⟩²,  η={ETA}, σ_Y={sigma_y}, β={BETA}")
    print(f"  E_inf={E_INF}, E1={E1} (pure Maxwell)")
    print(f"  Amps: {[f'{a:.5f}' for a in unique_amps]}")
    print(f"  Rates: {STRAIN_RATES} s⁻¹ → {len(samples)} samples")
    if preset:
        print(f"  Using preset configuration")
    print("=" * 60)

    result = run_single_config(
        phi_kind='bingham',
        phi_params={'eta': ETA, 'sigma_y': sigma_y, 'beta': BETA},
        potential_name=f'bingham_sy{sigma_y}',
        E_inf=E_INF, E1=E1,
        meas_noise=0.000, S=len(samples),
        ts=ts, run_id="base", seed=42,
        preset=preset,
        amps_list=unique_amps,
        freqs_list=unique_freqs,
        samples_list=samples,
        force_hysteresis=force_hysteresis,
        waveform='triangle',
    )
    return [result]


def main():
    """Run Bingham viscoplastic benchmark (E3)."""
    parser = argparse.ArgumentParser(description="Bingham viscoplastic benchmark (E3)")
    parser.add_argument('--mode', choices=['base', 'advanced'], default='base',
                        help='Benchmark mode: base (quick) or advanced (noise-free, 5 trials)')
    parser.add_argument('--preset', choices=list(PRESETS.keys()), default=None,
                        help='GP parameter preset (overrides default parameters)')
    parser.add_argument('--hysteresis', action='store_true',
                        help='Use hysteresis mode: steady-state full-stress nRMSE on last cycle')
    parser.add_argument('--overstress-exponent', type=float, default=None,
                        help="Perzyna overstress exponent q in phi* = (1/(q*eta))<|A|-sigma_Y>^q. "
                             "Omit for the published E3 ground truth (bingham, q fixed at 2). "
                             "Giving it selects the 'perzyna' ground truth instead, which exists "
                             "solely for the same-threshold / different-kinetics benchmark E4 "
                             "(Table 11). At q=2 the two are bit-identical.")
    parser.add_argument('--sigma-y', type=float, default=SIGMA_Y_DEFAULT,
                        help=f'Yield stress σ_Y (default: {SIGMA_Y_DEFAULT})')
    parser.add_argument('--num-trials', type=int, default=1,
                        help='Number of Monte Carlo trials per configuration (default: 1)')
    parser.add_argument('--base-seed', type=int, default=42,
                        help='Base seed for random number generation (default: 42)')
    parser.add_argument('--training-integrator', type=str, default='euler', choices=['euler', 'rk4'],
                        help='Integrator for GP fitness/tuning (default: euler)')
    parser.add_argument('--data-integrator', type=str, default='rk4', choices=['euler', 'rk4'],
                        help='Integrator for data generation (default: rk4)')
    parser.add_argument('--plotting-integrator', type=str, default='rk4', choices=['euler', 'rk4'],
                        help='Integrator for final plotting (default: rk4)')
    parser.add_argument('--fitness-timeout', type=float, default=None,
                        help='Timeout in seconds for each fitness evaluation')
    parser.add_argument('--timestamp', type=str, default=None,
                        help='Timestamp string (format: YYYYMMDD_HHMMSS)')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Number of parallel worker processes')
    parser.add_argument('--gp-max-nodes', type=int, default=None,
                        help='Override the node budget for candidate expressions '
                             '(composition-extension ablation).')
    parser.add_argument('--population-size', type=int, default=None,
                        help='Population size, overriding the preset. The published synthetic benchmarks use 50. The E4 kinetics benchmark (Table 11) uses 75: its Macaulay exponent is fixed at birth and not tunable, so extending the exponent library from {1,2} to {1,2,3} splits the same pool of Macaulay individuals three ways instead of two, dropping those born with the correct exponent from ~6 to ~4 out of a population of 50. Raising the population restores that count. It did not change the recovery rate in a test (q=2 and q=3 gave 4/5 and 4/5 at 50, 4/5 and 3/5 at 75).')
    parser.add_argument('--macaulay-k-bound', type=float, default=None,
                        help="Upper bound of the tuner box for the Macaulay "
                             "coefficient k (default 1.0). Raise it when the "
                             "ground-truth k is at or above the bound: at "
                             "Perzyna q=1 the truth is exactly 1.0, so the "
                             "optimum sits ON the boundary and k comes back "
                             "pinned rather than identified. The experimental "
                             "campaign already runs with 10.")
    parser.add_argument('--best-tracker', choices=('rescore', 'copy', 'latch'), default=None,
                        help="How the tracked best is re-evaluated each generation. 'rescore' "
                             "(default since 2026-10-10) scores it with the current parsimony, like the "
                             "population; 'copy' reproduces the runs of 2026-10-04..10, 'latch' the "
                             "published ones.")
    parser.add_argument('--macaulay-c-init-mode', choices=('measured', 'legacy'),
                        default=None,
                        help="Range for the Macaulay threshold init. 'measured' "
                             "(default) uses max|A_train|, which is exact and "
                             "free. 'legacy' uses the elastic upper bound "
                             "(E_inf+E1)*max|eps| of the published runs, which "
                             "is loose by however much the material flows and "
                             "left 62%% of q=3 candidates born above the largest "
                             "force in the data, where the objective is flat.")
    parser.add_argument('--macaulay-p-set', type=str, default=None, metavar='LIST',
                        help="Comma-separated integer exponents for the Macaulay primitive, e.g. '1,2,3'. Default is the published library, 1,2. The exponents are integers on purpose: the flow rule is <|A|-sigma_Y>^(p-1), so p names a classical model -- 1 rate-independent Coulomb plasticity, 2 Bingham, 3 Perzyna with overstress exponent 2 -- whereas a continuous exponent has no established interpretation for yield-type potentials and drifts to non-physical values in the tuner.")
    parser.add_argument('--exclude-primitive', action='append', default=None,
                        metavar='NAME',
                        help="Remove a primitive from the grammar library "
                             "(repeatable). Out-of-library benchmark (Table 12). "
                             "Valid names: abs_p, cosh_minus1, logcosh, "
                             "pseudo_huber, sinh2, exp_abs_variant, exp_A2_variant, "
                             "macaulay_softplus. An unknown name is an error.")
    parser.add_argument('--no-composition', action='store_true',
                        help='Restrict the grammar to positively scaled sums of '
                             'primitives, disabling compositions f(g(A)). '
                             'Composition-extension ablation.')
    parser.add_argument('--parsimony', type=float, default=None,
                        help='Parsimony coefficient per node, overriding the preset (synthetic presets: 0.01; '
                             'the experimental identification runs with 0).')
    parser.add_argument('--polish-final', action='store_true',
                        help='Final step of the method (gears/models/symbolic/polish.py): '
                             're-optimise the distinct structures among the best fraction of the '
                             'final population, with the search fitness as objective, and report the best.')
    parser.add_argument('--polish-fraction', type=float, default=None,
                        help='Fraction of the final population whose distinct structures are polished (default 0.1).')
    parser.add_argument('--polish-starts', type=int, default=None,
                        help='Starting points per structure (default 3).')
    parser.add_argument('--polish-wall', type=float, default=None,
                        help='Wall-clock limit per start, in seconds (default: the fitness timeout).')
    parser.add_argument('--polish-from', type=str, default=None, metavar='RESULTS_DIR',
                        help='Skip the search and apply the final step to the final population of the '
                             'same trial of a previous run (its results/montecarlo_* directory). '
                             'The dataset is regenerated from the same seed and checked against that run.')
    args = parser.parse_args()

    if args.timestamp:
        ts = args.timestamp
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    sigma_y = args.sigma_y
    preset = get_preset(args.preset) if args.preset else None
    if preset is not None and (args.gp_max_nodes is not None or args.no_composition
                            or args.exclude_primitive or args.macaulay_p_set
                            or args.population_size or args.macaulay_k_bound
                            or args.macaulay_c_init_mode):
        preset = dict(preset)  # don't mutate the cached PRESETS entry
        if args.gp_max_nodes is not None:
            preset['gp_max_nodes'] = int(args.gp_max_nodes)
            print(f">>> Override: gp_max_nodes = {args.gp_max_nodes}")
        if args.population_size:
            preset['population_size'] = int(args.population_size)
            print(f">>> Override: population_size = {args.population_size}")
        if args.macaulay_k_bound:
            preset['macaulay_k_bound'] = float(args.macaulay_k_bound)
            print(f">>> Override: macaulay_k_bound = {args.macaulay_k_bound}")
        if args.macaulay_c_init_mode:
            preset['macaulay_c_init_mode'] = args.macaulay_c_init_mode
            print(f">>> Override: macaulay_c_init_mode = {args.macaulay_c_init_mode}")
        if args.macaulay_p_set:
            _ps = tuple(float(x) for x in args.macaulay_p_set.split(','))
            preset['gp_macaulay_p_set'] = _ps
            print(f">>> Override: gp_macaulay_p_set = {_ps}")
        if args.exclude_primitive:
            preset['gp_exclude_primitives'] = tuple(args.exclude_primitive)
            print(f">>> Override: gp_exclude_primitives = "
                  f"{tuple(args.exclude_primitive)} (out-of-library ablation)")
        if args.no_composition:
            preset['gp_allow_composition'] = False
            print(">>> Override: gp_allow_composition = False "
                  "(restricted grammar: sums of primitives only)")
    if preset is not None and args.best_tracker:
        preset = dict(preset)
        preset['gp_best_tracker'] = args.best_tracker
        print(f">>> Override: gp_best_tracker = {args.best_tracker}")
    if preset is not None and args.parsimony is not None:
        preset = dict(preset)
        preset['parsimony_coefficient'] = float(args.parsimony)
        print(f">>> Override: parsimony_coefficient = {args.parsimony}")
    if preset is not None and (args.polish_final or args.polish_from):
        preset = dict(preset)
        preset['gp_polish_final'] = True
        if args.polish_from:
            preset['gp_polish_from'] = str(args.polish_from)
        for _k, _v in (('gp_polish_fraction', args.polish_fraction),
                       ('gp_polish_starts', args.polish_starts),
                       ('gp_polish_wall', args.polish_wall)):
            if _v is not None:
                preset[_k] = _v
        print(f">>> Override: gp_polish_final = True (fraction {preset.get('gp_polish_fraction', 0.1)}, "
              f"starts {preset.get('gp_polish_starts', 3)}, wall {preset.get('gp_polish_wall')})")
    if preset:
        print(f"\n>>> Using preset: {args.preset}")
        print(f"    population_size={preset.get('population_size')}, "
              f"generations={preset.get('generations')}, "
              f"max_depth={preset.get('gp_max_depth')}")

    if args.mode == 'base':
        results = run_base_mode(ts, preset=preset, force_hysteresis=args.hysteresis, sigma_y=sigma_y)
    else:
        samples, unique_amps, unique_freqs = _build_samples(sigma_y, E1, STRAIN_RATES)

        print(f"\n{'='*60}")
        print(f"BINGHAM E3 — σ_Y = {sigma_y}")
        print(f"  Amps: {[f'{a:.6f}' for a in unique_amps]}")
        print(f"  Rates: {STRAIN_RATES} → {len(samples)} samples")
        print(f"{'='*60}")

        # Default path is untouched: without --overstress-exponent this is the
        # published E3 configuration, byte for byte.
        if args.overstress_exponent is None:
            _kind = 'bingham'
            _params = {'eta': ETA, 'sigma_y': sigma_y, 'beta': BETA}
            _name = f'bingham_sy{sigma_y}'
        else:
            _q = float(args.overstress_exponent)
            _kind = 'perzyna'
            _params = {'eta': ETA, 'sigma_y': sigma_y, 'beta': BETA, 'q': _q}
            _name = f'perzyna_sy{sigma_y}_q{_q}'
            print(f"  ground truth: perzyna, q = {_q} (E4 benchmark)")

        results = run_advanced_mode(
            phi_kind=_kind,
            phi_params=_params,
            potential_name=_name,
            ts=ts,
            preset=preset,
            force_hysteresis=args.hysteresis,
            waveform='triangle',
            samples_list=samples,
            E_inf=E_INF,
            E1_values=[E1],
            meas_noise_values=[0.0],     # noise-free (paper T2)
            ou_sigma_values=[0.0],       # noise-free (paper T2)
            default_S=len(samples),
            freqs_list=unique_freqs,
            amps_list=unique_amps,
            num_trials=args.num_trials,
            base_seed=args.base_seed,
            training_integrator=args.training_integrator,
            data_integrator=args.data_integrator,
            plotting_integrator=args.plotting_integrator,
            fitness_timeout=args.fitness_timeout,
            num_workers=args.num_workers,
        )

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"bingham_benchmark_{args.mode}_{ts}.log"

    payload = {
        'timestamp': ts,
        'mode': args.mode,
        'sigma_y': sigma_y,
        'num_runs': len(results),
        'runs': results
    }

    with open(log_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark log to: {log_path}")


if __name__ == "__main__":
    main()
