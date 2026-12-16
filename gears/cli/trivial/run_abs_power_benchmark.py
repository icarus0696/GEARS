"""
abs-power potential benchmark: φ*(A) = c*|A|^q / q.

Supports two modes:
  - BASE: Quick validation with fixed parameters (default)
  - ADVANCED: Robustness testing with parameter sweeps

Supports preset selection:
  --preset trivial|standard|composition|nested|exploration|refinement|fast|robust

Usage:
  python -m gears.cli.trivial.run_abs_power_benchmark
  python -m gears.cli.trivial.run_abs_power_benchmark --mode advanced
  python -m gears.cli.trivial.run_abs_power_benchmark --preset fast

NOTE ON CONSISTENCY:
Different GP parameters (presets) can lead to different expression forms even when
they are mathematically equivalent. This is normal because:
1. GP explores different regions of the solution space
2. Equivalent expressions (e.g., c*|A|^q vs |A|^q*c) may be found
3. Symbolic simplification can produce different representations

For consistent exploration:
- Use the same preset across all runs you want to compare
- Use the same random seed (default: 42)
- Check the expression_comparison.json file to see which expressions are equivalent
- Focus on the derivative (evolution law) rather than the exact form of φ*
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

from gears.cli.trivial.benchmark_base import run_single_config, run_advanced_mode
from gears.config.presets import get_preset, PRESETS


def run_base_mode(ts: str, preset: Optional[Dict[str, Any]] = None, dma: bool = False) -> List[Dict[str, Any]]:
    """
    BASE MODE: Quick validation with fixed parameters.
    """
    print("=" * 60)
    print("ABS-POWER BENCHMARK - BASE MODE")
    print("Quick validation with fixed parameters")
    if preset:
        print(f"Using preset configuration")
    print("=" * 60)

    c = 1.0
    q = 1.5
    result = run_single_config(
        phi_kind='abs_power',
        phi_params={'c': c, 'q': q},
        potential_name='abs_power',
        E_inf=1.0, E1=50.0,
        meas_noise=0.000, S=9,  # S is superseded by the provided amp/freq grids below
        ts=ts, run_id="base", seed=42,
        preset=preset,
        amps_list=np.linspace(0.01, 0.05, 3).tolist(),  # 3 ampiezze
        freqs_list=[1.0, 10.0, 20.0, 50.0],  # 0.1 Hz transizione vetrosa; 100 Hz rimosso
        dma=dma,
    )
    return [result]


def main():
    """
    Run abs-power potential benchmark: φ*(A) = c*|A|^q / q.
    """
    parser = argparse.ArgumentParser(description="abs-power potential benchmark")
    parser.add_argument('--mode', choices=['base', 'advanced'], default='base',
                        help='Benchmark mode: base (quick) or advanced (robustness sweep)')
    parser.add_argument('--preset', choices=list(PRESETS.keys()), default=None,
                        help='GP parameter preset (overrides default parameters)')
    parser.add_argument('--dma', action='store_true',
                        help='Use DMA post-processing (first-harmonic linearized data) before GP')
    parser.add_argument('--num-trials', type=int, default=1,
                        help='Number of Monte Carlo trials per configuration (default: 1)')
    parser.add_argument('--base-seed', type=int, default=42,
                        help='Base seed for random number generation (default: 42)')
    parser.add_argument('--training-integrator', type=str, default='euler', choices=['euler', 'rk4'],
                        help='Integrator for GP fitness/tuning (default: euler to avoid inverse crime)')
    parser.add_argument('--data-integrator', type=str, default='rk4', choices=['euler', 'rk4'],
                        help='Integrator for data generation (default: rk4 for accuracy)')
    parser.add_argument('--plotting-integrator', type=str, default='rk4', choices=['euler', 'rk4'],
                        help='Integrator for final plotting (default: rk4 for accuracy, use euler for speed)')
    parser.add_argument('--fitness-timeout', type=float, default=None,
                        help='Timeout in seconds for each fitness evaluation (None = no timeout, recommended: 120-180s for complex expressions)')
    parser.add_argument('--timestamp', type=str, default=None,
                        help='Timestamp string (format: YYYYMMDD_HHMMSS). If not provided, will be generated automatically.')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Number of parallel worker processes (default: min(16, CPU_count-1))')
    parser.add_argument('--phi-q', type=float, default=None,
                        help='Override power-law exponent q (default: 3.0 for advanced mode)')
    parser.add_argument('--phi-c', type=float, default=None,
                        help='Override power-law coefficient c (default: 2.0 for advanced mode)')
    parser.add_argument('--noise-free', action='store_true',
                        help='Run noise-free only (no noise sweep, single config per trial)')
    parser.add_argument('--gp-max-nodes', type=int, default=None,
                        help='Override the node budget for candidate expressions '
                             '(composition-extension ablation).')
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
    parser.add_argument('--best-tracker', choices=('rescore', 'copy', 'latch'), default=None,
                        help="How the tracked best is re-evaluated each generation. 'rescore' "
                             "(default since 2026-10-10) scores it with the current parsimony, like the "
                             "population; 'copy' reproduces the runs of 2026-10-04..10, 'latch' the "
                             "published ones.")
    parser.add_argument('--macaulay-c-init-mode', choices=('measured', 'legacy'), default=None,
                        help="Range for the Macaulay threshold init. 'measured' (default) uses max|A_train|; "
                             "'legacy' uses the elastic upper bound (E_inf+E1)*max|eps| of the published runs.")
    args = parser.parse_args()

    # Use provided timestamp or generate one
    if args.timestamp:
        ts = args.timestamp
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load preset if specified
    preset = get_preset(args.preset) if args.preset else None
    if preset is not None and (args.gp_max_nodes is not None or args.no_composition
                            or args.exclude_primitive):
        preset = dict(preset)  # don't mutate the cached PRESETS entry
        if args.gp_max_nodes is not None:
            preset['gp_max_nodes'] = int(args.gp_max_nodes)
            print(f">>> Override: gp_max_nodes = {args.gp_max_nodes}")
        if args.exclude_primitive:
            preset['gp_exclude_primitives'] = tuple(args.exclude_primitive)
            print(f">>> Override: gp_exclude_primitives = "
                  f"{tuple(args.exclude_primitive)} (out-of-library ablation)")
        if args.no_composition:
            preset['gp_allow_composition'] = False
            print(">>> Override: gp_allow_composition = False "
                  "(restricted grammar: sums of primitives only)")
    if preset is not None and args.macaulay_c_init_mode:
        preset = dict(preset)
        preset['macaulay_c_init_mode'] = args.macaulay_c_init_mode
        print(f">>> Override: macaulay_c_init_mode = {args.macaulay_c_init_mode}")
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
        results = run_base_mode(ts, preset=preset, dma=args.dma)
    else:
        c = args.phi_c if args.phi_c is not None else 2.0
        q = args.phi_q if args.phi_q is not None else 3.0
        potential_label = f'abs_power_q{q}' if args.phi_q is not None else 'abs_power'
        if args.noise_free:
            meas_noise_values = [0.0]
            ou_sigma_values = [0.0]
        else:
            meas_noise_values = [0.0, 0.005, 0.01]
            ou_sigma_values = [0.0, 0.002, 0.005]
        results = run_advanced_mode(
            phi_kind='abs_power',
            phi_params={'c': c, 'q': q},
            potential_name=potential_label,
            ts=ts,
            preset=preset,
            dma=args.dma,
            E_inf=1.0,
            E1_values=[30.0],
            meas_noise_values=meas_noise_values,
            ou_sigma_values=ou_sigma_values,
            default_S=10,
            # Include 0.1 Hz only for generic runs (no --phi-q); sweep calls pass --phi-q
            # and skip 0.1 Hz to avoid the glassy-transition regime at q<2.
            freqs_list=([0.1, 1.0, 10.0, 20.0, 50.0] if args.phi_q is None
                        else [1.0, 10.0, 20.0, 50.0]),
            # amps_list=[0.01],  # 1 ampiezza per test veloce
            amps_list=[0.01, 0.03, 0.05],  # lista ampiezze completa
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
    log_path = log_dir / f"abs_power_benchmark_{args.mode}_{ts}.log"

    payload = {
        'timestamp': ts,
        'mode': args.mode,
        'num_runs': len(results),
        'runs': results
    }

    with open(log_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved benchmark log to: {log_path}")


if __name__ == "__main__":
    main()
