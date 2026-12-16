"""The experimental histories of Section 5, built from data/experimental_sin.

Same selection and processing as the paper's runs, i.e. as
gears.cli.trivial.run_experimental_sin_benchmark with --variant all_amp,
--max-freq-hz 1.0 and --fitness-mode hysteresis_history: the 20 tests with
f <= 1 Hz, each as its entire measured history (rollout from z(0) = 0).

The published runs read the same arrays from a .npz file written at the start
of each run; those files are not part of this repository. Rebuilding them from
the raw files gives the same data bit for bit: checked against the .npz files
of every published experimental run (the Zener fit, F, R-20, its rerun of
trial 8 and the frozen moduli: 52 files).
"""
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experimental_sin"


@lru_cache(maxsize=None)
def histories(E_inf: float = 1.2, E1: float = 2.0):
    """List of (time, strain, stress) arrays, one per test."""
    from gears.cli.trivial.run_experimental_sin_benchmark import _discover_and_filter
    from gears.data.experimental_sin_loader import build_sin_dataset
    rows = _discover_and_filter(DATA, "all_amp", 1.0)
    d = build_sin_dataset(txt_paths=[p for p, _, _ in rows], ppc=128, cycles=1,
                          E_inf=E_inf, E1=E1, full_history_n_cycles=1)
    return list(zip(d["time_list"], d["strain_list"], d["stress_meas_list"]))
