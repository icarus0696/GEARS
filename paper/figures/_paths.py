"""Paths shared by the figure scripts of paper/figures."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]       # repository root
FIG = ROOT / "paper" / "figures"
DATA = FIG / "data"                              # exported data the figures are drawn from
PDF = FIG / "pdf"                                # the figures
RESULTS = ROOT / "paper" / "results"             # published outputs
EXPERIMENTAL = ROOT / "data" / "experimental_sin"

# Folders of regenerated datasets (--dataset-dir), searched when the dataset a
# published run wrote (data/benchmarks/..., not part of the repository) is absent.
DATASET_DIRS = []


def dataset(path_str) -> Path:
    """The dataset of a run: the file at the path the run stored, relative to the
    repository root, if present; else the same cell, trial and kind (.npz or
    _dma.npz) in a DATASET_DIRS folder, i.e. a data/benchmarks/benchmark_* folder
    written by the scripts of experiments/, which regenerate the same data.
    Files are matched on the name up to the trial number (benchmark, moduli,
    noise cell, trial), which excludes the timestamp."""
    p = Path(path_str)
    p = p if p.is_absolute() else ROOT / p
    if p.exists() or not DATASET_DIRS:
        return p
    key = re.match(r"(.*_trial\d+)_", p.name).group(1)
    dma = p.name.endswith("_dma.npz")
    for d in DATASET_DIRS:
        hits = [f for f in Path(d).glob(f"*/{key}_*.npz") if f.name.endswith("_dma.npz") == dma]
        if len(hits) == 1:
            return hits[0]
    raise SystemExit(f"dataset {p.name} found neither at {p} nor in {', '.join(map(str, DATASET_DIRS))}")
