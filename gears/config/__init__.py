"""Configuration presets for GP-based symbolic regression."""

from .presets import (
    get_preset,
    get_preset_for_benchmark,
    list_presets,
    describe_preset,
    make_faster,
    make_more_exploratory,
    make_more_exploitative,
    PRESETS,
    BENCHMARK_TO_PRESET,
)

__all__ = [
    'get_preset',
    'get_preset_for_benchmark',
    'list_presets',
    'describe_preset',
    'make_faster',
    'make_more_exploratory',
    'make_more_exploitative',
    'PRESETS',
    'BENCHMARK_TO_PRESET',
]

