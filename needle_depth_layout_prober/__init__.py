"""Needle Depth Layout Prober for stratified lost-in-the-middle context diagnostics."""
from .core import (
    CanaryNeedle,
    DepthBucketStats,
    LayoutProbeReport,
    ProbePlacement,
    ProberError,
    evaluate_probe_responses,
    generate_probe_suite,
)

__version__ = "0.1.0"
__all__ = [
    "CanaryNeedle",
    "DepthBucketStats",
    "LayoutProbeReport",
    "ProbePlacement",
    "ProberError",
    "evaluate_probe_responses",
    "generate_probe_suite",
]
