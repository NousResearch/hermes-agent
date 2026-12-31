"""Typed-effect metamorphic scoring for prompt-injection pairs.

See README.md in this directory and arXiv:2612.40396.
"""
from evals.typed_effects.effects import Effect, extract_calls, map_calls
from evals.typed_effects.relations import Context, evaluate, score_pairs

__all__ = ["Context", "Effect", "evaluate", "extract_calls", "map_calls",
           "score_pairs"]
