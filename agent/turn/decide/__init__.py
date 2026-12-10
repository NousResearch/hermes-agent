"""Pure turn-loop decisions: inputs are plain values, outputs are plain values.

Modules here import only the standard library and each other, and never touch files, the
network, the clock or an agent; ``scripts/boundary_lint.py --check`` fails the build otherwise.
The caller measures, acts and reports; these modules only decide.
"""
