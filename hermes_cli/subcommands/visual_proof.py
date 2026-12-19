"""``hermes visual-proof`` subcommand parser."""

from __future__ import annotations


def build_visual_proof_parser(subparsers) -> None:
    """Attach the ``visual-proof`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "visual-proof", help="Bind visual comparison reports to the checkout Review shows",
        description="Attach a visual comparison report.json (Visual Oracle, Visual Gate, ...) to the "
            "current commit and uncommitted tree, then list it beside Review. A later code change "
            "marks the proof stale.")
    from hermes_cli.visual_proof import register_cli

    register_cli(parser)
