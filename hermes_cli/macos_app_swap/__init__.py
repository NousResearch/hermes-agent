"""Replacing an installed macOS ``Hermes.app`` with a rebuilt one.

``staging`` copies the new bundle beside the installed app, swaps it in and clears what a swap left.
"""

from hermes_cli.macos_app_swap.staging import discard_spent_staging, install_staged_bundle

__all__ = ["discard_spent_staging", "install_staged_bundle"]
