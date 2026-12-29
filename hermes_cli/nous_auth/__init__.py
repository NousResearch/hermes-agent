"""Nous sign-in state kept in ``auth.json``.

- ``stored_url``: which stored inference URL may receive the bearer.
"""
from hermes_cli.nous_auth.stored_url import usable_inference_url

__all__ = ["usable_inference_url"]
