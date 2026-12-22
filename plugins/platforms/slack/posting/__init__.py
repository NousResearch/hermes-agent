"""Slack posting: final handles captioned uploads; options normalizes Web API settings and responses."""

from .final import upload_final
from .options import response_payload, unfurl_kwargs

__all__ = ["response_payload", "unfurl_kwargs", "upload_final"]
