"""What the gateway writes into ``gateway_state.json``. ``error_text``: failure text with its secrets masked."""

from gateway.runtime_status.error_text import masked_error_text

__all__ = ["masked_error_text"]
