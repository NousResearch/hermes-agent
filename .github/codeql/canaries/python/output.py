"""CodeQL detection canaries for hermes/py/credential-in-output. Never imported.

``EXPECT ALERT`` functions must be flagged; ``EXPECT CLEAN`` functions must not.
"""
import logging

from agent.redact import mask_secret

logger = logging.getLogger(__name__)


class _Client:
    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model


def partial_key_print(api_key: str):
    """EXPECT ALERT: a slice of the key is still the key."""
    print(f"Current key: {api_key[:8]}...")


def token_in_log(access_token: str):
    """EXPECT ALERT: the token itself is a log argument."""
    logger.info("refreshed token %s", access_token)


def concatenated_password(password: str):
    """EXPECT ALERT: string concatenation carries the value."""
    print("password is " + password)


def masked_key_print(api_key: str):
    """EXPECT CLEAN: output of the masking helper."""
    print(f"Current key: {mask_secret(api_key)}")


def sibling_field(api_key: str):
    """EXPECT CLEAN: the object holds a key, but only its model name is logged."""
    client = _Client(api_key, "some-model")
    logger.info("using model %s", client.model)
    print(f"model: {client.model}")


def key_length(api_key: str):
    """EXPECT CLEAN: a length is not the value."""
    print(f"key length: {len(api_key)}")


def dict_lookup(cfg: dict):
    """EXPECT ALERT: a credential read from a mapping by key."""
    print("configured with", cfg["api_key"])


def env_var_name(api_key_env: str):
    """EXPECT CLEAN: the name of the variable, not its value."""
    print(f"reading the key from ${api_key_env}")


def token_budget(max_tokens: int, input_tokens: int):
    """EXPECT CLEAN: token counts are not credentials."""
    logger.info("budget %s, used %s", max_tokens, input_tokens)


def _mask_value(value: str) -> str:
    return value[:20]


def unlisted_masking_helper(api_key: str):
    """EXPECT ALERT: a helper that merely sounds like masking is not trusted."""
    print(f"Current key: {_mask_value(api_key)}")
