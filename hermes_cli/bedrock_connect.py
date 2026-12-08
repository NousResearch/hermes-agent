"""Connect a GUI user to AWS Bedrock: check a sign-in, save it to the profile, drop stale clients.

One sign-in method is saved at a time. botocore prefers a bearer token over an IAM key pair and a
key pair over ``AWS_PROFILE``, so a leftover from an earlier method would silently sign every call.
Callers bind the owning profile scope; :func:`check_sign_in` does network I/O and needs no lock.
"""

from __future__ import annotations

import configparser
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

from agent import bedrock_adapter
from hermes_cli.config import (
    load_config, load_env, remove_env_value, require_env_writable, save_config, save_env_value,
)
from pm import ensure_import

logger = logging.getLogger(__name__)

SignInMethod = Literal["profile", "access_keys", "api_key"]

# Method -> the .env vars it owns, in botocore's precedence order (the first set method wins).
_METHOD_ENV_VARS: dict[SignInMethod, tuple[str, ...]] = {
    "api_key": ("AWS_BEARER_TOKEN_BEDROCK",),
    "access_keys": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"),
    "profile": ("AWS_PROFILE",),
}
_ALL_ENV_VARS = tuple(var for names in _METHOD_ENV_VARS.values() for var in names)

_REGION_RE = re.compile(r"^[a-z]{2,4}(-[a-z]+)+-\d{1,2}$")

# Error codes that mean AWS does not accept the credential itself.
_REJECTED_CODES = frozenset({
    "UnrecognizedClientException", "InvalidSignatureException", "InvalidClientTokenId",
    "ExpiredTokenException", "ExpiredToken", "SignatureDoesNotMatch",
})


@dataclass(frozen=True)
class SignIn:
    method: SignInMethod
    region: str
    profile: str = ""
    access_key_id: str = ""
    secret_access_key: str = ""
    session_token: str = ""
    api_key: str = ""

    def env_values(self) -> dict[str, str]:
        values = {
            "AWS_BEARER_TOKEN_BEDROCK": self.api_key,
            "AWS_ACCESS_KEY_ID": self.access_key_id,
            "AWS_SECRET_ACCESS_KEY": self.secret_access_key,
            "AWS_SESSION_TOKEN": self.session_token,
            "AWS_PROFILE": self.profile,
        }
        return {var: values[var] for var in _METHOD_ENV_VARS[self.method] if values[var]}


@dataclass(frozen=True)
class CheckResult:
    """``error`` blocks the save; ``warning`` is shown but the sign-in is kept."""

    error: str = ""
    warning: str = ""


def sign_in_problem(sign_in: SignIn) -> str:
    """Why *sign_in* is unusable before any network call, or ``""``."""
    if not _REGION_RE.match(sign_in.region):
        return f"'{sign_in.region}' is not an AWS region. Enter one such as us-east-1."
    required = {
        "profile": ((sign_in.profile, "Choose an AWS profile."),),
        "access_keys": ((sign_in.access_key_id, "Enter the access key ID."),
                        (sign_in.secret_access_key, "Enter the secret access key.")),
        "api_key": ((sign_in.api_key, "Enter the Bedrock API key."),),
    }[sign_in.method]
    return next((message for value, message in required if not value), "")


def _control_client(boto3: Any, sign_in: SignIn) -> Any:
    """A ``bedrock`` client signed by exactly the entered credential, never the ambient chain."""
    from botocore.config import Config

    if sign_in.method == "api_key":
        session, signature = bedrock_adapter.bearer_session(boto3, sign_in.api_key), "bearer"
    elif sign_in.method == "access_keys":
        session, signature = boto3.Session(
            botocore_session=bedrock_adapter.explicit_credential_session(),
            aws_access_key_id=sign_in.access_key_id, aws_secret_access_key=sign_in.secret_access_key,
            aws_session_token=sign_in.session_token or None), "v4"
    else:
        session, signature = boto3.Session(profile_name=sign_in.profile), "v4"
    config = Config(connect_timeout=5, read_timeout=15, retries={"total_max_attempts": 1},
                    signature_version=signature)
    return session.client("bedrock", region_name=sign_in.region, config=config)


def _client_error_result(sign_in: SignIn, exc: Any) -> CheckResult:
    error = exc.response.get("Error", {})
    code, message = str(error.get("Code", "")), str(error.get("Message", ""))
    if code in _REJECTED_CODES or "authentication failed" in message.lower():
        if sign_in.method == "api_key":
            # AWS gives one answer for a bad key and for a short-term key used outside its region.
            return CheckResult(error=(
                f"AWS rejected this API key. Check that you copied all of it, that it has not expired, and that "
                f"{sign_in.region} is the region it was created in (short-term keys work in one region only)."))
        expired = "expired" in f"{code} {message}".lower()
        return CheckResult(error=(
            "These AWS credentials have expired. Get a new set and try again." if expired
            else f"AWS rejected these credentials ({code}). Check that you copied them completely."))
    # An IAM policy may allow invoking models without allowing listing them.
    return CheckResult(warning=(
        f"Signed in, but AWS would not list models in {sign_in.region} ({code}). "
        "Showing the built-in model list."))


def check_sign_in(sign_in: SignIn) -> CheckResult:
    """Ask Bedrock to list models with the entered credential."""
    try:
        ensure_import("bedrock")
        import boto3
        from botocore.exceptions import BotoCoreError, ClientError, ConnectionError, HTTPClientError
    except Exception as exc:  # health: allow HX011 -- any install failure is reported to the user
        logger.warning("Bedrock SDK install failed", exc_info=True)
        return CheckResult(error=f"Could not install the AWS SDK: {exc}")
    try:
        _control_client(boto3, sign_in).list_foundation_models()
    except ClientError as exc:
        return _client_error_result(sign_in, exc)
    except (ConnectionError, HTTPClientError):
        return CheckResult(warning=(
            f"Saved without checking: could not reach AWS Bedrock in {sign_in.region}."))
    except BotoCoreError as exc:
        # Everything else botocore raises here is local: missing profile, expired SSO session, ...
        hint = (f" If it uses SSO, run: aws sso login --profile {sign_in.profile}"
                if sign_in.method == "profile" else "")
        return CheckResult(error=f"{exc}.{hint}")
    return CheckResult()


def _drop_cached_clients() -> None:
    """Make the next request sign with what was just saved, without a restart."""
    from hermes_cli.models import clear_provider_models_cache

    bedrock_adapter.reset_client_cache()
    bedrock_adapter.reset_discovery_cache()
    clear_provider_models_cache("bedrock")
    try:
        # The Claude route signs through the anthropic SDK, which memoizes its boto3 Session.
        from anthropic.lib.bedrock._auth import _get_session
    except ImportError:
        return
    _get_session.cache_clear()


def _set_region(region: str) -> None:
    config = load_config()
    section = config.get("bedrock")
    config["bedrock"] = {**(section if isinstance(section, dict) else {}), "region": region}
    model = config.get("model")
    if region and isinstance(model, dict) and model.get("provider") == "bedrock":
        # The context-window probe and mid-session model switches read the region from this URL.
        model["base_url"] = f"https://bedrock-runtime.{region}.amazonaws.com"
    save_config(config)


def save_sign_in(sign_in: SignIn) -> None:
    """Write *sign_in* to the current profile, replacing any other method's leftovers."""
    for var in _ALL_ENV_VARS:  # refuse before the first write, never half-way
        require_env_writable(var, "set")
    values = sign_in.env_values()
    for var in _ALL_ENV_VARS:
        if var in values:
            save_env_value(var, values[var])
        else:
            remove_env_value(var)
    _set_region(sign_in.region)
    _drop_cached_clients()


def disconnect() -> None:
    """Forget the saved sign-in and region. ``~/.aws`` is never touched."""
    for var in _ALL_ENV_VARS:
        require_env_writable(var, "remove")
    for var in _ALL_ENV_VARS:
        remove_env_value(var)
    _set_region("")
    _drop_cached_clients()


def install_claude_sdk() -> str:
    """Claude on Bedrock runs through the anthropic SDK; return a warning when it cannot install."""
    try:
        ensure_import("anthropic")
    except Exception as exc:  # health: allow HX011 -- non-Claude models still work without it
        logger.warning("anthropic SDK install failed", exc_info=True)
        return f"Claude models need one more component that could not be installed: {exc}"
    return ""


def discovered_models(region: str) -> list[str]:
    """Text models routable from *region*, recommended first; the curated list if listing fails."""
    from hermes_cli.model_setup_flows_bedrock import _bedrock_text_model_ids, bedrock_model_routable_from_region
    from hermes_cli.models import _PROVIDER_MODELS

    live = bedrock_adapter.discover_bedrock_models(region)
    if live:
        return _bedrock_text_model_ids(live, region)
    return [m for m in _PROVIDER_MODELS.get("bedrock", []) if bedrock_model_routable_from_region(m, region)]


def default_model(models: list[str]) -> str:
    """Keep the model already in use on Bedrock; else the first recommended one."""
    model = load_config().get("model")
    if isinstance(model, dict) and model.get("provider") == "bedrock" and model.get("default") in models:
        return str(model["default"])
    return models[0] if models else ""


def _shared_config_profiles() -> list[str]:
    """Profile names in ``~/.aws``, read without boto3 (not installed before the first connect)."""
    names: set[str] = set()
    for env_var, default, prefix in (
        ("AWS_CONFIG_FILE", "~/.aws/config", "profile "),
        ("AWS_SHARED_CREDENTIALS_FILE", "~/.aws/credentials", ""),
    ):
        parser = configparser.RawConfigParser()
        try:
            parser.read(Path(os.environ.get(env_var) or default).expanduser(), encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError, configparser.Error):
            logger.warning("Could not read the AWS file named by %s", env_var, exc_info=True)
            continue
        for section in parser.sections():
            if section == "default" or not prefix:
                names.add(section)
            elif section.startswith(prefix):
                names.add(section[len(prefix):].strip())
    return sorted(names, key=lambda name: (name != "default", name.lower()))


def status() -> dict[str, Any]:
    """What this profile has saved. Never returns a secret."""
    env = load_env()
    method: Optional[SignInMethod] = next(
        (name for name, names in _METHOD_ENV_VARS.items()
         if all(env.get(var) for var in names if var != "AWS_SESSION_TOKEN")), None)
    return {
        "method": method,
        "profile": env.get("AWS_PROFILE", ""),
        "region": bedrock_adapter.resolve_bedrock_runtime_region(),
        "profiles": _shared_config_profiles(),
    }
