"""CodeQL detection canaries for hermes/py/credential-in-storage. Never imported.

``EXPECT ALERT`` functions must be flagged; ``EXPECT CLEAN`` functions must not.
"""
import json
from pathlib import Path

from fastapi import Response

from agent.redact import mask_secret


def plain_key_to_file(api_key: str, target: str):
    """EXPECT ALERT: the key itself is written."""
    Path(target).write_text(api_key, encoding="utf-8")


def key_in_json_file(api_key: str, target: str):
    """EXPECT ALERT: the key is serialised inside a mapping."""
    Path(target).write_text(json.dumps({"provider": "example", "api_key": api_key}), encoding="utf-8")


def key_in_env_line(password: str, path: Path):
    """EXPECT ALERT: the password is formatted into a line."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"DB_PASSWORD={password}\n")


def masked_key_to_file(api_key: str, target: str):
    """EXPECT CLEAN: only the masked form is written."""
    Path(target).write_text(mask_secret(api_key), encoding="utf-8")


def model_name_to_file(api_key: str, target: str):
    """EXPECT CLEAN: the mapping holds a key, but only the model name is written."""
    settings = {"api_key": api_key, "model": "some-model"}
    Path(target).write_text(settings["model"], encoding="utf-8")


def env_var_name_to_file(api_key_env: str, target: str):
    """EXPECT CLEAN: the name of the variable, not its value."""
    Path(target).write_text(json.dumps({"api_key_env": api_key_env}), encoding="utf-8")


def _write_secret_to(path: Path, api_key: str):
    """EXPECT ALERT: reached with a real Path from the caller below."""
    path.write_text(api_key, encoding="utf-8")


def _caller(target: str, api_key: str):
    _write_secret_to(Path(target), api_key)


def password_in_cookie(password: str):
    """EXPECT ALERT: a password must not be kept in a cookie."""
    response = Response()
    response.set_cookie("remembered", password)
    return response


def session_token_in_cookie(session_token: str):
    """EXPECT CLEAN: a session token in a cookie is how sessions work."""
    response = Response()
    response.set_cookie("session", session_token)
    return response
