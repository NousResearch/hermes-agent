"""``hermes secrets`` subcommand parser.

The Bitwarden and 1Password handlers live in ``hermes_cli.secrets_cli`` and
``hermes_cli.onepassword_secrets_cli``, bound by name and imported on first call: building this
parser (every whole-tree parse) loads neither those CLIs, ``rich``, nor a secret-source backend
(``cryptography``, whose native extension on Windows maps into the updater process and defers its
self-lock preflight; see #86781).
"""

from __future__ import annotations

from hermes_cli._parser import lazy_handler
from hermes_cli._secrets_common import OP_DEFAULT_TOKEN_ENV, arg, flag, register_subcommands


def _bitwarden(name: str):
    return lazy_handler("hermes_cli.secrets_cli", name)


def _onepassword(name: str):
    return lazy_handler("hermes_cli.onepassword_secrets_cli", name)


def _register_bitwarden(parent_parser) -> None:
    """Attach the ``bitwarden`` subcommand tree to a parent parser."""
    register_subcommands(parent_parser, "secrets_bw_command", (
        ("setup", "Interactive wizard: install bws, store access token, pick project", _bitwarden("cmd_setup"), (
            arg("--project-id", "Pre-select a project UUID instead of prompting"),
            arg("--access-token", "Provide the access token non-interactively (will be stored in .env)"),
            arg("--server-url", (
                "Bitwarden region / self-hosted endpoint. Examples: "
                "https://vault.bitwarden.com (US, default), "
                "https://vault.bitwarden.eu (EU), or your self-hosted URL. "
                "Skips the interactive region prompt."
            )),
        )),
        ("status", "Show config + binary + token validation status", _bitwarden("cmd_status"), ()),
        ("token", "Rotate the access token: validate a new one and store it in .env", _bitwarden("cmd_token"), (
            arg("--access-token", "Provide the new token non-interactively (default: masked prompt)"),
            flag("--no-verify", "Store without probing Bitwarden first (not recommended)"),
        )),
        ("sync", "Fetch secrets now and report what changed", _bitwarden("cmd_sync"), (
            flag("--apply", "Actually export the secrets into the current shell's env (default: dry-run)"),
        )),
        ("disable", "Turn off the Bitwarden integration", _bitwarden("cmd_disable"), ()),
        ("install", "Install the PM-pinned bws binary", _bitwarden("cmd_install"), (
            flag("--force", "Verify and repair the managed copy"),
        )),
    ))


def _register_onepassword(parent_parser) -> None:
    """Attach the ``onepassword`` subcommand tree to a parent parser."""
    register_subcommands(parent_parser, "secrets_op_command", (
        ("setup", "Verify the op CLI, set account / token env var, and enable", _onepassword("cmd_setup"), (
            arg("--account", "1Password account shorthand or sign-in address (op --account)"),
            arg("--token-env", f"Env var holding a service-account token (default {OP_DEFAULT_TOKEN_ENV})"),
            arg("--token", "Service-account token to store in .env non-interactively"),
            arg("--binary-path", "Absolute path to the op binary (skips PATH lookup)"),
        )),
        ("status", "Show config + op binary + references", _onepassword("cmd_status"), ()),
        ("token", "Rotate the service-account token: validate and store it in .env", _onepassword("cmd_token"), (
            arg("--token", "Provide the new token non-interactively (default: masked prompt)"),
            flag("--no-verify", "Store without probing 1Password first (not recommended)"),
        )),
        ("set", "Map an env var to an op:// reference", _onepassword("cmd_set"), (
            arg("env_var", "Environment variable name, e.g. OPENAI_API_KEY"),
            arg("reference", "1Password reference, e.g. op://Private/OpenAI/api key"),
        )),
        ("remove", "Remove an env-var → reference mapping", _onepassword("cmd_remove"), (
            arg("env_var", "Environment variable name to unmap"),
        )),
        ("sync", "Resolve references now and report what changed", _onepassword("cmd_sync"), (
            flag("--apply", "Actually export resolved values into the current shell (default: dry-run)"),
        )),
        ("disable", "Turn off the 1Password integration", _onepassword("cmd_disable"), ()),
    ))


def build_secrets_parser(subparsers) -> None:
    """Attach the ``secrets`` subcommand to ``subparsers``."""
    secrets_parser = subparsers.add_parser(
        "secrets", help="Manage external secret sources (Bitwarden, 1Password)",
        description="Pull API keys from an external secret manager at process startup "
            "instead of storing them in ~/.hermes/.env.  Supports Bitwarden "
            "Secrets Manager and 1Password.  See: "
            "https://hermes-agent.nousresearch.com/docs/user-guide/secrets/")
    secrets_subparsers = secrets_parser.add_subparsers(dest="secrets_command")

    secrets_bw = secrets_subparsers.add_parser(
        "bitwarden", aliases=["bw"], help="Bitwarden Secrets Manager integration")

    secrets_op = secrets_subparsers.add_parser(
        "onepassword", aliases=["op", "1password"], help="1Password (op:// references) integration")

    _register_bitwarden(secrets_bw)
    _register_onepassword(secrets_op)

    def _dispatch_secrets(args):
        sub = getattr(args, "secrets_command", None)
        if sub is None:
            secrets_parser.print_help()
            return 0
        return args.func(args)

    secrets_parser.set_defaults(func=_dispatch_secrets)
