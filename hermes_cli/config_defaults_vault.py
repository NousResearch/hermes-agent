"""Browser credential-vault defaults (``config_defaults.DEFAULT_CONFIG["vault"]``).

Pure-data leaf module like ``config_defaults_voice``: the comments are the user-facing docs of the
``vault:`` section in config.yaml.
"""

VAULT_DEFAULTS = {
    "key_storage": "file",  # NEW vault's key: file (0600 vault.key) | keychain (OS; file if none). See `hermes vault key`.
    "onepassword": {  # detected managers are login sources unless the user opts out (enabled: false)
        "enabled": True,        # `op` CLI: Login items with a website URL become fillable handles.
        "account": "",          # account shorthand for `op --account`; empty = default account.
        "binary_path": "",      # absolute path to op; empty = PATH.
        # Env var holding a service-account token (headless auth, no unlock prompt). Unset = prompt.
        "service_account_token_env": "OP_SERVICE_ACCOUNT_TOKEN",
    },
    "bitwarden": {
        "enabled": True,        # `bw` CLI (Password Manager, not Secrets Manager); run `bw login` once first.
        "binary_path": "",      # absolute path to bw; empty = PATH.
    },
    "dashlane": {
        "enabled": True,        # `dcli` CLI (Dashlane CLI); run `dcli sync` once first.
        "binary_path": "",      # absolute path to dcli; empty = PATH.
        # Env var holding non-interactive device keys (`dcli devices register`), like a 1Password
        # service account: skips the unlock prompt. Unset = ask for the master password.
        "service_device_keys_env": "DASHLANE_SERVICE_DEVICE_KEYS",
        # Exact origins a Dashlane payment card may be filled on, keyed by last-4 digits or card id:
        # {"0829": ["https://www.amazon.fr"]}. Dashlane links cards to no website; an unbound card
        # is listed but never filled.
        "card_origins": {},
    },
}
