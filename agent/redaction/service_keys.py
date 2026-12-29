"""Key-prefix patterns that end ``agent.redact._PREFIX_PATTERNS``: the entries that need more than one line there.

Like every entry of that list, each pattern opens on a literal prefix: the pre-screen gates are derived from it.
"""

# ``<prefix><opaque body>`` keys of services whose prefix is also a plausible start of a snake_case name
# (``bu_session_manager_for_remote_browsers``). The lookahead wants an upper-case letter or a digit near the
# start of the body, which such names do not have.
_OPAQUE_BODY = r"(?=[a-z_-]{0,40}[A-Z0-9])[A-Za-z0-9_-]{20,}"

SERVICE_KEY_PATTERNS = (
    r"AKIA[A-Z0-9]{16}",                # AWS Access Key ID
    # Browser Use, Vercel AI Gateway, Vercel access token, Daytona.
    *(prefix + _OPAQUE_BODY for prefix in ("bu_", "vck_", "vcp_", "dtn_")),
)
