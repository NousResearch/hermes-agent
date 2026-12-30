"""Key-prefix patterns that end ``agent.redact._PREFIX_PATTERNS``: the entries that need more than one line there.

Like every entry of that list, each pattern opens on a literal prefix: the pre-screen gates are derived from it.
"""

# ``<prefix><opaque body>`` keys of services whose prefix is also a plausible start of a snake_case name
# (``bu_session_manager_for_remote_browsers``). The lookahead wants an upper-case letter or a digit near the
# start of the body, which such names do not have.
_OPAQUE_BODY = r"(?=[a-z_-]{0,40}[A-Z0-9])[A-Za-z0-9_-]{20,}"

SERVICE_KEY_PATTERNS = (
    r"AKIA[A-Z0-9]{16}",                # AWS Access Key ID
    # AWS temporary (STS) access key ID, what a role, an SSO session or an instance profile signs with. The ID
    # in front of a SigV4 scope (``<id>/<YYYYMMDD>/``, raw or percent-encoded) stays: that is how a pre-signed
    # link carries it, and such a link came back whole before this pattern existed.
    r"ASIA[A-Z0-9]{16}(?!(?:/|%2F|%2f)\d{8}(?:/|%2F|%2f))",
    # Supabase management token: ``sbp_`` + 40 hex, optionally with a short kind segment (``sbp_oauth_…``). Hex
    # only: a looser body also takes names such as ``sbp_internationalization_settings``.
    r"sbp_(?:[a-z0-9]{1,8}_)?[A-Fa-f0-9]{40,}",
    # Webhook signing secret (Stripe, Svix and other Standard Webhooks senders): random base64, which has a digit.
    # Placeholders (``whsec_YourWebhookSigningSecret_goes_here``) are words and ``_`` only.
    r"whsec_(?=[A-Za-z+/]*[0-9])[A-Za-z0-9+/]{24,}={0,2}",
    # Browser Use, Vercel AI Gateway, Vercel access token, Daytona.
    *(prefix + _OPAQUE_BODY for prefix in ("bu_", "vck_", "vcp_", "dtn_")),
)
