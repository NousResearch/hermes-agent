"""``hermes webhook`` subcommand parser."""

from __future__ import annotations

from typing import Callable


def build_webhook_parser(subparsers, *, cmd_webhook: Callable) -> None:
    """Attach the ``webhook`` subcommand to ``subparsers``."""
    webhook_parser = subparsers.add_parser(
        "webhook", help="Manage dynamic webhook subscriptions",
        description="Create, list, and remove webhook subscriptions for event-driven agent activation",
    )
    webhook_subparsers = webhook_parser.add_subparsers(dest="webhook_action")

    wh_sub = webhook_subparsers.add_parser(
        "subscribe", aliases=["add"], help="Create a webhook subscription")
    wh_sub.add_argument("name", help="Route name (used in URL: /webhooks/<name>)")
    wh_sub.add_argument(
        "--prompt", default="", help="Prompt template with {dot.notation} payload refs")
    wh_sub.add_argument("--events", default="", help="Comma-separated event types to accept")
    wh_sub.add_argument("--description", default="", help="What this subscription does")
    wh_sub.add_argument("--skills", default="", help="Comma-separated skill names to load")
    wh_sub.add_argument(
        "--deliver", default="log",
        help="Delivery target name: log, telegram, discord, slack, etc. Pass the chat ID with --deliver-chat-id.")
    wh_sub.add_argument(
        "--deliver-chat-id", default="", help="Target chat ID for cross-platform delivery")
    wh_sub.add_argument("--secret", default="", help="HMAC secret (auto-generated if omitted)")
    wh_sub.add_argument(
        "--signature", choices=("generic", "github", "gitlab", "linear", "hmac-sha256"), default=None,
        help="Signature scheme this route accepts; every other header family is rejected. generic "
        "(default for new routes) = X-Webhook-Signature-V2 + X-Webhook-Timestamp or Standard Webhooks/Svix; "
        "github = X-Hub-Signature-256; gitlab = X-Gitlab-Token or a GitLab signing token; "
        "linear = Linear-Signature; hmac-sha256 = custom body HMAC-SHA256 header pinned with "
        "--signature-header. Kept on update when omitted.")
    wh_sub.add_argument(
        "--signature-header", dest="signature_header", default=None, metavar="HEADER",
        help="With --signature hmac-sha256: exact HTTP header carrying the HMAC-SHA256 signature "
        "(e.g. Plain-Request-Signature, X-Shopify-Hmac-Sha256, Sentry-Hook-Signature).")
    wh_sub.add_argument(
        "--signature-encoding", dest="signature_encoding", choices=("hex", "base64"), default=None,
        help="With --signature hmac-sha256: signature digest encoding (default: hex).")
    wh_sub.add_argument(
        "--signature-prefix", dest="signature_prefix", default=None, metavar="PREFIX",
        help="With --signature hmac-sha256: required literal prefix before the digest (e.g. 'sha256=').")
    wh_sub.add_argument(
        "--signature-key", dest="signature_key", default=None, metavar="LABEL",
        help="With --signature hmac-sha256: the header is a 'label=value,label=value' list and this label "
        "carries the digest (Buildkite: signature; Stripe: v1).")
    wh_sub.add_argument(
        "--signature-timestamp-key", dest="signature_timestamp_key", default=None, metavar="LABEL",
        help="With --signature-key: label of the timestamp signed as '<timestamp>.<body>'; deliveries more "
        "than 5 minutes off are refused (Buildkite: timestamp; Stripe: t).")
    wh_sub.add_argument(
        "--signature-payload", dest="signature_payload", default=None, metavar="TEMPLATE",
        help="With --signature-timestamp-key: what the provider signs, when it is not '{timestamp}.{body}' "
        "(Rootly: '{timestamp}{body}').")
    wh_sub.add_argument(
        "--event-type-header", dest="event_type_header", default=None, metavar="HEADER",
        help="Optional HTTP header carrying the event type for --events matching (e.g. X-Shopify-Topic).")
    wh_sub.add_argument(
        "--event-type-path", dest="event_type_path", default=None, metavar="PATH",
        help="Optional dot-notation JSON path carrying the event type (e.g. eventType, event.type).")
    wh_sub.add_argument(
        "--route-profile", dest="route_profile", default=None, metavar="PROFILE",
        help="Bind the route to a multiplexed profile: only POSTs to /p/PROFILE/webhooks/<name> "
        "are accepted and the agent runs as that profile (default: default; kept on update). "
        "Changing an existing route's profile rotates its HMAC secret unless a different --secret is supplied. "
        "Distinct from the global -p/--profile, which picks the gateway whose subscriptions "
        "file is written.")
    wh_sub.add_argument(
        "--deliver-only", action="store_true",
        help="Skip the agent — deliver the rendered prompt directly as the "
        "message. Zero LLM cost. Requires --deliver to be a real target "
        "(not 'log').")
    wh_sub.add_argument(
        "--mirror-to-session", action="store_true",
        help="Also write each delivered message into the target chat's session, so replying to it "
        "in that chat has context. Only for sources whose content you trust in your conversation.")
    wh_sub.add_argument(
        "--script", default="",
        help="Filter/transform script under ~/.hermes/scripts/. The route "
        "payload is passed as JSON on stdin; empty stdout, [SILENT], or a "
        "nonzero exit code ignores the webhook.")
    wh_sub.add_argument(
        "--cron-job", default="",
        help="Fire an existing cron job (by ID or name) when this route receives an event, instead of "
        "starting a fresh agent run. The rendered --prompt template is passed to the job as transient "
        "per-run context; the job's own prompt, skills, and delivery settings apply. Mutually exclusive "
        "with --deliver-only.")
    wh_sub.add_argument(
        "--batch-window", dest="batch_window", type=float, default=None, metavar="SECONDS",
        help="With --cron-job: queue distinct events and fire the job ONCE for all of them after SECONDS "
        "without a new event (default off: every event fires the job).")
    wh_sub.add_argument(
        "--batch-max", dest="batch_max", type=int, default=None, metavar="EVENTS",
        help="With --cron-job: start the queued run as soon as EVENTS events are waiting (default 20).")

    webhook_subparsers.add_parser("list", aliases=["ls"], help="List all dynamic subscriptions")

    wh_rm = webhook_subparsers.add_parser("remove", aliases=["rm"], help="Remove a subscription")
    wh_rm.add_argument("name", help="Subscription name to remove")

    wh_test = webhook_subparsers.add_parser("test", help="Send a test POST to a webhook route")
    wh_test.add_argument("name", help="Subscription name to test")
    wh_test.add_argument(
        "--payload", default="", help="JSON payload to send (default: test payload)")

    for action, text in (("pending", "Show events queued for a batched cron route"),
                         ("flush", "Run a batched cron route's queued events now")):
        webhook_subparsers.add_parser(action, help=text).add_argument("name", help="Subscription name")

    webhook_parser.set_defaults(func=cmd_webhook)
