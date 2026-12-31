"""hermes webhook — manage dynamic webhook subscriptions from the CLI."""

import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import shlex
import threading
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from hermes_constants import display_hermes_home
from utils import atomic_json_write
from hermes_cli.config import cfg_get


_SUBSCRIPTIONS_FILENAME = "webhook_subscriptions.json"
_SUBSCRIPTIONS_FILE_MODE = 0o600
_SUBSCRIPTIONS_LOCK_FILENAME = ".webhook_subscriptions.lock"
_SUBSCRIPTIONS_THREAD_LOCK = threading.Lock()
_MISSING_SUBSCRIPTION = object()


class SubscriptionMutationConflict(RuntimeError):
    """The route changed after a caller took the snapshot it intended to replace."""


def _subscriptions_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / _SUBSCRIPTIONS_FILENAME


def _subscriptions_lock_path() -> Path:
    return _subscriptions_path().with_name(_SUBSCRIPTIONS_LOCK_FILENAME)


@contextmanager
def _subscriptions_lock():
    """Serialize subscription snapshots and mutations across threads and processes."""
    from hermes_cli.active_sessions import _FileLock

    with _SUBSCRIPTIONS_THREAD_LOCK:
        with _FileLock(_subscriptions_lock_path()):
            yield


def _load_subscriptions_unlocked() -> dict[str, dict]:
    """Read one complete store snapshot; unreadable or malformed files read as empty."""
    try:
        raw = _subscriptions_path().read_bytes()
    except OSError:
        return {}
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _load_subscriptions() -> dict[str, dict]:
    """Lock-free read: writers publish by atomic rename, so a reader always sees one whole
    snapshot, and read-only homes (no lock file can be created) keep working."""
    return _load_subscriptions_unlocked()


def _save_subscriptions_unlocked(subs: dict[str, dict]) -> None:
    # The file holds per-route HMAC secrets: atomic_json_write fchmods the temp file 0o600 BEFORE the
    # rename (no umask window) and re-asserts the mode on the destination afterwards.
    atomic_json_write(_subscriptions_path(), subs, mode=_SUBSCRIPTIONS_FILE_MODE)


def _mutate_subscriptions(mutate: Callable[[dict[str, dict]], Any]) -> Any:
    """Lock, re-read, mutate and atomically publish one complete store snapshot."""
    with _subscriptions_lock():
        subscriptions = _load_subscriptions_unlocked()
        result = mutate(subscriptions)
        _save_subscriptions_unlocked(subscriptions)
        return result


def _replace_subscription(name: str, route: dict, expected: object) -> dict:
    """CAS one route so a stale update cannot recreate a removed or disabled record.

    A general update is not an enable operation: an explicit ``enabled: False`` on the
    replaced record survives (only the dashboard's dedicated enabled endpoint lifts it).
    Returns the route as published.
    """
    def replace(subscriptions: dict[str, dict]) -> dict:
        current = subscriptions.get(name, _MISSING_SUBSCRIPTION)
        expected_missing = expected is _MISSING_SUBSCRIPTION
        if (current is _MISSING_SUBSCRIPTION) != expected_missing or (
            not expected_missing and current != expected
        ):
            raise SubscriptionMutationConflict(
                f"Webhook subscription '{name}' changed concurrently; retry the operation."
            )
        published = route
        if isinstance(current, dict) and current.get("enabled") is False:
            published = {**route, "enabled": False}
        subscriptions[name] = published
        return published

    return _mutate_subscriptions(replace)


def _get_webhook_config() -> dict:
    """Load webhook platform config. Returns {} if not configured."""
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
        return cfg_get(cfg, "platforms", "webhook", default={})
    except Exception:
        return {}


def _is_webhook_enabled() -> bool:
    return bool(_get_webhook_config().get("enabled"))


def _get_webhook_base_url() -> str:
    wh = _get_webhook_config().get("extra", {})
    host = wh.get("host")
    display_host = "localhost" if not host or host in {"0.0.0.0", "::"} else host
    if ":" in display_host and not display_host.startswith("["):
        display_host = f"[{display_host}]"
    return f"http://{display_host}:{wh.get('port', 8644)}"


def _route_url(name: str, route: dict) -> str:
    profile = route.get("profile", "default")
    prefix = f"/p/{profile}" if profile != "default" else ""
    return f"{_get_webhook_base_url()}{prefix}/webhooks/{name}"


def _setup_hint() -> str:
    _dhh = display_hermes_home()
    return f"""
  Webhook platform is not enabled. To set it up:

  1. Run the gateway setup wizard:
     hermes gateway setup

  2. Or manually add to {_dhh}/config.yaml:
     platforms:
       webhook:
         enabled: true
         extra:
           port: 8644
           secret: "your-global-hmac-secret"

  3. Or set environment variables in {_dhh}/.env:
     WEBHOOK_ENABLED=true
     WEBHOOK_PORT=8644
     WEBHOOK_SECRET=your-global-secret

  Then start the gateway: hermes gateway run
"""


def webhook_command(args):
    """Entry point for 'hermes webhook' subcommand."""
    sub = getattr(args, "webhook_action", None)
    if not sub:
        print("Usage: hermes webhook {subscribe|list|remove|test|pending|flush}")
        print("Run 'hermes webhook --help' for details.")
        return
    if not _is_webhook_enabled():
        print(_setup_hint())
        return 1
    handler = _ACTIONS.get(sub)
    if handler is not None:
        # A refusal returns 1 so scripts can tell no route was written (#139332).
        return handler(args)


def _route_signature(args, existing: dict, is_update: bool) -> dict:
    """The ``signature`` key (and custom ``hmac-sha256`` parameters) for the saved route. New routes are
    pinned to timestamp-bound generic signatures; an update keeps the route's pin (or its absence), so
    re-running subscribe never breaks a provider route created before pins existed. An invalid stored pin
    (false, "") is kept too: the gateway refuses that route, whereas dropping it would republish it
    unpinned and accept body-only GitHub/Linear MACs again."""
    requested = getattr(args, "signature", None)
    if requested is not None:
        sig_block: dict[str, Any] = {"signature": requested}
    elif not is_update:
        sig_block = {"signature": "generic"}
    else:
        sig_block = {"signature": existing["signature"]} if "signature" in existing else {}

    if sig_block.get("signature") == "hmac-sha256":
        sig_header = getattr(args, "signature_header", None)
        if sig_header is None:
            sig_header = existing.get("signature_header")
        if isinstance(sig_header, str) and sig_header.strip():
            sig_block["signature_header"] = sig_header.strip()
        sig_encoding = getattr(args, "signature_encoding", None)
        if sig_encoding is None:
            sig_encoding = existing.get("signature_encoding", "hex")
        if sig_encoding:
            sig_block["signature_encoding"] = sig_encoding
        sig_prefix = getattr(args, "signature_prefix", None)
        if sig_prefix is None:
            sig_prefix = existing.get("signature_prefix", "")
        if isinstance(sig_prefix, str) and sig_prefix:
            sig_block["signature_prefix"] = sig_prefix
        sig_block.update(_kept_text_options(
            args, existing, ("signature_key", "signature_timestamp_key", "signature_payload")))
    return sig_block


def _kept_text_options(requested, existing: dict, keys: tuple[str, ...]) -> dict[str, str]:
    """Optional text fields of a route: the requested value, else the stored one; an empty one clears it."""
    out: dict[str, str] = {}
    for key in keys:
        val = getattr(requested, key, None)
        if val is None:
            val = existing.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = val.strip()
    return out


def _is_known_delivery_target(target: object) -> bool:
    """Whether the gateway can dispatch ``target``; plugin platforms register only after discovery."""
    from gateway.webhook_targets import is_dispatchable_target

    if not isinstance(target, str) or is_dispatchable_target(target):
        return isinstance(target, str)
    from hermes_cli.plugins import discover_plugins

    discover_plugins()
    return is_dispatchable_target(target)


_REPAIR_FLAGS = (("prompt", "--prompt"), ("description", "--description"), ("script", "--script"),
                 ("cron_job", "--cron-job"))


def _repair_command(name: str, route: dict) -> str:
    """A ``subscribe`` line that fixes the target AND resupplies the route's other saved options: subscribe
    replaces the whole route (secret, signature and profile are kept on update by themselves)."""
    parts = ["hermes", "webhook", "subscribe", name, "--deliver", "telegram", "--deliver-chat-id", "<CHAT_ID>"]
    for key, flag in _REPAIR_FLAGS:
        if isinstance(route.get(key), str) and route[key]:
            parts += [flag, shlex.quote(route[key])]
    for key, flag in (("events", "--events"), ("skills", "--skills")):
        if isinstance(route.get(key), list) and route[key]:
            parts += [flag, shlex.quote(",".join(map(str, route[key])))]
    parts += [flag for key, flag in (("deliver_only", "--deliver-only"), ("mirror_to_session", "--mirror-to-session"))
              if route.get(key) is True]
    return " ".join(parts)


def _subscribe_input_error(name: str, deliver: str, args=None) -> str | None:
    if args is not None and (batch_error := _route_batch(args)[1]):
        return batch_error
    if not re.match(r'^[a-z0-9][a-z0-9_-]*$', name):
        return f"Error: Invalid name '{name}'. Use lowercase alphanumeric with hyphens/underscores."
    if not _is_known_delivery_target(deliver):
        return (f"Error: Unknown delivery target '{deliver}'. Use a platform name such as 'telegram'; "
                "pass its chat ID separately with --deliver-chat-id.")
    return None


_CUSTOM_SIGNATURE_OPTIONS = ("signature_header", "signature_encoding", "signature_prefix", "signature_key",
                             "signature_timestamp_key", "signature_payload")


def _route_subscribe_config_error(name: str, route: dict, requested) -> Optional[str]:
    """``requested``: the CLI args or API body the route was built from."""
    from gateway.platforms.webhook import _custom_hmac_config_error, _event_type_config_error  # health: allow PLC0415 -- avoid importing gateway at CLI module load
    if route.get("signature") == "hmac-sha256":
        if custom_err := _custom_hmac_config_error(name, route):
            return custom_err
    elif unused := [key for key in _CUSTOM_SIGNATURE_OPTIONS if getattr(requested, key, None)]:
        # Saving without them would report success for a route that refuses every delivery.
        return (f"{', '.join(unused)} only work with signature 'hmac-sha256', but this route uses "
                f"{route.get('signature') or 'no pin'!r}. Set the signature to 'hmac-sha256' as well.")
    return _event_type_config_error(name, route)


def _resolve_subscribe_profile(args, existing: dict) -> tuple[Optional[str], Optional[str]]:
    profile_arg = getattr(args, "route_profile", None)
    if profile_arg is None:
        return existing.get("profile", "default"), None
    from hermes_cli.profiles import normalize_profile_name, profile_exists, validate_profile_name  # health: allow PLC0415 -- lazy profile check
    try:
        profile = normalize_profile_name(profile_arg)
        validate_profile_name(profile)
    except ValueError as exc:
        return None, f"Error: {exc}"
    if not profile_exists(profile):
        return None, f"Error: Profile '{profile}' does not exist."
    return profile, None


def _cmd_subscribe(args):
    name = args.name.strip().lower().replace(" ", "-")
    if error := _subscribe_input_error(name, args.deliver or "log", args):
        print(error)
        return 1

    subs = _load_subscriptions()
    expected = subs.get(name, _MISSING_SUBSCRIPTION)
    is_update = expected is not _MISSING_SUBSCRIPTION
    existing = expected if isinstance(expected, dict) else {}
    profile, profile_err = _resolve_subscribe_profile(args, existing)
    if profile_err or profile is None:
        print(profile_err)
        return 1
    existing_profile = existing.get("profile", "default")
    profile_changed = is_update and profile != existing_profile
    if profile_changed and args.secret and args.secret == existing.get("secret"):
        print(
            "Error: Rebinding a webhook route requires a new HMAC secret. "
            "Omit --secret to generate one automatically, or provide a different secret."
        )
        return 1
    secret = args.secret or (None if profile_changed else existing.get("secret")) or secrets.token_urlsafe(32)
    events = [e.strip() for e in args.events.split(",")] if args.events else []
    route = {
        "description": args.description or f"Agent-created subscription: {name}",
        "events": events,
        "secret": secret,
        "prompt": args.prompt or "",
        "skills": [s.strip() for s in args.skills.split(",")] if args.skills else [],
        "deliver": args.deliver or "log",
        "profile": profile,
        **_route_signature(args, existing, is_update),
        **_kept_text_options(args, existing, ("event_type_header", "event_type_path")),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    if cfg_err := _route_subscribe_config_error(name, route, args):
        print(f"Error: {cfg_err}")
        return 1

    if getattr(args, "deliver_only", False):
        if getattr(args, "cron_job", ""):
            print(
                "Error: --deliver-only and --cron-job are mutually exclusive. "
                "--deliver-only pushes the rendered template as a message; "
                "--cron-job fires an existing cron job (which handles its own "
                "delivery)."
            )
            return 1
        if route["deliver"] == "log":
            print(
                "Error: --deliver-only requires --deliver to be a real target "
                "(telegram, discord, slack, github_comment, etc.) — not 'log'.")
            return 1
        route["deliver_only"] = True
    if getattr(args, "mirror_to_session", False):
        route["mirror_to_session"] = True
    cron_job = (getattr(args, "cron_job", "") or "").strip()
    if cron_job:
        # Validate the reference up-front so a typo surfaces here, not on the first inbound event.
        from cron.jobs import AmbiguousJobReference
        try:
            job = _resolve_route_cron_job(profile, cron_job)
        except AmbiguousJobReference as e:
            print(f"Error: {e}")
            return 1
        if job is None:
            print(f"Error: no cron job matches '{cron_job}'. List jobs with: hermes cron list")
            return 1
        route["cron_job"] = job["id"]
    route.update(_route_batch(args)[0])  # validated with the other inputs above
    script = (getattr(args, "script", "") or "").strip()
    if script:
        route["script"] = script
    if args.deliver_chat_id:
        route["deliver_extra"] = {"chat_id": args.deliver_chat_id}
    try:
        route = _replace_subscription(name, route, expected)
    except SubscriptionMutationConflict as exc:
        print(f"Error: {exc}")
        return 1

    print(f"\n  {'Updated' if is_update else 'Created'} webhook subscription: {name}")
    print(f"  URL:    {_route_url(name, route)}")
    print(f"  Profile: {profile}")
    # Masked: the full secret would otherwise land in scrollback, agent transcripts and CI logs.
    from agent.redact import mask_secret
    from hermes_constants import display_hermes_home
    print(f"  Secret: {mask_secret(secret)} (full value in {display_hermes_home()}/{_SUBSCRIPTIONS_FILENAME})")
    print(f"  Events: {', '.join(events) or '(all)'}")
    print(f"  Signature: {route.get('signature', 'any supported scheme (unpinned)')!s}")
    print(f"  Deliver: {route['deliver']}")
    if route.get("deliver_only"):
        print("  Mode: direct delivery (no agent, zero LLM cost)")
    if route.get("mirror_to_session"):
        print("  Replies: each delivery is mirrored into the target chat's session")
    if route.get("cron_job"):
        print(f"  Mode: cron-job trigger — fires job '{route['cron_job']}' on each event")
    if route.get("prompt"):
        prompt_preview = route["prompt"][:80] + ("..." if len(route["prompt"]) > 80 else "")
        print(f"  {'Message' if route.get('deliver_only') else 'Prompt'}: {prompt_preview}")
    if route.get("script"):
        print(f"  Script: {route['script']}")
    print("\n  Configure your service to POST to the URL above.")
    print("  Use the route's stored secret for HMAC-SHA256 signature validation.")
    print("  The gateway must be running to receive events (hermes gateway run).\n")


def _resolve_route_cron_job(profile: str, reference: str):
    """Match runtime routing without changing the caller's subscription/config home."""
    from cron.jobs import resolve_job_ref, use_cron_store
    from hermes_cli.profiles import get_profile_dir

    # Bare/default routes execute in the ambient home, including standalone installs.
    if profile == "default":
        return resolve_job_ref(reference)
    with use_cron_store(get_profile_dir(profile)):
        return resolve_job_ref(reference)


def _route_batch(args) -> tuple[dict, str | None]:
    """The ``batch`` key from --batch-window/--batch-max, or an error line."""
    window, max_events = getattr(args, "batch_window", None), getattr(args, "batch_max", None)
    if window is None and max_events is None:
        return {}, None
    if not (getattr(args, "cron_job", "") or "").strip():
        return {}, "Error: --batch-window/--batch-max queue events for one cron job run; they need --cron-job."
    if (window is not None and (not math.isfinite(window) or window <= 0)) or (
        max_events is not None and not 1 <= max_events <= 200
    ):
        return {}, "Error: --batch-window must be positive and --batch-max between 1 and 200."
    return {"batch": {k: v for k, v in (("window_seconds", window), ("max_events", max_events))
                      if v is not None}}, None


def _cmd_list(args):
    subs = _load_subscriptions()
    if not subs:
        print("  No dynamic webhook subscriptions.")
        print("  Create one with: hermes webhook subscribe <name>")
        return

    print(f"\n  {len(subs)} webhook subscription(s):\n")
    for name, route in subs.items():
        events = ", ".join(route.get("events", [])) or "(all)"
        deliver = route.get("deliver", "log")
        invalid_delivery = not _is_known_delivery_target(deliver)
        if invalid_delivery:
            deliver = f"{deliver} (INVALID)"
        if route.get("deliver_only"):
            deliver = f"{deliver} (direct — no agent)"
        if route.get("cron_job"):
            deliver = f"cron job '{route['cron_job']}'"
        desc = route.get("description", "")
        print(f"  ◆ {name}")
        if desc:
            print(f"    {desc}")
        profile = route.get("profile", "default")
        print(f"    URL:     {_route_url(name, route)}")
        print(f"    Profile: {profile}")
        print(f"    Events:  {events}")
        print(f"    Deliver: {deliver}")
        if invalid_delivery:
            print(f"    Fix:     {_repair_command(name, route)}")
            print("             (subscribe replaces the whole route; adjust the platform and chat ID as needed)")
        if route.get("script"):
            print(f"    Script:  {route['script']}")
        if isinstance(batch := route.get("batch"), dict):
            win = 30 if batch.get("window_seconds") is None else batch["window_seconds"]
            cap = 20 if batch.get("max_events") is None else batch["max_events"]
            print(f"    Batch:   one run per {win:g}s quiet window, up to {cap} events")
        print()


def _cmd_remove(args):
    name = args.name.strip().lower()

    def remove(subscriptions: dict[str, dict]) -> None:
        if name not in subscriptions:
            raise KeyError(name)
        del subscriptions[name]

    try:
        _mutate_subscriptions(remove)
    except KeyError:
        print(f"  No subscription named '{name}'.")
        print("  Note: Static routes from config.yaml cannot be removed here.")
        return
    print(f"  Removed webhook subscription: {name}")


def _cmd_test(args):
    """Send a test POST to a webhook route."""
    name = args.name.strip().lower()
    subs = _load_subscriptions()
    if name not in subs:
        print(f"  No subscription named '{name}'.")
        return
    secret = subs[name].get("secret", "")
    url = _route_url(name, subs[name])
    payload = args.payload or json.dumps({
        "test": True, "event_type": "test", "message": "Hello from hermes webhook test",
        "id": secrets.token_hex(8),
    })
    headers = {"Content-Type": "application/json",
               **_test_signature_headers(subs[name].get("signature"), secret, payload.encode(), route=subs[name])}
    print(f"  Sending test POST to {url}")
    try:
        req = urllib.request.Request(url, data=payload.encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode()
            print(f"  Response ({resp.status}): {body}")
    except Exception as e:
        print(f"  Error: {e}")
        print("  Is the gateway running? (hermes gateway run)")


def _cmd_batch(args, action: str):
    """Read the pending count of a batched cron route, or start its queued batch now."""
    name = args.name.strip().lower()
    route = _load_subscriptions().get(name)
    if route is None:
        print(f"  No subscription named '{name}'.")
        return 1
    if not isinstance(route.get("batch"), dict):
        print(f"  Route '{name}' does not batch events (subscribe with --cron-job and --batch-window).")
        return 1
    body = json.dumps({"action": action}).encode()
    headers = {"Content-Type": "application/json",
               **_test_signature_headers(route.get("signature"), route.get("secret", ""), body, route=route)}
    try:
        req = urllib.request.Request(_route_url(name, route) + "/batch", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            state = json.loads(resp.read().decode())
    except (OSError, ValueError) as e:  # URLError/HTTPError/timeouts are OSError; a bad body is ValueError
        print(f"  Error: {e}")
        print("  Is the gateway running? (hermes gateway run)")
        return 1
    running = " (a batched run is in progress)" if state.get("running") else ""
    if action == "flush":
        if state.get("started"):
            print(f"  Started a run of '{state['cron_job']}' with {state['flushed']} queued event(s).")
        elif state.get("flushed"):
            print(f"  {state['flushed']} queued event(s) will start as soon as the current run of "
                  f"'{state['cron_job']}' finishes.")
        else:
            print(f"  Nothing queued for '{name}'{running}.")
        return 0
    print(f"  {name}: {state['pending']} event(s) waiting for '{state['cron_job']}'{running}")
    for delivery_id in state.get("delivery_ids", []):
        print(f"    - {delivery_id}")
    return 0


def _test_signature_headers(scheme, secret: str, body: bytes, *, route: dict | None = None) -> dict[str, str]:
    """Sign like the route's pinned provider would; generic and unpinned routes get timestamp-bound V2."""
    body_mac = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    if scheme == "hmac-sha256" and isinstance(route, dict):
        header_name = (route.get("signature_header") or "").strip()
        encoding = route.get("signature_encoding", "hex")
        prefix = route.get("signature_prefix") or ""
        label, timestamp_label = route.get("signature_key"), route.get("signature_timestamp_key")
        timestamp = str(int(time.time()))
        from gateway.platforms.webhook import custom_signed_content  # health: allow PLC0415 -- avoid importing gateway at CLI module load
        signed = custom_signed_content(route, timestamp, body) if timestamp_label else body
        mac = hmac.new(secret.encode(), signed, hashlib.sha256)
        value = prefix + (base64.b64encode(mac.digest()).decode() if encoding == "base64" else mac.hexdigest())
        if label:
            value = (f"{timestamp_label}={timestamp}," if timestamp_label else "") + f"{label}={value}"
        out = {header_name: value} if header_name else {}
        if ev_header := (route.get("event_type_header") or "").strip():
            out[ev_header] = "test"
        return out
    if scheme == "github":
        return {"X-Hub-Signature-256": "sha256=" + body_mac, "X-GitHub-Event": "test"}
    if scheme == "linear":
        return {"Linear-Signature": body_mac}
    if scheme == "gitlab":
        return {"X-Gitlab-Token": secret, "X-Gitlab-Event": "test"}
    return generic_v2_signature_headers(secret, body)


def generic_v2_signature_headers(secret: str, body: bytes) -> dict[str, str]:
    """The generic V2 pair an inbound webhook route verifies: hex HMAC-SHA256 of ``<timestamp>.<body>``.
    Shared by ``hermes webhook test`` and ``hooks.outbound`` deliveries so Hermes -> Hermes stays signed one way."""
    timestamp = str(int(time.time()))
    v2 = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()
    return {"X-Webhook-Signature-V2": v2, "X-Webhook-Timestamp": timestamp}


_ACTIONS = {
    "subscribe": _cmd_subscribe, "add": _cmd_subscribe,
    "list": _cmd_list, "ls": _cmd_list,
    "remove": _cmd_remove, "rm": _cmd_remove,
    "test": _cmd_test,
    "pending": lambda args: _cmd_batch(args, "status"),
    "flush": lambda args: _cmd_batch(args, "flush")}
