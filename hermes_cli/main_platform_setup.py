"""Interactive messaging-platform setup wizards: WhatsApp (bridge + Cloud API), Slack manifest.

Split out of ``hermes_cli/main.py``. Names that still live in main are imported lazily at call time.
"""

import contextlib
import json
import shutil
import subprocess
import sys

from hermes_cli.cli_output import line_input
from hermes_cli.model_setup_flows_common import _say


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _yes_no(prompt: str) -> bool:
    """``[y/N]`` prompt; Ctrl-C/EOF counts as "no"."""
    try:
        response = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        response = "n"
    return response.lower() in {"y", "yes"}


def _whatsapp_choose_mode(get_env_value, save_env_value):
    """Choose bot, self-chat, or self-chat with explicitly allowlisted DMs."""
    mode_labels = {
        "bot": "separate bot number",
        "self-chat": "personal number (self-chat)",
        "self-chat-allowlist": "personal number (self-chat + allowed contacts)",
    }
    current_mode = (get_env_value("WHATSAPP_MODE") or "").strip().lower()
    if current_mode in mode_labels:
        print(f"\n✓ Mode: {mode_labels[current_mode]}")
        return current_mode

    _say("", "How will you use WhatsApp with Hermes?", "",
         "  1. Separate bot number (recommended)",
         "     People message the bot's number directly — cleanest experience.",
         "     Requires a second phone number with WhatsApp installed on a device.", "",
         "  2. Personal number (self-chat)",
         "     You message yourself to talk to the agent.", "",
         "  3. Personal number + explicitly allowed contacts",
         "     You can message yourself, and only contacts you list may DM you.",
         "     Groups are blocked and '*' is not allowed in this mode.", "")
    try:
        choice = input("  Choose [1/2/3]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled.")
        return None

    modes = {"1": "bot", "2": "self-chat", "3": "self-chat-allowlist"}
    mode = modes.get(choice)
    if mode is None:
        print("  ⚠ Invalid choice. Run 'hermes whatsapp' again to choose a mode.")
        return None

    save_env_value("WHATSAPP_MODE", mode)
    print(f"  ✓ Mode: {mode_labels[mode]}")
    if mode == "bot":
        _say("",
             "  Use a second number for the bot, for example with WhatsApp Business.",
             "  WhatsApp Business can run alongside your personal WhatsApp.")
    return mode


def _whatsapp_allowed_users(wa_mode: str, get_env_value, save_env_value) -> None:
    """Show / set WHATSAPP_ALLOWED_USERS, requiring named contacts in hybrid mode."""
    current_users = (get_env_value("WHATSAPP_ALLOWED_USERS") or "").strip()
    hybrid_mode = wa_mode == "self-chat-allowlist"

    def _normalized_users(raw: str) -> str:
        return ",".join(part.replace(" ", "") for part in raw.split(",") if part.strip())

    current_entries = [part.strip() for part in current_users.split(",") if part.strip()]
    current_is_valid = bool(current_entries) and "*" not in current_entries
    if current_users:
        if hybrid_mode:
            print(f"✓ Explicit allowlist configured ({len(current_entries)} contact(s)).")
        else:
            print(f"✓ Allowed users: {current_users}")
        if not hybrid_mode or current_is_valid:
            if not _yes_no("\n  Update allowed users? [y/N] "):
                return
        else:
            print("  ⚠ This mode requires named contacts; an empty list or '*' is not allowed.")

    if hybrid_mode:
        while True:
            raw = line_input(
                "  Phone numbers allowed to DM this account (comma-separated; '*' is not allowed): "
            ).strip()
            users = _normalized_users(raw)
            entries = users.split(",") if users else []
            if not entries or "*" in entries:
                print("  ⚠ Enter at least one contact and do not use '*'.")
                continue
            save_env_value("WHATSAPP_ALLOWED_USERS", users)
            print(f"  ✓ Explicit contact allowlist saved ({len(entries)} contact(s)).")
            return

    if wa_mode == "bot":
        if not current_users:
            print()
            print("  Who should be allowed to message the bot?")
            phone = line_input("  Phone numbers (comma-separated, or * for anyone): ").strip()
        else:
            phone = line_input("  Phone numbers that can message the bot (comma-separated): ").strip()
    else:
        if not current_users:
            print()
        phone = line_input("  Your phone number (e.g. 15551234567): ").strip()
    if phone:
        normalized = _normalized_users(phone)
        save_env_value("WHATSAPP_ALLOWED_USERS", normalized)
        print(f"  ✓ Allowed users set: {normalized}")
    elif not current_users:
        print("  ⚠ No allowlist configured; external messages remain subject to the configured DM policy.")


def _whatsapp_warn_customer_facing(wa_mode: str, get_env_value) -> None:
    """A bot number open to anyone with no home channel: every new session's first message gets the
    /sethome nudge and every sender sees tool progress, so point the operator at the hardening recipe."""
    from gateway.config import Platform, load_gateway_config
    from gateway.platforms.whatsapp_common import WhatsAppBehaviorMixin as _wa
    from utils import is_truthy_value

    if wa_mode != "bot":
        return
    config = load_gateway_config()
    extra = getattr(config.platforms.get(Platform.WHATSAPP), "extra", None) or {}
    # The adapter's own precedence: a config.yaml allow_from beats WHATSAPP_ALLOWED_USERS.
    _, raw = _wa._select_allowlist(extra, ("allow_from", "allowFrom"), ("WHATSAPP_ALLOWED_USERS",), get_env_value)
    if "*" not in _wa._coerce_allow_list(raw) and not is_truthy_value(get_env_value("WHATSAPP_ALLOW_ALL_USERS")):
        return
    if (get_env_value("WHATSAPP_HOME_CHANNEL") or "").strip() or config.get_home_channel(Platform.WHATSAPP):
        return
    _say("", "  ⚠ This bot answers anyone and has no home channel. Before opening it to customers, see",
         "    https://hermes-agent.nousresearch.com/docs/user-guide/messaging/whatsapp/#customer-facing-bot")


def _whatsapp_bridge_dependencies_current(bridge_dir) -> bool:
    """An existing node_modules directory can still contain the previous bridge build."""
    try:
        desired = json.loads((bridge_dir / "package-lock.json").read_text(encoding="utf-8-sig"))
        installed = json.loads((bridge_dir / "node_modules" / ".package-lock.json").read_text(encoding="utf-8-sig"))
        packages = desired["packages"]
        actual = installed["packages"]
        dependencies = packages[""]["dependencies"]
        for name in dependencies:
            key = "node_modules/" + name
            expected = packages[key]
            present = actual.get(key, {})
            if any(present.get(field) != expected.get(field) for field in ("version", "integrity")):
                return False
            if not (bridge_dir / key / "package.json").is_file():
                return False
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return True


def _whatsapp_install_bridge(bridge_dir) -> bool:
    """Step 4 of ``hermes whatsapp``: ``npm install`` the bridge when needed. False = stop."""
    from utils import env_int
    if _whatsapp_bridge_dependencies_current(bridge_dir):
        print("✓ Bridge dependencies already installed")
        return True
    print("\n→ Installing WhatsApp bridge dependencies (this can take a few minutes)...")
    import pm

    try:
        npm, env = pm.npm_command(explicit=True)
        result = subprocess.run(
            [npm, "install", "--no-fund", "--no-audit", "--progress=false"],
            cwd=str(bridge_dir), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
            timeout=env_int("WHATSAPP_NPM_INSTALL_TIMEOUT", 300),
            encoding="utf-8", errors="replace", env=env, check=False)
    except (pm.InstallError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"  ✗ Bridge dependency preparation failed: {exc}")
        return False
    except KeyboardInterrupt:
        print("\n  ✗ Install cancelled")
        return False
    if result.returncode != 0:
        err = (result.stderr or "").strip()
        preview = "\n".join(err.splitlines()[-30:]) if err else "(no output)"
        _say("  ✗ npm install failed:", preview)
        return False
    print("  ✓ Dependencies installed")
    return True


def _whatsapp_has_paired_identity(session_dir):
    """Baileys writes an identity only after validating the primary's pairing response."""
    try:
        creds = json.loads((session_dir / "creds.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    if not isinstance(creds, dict) or not isinstance(creds.get("me"), dict):
        return False
    return isinstance(creds["me"].get("id"), str) and bool(creds["me"]["id"])


def cmd_whatsapp(args):
    """Set up WhatsApp: choose mode, configure, install bridge, pair via QR."""
    from hermes_cli.main import _require_tty, get_hermes_home
    _require_tty("whatsapp")
    from hermes_cli.config import get_env_value, save_env_value
    from hermes_constants import ensure_private_store, find_node_executable, with_hermes_node_path
    _say("", "☤ WhatsApp Setup", "=" * 50)

    wa_mode = _whatsapp_choose_mode(get_env_value, save_env_value)
    if wa_mode is None:
        return

    # WHATSAPP_ENABLED=true is deliberately NOT written here: an aborted wizard (Ctrl+C, failed npm
    # install, missed QR scan) would leave .env claiming WhatsApp is ready with no creds.json, and
    # every `hermes gateway` would pay a 30s bridge timeout + indefinite retries. Set only after
    # pairing succeeds; prior successful pairings stay enabled.
    print()
    if (get_env_value("WHATSAPP_ENABLED") or "").lower() == "true":
        print("✓ WhatsApp is already enabled")

    _whatsapp_allowed_users(wa_mode, get_env_value, save_env_value)
    _whatsapp_warn_customer_facing(wa_mode, get_env_value)

    from gateway.platforms.whatsapp_common import WhatsAppBridgeUnavailable, resolve_whatsapp_bridge_dir
    try:
        bridge_dir = resolve_whatsapp_bridge_dir()
    except WhatsAppBridgeUnavailable as exc:
        print(f"\n✗ {exc}")
        return
    bridge_script = bridge_dir / "bridge.js"
    if not bridge_script.exists():
        print(f"\n✗ Bridge script not found at {bridge_script}")
        return
    if not _whatsapp_install_bridge(bridge_dir):
        return
    from gateway.platforms.whatsapp_common import apply_web_version_env, web_version_from_config, whatsapp_web_version
    try:  # once, before the re-pair prompt can clear a session that a malformed pin would then fail to replace
        version_pin = whatsapp_web_version(web_version_from_config(get_hermes_home()))
    except ValueError as exc:
        print(f"\n✗ {exc}")
        return

    # Existing session: re-pair or keep.
    session_dir = get_hermes_home() / "whatsapp" / "session"
    # The session holds the account's keys: owner-only, and the pairing child writes at that umask (#80090).
    store_umask = ensure_private_store(session_dir)
    if (session_dir / "creds.json").exists():
        print("✓ Existing WhatsApp session found")
        if _yes_no("\n  Re-pair? This will clear the existing session. [y/N] "):
            shutil.rmtree(session_dir, ignore_errors=True)
            ensure_private_store(session_dir)
            print("  ✓ Session cleared")
        else:
            if not _whatsapp_has_paired_identity(session_dir):
                print("Pairing is incomplete. Run 'hermes whatsapp' again and choose to re-pair.")
                return
            # Older installs may have lost WHATSAPP_ENABLED; a kept pairing re-asserts it.
            if (get_env_value("WHATSAPP_ENABLED") or "").lower() != "true":
                save_env_value("WHATSAPP_ENABLED", "true")
            _say("\n✓ WhatsApp is configured and paired!", "  Start the gateway with: hermes gateway")
            return

    # QR code pairing
    _say("", "─" * 50)
    if wa_mode == "bot":
        _say("📱 Open WhatsApp (or WhatsApp Business) on the", "   phone with the BOT's number, then scan:")
    else:
        print("📱 Open WhatsApp on your phone, then scan:")
    _say("", "   Settings → Linked Devices → Link a Device", "─" * 50, "")
    import pm

    node = find_node_executable("node")
    if node is None:
        try:
            pm.ensure("node", explicit=True)
            installed = pm.installed_package("node")
            if installed is None or installed.binary is None:
                raise pm.InstallError("node", "Node.js binary is missing after preparation")
            node = str(installed.binary)
        except pm.InstallError as exc:
            print(f"  ✗ Node.js preparation failed: {exc}")
            return
    pair_command = [node, str(bridge_script), "--pair-only", "--session", str(session_dir)]
    if getattr(args, "passkey_browser", None):
        pair_command.extend(["--passkey-browser", args.passkey_browser])
    from terminal_backends.local import hermes_subprocess_env
    # Pair-only bridge.js reads only the version pin below; its npm deps must not see Hermes' credentials.
    pair_env = apply_web_version_env(with_hermes_node_path(hermes_subprocess_env()), version_pin)
    pair_result = None
    with contextlib.suppress(KeyboardInterrupt):
        # health: allow HX006 -- interactive child: ends on success, failure or Ctrl+C; a fixed bound kills it mid-prompt
        pair_result = subprocess.run(pair_command, cwd=str(bridge_dir), env=pair_env, check=False,
                                     umask=store_umask)

    print()
    if pair_result is None or pair_result.returncode != 0 or not _whatsapp_has_paired_identity(session_dir):
        print("⚠ Pairing may not have completed. Run 'hermes whatsapp' to try again.")
        return
    # Only enable WhatsApp now that pairing actually succeeded (see above).
    save_env_value("WHATSAPP_ENABLED", "true")
    _say("✓ WhatsApp paired successfully!", "")
    if wa_mode == "bot":
        _say("  Next steps:", "    1. Start the gateway:  hermes gateway",
             "    2. Send a message to the bot's WhatsApp number",
             "    3. The agent will reply automatically", "",
             "  Tip: Agent responses are prefixed with '☤ Hermes Agent'")
    else:
        _say("  Next steps:", "    1. Start the gateway:  hermes gateway",
             "    2. Open WhatsApp → Message Yourself",
             "    3. Type a message — the agent will reply", "",
             "  Tip: Agent responses are prefixed with '☤ Hermes Agent'",
             "  so you can tell them apart from your own messages.")
    _say("", "  Or install as a service: hermes gateway install")


def cmd_whatsapp_cloud(args):
    """Set up WhatsApp Business Cloud API (official Meta integration) — complementary to the
    ``hermes whatsapp`` Baileys bridge wizard. See ``plugins/platforms/whatsapp_cloud/setup_wizard.py``."""
    from hermes_cli.main import _require_tty
    _require_tty("whatsapp-cloud")
    from plugins.platforms.whatsapp_cloud.setup_wizard import run_whatsapp_cloud_setup
    return run_whatsapp_cloud_setup()


def cmd_slack(args):
    """``hermes slack <subcommand>``; ``manifest`` prints or writes a Slack app manifest with
    the most-used gateway commands registered as first-class slashes (Slack's 25-per-app cap)."""
    sub = getattr(args, "slack_command", None)
    if sub in {None, ""}:
        _err("usage: hermes slack <subcommand>\n"
             "\n"
             "subcommands:\n"
             "  manifest   Generate a Slack app manifest with the most-used\n"
             "             commands as native slashes (rest via /hermes)\n"
             "\n"
             "Run `hermes slack manifest -h` for details.")
        return 1

    if sub == "manifest":
        from hermes_cli.slack_cli import slack_manifest_command
        status = slack_manifest_command(args)
        if status:
            raise SystemExit(status)
        return status

    _err(f"Unknown slack subcommand: {sub}")
    return 1
