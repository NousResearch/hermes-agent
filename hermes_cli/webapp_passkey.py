"""``hermes webapp passkey``: the passkey (WebAuthn) second factor of Webapp sign-in.

``setup`` writes the ``dashboard.webauthn`` block (rp_id / rp_name / origins), the values that must
be decided before a first credential exists because passkeys bind to ``rp_id`` forever, and turns
the second factor on (``dashboard.basic_auth.second_factor: webauthn``): from then on every sign-in
asks for the password and then a passkey. ``add`` prints a one-shot ``<origin>/auth/webauthn/enrol?
token=…`` link; it is also Recovery, since shell access to the host is the only way back in after
losing every passkey. ``list`` shows the enrolled passkeys and ``remove`` drops lost ones, offering
to sign out every device (``hermes webapp --sign-out --all-devices``).
"""

from __future__ import annotations

import re
import sys
from typing import Any
from urllib.parse import quote, urlsplit


def _resolve_provider_settings() -> dict:
    """Resolve ``dashboard.webauthn`` config exactly as the server plugin does;
    print the actionable skip reason and exit on any misconfiguration."""
    from plugins.dashboard_auth._shared import SkipRegistration
    from plugins.dashboard_auth.webauthn import _settings

    try:
        return _settings()
    except SkipRegistration as skip:
        print(f"✗ {skip.reason}")
        if skip.reason.startswith("dashboard.webauthn"):
            print("→ Configure it first: hermes webapp passkey setup")
        sys.exit(1)


def cmd_passkey_add(args) -> None:
    """Issue a one-shot enrolment URL: ``hermes webapp passkey add``."""
    import time

    from plugins.dashboard_auth.webauthn import store as webauthn_store
    from plugins.dashboard_auth.webauthn import WebauthnDashboardAuthProvider

    kwargs = _resolve_provider_settings()
    provider = WebauthnDashboardAuthProvider(**kwargs)
    origins = tuple(provider._origins)
    origin_arg = (getattr(args, "origin", "") or "").strip().rstrip("/")
    chosen = ""
    if origin_arg:
        for entry in origins:
            if entry == origin_arg or entry.split("://", 1)[-1] == origin_arg:
                chosen = entry
                break
        if not chosen:
            print(f"✗ --origin {origin_arg!r} is not in dashboard.webauthn.origins "
                  f"({', '.join(origins)}).")
            sys.exit(1)
    elif len(origins) > 1:
        print("Multiple configured origins; pick one with --origin:")
        for entry in origins:
            print(f"  - {entry}")
        sys.exit(1)
    else:
        chosen = origins[0]
    token = provider.issue_enrolment_token()
    url = f"{chosen}/auth/webauthn/enrol?token={token}"
    label = (getattr(args, "label", "") or "").strip()
    if label:
        url += f"&label={quote(label, safe='')}"

    print("Open this URL in a browser on the configured origin (secure context):")
    print(f"  {url}")
    print()
    expires_at = int(time.time()) + webauthn_store.ENROLMENT_TOKEN_TTL_SECONDS
    store_path = getattr(provider, "_store_path", "")
    print(f"Token {token[:8]}… pending in {store_path or 'the dashboard_webauthn.json store'};")
    print(f"single-use, expires {time.strftime('%H:%M:%S', time.gmtime(expires_at))}Z "
          f"({int(webauthn_store.ENROLMENT_TOKEN_TTL_SECONDS / 60)} minutes) — open it before then.")
    print()
    print("Then enrol a second passkey (a backup security key) the same way, so one lost")
    print("key cannot lock you out. A new link does not cancel earlier ones; a used link")
    print("answers 'unknown, already used'.")


def _load_store_or_exit():
    """``(store module, store path, document)`` for the configured credential store; exits on a
    missing block or an unreadable store (never edits a store it could not read)."""
    from plugins.dashboard_auth._shared import load_config_section
    from plugins.dashboard_auth.webauthn import _TAG, logger, store

    section = load_config_section(logger, _TAG, "dashboard", "webauthn")
    if not section:
        print("✗ dashboard.webauthn is not configured; run `hermes webapp passkey setup` first.")
        sys.exit(1)
    store_path = store.resolve_store_path(str(section.get("credential_store", "")).strip())
    try:
        return store, store_path, store.load(store_path)
    except Exception as exc:  # health: allow BLE001 -- fail closed, never edit a store it could not read
        print(f"✗ Cannot read the credential store {store_path}: {exc}")
        sys.exit(1)


def cmd_passkey_list(args) -> None:
    """Show the enrolled passkeys: ``hermes webapp passkey list``."""
    del args
    _store, store_path, doc = _load_store_or_exit()
    credentials = doc.get("credentials") or []
    if not credentials:
        print(f"No passkey is enrolled ({store_path}). Add one with `hermes webapp passkey add`.")
        return
    for record in credentials:
        print(f"  {record.get('label', '?'):<24} {record.get('credential_id', '')[:24]}…  "
              f"enrolled {record.get('created_at', '?')}  transports: "
              f"{', '.join(record.get('transports') or []) or '-'}")
    print(f"{len(credentials)} passkey(s) in {store_path}.")


def cmd_passkey_remove(args) -> None:
    """Remove enrolled passkeys: ``hermes webapp passkey remove``."""
    forget_all = bool(getattr(args, "all_credentials", False))
    label = (getattr(args, "label", "") or "").strip()
    credential_id = (getattr(args, "credential_id", "") or "").strip()
    if not (forget_all or label or credential_id):
        print("Nothing to remove: pass --all, --label <label> or --credential-id <b64url rawId>.")
        sys.exit(1)
    store, store_path, doc = _load_store_or_exit()
    credentials = doc.get("credentials") or []
    keep, removed = [], []
    for record in credentials:
        matches = (
            (forget_all and not label and not credential_id)
            or (bool(label) and record.get("label", "") == label)
            or (bool(credential_id) and record.get("credential_id", "") == credential_id))
        (removed if matches else keep).append(record)
    if not removed:
        print("No matching credential found. Enrolled:")
        for record in credentials:
            print(f"  - {record.get('label', '?')}  {record.get('credential_id', '')[:24]}…  "
                  f"(enrolled {record.get('created_at', '?')})")
        sys.exit(1)
    doc["credentials"] = keep
    if not keep:
        doc.pop("rp_id", None)  # a store with zero credentials is origin-agnostic again
    store.prune_pending_enrolments(doc)
    store.save(store_path, doc)
    for record in removed:
        print(f"removed: {record.get('label', '?')}  {record.get('credential_id', '')[:24]}…")
    if not keep:
        print("No passkey is left: nobody can sign in until you add one with "
              "`hermes webapp passkey add`.")
    else:
        print(f"{len(keep)} passkey(s) remain enrolled.")
    _offer_sign_out_everywhere(args)


def _offer_sign_out_everywhere(args) -> None:
    """A removed passkey does not end the sessions it opened; offer to end every session."""
    wanted = bool(getattr(args, "sign_out_everywhere", False))
    if not wanted and sys.stdin.isatty():
        wanted = _confirm("Sign out every device too (browsers, Hermes Desktop, the mobile app)?", True)
    if not wanted:
        print("Sessions already signed in stay valid; end them with "
              "`hermes webapp --sign-out --all-devices`.")
        return
    from hermes_cli.webapp_sign_out import sign_out_all_devices

    sign_out_all_devices()


# ---------------------------------------------------------------------------
# setup — write the dashboard.webauthn block BEFORE any enrolment
# ---------------------------------------------------------------------------

# A bare hostname: "localhost", or ≥2 dot-separated labels (a registrable
# domain can never be a single word). No scheme, port, path or trailing dot.
_HOST_RE = re.compile(
    r"(?:localhost|[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9]))+)")


def _preflight(args) -> None:
    """Fail fast on prerequisites BEFORE the operator types anything.

    Two checks, both blocking (a config the box can't serve is noise):
    1. config.yaml must be readable — save_config fails closed later, but
       that is after twenty keystrokes; say it here instead.
    2. fido2 (the `webauthn` extra) must be importable — the pairing check
       and the provider both need it. Interactive runs get a one-prompt
       install (PM unions the extra into the recorded graph); non-interactive
       runs print the remedy and stop. --skip-preflight stages the config
       without either check (for provisioning a config for ANOTHER box).
    """
    from hermes_cli.config import load_config_readonly

    try:
        load_config_readonly()
    except Exception as exc:  # health: allow BLE001 -- same failure save_config would hit later
        print(f"✗ config.yaml is unreadable — fix it before setup; nothing was written: {exc}")
        sys.exit(1)
    if getattr(args, "skip_preflight", False):
        return
    import importlib.util

    if importlib.util.find_spec("fido2") is not None:
        return
    print("✗ fido2 (the 'webauthn' extra) is not installed — passkeys cannot be "
          "provisioned or served on this box without it.")
    remedy = "hermes pm install --extra webauthn"
    usable = False
    if sys.stdin.isatty():
        try:
            import pm
        except Exception:  # health: allow BLE001 -- not a PM-managed install here
            pm = None
        if pm is not None and _confirm("Install the 'webauthn' extra now?", True):
            try:
                pm.sync_venv(["webauthn"], explicit=True)
                importlib.invalidate_caches()  # the running process must re-scan site-packages
                if importlib.util.find_spec("fido2") is not None:
                    print("  ✓ webauthn extra installed")
                    usable = True
                else:
                    print("  ✓ webauthn extra installed, but this running process "
                          "still can't see it")
                    print("→ Run `hermes webapp passkey setup` again — a fresh "
                          "process picks the extra up; nothing else is needed.")
                    sys.exit(1)
            except Exception as exc:  # health: allow BLE001 -- fall through to the manual remedy
                print(f"  ✗ {exc}")
    if not usable:
        print(f"→ {remedy}")
        print("  Run setup again after installing; --skip-preflight stages the "
              "config on THIS box without the check (use only when the "
              "gateway runs elsewhere).")
        sys.exit(1)


class _OriginRejected(Exception):
    """A candidate origin fails a validation rule; message = operator hint."""


def _clean_rp_id(raw: str) -> tuple:
    """A paste-tolerant rp_id cleaner: accepts a bare domain or a full URL and
    returns ``(candidate, problem_text)``."""
    raw = str(raw or "").strip().strip('"')
    if not raw:
        return None, ""
    url_host = urlsplit(raw).hostname if "://" in raw else None
    candidate = (url_host or raw).strip(".").lower()
    if _HOST_RE.fullmatch(candidate) is None:
        return None, (f"{candidate!r} is not a bare hostname — no scheme, port, "
                      "path or trailing dot; only 'localhost' may be a single word.")
    return candidate, ""


def _pairing_text(canonical: str, rp_id: str, host: str) -> str:
    if host == "localhost" or host.endswith(".localhost") or host == "127.0.0.1":
        return (f"{canonical} cannot pair with rp_id {rp_id!r}: a localhost origin "
                "needs rp_id 'localhost' — and then no https:// origin can be "
                "enrolled against the same store.")
    return (f"{canonical} does not pair with rp_id {rp_id!r}: the RP ID must equal "
            "the origin's host or be a registrable suffix of it. Fix rp_id or the "
            "origin; a mismatched pairing cannot work after enrolment.")


def _structural_pairing(rp_id: str, host: str) -> bool:
    return host == rp_id or host.endswith("." + rp_id)


def _validated_origin(raw: str, rp_id: str) -> str:
    """Canonicalize + validate one origin exactly as the server plugin would
    (https-only off localhost; fido2's ``verify_rp_id`` when the extra is
    installed here, a structural proxy of the W3C rule when not — the server
    re-validates with the real library at boot either way)."""
    try:
        from plugins.dashboard_auth.webauthn import _normalize_origin
    except ModuleNotFoundError as exc:
        if getattr(exc, "name", "") == "fido2":
            # e.g. --skip-preflight on a box without the extra: a clean exit,
            # not the package __init__'s import traceback.
            print("✗ fido2 (the 'webauthn' extra) is not importable — install it "
                  "(pip install 'hermes-agent[webauthn]' or: hermes pm install "
                  "--extra webauthn) and run setup again.")
            sys.exit(1)
        raise

    canonical = _normalize_origin(raw)
    if canonical is None:
        raise _OriginRejected(f"{raw!r} is not a valid origin (use scheme://host[:port]).")
    host = urlsplit(canonical).hostname or ""
    if canonical.startswith("http://") and host != "localhost" and not host.endswith(".localhost"):
        raise _OriginRejected(
            f"{canonical} is plain http on a non-localhost host. WebAuthn needs a "
            "secure context: use https:// (reverse proxy) or the SSH-tunnel path "
            "'http://localhost:<port>'.")
    verify = None
    try:
        from plugins.dashboard_auth.webauthn import crypto as _wa_crypto
        verify = _wa_crypto.verify_rp_id
    except Exception:  # health: allow BLE001 -- any import failure here means "no fido2 on this box"
        verify = None
    if verify is not None:
        if not verify(rp_id, canonical):
            raise _OriginRejected(_pairing_text(canonical, rp_id, host))
    elif not _structural_pairing(rp_id, host):
        raise _OriginRejected(_pairing_text(canonical, rp_id, host))
    return canonical


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        return input(f"{prompt}{suffix}: ").strip() or default
    except EOFError:
        print("\n✗ no interactive input available; pass --rp-id/--rp-name/--origin flags.")
        sys.exit(1)


def _confirm(prompt: str, default: bool = True) -> bool:
    try:
        answer = input(f"{prompt} {'[Y/n]' if default else '[y/N]'}: ").strip().lower()
    except EOFError:
        print("\n✗ no interactive input available; pass --rp-id/--rp-name/--origin flags.")
        sys.exit(1)
    if not answer:
        return default
    return answer in ("y", "yes")


def _acquire_rp_id(args, section: dict) -> str:
    """--rp-id wins; otherwise prompt (loop on invalid input; default = current)."""
    candidate, problem = _clean_rp_id(str(getattr(args, "rp_id", "") or ""))
    if candidate:
        return candidate
    if problem:
        print(f"✗ --rp-id: {problem}")
        sys.exit(1)
    if not sys.stdin.isatty():
        print("✗ no interactive input available and --rp-id was not given. Flags:")
        print("    hermes webapp passkey setup --rp-id <domain> --rp-name <label> --origin <url>")
        sys.exit(1)
    current = str(section.get("rp_id", "")).strip().strip(".")
    prompt = "RP ID — registrable domain, e.g. dash.example.com (passkeys bind to it FOREVER)"
    if current:
        prompt += f"; press Enter to keep {current!r}"
    for _ in range(5):
        candidate, problem = _clean_rp_id(_ask(prompt, current))
        if candidate:
            return candidate
        print(f"  ✗ {problem}")
    print("✗ rp_id stayed invalid after 5 tries; nothing was written.")
    sys.exit(1)  # type: ignore[unreachable]


def _acquire_rp_name(args, rp_id: str, section: dict) -> str:
    name = str(getattr(args, "rp_name", "") or "").strip()
    if name:
        return name
    if sys.stdin.isatty():
        current = str(section.get("rp_name", "")).strip()
        name = _ask("RP name — the label the browser shows in its passkey UI", current or rp_id)
    return name or rp_id


def _acquire_origins(args, rp_id: str, section: dict) -> list:
    """--origin (repeatable) wins; otherwise prompt with sane proposals."""
    flag_origins = [str(o).strip() for o in (getattr(args, "origin", None) or []) if str(o).strip()]
    try:
        if flag_origins:
            canonical = [_validated_origin(o, rp_id) for o in flag_origins]
        else:
            if not sys.stdin.isatty():
                print("✗ no interactive input available and --origin was not given. Flags:")
                print("    hermes webapp passkey setup --rp-id <domain> --rp-name <label> --origin <url>")
                sys.exit(1)
            canonical = []
            if rp_id == "localhost":
                port = _ask("Local port your SSH tunnel forwards to the Webapp", str(_webapp_port()))
                canonical.append(_validated_origin(f"http://localhost:{port}", rp_id))
            else:
                proposed = f"https://{rp_id}"
                print(f"  The origin is what the browser's address bar shows, e.g. {proposed}.")
                if _confirm(f"Include {proposed}?", True):
                    canonical.append(_validated_origin(proposed, rp_id))
                if canonical and _confirm("Do users ALSO reach it via www.<domain>?", False):
                    canonical.append(_validated_origin(f"https://www.{rp_id}", rp_id))
                while True:
                    entry = _ask("Another origin (scheme://host[:port]; blank = done)")
                    if not entry:
                        break
                    try:
                        extra = _validated_origin(entry, rp_id)
                    except _OriginRejected as rejected:
                        print(f"  ✗ {rejected}")
                        continue
                    if extra in canonical:
                        print("  already included.")
                        continue
                    canonical.append(extra)
    except _OriginRejected as rejected:
        print(f"✗ --origin: {rejected}")
        sys.exit(1)
    if not canonical:
        print("✗ setup needs at least one origin; nothing was written.")
        sys.exit(1)
    return canonical


def _store_has_credentials(section: dict) -> bool:
    """True when the credential store holds/pends anything (or cannot be read —
    conservative, since changing rp_id would strand it)."""
    from plugins.dashboard_auth.webauthn import store as webauthn_store

    try:
        doc = webauthn_store.load(webauthn_store.resolve_store_path(
            str(section.get("credential_store", "")).strip()))
    except Exception:  # health: allow BLE001 -- a unreadable store is treated as populated
        return True
    return bool((doc.get("credentials") or []) or (doc.get("pending_enrolments") or {}))


def _basic_auth_configured() -> bool:
    """True when a usable password login exists (the passkey's first factor)."""
    from hermes_cli.config import load_config_readonly

    basic = ((load_config_readonly().get("dashboard") or {}).get("basic_auth")) or {}
    return bool(
        str(basic.get("username") or "").strip()
        and (str(basic.get("password_hash") or "").strip()
             or str(basic.get("password") or "").strip()))


def _acquire_basic_auth(args) -> dict | None:
    """Offer to seed ``dashboard.basic_auth`` when no password login exists.

    The passkey is a SECOND factor: without the password step beneath it no one can
    sign in. Interactive only; default N; returns the block to write or None
    (``hermes webapp password`` does the same outside the wizard).
    """
    if _basic_auth_configured():
        return None
    if not sys.stdin.isatty():
        print("⚠ No password login is configured (dashboard.basic_auth): the passkey is a")
        print("  second factor and needs the password before it. Set one with")
        print("  `hermes webapp password`.")
        return None
    print()
    print("  The passkey is a second factor on the password login, and no password")
    print("  is configured yet.")
    if not _confirm("Configure the password login now (dashboard.basic_auth)?", False):
        return None
    import getpass
    import secrets

    username = input("  Username [admin]: ").strip() or "admin"
    pw = getpass.getpass("  Password: ")
    if not pw or pw != getpass.getpass("  Confirm password: "):
        print("  ✗ empty or mismatched password — skipping (see the deployment note below).")
        return None
    from plugins.dashboard_auth.basic import hash_password

    return {"username": username, "password_hash": hash_password(pw),
            "password": "", "secret": secrets.token_urlsafe(32)}


def _write_webauthn_block(rp_id: str, rp_name: str, origins: list, args,
                          basic_auth: dict | None = None) -> str:
    """Save the decided keys (the webauthn trio, the second factor, and dashboard.trusted_proxies
    when the operator confirmed a proxy) through the config writer; returns the config path."""
    from hermes_cli import config as config_mod

    trusted = _acquire_trusted_proxy(origins, args)
    config_path = config_mod.get_config_path()
    # The webauthn block alone does nothing: second_factor makes the password require it.
    dashboard: dict[str, Any] = {
        "webauthn": {"rp_id": rp_id, "rp_name": rp_name, "origins": origins},
        "basic_auth": {**(basic_auth or {}), "second_factor": "webauthn"}}
    if trusted:
        dashboard["trusted_proxies"] = trusted
    partial: dict[str, Any] = {"dashboard": dashboard}
    preserve: set[tuple[str, ...]] = {("dashboard", "webauthn", key) for key in ("rp_id", "rp_name", "origins")}
    preserve.add(("dashboard", "basic_auth", "second_factor"))
    if trusted:
        preserve.add(("dashboard", "trusted_proxies"))
    if basic_auth:
        preserve.add(("dashboard", "basic_auth"))
    try:
        config_mod.save_config(partial, preserve_keys=preserve, merge_existing=True)
    except Exception as exc:  # health: allow BLE001 -- the fail-closed reader refuses damaged files
        print(f"✗ config.yaml was not written (nothing changed): {exc}")
        sys.exit(1)
    if trusted:
        print(f"✓ dashboard.trusted_proxies: {', '.join(trusted)} written")
    if basic_auth:
        print(f"✓ dashboard.basic_auth written (username: {basic_auth['username']}; "
              "scrypt hash — the plaintext was never stored)")
        try:
            from hermes_cli.plugins_cmd import ensure_basic_auth_plugin_enabled_in_config

            cfg = config_mod.load_config()
            if ensure_basic_auth_plugin_enabled_in_config(cfg):
                config_mod.save_config({"plugins": cfg.get("plugins") or {}},
                                       preserve_keys={("plugins", "disabled")},
                                       merge_existing=True)
                print("  ✓ re-enabled the bundled basic plugin (it was in plugins.disabled)")
        except Exception as exc:  # health: allow BLE001 -- informational; the boot gate re-checks
            print(f"  (plugin-enable re-check skipped: {exc})")
    return str(config_path)


def _webapp_port() -> int:
    from hermes_cli.config import load_config_readonly

    try:
        return int(((load_config_readonly().get("webapp") or {}).get("port")) or 9120)
    except (TypeError, ValueError):
        return 9120


def _topology_advisory(origins: list[str]) -> None:
    """Post-write deployment note for public-https origins: the Webapp must be served at that origin
    behind a TLS proxy the gateway trusts, or the passkey step cannot run there and sign-in fails."""
    public_https = [o for o in origins
                    if o.startswith("https://") and "localhost" not in o]
    if not public_https:
        return
    print(f"⚠ Deployment note: {public_https[0]} must reach the gateway's Webapp through a TLS")
    print("  reverse proxy. In config.yaml:")
    print(f"    webapp: {{enabled: true, host: 0.0.0.0, public_url: {public_https[0]}}}")
    print("    dashboard: {trusted_proxies: [<proxy IP>]}   # else X-Forwarded-Proto is ignored")
    print("  Sign-in on any other origin (a LAN http:// address) is refused: the passkey")
    print("  step cannot run there.")


def _proxy_candidates(port: int = 0) -> list[str]:
    """Best-effort reverse-proxy IP candidates, from the established-connection
    table: if the dashboard is running and someone has opened it through the
    proxy, the proxy's IP is the non-loopback peer on the dashboard port.
    Detection is a SUGGESTION only — trusted_proxies is fail-closed security
    config, so the operator always confirms before anything is written."""
    import ipaddress
    import subprocess

    port = port or _webapp_port()
    try:
        proc = subprocess.run(["ss", "-tnH", "state", "established",
                               f"( sport = :{port} )"],
                              capture_output=True, text=True, encoding="utf-8", timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    me = _local_addrs()
    out: list[str] = []
    port_suffix = f":{port}"
    for line in (proc.stdout or "").splitlines():
        fields = line.split()
        if len(fields) < 4:
            continue
        # Column layout differs: `ss -tnH state established` OMITS the State
        # column ([Recv-Q, Send-Q, Local, Peer]) while a plain listing keeps it
        # ([State, Recv-Q, Send-Q, Local, Peer]). Find the LOCAL endpoint by its
        # dashboard port and take the next field as the peer — layout-agnostic.
        peer = None
        for i, field in enumerate(fields):
            if field.endswith(port_suffix) and i + 1 < len(fields):
                peer = fields[i + 1].rsplit(":", 1)[0].strip("[]")
                break
        if not peer:
            continue
        try:
            ip = ipaddress.ip_address(peer)
        except ValueError:
            continue
        if ip.is_loopback or peer in me or str(ip) in me or peer in out:
            continue
        out.append(peer)
    return out


def _local_addrs() -> set:
    """Every address assigned to THIS host, so the machine's own addresses —
    including hairpin connections where a local client reaches the dashboard
    through the proxy's public name and shows up as a non-loopback peer —
    never masquerade as the proxy. ``hostname -I`` enumerates all of them on
    Linux; getaddrinfo(hostname) is the fallback (it can return only
    loopback, which is exactly how a self-connection slips through)."""
    import socket
    import subprocess

    out: set = set()
    try:
        proc = subprocess.run(["hostname", "-I"], capture_output=True, text=True, encoding="utf-8",
                              timeout=5, check=False)
        out.update(proc.stdout.split())
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None):
            out.add(info[4][0])
    except OSError:
        pass
    return out


def _acquire_trusted_proxy(origins: list[str], args) -> list[str]:
    """Decide dashboard.trusted_proxies: an explicit --trusted-proxy flag, a
    confirmed detection, or (silent in non-interactive runs) an advisory.

    Single value only, and the wildcard default routes are REJECTED even when
    typed — trusting 0.0.0.0/0 would let any LAN peer forge X-Forwarded-Proto
    and impersonate the https gate. Empty = leave unset (advisory only).
    """
    import ipaddress

    def _validate(raw: str) -> str:
        net = ipaddress.ip_network(raw if "/" in raw else f"{raw}/128"
                                   if ":" in raw else f"{raw}/32", strict=False)
        if net.prefixlen == 0 or net.version == 4 and net.prefixlen < 8:
            raise ValueError(f"{raw} is too broad to trust — a trusted proxy must be "
                             "a specific address, not a wildcard route")
        return str(net)

    flag = str(getattr(args, "trusted_proxy", "") or "").strip()
    if flag:
        try:
            return [_validate(flag)]
        except ValueError as exc:
            print(f"✗ {exc}")
            sys.exit(1)

    public_https = [o for o in origins
                    if o.startswith("https://") and "localhost" not in o]
    if not public_https:
        return []
    if not sys.stdin.isatty():
        return []
    candidates = _proxy_candidates()
    if len(candidates) == 1:
        raw = input(f"  Trust the detected reverse proxy {candidates[0]} for "
                    "X-Forwarded-Proto? [Y/n]: ").strip().lower()
        if raw in ("", "y", "yes"):
            return [_validate(candidates[0])]
        return []  # declined — the deployment note below shows the manual step
    hint = f" (detected: {', '.join(candidates)})" if candidates else ""
    print()
    answer = input(
        f"  Reverse-proxy IP to trust for X-Forwarded-Proto{hint}\n"
        "  (the proxy's address as seen by THIS machine; blank to skip): "
    ).strip()
    if not answer:
        return []
    try:
        return [_validate(answer)]
    except ValueError as exc:
        print(f"  ✗ {exc} — leaving trusted_proxies unset; see the deployment note below.")
        return []


def cmd_passkey_setup(args) -> None:
    """Write the ``dashboard.webauthn`` block and require it: ``hermes webapp passkey setup``."""
    import logging

    from plugins.dashboard_auth._shared import SkipRegistration, load_config_section

    log = logging.getLogger("hermes_cli.webapp_passkey")

    _preflight(args)
    section = load_config_section(log, "dashboard-webauthn-setup", "dashboard", "webauthn")
    existing_rp_id = str(section.get("rp_id", "")).strip().strip(".")

    rp_id = _acquire_rp_id(args, section)
    if existing_rp_id and rp_id != existing_rp_id and _store_has_credentials(section):
        warn = (
            f"⚠ {existing_rp_id!r} already has enrolled credentials in the store; every "
            f"passkey is bound to its rp_id — switching to {rp_id!r} makes ALL of them "
            "unusable (remove them with 'hermes webapp passkey remove --all' or "
            "delete the store).")
        if getattr(args, "force", False):
            print(warn)
            print("  proceeding (--force given).")
        elif sys.stdin.isatty():
            print(warn)
            if input("Type YES to switch rp_id anyway: ").strip() != "YES":
                print("Cancelled — nothing was written.")
                sys.exit(1)
        else:
            print(warn)
            print("✗ re-run with --force to confirm the switch.")
            sys.exit(1)
    rp_name = _acquire_rp_name(args, rp_id, section)
    origins = _acquire_origins(args, rp_id, section)
    basic_auth = _acquire_basic_auth(args)

    if sys.stdin.isatty() and not (
            str(getattr(args, "rp_id", "") or "").strip()
            and str(getattr(args, "rp_name", "") or "").strip()
            and getattr(args, "origin", None)):
        print()
        print("Writing this dashboard.webauthn block:")
        print(f"  rp_id:   {rp_id}")
        print(f"  rp_name: {rp_name}")
        for entry in origins:
            print(f"  origin:  {entry}")
        if not _confirm("Write to config.yaml?", True):
            print("Cancelled — nothing written.")
            return

    config_path = _write_webauthn_block(rp_id, rp_name, origins, args,
                                                basic_auth=basic_auth)

    resolution = "the server re-validates it at boot"
    try:
        from plugins.dashboard_auth.webauthn import _settings
        _settings()
        resolution = "resolves cleanly"
    except SkipRegistration as skip:
        resolution = f"the server will refuse it at boot: {skip.reason}"
    except Exception as exc:  # health: allow BLE001 -- informational only; the server decides
        resolution = f"could not re-check on this box ({type(exc).__name__}: {exc}); the server re-validates at boot"

    print()
    print(f"✓ dashboard.webauthn written to {config_path}")
    print(f"  rp_id:   {rp_id}   ← frozen per credential; changing it later bricks every passkey")
    print(f"  rp_name: {rp_name}")
    print(f"  origins: {', '.join(origins)}")
    print(f"  config {resolution}.")
    _topology_advisory(origins)
    print()
    print("  dashboard.basic_auth.second_factor: webauthn — every sign-in now needs the password")
    print("  AND a passkey; until one is enrolled, nobody can sign in.")
    print()
    print("Next:")
    print("  1. Restart the gateway (hermes gateway restart): the passkey check registers at boot.")
    print("  2. hermes webapp passkey add --label 'primary key'")
    print("     Open the printed link in a browser at that origin and touch the key; only the")
    print("     public half reaches Hermes.")
    print("  3. Add a backup key the same way, so a lost key cannot lock you out.")