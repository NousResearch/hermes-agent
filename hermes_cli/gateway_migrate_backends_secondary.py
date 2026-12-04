"""Profile dashboards the backend migration retires beside the one it moves ("secondaries").

One gateway serves every profile of a machine, so a move that leaves another profile's dashboard running
leaves a second owner of the session store beside it. Two shapes are retired by the same ``--apply``:

- ``same-home`` (B1): a dashboard started for a named profile without ``--isolated`` routes to the
  machine-level home, so two backends serve one home. The primary is the one whose launch names no
  profile, else the only one reachable from other machines; each other one must name a profile. If any
  of them cannot be retired, the plan stays blocked and nothing moves.
- ``own-home`` (B2): a dashboard started with ``--isolated`` for profile ``NAME`` serves
  ``<root>/profiles/NAME``. Planned from the root's default home only (its gateway serves the machine).
  One that cannot be retired is left running, and the plan says why.

A secondary is retired only when its users lose nothing at sign-in (:func:`_signin_problem`), only after
the primary's move has verified, and is put back by itself when its stop or check fails. Each one is
recorded under ``secondaries`` in the primary's manifest; ``--restore`` brings each back.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import logging
import os
from pathlib import Path
from typing import Optional

from hermes_cli.gateway_migrate_backends_plan import (
    _NEVER_TOUCHED, _SECRET_KEY, _SIGN_IN_KEYS, _UNSUPPORTED, _address_of, _argv_of, _record, _supervisor_kind,
    format_address, hermes_command, probe_host, provider_names,
)

logger = logging.getLogger(__name__)

#: The sign-in settings compared between a secondary and the Webapp: a different cookie signing key or
#: session lifetime changes no credential (everyone signs in again after a move anyway).
_COMPARED_KEYS = _SIGN_IN_KEYS - {_SECRET_KEY, "HERMES_DASHBOARD_BASIC_AUTH_TTL_SECONDS"}
_UNCOMPARED_CONFIG = {"public_url"}
_UNCOMPARED_BASIC = {"secret", "session_ttl_seconds"}
_RESPAWNED = frozenset({"manual", "startup-folder"})


# --------------------------------------------------------------------------- reading a launch


def launch_profile(argv: list[str]) -> Optional[str]:
    """The profile a dashboard's command line names (``--open-profile NAME``, which a routed named-profile
    launch carries, else ``-p``/``--profile NAME``), or None for the default profile or none named."""
    named: dict[str, Optional[str]] = {"open": None, "profile": None}
    words = [str(w) for w in argv or []]
    for i, word in enumerate(words):
        value = words[i + 1] if i + 1 < len(words) else None
        for flag, key in (("--open-profile", "open"), ("-p", "profile"), ("--profile", "profile")):
            if word == flag and value:
                named[key] = value
            elif word.startswith(f"{flag}=") and flag != "-p":
                named[key] = word.split("=", 1)[1]
    name = named["open"] or named["profile"]
    return None if not name or name == "default" else name


def _loopback(host: Optional[str]) -> bool:
    if host is None:
        return False
    if host == "localhost":
        return True
    with contextlib.suppress(ValueError):
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    return False


def pick_primary(items: list, host) -> Optional[tuple]:
    """``(primary, others)`` for several backends of one home with no ``--address`` (rule: the one whose
    launch names no profile, if exactly one; else the only non-loopback one, if exactly one), or None when
    that does not pick one or an other one names no profile (two default-profile backends are not a
    per-profile dashboard: the existing blocker stays)."""
    unnamed = [i for i in items if launch_profile(_argv_of(i, host)) is None]
    if len(unnamed) == 1:
        primary = unnamed[0]
    else:
        wide = [i for i in items if (a := _address_of(i, host)) is not None and not _loopback(a[0])]
        if len(wide) != 1:
            return None
        primary = wide[0]
    others = [i for i in items if i is not primary]
    if any(launch_profile(_argv_of(i, host)) is None for i in others):
        return None
    return primary, others


def _own_profile(item, host) -> Optional[tuple[str, str]]:
    """``(profile, home)`` when *item* serves another profile home of this root (``<root>/profiles/NAME``)."""
    from hermes_cli.dashboard_procs import _normalized_home_for_compare
    from hermes_constants import profile_name_for_home
    if not item.hermes_home or item.this_home or profile_name_for_home(str(host.home)) != "default":
        return None
    home = Path(item.hermes_home)
    if _normalized_home_for_compare(str(home.parent)) != _normalized_home_for_compare(str(host.home / "profiles")):
        return None
    return home.name, str(home)


# --------------------------------------------------------------------------- sign-in


def _dashboard_section(cfg: dict) -> dict:
    section = cfg.get("dashboard")
    out = {k: v for k, v in (section if isinstance(section, dict) else {}).items() if k not in _UNCOMPARED_CONFIG}
    if isinstance(out.get("basic_auth"), dict):
        out["basic_auth"] = {k: v for k, v in out["basic_auth"].items() if k not in _UNCOMPARED_BASIC}
    return out


def _process_env(home_host, env: dict, carry: Optional[dict] = None) -> Optional[dict]:
    """The environment a process of *home_host*'s home ends up with when it starts with *env*: *env*, then
    *carry* (keys a move writes into the ``.env``), then the home's ``.env`` loaded over them with each
    ``${VAR}`` resolved in *env* (``env_loader._resolve_dotenv_assignments``, as the process loads it), then
    the managed ``.env``. None when the ``.env`` cannot be read or a compared key's template reads a variable
    *env* does not set: what it resolves to cannot be told."""
    from hermes_cli.env_loader import _parse_dotenv_file, _resolve_dotenv_assignments
    from hermes_cli.gateway_migrate_backends_plan import _outside_reads
    path = Path(home_host.home) / ".env"
    assignments = _parse_dotenv_file(path) if path.exists() else []
    reads = _outside_reads(assignments)
    if any(name in _COMPARED_KEYS and any(v not in env for v in reads.get(name, ())) for name, _v in assignments):
        return None
    out = {**env, **(carry or {})}
    resolved = _resolve_dotenv_assignments(assignments, env, override=True)
    out.update({k: v for k, v in resolved.items() if v is not None})
    out.update(home_host.managed_env() or {})
    return out


def _unresolved(value) -> bool:
    """Whether *value* still holds a ``${VAR}``/``${env:VAR}`` reference (expansion keeps one it cannot set)."""
    from hermes_cli.config import _ENV_REF_RE, _env_ref_var_name
    if isinstance(value, dict):
        return any(_unresolved(v) for v in value.values())
    if isinstance(value, list):
        return any(_unresolved(v) for v in value)
    return isinstance(value, str) and any(_env_ref_var_name(r) is not None for r in _ENV_REF_RE.findall(value))


def _dashboard_settings(home_host, process_env: dict) -> Optional[dict]:
    """The home's ``dashboard:`` settings as a process with *process_env* reads them (the host's
    ``effective_config``, with ``${VAR}`` resolved in that environment, not this command's). None when one
    names a variable that environment does not set: what it resolves to cannot be told."""
    section = _dashboard_section(home_host.effective_config(env=process_env))
    return None if _unresolved(section) else section


def signin_signature(home_host, launcher_env: Optional[dict], status: Optional[dict], *,
                     carry: Optional[dict] = None) -> Optional[str]:
    """A digest of the sign-in a backend of *home_host*'s home offers (never its values): the sign-in values
    its process ends up with (:func:`_process_env`), the home's ``dashboard:`` settings resolved in that same
    environment (:func:`_dashboard_settings`), and what its
    ``/api/health`` says (sign-in required, provider names). None when anything of it cannot be read."""
    if launcher_env is None or status is None or status.get("health") == "missing":
        return None
    from hermes_cli.gateway_migrate_backends_plan import secret_sources_enabled
    try:
        if secret_sources_enabled(home_host.effective_config()):
            return None  # it applies after the .env and may replace a sign-in key: never fetched here
        full = _process_env(home_host, launcher_env, carry)
        section = None if full is None else _dashboard_settings(home_host, full)
    except Exception:  # an unreadable .env or config.yaml: the sign-in is unknown
        logger.debug("sign-in settings of %s could not be read", home_host.home, exc_info=True)
        return None
    if full is None or section is None:
        return None
    keys = {k: v for k, v in full.items() if k in _COMPARED_KEYS and v}
    providers = status.get("auth_providers")
    blob = {"keys": keys, "dashboard": section,
            "auth_required": bool(status.get("auth_required")),
            "providers": provider_names(providers) if isinstance(providers, list) else None}
    return hashlib.sha256(json.dumps(blob, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _signin_problem(primary_signature: Optional[str], sec_host, env, status, address) -> Optional[str]:
    """Why the secondary's users would lose something at sign-in, else None: a loopback-only backend with no
    sign-in loses nothing; any other must offer exactly the Webapp's sign-in (same provider, same credential)."""
    if status is None or status.get("health") == "missing":
        return "its sign-in state cannot be read (it does not answer GET /api/health)"
    if _loopback(address[0]) and status.get("auth_required") is False:
        return None
    mine = signin_signature(sec_host, env, status)
    if mine is None:
        return ("its sign-in settings cannot be read or resolved (launch environment, .env, config.yaml or an "
                "external secret source), so they cannot be compared with the Webapp's")
    if primary_signature is None:
        return ("the Webapp's sign-in settings cannot be read or resolved (the gateway's environment, .env, "
                "config.yaml or an external secret source), so they cannot be compared with this dashboard's")
    if mine != primary_signature:
        return ("its sign-in settings differ from the ones the Webapp will use (provider or credential), so its "
                "users could not sign in the way they do now")
    return None


# --------------------------------------------------------------------------- planning


def _home_host(host, home: Optional[str]):
    return host if home is None else host.for_home(Path(home))


def _evaluate(plan, host, item, *, profile: str, home: Optional[str], primary_signature, force_interrupt) -> dict:
    """One secondary: what the plan shows about it and whether it is retired (``retire``/``reason``). Nothing
    about a secondary breaks the primary's plan: what cannot be read is a reason it is not retired."""
    from hermes_cli.profiles import profile_is_standalone
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    sec_host = _home_host(host, home)
    address = _address_of(item, sec_host)
    kind = _supervisor_kind(item, sec_host)
    entry = {"profile": profile, "home": home or plan.home, "shape": "own-home" if home else "same-home",
             "address": format_address(*address) if address else None, "supervisor": kind, "unit": item.unit,
             "pid": item.pid, "retire": False, "reason": "", "rec": {},
             "dial": {"host": probe_host(address[0]), "port": address[1]} if address else None,
             "_argv": _argv_of(item, sec_host), "_env": None}  # the _ keys stay in memory (may hold credentials)
    try:
        rec, env = _record(item, sec_host) if kind not in _UNSUPPORTED else ({}, None)
        entry["rec"], entry["_env"] = rec, env
        entry["reason"] = _problem(plan, sec_host, item, kind, rec, env, address, home, primary_signature,
                                   force_interrupt, standalone=bool(home) and profile_is_standalone(Path(home)),
                                   elsewhere=bool(home) and run_elsewhere_for_home(home) is not None) or ""
    except Exception as exc:  # e.g. an unreadable config.yaml or .env in the profile's home
        logger.debug("profile %s's dashboard could not be checked", profile, exc_info=True)
        entry["reason"] = f"its settings cannot be read ({type(exc).__name__}), so its sign-in is unknown"
    entry["retire"] = not entry["reason"]
    return entry


def _problem(plan, sec_host, item, kind, rec, env, address, home, primary_signature, force_interrupt, *,
             standalone: bool, elsewhere: bool) -> Optional[str]:
    if kind in _UNSUPPORTED:
        return f"it is supervised by {kind}, which this command moves only by hand"
    if address is None:
        return "its command line cannot be read, so the address it serves is unknown"
    if standalone:
        return "its profile runs its own gateway (gateway.standalone), so the machine's gateway does not serve it"
    if elsewhere:
        return "a plugin runs its profile elsewhere"
    if not item.running:
        return "it is not running, so its sign-in cannot be checked"
    if kind in _RESPAWNED | {"scheduled-task"} and rec.get("start_time") is None:
        return "its start time cannot be read, so this command cannot prove it would stop that process and no other"
    if kind in _RESPAWNED and (env is None or not rec.get("cwd")):
        return "its launch environment or working directory cannot be read, so it could not be started again"
    if kind == "systemd" and (rec.get("unit_file_state") or "") not in sec_host.RESTORABLE_UNIT_STATES:
        return f"{item.unit} is {rec.get('unit_file_state') or 'in an unknown state'}, which a restore could not put back"
    if (guard := sec_host.old_unit_dropin_path(rec)) and Path(guard).exists():
        return f"{guard} already exists"
    if kind == "launchd" and rec.get("unit_path") and os.path.lexists(parked := f"{rec['unit_path']}.disabled"):
        return f"{parked} already exists (disabling it would replace that file)"
    turns = sec_host.running_turns(item.pid, rec.get("start_time")) if item.pid else 0
    if not force_interrupt and turns != 0:
        return ("its chat activity cannot be read" if turns is None else f"{turns} turn(s) are running on it") + \
            " (let them finish, or re-run with --force-interrupt)"
    status = sec_host.http_status(probe_host(address[0]), address[1])
    return _signin_problem(primary_signature, sec_host, env, status, address)


def attach(plan, host, items: list, same_home: list, *, force_interrupt: bool) -> None:
    """Plan the secondaries of *plan* (its primary is chosen and recorded): *same_home* are the other backends
    of this home that :func:`pick_primary` left (B1); *items* every backend found (for B2)."""
    if not plan.rec or plan.unsupported or plan.new_host is None:
        return
    own_home = [(i, owner) for i in items
                if i.supervisor not in _NEVER_TOUCHED and (owner := _own_profile(i, host)) is not None]
    if not same_home and not own_home:
        return  # a home with one old backend: nothing more is read (its plan is exactly as before)
    status = host.http_status(plan.old_probe_host, plan.old_port) if plan.rec.get("was_active") else None
    gateway_env, unknown = host.gateway_environment()
    # The Webapp's sign-in: the moved home's .env (with the keys the move writes into it) resolved in the
    # environment the gateway will really run with.
    primary = None if unknown is not None else signin_signature(host, gateway_env, status, carry=plan.carry)
    found = [_evaluate(plan, host, i, profile=launch_profile(_argv_of(i, host)) or "default", home=None,
                       primary_signature=primary, force_interrupt=force_interrupt) for i in same_home]
    found += [_evaluate(plan, host, item, profile=owner[0], home=owner[1], primary_signature=primary,
                        force_interrupt=force_interrupt) for item, owner in own_home]
    plan.secondaries = found
    new = format_address(plan.new_host, plan.new_port)
    held = [e for e in found if e["shape"] == "same-home" and not e["retire"]]
    if held:
        where = ", ".join(format_address(plan.old_host, plan.old_port) if e is None else e["address"] or "?"
                          for e in [None, *[x for x in found if x["shape"] == "same-home"]])
        why = "; ".join(f"profile {e['profile']}'s dashboard on {e['address']}: {e['reason']}" for e in held)
        plan.blockers.append(f"More than one old backend serves this home ({where}), and the other one(s) cannot be "
                             f"retired with this move ({why}). Pick one with --address HOST:PORT, or stop the "
                             f"other one(s) first. Nothing changed.")
    for e in found:
        what = f"profile {e['profile']}'s dashboard on {e['address']} ({_who(e)})"
        if e["retire"]:
            plan.takes_over.append(f"Retires {what}: it is stopped and disabled once the move has verified; "
                                   f"profile {e['profile']} then opens on {new} with the profile switcher.")
        elif e["shape"] == "own-home":
            plan.notices.append(f"Leaves {what} running: {e['reason']}.")


def _who(e: dict) -> str:
    if e["unit"]:
        return f"{e['supervisor']} {e['unit']}"
    return f"pid {e['pid']}" if e["pid"] else e["supervisor"]


def public_view(plan) -> list[dict]:
    """The JSON ``secondaries`` list (no launcher argv or environment)."""
    keys = ("profile", "home", "shape", "address", "supervisor", "unit", "pid", "retire", "reason")
    return [{k: e[k] for k in keys} for e in plan.secondaries]


def planned_unit(plan, item) -> bool:
    """Whether *item* is a same-home secondary this plan retires (not \"another old backend\" left running)."""
    return any(e["retire"] and e["shape"] == "same-home" and e["unit"] == item.unit and e["pid"] == item.pid
               for e in getattr(plan, "secondaries", []))


def token_part(plan) -> list:
    return sorted([e["profile"], e["home"], e["address"] or "", e["supervisor"], e["unit"] or "", e["retire"]]
                  for e in getattr(plan, "secondaries", []))


# --------------------------------------------------------------------------- retiring after the move


def _gone(host, entry: dict) -> bool:
    dial = entry["dial"]
    return host.http_status(dial["host"], dial["port"]) is None


def _served(host, entry: dict) -> bool:
    return host.gateway_serves_profile(entry["profile"])


def webapp_answers(host, m: dict) -> bool:
    """Whether the gateway's Webapp answers ``/api/status`` at the address the plan promised (the record's)."""
    dial = m.get("dial") or {}
    hosts = dial.get("verify_hosts") or [dial.get("host")]
    return bool(hosts[0]) and host.gateway_status(hosts[0], dial.get("new_port")) is not None


def _after_check(host, sec_host, m: dict, entry: dict) -> Optional[str]:
    """Rule 6: why the retirement did not work, else None (waits up to the primary's verify time)."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    ok = lambda: _gone(sec_host, entry) and _served(host, entry) and webapp_answers(host, m)
    if engine._wait(host, engine.VERIFY_SECONDS, ok):
        return None
    if not _gone(sec_host, entry):
        return "its address still answers"
    if not _served(host, entry):
        return f"the gateway does not serve profile {entry['profile']}"
    return f"the Webapp does not answer on {m.get('new_address')}"


class _Untouched(RuntimeError):
    """A secondary left exactly as it was: no supervisor call was made (*state* says why)."""

    def __init__(self, message: str, state: str):
        super().__init__(message)
        self.state = state


def record_pending(run, plan) -> None:
    """Before the record says ``done``: every secondary the plan retires, as ``pending``, so a run that dies
    before retiring them leaves work a later ``--apply`` finishes (and ``--status`` shows)."""
    entries = []
    for n, sec in enumerate(e for e in getattr(plan, "secondaries", []) if e["retire"]):
        entry = {k: v for k, v in sec.items() if not k.startswith("_")}
        entry.update(state="pending", stopped=False, disabled=False, backups={},
                     enabled_before=_enabled(entry["rec"]))
        if entry["supervisor"] in _RESPAWNED:
            entry["backups"] = _snapshot(run.host, n, sec)
        entries.append(entry)
    if entries:
        run.data["secondaries"] = entries
        run.save()


def pending(m: Optional[dict]) -> list[dict]:
    """The secondaries a later ``--apply`` still retires: never started, left for a turn, or interrupted part
    way (``stopping``: :func:`_stop` resumes from its recorded stages)."""
    return [e for e in (m or {}).get("secondaries") or []
            if e.get("state") in ("pending", "left_running", "stopping")]


def retire_pending(run, *, force_interrupt: bool = False) -> None:
    """Retire every secondary still ``pending`` in the record, after the primary's move verified, and print
    where each retired profile opens now. One whose stop or check fails is put back by itself and reported;
    one that changed since the plan, or runs a turn, is left as it is. The verified primary is never undone."""
    host, m = run.host, run.data
    lines: list[str] = []
    for entry in pending(m):
        sec_host = _home_host(host, entry["home"] if entry["shape"] == "own-home" else None)
        entry["state"] = "stopping"
        run.save()  # before its first change: --restore finds it whatever happens next
        try:
            _stop(run, sec_host, entry, force_interrupt=force_interrupt)
            if (why := _after_check(host, sec_host, m, entry)) is not None:
                raise RuntimeError(f"the check after the stop failed: {why}")
        except _Untouched as exc:
            entry.update(state=exc.state, error=str(exc))
            run.save()
            print(f"  ⚠ profile {entry['profile']}'s dashboard on {entry['address']} was left running: {exc}")
            continue
        except Exception as exc:  # put back by itself; the verified primary stays moved
            logger.warning("retiring profile %s's dashboard failed", entry["profile"], exc_info=True)
            entry["error"] = str(exc)
            print(f"  ✗ profile {entry['profile']}'s dashboard on {entry['address']} was not retired: {exc}")
            entry["state"] = "put_back" if _put_back(sec_host, entry) is None else "put_back_failed"
            run.save()
            print(f"    ↩ {'put back: it answers again' if entry['state'] == 'put_back' else 'NOT put back'} "
                  f"({_restore_step(entry)})")
            continue
        entry["state"] = "retired"
        run.save()
        print(f"  ✓ retired profile {entry['profile']}'s dashboard on {entry['address']} ({_who(entry)})")
        lines.append(f"  Profile {entry['profile']} now opens on {m['new_address']}: pick it in the profile "
                     f"switcher (its old address {entry['address']} is retired).")
    if lines:
        print("\n".join(lines))


def finish_pending(host, m: dict, *, dry_run: bool, as_json: bool, force_interrupt: bool) -> int:
    """``--apply`` on a finished move whose profile dashboards are still ``pending`` (its run died between the
    primary's verify and their retirement): retire them now, the verified primary untouched."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    names = ", ".join(f"profile {e['profile']} on {e['address']}" for e in pending(m))
    message = (f"The move itself is done ({m.get('new_address')} is served by the gateway), but these profile "
               f"dashboards are still to retire: {names}.")
    if not dry_run and (why := engine._windows_caller_refused(host)) is not None:
        print(f"✗ Nothing changed: {why}.")  # a put-back would start a dashboard under this run's token or session
        return engine.EXIT_BLOCKED
    if dry_run:
        print(json.dumps({"applied": False, "dry_run": True, "nothing_to_do": False, "already_migrated": True,
                          "pending_secondaries": [_public(e) for e in pending(m)], "message": message,
                          "plan": None, "steps": [], "expect_token": None}, indent=2) if as_json
              else f"↻ {message} `--apply` retires them; the moved address is not touched.")
        return engine.EXIT_OK
    print(f"↻ {message} Retiring them now...")
    retire_pending(engine.Run(host, m), force_interrupt=force_interrupt)
    return engine.EXIT_OK


def _public(e: dict) -> dict:
    return {k: e.get(k) for k in ("profile", "home", "shape", "address", "unit", "state")}


def status_extra(m: dict, payload: dict) -> dict:
    """``--status``: each profile dashboard of the record and its state; the message says what is outstanding."""
    if not (entries := m.get("secondaries")):
        return payload
    payload["secondaries"] = [_public(e) for e in entries]
    if waiting := [e for e in entries if e.get("state") in ("pending", "left_running", "restore_pending", "stopping",
                                                             "restore_failed", "put_back_failed")]:
        what = ", ".join(f"profile {e['profile']} ({e['state'].replace('_', ' ')})" for e in waiting)
        payload["message"] = (payload["message"] + "; " if payload["message"] else "") + \
            f"profile dashboards not finished: {what}; run the same command again to finish them"
    return payload


def _enabled(rec: dict) -> bool:
    from hermes_cli.gateway_migrate_backends_apply import rec_enabled
    return rec_enabled(rec)


def _snapshot(host, n: int, sec: dict) -> dict:
    from hermes_cli.gateway_migrate_backends_apply import _write_private
    return {"launcher_argv": _write_private(host.home, f"secondary-{n}-launcher-argv.json", json.dumps(sec["_argv"])),
            "launcher_env": _write_private(host.home, f"secondary-{n}-launcher-env.json", json.dumps(sec["_env"]))}


def _stop(run, sec_host, entry: dict, *, force_interrupt: bool = False) -> None:
    """Stop and disable one secondary through its supervisor, each call recorded before it is made. Refuses
    (:class:`_Untouched`, no call made) when its process is no longer the one recorded, or a turn runs on it.
    An entry an interrupted run left part way resumes from its recorded stages: a stop that took effect is not
    made again, a disable (and the restart guard) is made again, as each is the same twice."""
    rec = entry["rec"]
    if entry.get("stopped") == "stopping" and not sec_host.same_process(rec.get("pid"), rec.get("start_time")):
        entry["stopped"] = True  # an interrupted run's stop took effect: the recorded process is gone
    if entry.get("stopped") is True and (other := _started_again(sec_host, rec)) is not None:
        raise _Untouched(f"it was started again after an interrupted stop ({other}), so it was not touched",
                         "not_touched")
    if entry.get("stopped") is not True:
        _stop_process(run, sec_host, entry, force_interrupt=force_interrupt)
    if entry.get("disabled") is not True:  # not yet, or interrupted part way: disabling again is the same
        entry["disabled"] = "disabling"
        run.save()
        sec_host.old_disable(rec)
        entry["disabled"] = True
        run.save()
    if (dropin := sec_host.old_unit_dropin_path(rec)) is not None:
        entry["dropin"] = dropin
        run.save()
        sec_host.write_old_unit_dropin(dropin)


def _started_again(sec_host, rec: dict) -> Optional[str]:
    """On a resumed retirement: the process its unit runs now, when that is not the recorded one (someone
    started the unit again between the runs), else None. Read as :func:`_changed_since_check` reads it."""
    from hermes_cli.gateway_migrate_backends_apply import _BY_PID
    if rec["supervisor"] in _BY_PID:
        return None  # no unit: nothing is called by name on a process this run did not check
    items = [i for i in sec_host.backends() if i.unit == rec.get("unit") and i.scope == rec.get("scope")]
    pid = next((i.pid for i in items if i.running and i.pid), None)
    if pid is None or sec_host.same_process(pid, rec.get("start_time")) and pid == rec.get("pid"):
        return None
    return f"pid {pid}"


def _stop_process(run, sec_host, entry: dict, *, force_interrupt: bool) -> None:
    """The stop of :func:`_stop`, made only while the recorded process still runs and no turn runs on it (a
    resumed stop, whose recorded process still runs, is checked the same way)."""
    from hermes_cli.gateway_migrate_backends_apply import _changed_since_check
    rec = entry["rec"]
    if (changed := _changed_since_check(sec_host, rec)) is not None:
        if entry.get("stopped") == "stopping":  # an interrupted run may have made the stop: it is not untouched
            raise RuntimeError(f"it changed after an interrupted stop ({changed})")
        raise _Untouched(f"it changed since the check ({changed}), so it was not touched", "not_touched")
    turns = sec_host.running_turns(rec["pid"], rec.get("start_time")) if rec.get("pid") else 0
    if turns != 0 and not force_interrupt:
        what = "its chat activity cannot be read" if turns is None else f"{turns} turn(s) are running on it"
        raise _Untouched(f"{what}; let them finish, then run --apply again (or with --force-interrupt)",
                         "left_running")
    entry["stopped"] = "stopping"
    run.save()
    sec_host.old_stop(rec)
    entry["stopped"] = True
    run.save()


def _snapshot_of(entry: dict, key: str):
    path = (entry.get("backups") or {}).get(key)
    if not path:
        return None
    with contextlib.suppress(OSError, ValueError):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return None


def _put_back(sec_host, entry: dict) -> Optional[str]:
    """Bring one retired secondary back in its recorded shape and check it answers; None when it does, else
    why not. Its restart guard goes, it is enabled again when it was, then started."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    rec = entry["rec"]
    try:
        if entry.get("dropin"):
            sec_host.remove_old_unit_dropin(entry["dropin"])
        if entry.get("disabled") and entry.get("enabled_before"):
            sec_host.old_enable(rec)
        if entry.get("stopped") or entry.get("state") in ("retired", "restore_pending"):
            if not (entry["supervisor"] in _RESPAWNED and sec_host.same_process(rec.get("pid"), rec.get("start_time"))):
                if entry["supervisor"] in _RESPAWNED and (why := engine._respawn_dies_here(sec_host)) is not None:
                    return f"it was not started again: {why}"
                sec_host.old_start(rec, _snapshot_of(entry, "launcher_env"), _snapshot_of(entry, "launcher_argv"))
    except Exception as exc:
        logger.warning("putting back profile %s's dashboard failed", entry.get("profile"), exc_info=True)
        return str(exc)
    dial = entry["dial"]

    def answers() -> bool:
        status = sec_host.http_status(dial["host"], dial["port"])
        return status is not None and status.get("health") != "missing"

    return None if engine._wait(sec_host, engine.ROLLBACK_VERIFY_SECONDS, answers) else f"{entry['address']} does not answer"


def _restore_step(entry: dict) -> str:
    rec = entry["rec"]
    if entry["supervisor"] == "systemd" and rec.get("unit"):
        user = " --user" if rec.get("scope") == "user" else ""
        drop = f"rm -f {entry['dropin']} && systemctl{user} daemon-reload && " if entry.get("dropin") else ""
        enable = "enable --now" if entry.get("enabled_before") else "start"
        return f"{drop}systemctl{user} {enable} {rec['unit']}"
    if entry["supervisor"] == "launchd" and rec.get("unit_path"):
        return f"mv {rec['unit_path']}.disabled {rec['unit_path']}; launchctl enable {rec['scope']}/{rec['unit']}; " \
               f"launchctl bootstrap {rec['scope']} {rec['unit_path']}"
    return f"start profile {entry['profile']}'s dashboard again the way it was started (it served {entry['address']})"


def restore_all(host, run, code: int) -> int:
    """``--restore``: once the primary is back (*code* 0), bring back every secondary the move retired, each
    in its recorded shape, and report each. Exit 5 when one does not come back (its step is printed)."""
    from hermes_cli.gateway_migrate_backends_apply import EXIT_OK, EXIT_ROLLBACK_INCOMPLETE
    entries = _to_restore(run.data)
    if not entries:
        return code
    if code != EXIT_OK:
        print("  The retired profile dashboards stay down until the primary is back; then run, for each:")
        for e in entries:
            print(f"    • {_restore_step(e)}")
        return code
    failed = False
    for entry in entries:
        sec_host = _home_host(host, entry["home"] if entry["shape"] == "own-home" else None)
        why = _put_back(sec_host, entry)
        entry["state"] = "restored" if why is None else "restore_failed"
        run.save()
        if why is None:
            print(f"  ✓ profile {entry['profile']}'s dashboard answers on {entry['address']} again ({_who(entry)})")
            continue
        failed = True
        print(f"  ✗ profile {entry['profile']}'s dashboard did not come back ({why}). By hand: {_restore_step(entry)}")
    return EXIT_ROLLBACK_INCOMPLETE if failed else code


#: Stopped (or maybe stopped) by a move and not back yet: what ``--restore`` brings back, again after a failure.
_UNDONE = ("stopping", "retired", "restore_pending", "restore_failed", "put_back_failed")


def _to_restore(m: Optional[dict]) -> list[dict]:
    return [e for e in (m or {}).get("secondaries") or [] if e.get("state") in _UNDONE]


def mark_restore_pending(run) -> None:
    """Before the primary's restore (which may finish the record as ``restored``): every secondary still to
    bring back says so, so a run that dies in between is finished by the next ``--restore``. One never
    stopped (``pending``) is dropped from the work."""
    for e in run.data.get("secondaries") or []:
        if e.get("state") in ("stopping", "retired"):
            e["state"] = "restore_pending"
        elif e.get("state") in ("pending", "left_running"):
            e["state"] = "not_touched"
    run.save()


def detached_respawn_refused(host, m: Optional[dict]) -> Optional[str]:
    """Why ``--restore --detach`` refuses for the profile dashboards it would bring back, else None: as for the
    primary, a hand-started one started from the background run's transient systemd unit stops with it."""
    hand = [e["profile"] for e in _to_restore(m) if e.get("supervisor") in _RESPAWNED]
    if not hand or host.gateway_kind() != "systemd":
        return None
    return (f"the dashboard of profile {', '.join(hand)} was started by hand, and a background run is a transient "
            f"systemd unit that stops what it starts when the run ends; run it from a terminal, without --detach: "
            f"{hermes_command(str(host.home), powershell=False)} gateway migrate --backends --restore")


def restore_unfinished(m: Optional[dict]) -> bool:
    """A finished restore whose profile dashboards are not all back yet."""
    return bool(m) and m.get("state") in ("restored", "rolled_back") and bool(_to_restore(m))


def restore_starts(m: Optional[dict]) -> bool:
    """Whether ``--restore`` takes one of the profile-dashboard routes that start a dashboard before the primary's
    checks (:func:`finish_restore`, :func:`retire_only_restore`)."""
    return bool(m) and (restore_unfinished(m) or (m.get("state") == "done" and m.get("mode") == "retire"))


def finish_restore(host, m: dict) -> int:
    from hermes_cli import gateway_migrate_backends_apply as engine
    print(f"↻ The old backend on {m.get('old_address')} is back, but these profile dashboards are not yet: "
          f"{', '.join('profile ' + e['profile'] for e in _to_restore(m))}. Bringing them back...")
    return restore_all(host, engine.Run(host, m), engine.EXIT_OK)


def after_recovery(host, run, code: int) -> int:
    """A ``--restore`` that stopped half-way and is finished by a later run: once the primary answers again,
    the profile dashboards that move retired come back too."""
    from hermes_cli.gateway_migrate_backends_apply import EXIT_OK, EXIT_ROLLBACK_INCOMPLETE
    if code == EXIT_ROLLBACK_INCOMPLETE or run.data.get("kind") != "restore":
        return code
    return restore_all(host, run, EXIT_OK)


def owner_restore_hint(host) -> Optional[str]:
    """For a profile home with no record of its own whose dashboard the default profile's move retired: the
    command that brings it back, else None."""
    from hermes_cli.gateway_migrate_backends_apply import read_manifest
    from hermes_cli.dashboard_procs import _normalized_home_for_compare
    home = Path(host.home)
    if home.parent.name != "profiles":
        return None
    root = home.parent.parent
    m = read_manifest(root) or {}
    mine = _normalized_home_for_compare(str(home))
    if not any(_normalized_home_for_compare(str(e.get("home") or "")) == mine and e.get("state") in _UNDONE
               for e in m.get("secondaries") or []):
        return None
    return (f"  This profile's dashboard was retired by the default profile's move; bring it back (with that move) "
            f"with: {hermes_command(str(root), powershell=host.os_family() == 'win32')} gateway migrate --backends --restore")



# --------------------------------------------------------------------------- a profile another home's gateway serves

RETIRE_STEPS = ("preflight", "manifest", "stop_old_backend", "verify")


def plan_retire_only(plan, host, force_interrupt: bool) -> bool:
    """A profile (B2) whose dashboard runs while another home's gateway already serves it with the Webapp on:
    plan only that dashboard's retirement, recorded in this home. False (the owner refusal stays) when the
    owner gateway's home or Webapp cannot be read, or its Webapp is not on."""
    owner_home = host.owner_gateway_home()
    if owner_home is None or len(plan.candidates) != 1:
        return False
    owner = host.for_home(owner_home)
    settings = owner.webapp_settings()
    status = owner.gateway_status(probe_host(settings.host), settings.port) if settings.enabled else None
    if status is None:
        return False
    item = plan.item = plan.candidates[0]
    plan.retire_only, plan.old_argv = True, _argv_of(item, host)
    plan.rec, env = _record(item, host)
    plan.gateway = {"kind": None, "owner_home": str(owner_home)}
    address = _address_of(item, host)
    if address is None:
        plan.blockers.append("This profile's dashboard command line cannot be read, so the address it serves is "
                             "unknown. Nothing changed.")
        return True
    from hermes_cli.gateway_migrate_backends_plan import _own_cgroup_inside
    if plan.rec["supervisor"] == "systemd" and _own_cgroup_inside(plan):
        plan.blockers.append(f"This command runs inside {plan.rec['unit']} itself, so stopping that unit would end "
                             f"the run. Run it from a terminal that is not part of that unit, or re-run with "
                             f"--detach.")
    (plan.old_host, plan.old_port), (plan.new_host, plan.new_port) = address, (settings.host, settings.port)
    plan.keep_webapp = True  # the owner's Webapp stays where it is; nothing is written in either home
    owner_env, unknown = owner.gateway_environment()  # the owner home's own service (SystemHost.for_home)
    signature = None if unknown is not None else signin_signature(owner, owner_env, status)
    name = Path(plan.home).name
    if reason := _problem(plan, host, item, _supervisor_kind(item, host), plan.rec, env, address, None, signature,
                          force_interrupt, standalone=False, elsewhere=False):
        plan.blockers.append(f"Profile {name}'s dashboard on {format_address(*address)} is left running: {reason}. "
                             f"Nothing changed.")
    else:
        plan.running_turns = 0
        plan.takes_over.append(f"Retires profile {name}'s dashboard on {format_address(*address)} ({_who_item(item)}): "
                               f"the gateway of {owner_home} already serves this profile; it then opens on "
                               f"{format_address(settings.host, settings.port)} with the profile switcher.")
    return True


def _who_item(item) -> str:
    return f"{item.supervisor} {item.unit}" if item.unit else f"pid {item.pid}"


def retire_steps(plan) -> list[dict]:
    titles = {"preflight": "check that the dashboard can be retired (nothing changed yet)",
              "manifest": "record it in backend_migration.json (this home's config.yaml and .env are not changed)",
              "stop_old_backend": "stop the dashboard and disable it (its unit file is kept)",
              "verify": f"verify its address no longer answers and the gateway serving "
                        f"{format_address(plan.new_host, plan.new_port)} serves this profile"}
    return [{"name": n, "title": titles[n]} for n in RETIRE_STEPS]


def retire_body(plan) -> list[str]:
    old = format_address(plan.old_host, plan.old_port) if plan.old_host is not None else "an unknown address"
    new = format_address(plan.new_host, plan.new_port) if plan.new_host is not None else "the owner's Webapp"
    lines = [f"  dashboard:     {_who(dict(supervisor=plan.rec.get('supervisor'), unit=plan.rec.get('unit'), pid=plan.rec.get('pid')))} on {old}",
             f"  served by:     the gateway of {plan.gateway.get('owner_home')} (its Webapp on {new})"]
    if plan.shows_steps:
        lines += ["", "  Steps:", *[f"    {n}. {s['title']}" for n, s in enumerate(retire_steps(plan)[1:], 1)]]
    return lines


def _retire_manifest(host, plan, entry: dict) -> dict:
    import os
    from gateway.status import get_process_start_time
    new = format_address(plan.new_host, plan.new_port)
    return {"version": 1, "kind": "apply", "mode": "retire", "state": "running", "step": "manifest", "message": "",
            "steps": [{"name": n, "state": "done" if n == "preflight" else "pending"} for n in RETIRE_STEPS],
            "entered": [], "old_address": entry["address"], "new_address": new, "home": str(host.home),
            "dial": {"host": entry["dial"]["host"], "old_host": entry["dial"]["host"], "old_port": plan.old_port,
                     "verify_hosts": [probe_host(plan.new_host)], "new_port": plan.new_port},
            "started_at": host.now(), "finished_at": None, "pid": os.getpid(),
            "pid_start_time": get_process_start_time(os.getpid()),
            "backups": {"config": None, "env": None, **entry["backups"]}, "old_backend": plan.rec,
            "old_backend_enabled": entry["enabled_before"], "gateway": dict(plan.gateway), "webapp_before": None,
            "auth_before": None, "copied_env_keys": [], "keep_webapp_address": True, "secondaries": [entry]}


def retire_only_apply(host, plan, *, force_interrupt: bool = False) -> int:
    """``--apply`` of a retire-only plan: stop and disable this profile's dashboard, check it, record it here."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    from hermes_cli.gateway_migrate_backends_detach import clear_refusal
    from hermes_cli.gateway_migrate_backends_plan import _owner_command
    promised = {"dial": {"verify_hosts": [probe_host(plan.new_host)], "new_port": plan.new_port}}
    if not webapp_answers(host, promised):  # checked again right before the stop: nowhere to go, nothing stops
        print(f"✗ Nothing changed: the Webapp does not answer on {format_address(plan.new_host, plan.new_port)}, "
              f"where this profile would open. Turn it on in the profile that runs that gateway first "
              f"({_owner_command(host)}), then run this again.")
        return engine.EXIT_BLOCKED
    clear_refusal(host.home)
    sec = {"profile": Path(plan.home).name, "home": plan.home, "shape": "own-home",
           "address": format_address(plan.old_host, plan.old_port), "supervisor": plan.rec["supervisor"],
           "unit": plan.rec.get("unit"), "pid": plan.rec.get("pid"), "rec": plan.rec,
           "dial": {"host": plan.old_probe_host, "port": plan.old_port}, "_argv": plan.old_argv,
           "_env": _record(plan.item, host)[1]}
    entry = {k: v for k, v in sec.items() if not k.startswith("_")}
    entry.update(state="stopping", stopped=False, disabled=False, enabled_before=_enabled(plan.rec),
                 backups=_snapshot(host, 0, sec) if entry["supervisor"] in _RESPAWNED else {})
    run = engine.Run(host, _retire_manifest(host, plan, entry))
    entry = run.data["secondaries"][0]
    run.save()
    print(f"  ✓ recorded the current state in {engine.manifest_path(host.home)}")
    run.step("manifest", "done")
    run.step("stop_old_backend")
    try:
        _stop(run, host, entry, force_interrupt=force_interrupt)
        run.step("stop_old_backend", "done")
        run.step("verify")
        if (why := _after_check(host, host, run.data, entry)) is not None:
            raise RuntimeError(why)
    except _Untouched as exc:
        run.step(run.data["step"], "failed", f"{exc}")
        entry["state"] = exc.state
        run.finish("rolled_back", f"nothing changed: {exc}")
        print(f"✗ Nothing changed: {exc}")
        return engine.EXIT_BLOCKED
    except Exception as exc:
        logger.warning("retiring this profile's dashboard failed; putting it back", exc_info=True)
        run.step(run.data["step"], "failed", f"{run.data['step']} failed: {exc}")
        print(f"  ✗ {exc}\n  ↩ Putting it back...")
        return _finish_put_back(run, host, entry, reason=f"{run.data['step']} failed: {exc}")
    run.step("verify", "done")
    entry["state"] = "retired"
    run.finish("done", f"retired: profile {entry['profile']} opens on {run.data['new_address']}")
    print(f"\n✓ Retired profile {entry['profile']}'s dashboard on {entry['address']}. It opens on "
          f"{run.data['new_address']} now: pick it in the profile switcher.\n  Undo with: "
          f"{hermes_command(str(host.home), powershell=host.os_family() == 'win32')} gateway migrate --backends --restore")
    return engine.EXIT_OK


def _finish_put_back(run, host, entry: dict, *, reason: str, final: str = "rolled_back") -> int:
    from hermes_cli import gateway_migrate_backends_apply as engine
    why = _put_back(host, entry)
    entry["state"] = "put_back" if why is None else "put_back_failed"
    if why is None:
        run.finish(final, f"{reason}; {final.replace('_', ' ')}, the dashboard answers on {entry['address']}")
        print(f"\n↩ {final.replace('_', ' ').capitalize()}: profile {entry['profile']}'s dashboard answers on "
              f"{entry['address']} again.")
        return engine.EXIT_ROLLED_BACK if final == "rolled_back" else engine.EXIT_OK
    run.finish("failed", f"{reason}; not put back: {why}")
    print(f"\n✗ Not put back ({why}). By hand: {_restore_step(entry)}")
    return engine.EXIT_ROLLBACK_INCOMPLETE


def retire_only_restore(host, m: dict, *, yes: bool) -> int:
    """``--restore`` of a retire-only record: bring the dashboard back in its recorded shape."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    if not engine._confirm(f"Start profile {Path(str(host.home)).name}'s dashboard on {m['old_address']} again?", yes):
        print("Aborted; nothing changed.")
        return engine.EXIT_OK
    m.update(kind="restore", state="running", step="start_old_backend", started_at=host.now(),
             steps=[{"name": "start_old_backend", "state": "running"}, {"name": "verify_old_backend", "state": "pending"}])
    run = engine.Run(host, m)
    run.save()
    entry = m["secondaries"][0]
    entry["state"] = "retired"  # what it is until it answers again
    return _finish_put_back(run, host, entry, reason="restore requested", final="restored")


def retire_only_recover(host, m: dict) -> int:
    """An interrupted retire-only run: put the dashboard back (never continued forward)."""
    from hermes_cli import gateway_migrate_backends_apply as engine
    print(f"↻ An earlier run that retired this profile's dashboard was interrupted at step '{m.get('step')}'. "
          f"Putting it back first...")
    code = _finish_put_back(engine.Run(host, m), host, m["secondaries"][0], reason=f"interrupted at {m.get('step')}")
    return engine.EXIT_ROLLBACK_INCOMPLETE if code == engine.EXIT_ROLLBACK_INCOMPLETE else engine.EXIT_ROLLED_BACK


def retire_manual_steps(m: dict) -> list[str]:
    entry = (m.get("secondaries") or [{}])[0]
    return [_restore_step(entry), f"# once it answers on {m.get('old_address')}, move "
                                  f"{Path(str(m.get('home') or '.')) / 'backend_migration.json'} aside"]
