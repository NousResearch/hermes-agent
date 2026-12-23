"""Hermes CLI - Unified command-line interface for Hermes Agent."""

import sys

# tickets_circuit_breaker: the Desktop fires `hermes gateway tickets` over SSH per chat open;
# when the machine saturates those calls time out (control_timeout) and the client retries,
# piling hundreds of full CLI boots onto 8 cores (measured load 136; session.resume blew its
# 30s budget and chats died with "gateway connection closed"). This gate runs at package
# import - before any heavy submodule loads, inside every launcher path (the Desktop re-pins
# its own shims, so the gate must live here) - and bounds concurrent one-shot ticket
# invocations to 8 flock slots shared with the venv wrapper's guard, shedding entirely above
# 2x cores. Excess calls exit 75 (EX_TEMPFAIL) in milliseconds; the machine recovers and calls
# succeed again. Long-lived `--serve` daemons and fast `--probe` checks are exempt so they
# never exhaust the 8 slots or trigger Desktop's `serve --isolated` fallback. Non-ticket argv
# (including `gateway run`) passes through untouched.
if ("gateway" in sys.argv and "tickets" in sys.argv
        and "--serve" not in sys.argv and "--probe" not in sys.argv):
    import fcntl as _fcntl
    import os as _os

    try:
        with open("/proc/loadavg") as _la:
            if int(float(_la.read().split()[0])) > 16:
                print('{"error":{"code":"busy","message":"machine busy; retry in a moment"}}',
                      file=sys.stderr)
                sys.exit(75)
    except (OSError, ValueError, IndexError):
        pass
    for _slot in range(8):
        _fd = _os.open(f"/tmp/.hermes-tickets-gate.{_slot}.lock", _os.O_RDWR | _os.O_CREAT, 0o666)
        try:
            _fcntl.flock(_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            break
        except OSError:
            _os.close(_fd)
    else:
        print('{"error":{"code":"busy","message":"ticket service busy; retry in a moment"}}',
              file=sys.stderr)
        sys.exit(75)

__release_date__ = "2026.9.24"
# Declared for type checkers and the old-updater surface audit; served lazily by __getattr__.
__version__: str


def __getattr__(name: str) -> str:
    """Old-updater compat: shipped updaters import ``__version__`` after the checkout swap.

    tests/compat/old_updater_surface.json freezes that import. In-tree code resolves
    identity through hermes_cli.version_info.get_version_info(); this reads only the
    install stamp -- never git -- and keeps the pre-stamp placeholder when a checkout
    has no stamp.

    Lazy because ``pm`` is not importable when this package loads: a venv
    editable-installed from a pre-PM tree maps only the top-level packages it knew
    at install time, and the repo root reaches ``sys.path`` only once
    ``hermes_bootstrap`` runs -- after this ``__init__``, from ``hermes_cli.main``.
    """
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from hermes_cli.steward import read_install_stamp
    try:
        from pm.paths import repo_root
    except ModuleNotFoundError as exc:
        if exc.name != "pm.paths" and not "pm.paths".startswith(f"{exc.name}."):
            raise
        # The old editable finder may not know the new pm package yet.
        import json
        from pathlib import Path
        try:
            stamp = json.loads((Path(__file__).resolve().parents[1] / "install-stamp.json").read_text(encoding="utf-8-sig"))
            return str(stamp.get("baseVersion") or "0.0.0")
        except (OSError, ValueError, AttributeError):
            return "0.0.0"
    return str(read_install_stamp(repo_root()).get("baseVersion") or "0.0.0")


def _ensure_utf8() -> bool:
    """Force UTF-8 stdout/stderr to prevent UnicodeEncodeError crashes; True when a stream was repaired.

    The CLI prints box-drawing characters and the ☤ glyph in the setup wizard, doctor, and status
    banners; under a non-UTF-8 codec that raises before the command can even start (e.g.
    `hermes setup` on a fresh Pi).
    """
    repaired = False
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue
        try:
            if (getattr(stream, "encoding", "") or "").lower().replace("-", "") == "utf8":
                continue
            # Preferred: reconfigure in place, preserving object identity so code already holding
            # a reference to the old sys.stdout benefits from the repair too.
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(encoding="utf-8", errors="replace")
            else:
                # No reconfigure(): reopen the fd as UTF-8 (closefd=False keeps the original fd open).
                new_stream = open(stream.fileno(), "w", encoding="utf-8", errors="replace",  # windows-footgun: ok (stdout re-open for write, not a read)
                                  buffering=1, closefd=False)
                setattr(sys, stream_name, new_stream)
            repaired = True
        except (AttributeError, OSError, ValueError):
            pass
    return repaired


# Import repairs only this process's streams. Gateway, compute host, and test code import this
# package as a library; rewriting their os.environ would leak into every child they spawn, so the
# child-process UTF-8 hint is applied by the CLI entry point (hermes_cli.main.main) instead.
_stdio_repaired = _ensure_utf8()
