#!/usr/bin/env python3
"""FSSS e2e on sh1k1 — real components, simulated PAOYING outage.

Primary  = custom endpoint on a dead port (127.0.0.1:9)  → real connection-refused.
Fallback = the real local llama-server (127.0.0.1:8080, Qwen3.5-4B).

Exercised for real: config load, HTTP failure, error classifier, fsss state machine,
_fsss_count_availability_failure hook (+ arm notice), _on_primary_route / find_chain_entry
pre-bind decisions, restore_primary_runtime hold gate, fallback inference, the CLI
status/deactivate surface, and the fresh-cycle counter reset after deactivate.

Run: .venv/bin/python tests/e2e_fsss_local.py   (from the repo root)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

E2E_HOME = os.path.expanduser("~/.hermes/cache/scratch/fsss-e2e")
os.environ["HERMES_HOME"] = E2E_HOME

DEAD_BASE = "http://127.0.0.1:9/v1"
DEAD_MODEL = "dead-primary"
LIVE_BASE = "http://127.0.0.1:8080/v1"

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def main() -> int:
    from openai import OpenAI

    from agent import fsss
    from agent import agent_runtime_helpers as helpers
    from agent.chat_completion_helpers import _fsss_count_availability_failure
    from agent.error_classifier import classify_api_error
    from hermes_cli.config import load_config

    cfg = load_config()
    chain = cfg.get("fallback_providers") or []
    check("config: fallback chain loaded from e2e home", len(chain) == 1, f"{len(chain)} entries")
    entry = chain[0]
    live_model = str(entry.get("model") or "")
    check("config: fallback entry is the local 4B", LIVE_BASE in str(entry.get("base_url")),
          f"{entry.get('provider')} {live_model[:40]}")

    class StubAgent:
        """Enough surface for the FSSS hooks; notices are captured, not displayed."""

        def __init__(self, chain_, *, on_primary=True, fallback_activated=False):
            self.provider = "custom"
            self.model = DEAD_MODEL
            self.base_url = DEAD_BASE
            self._primary_runtime = (
                {"provider": "custom", "model": DEAD_MODEL, "base_url": DEAD_BASE}
                if on_primary else {"provider": "custom", "model": "", "base_url": ""}
            )
            self._fallback_chain = chain_
            self._user_turn_count = 1
            self._fallback_activated = fallback_activated
            self._fallback_index = 0
            self._hidden_fallback_notice = None
            self.notices: list[str] = []

        def _emit_status_kind(self, kind, text, origin=None):
            self.notices.append(str(getattr(text, "text", text)))

        def __getattr__(self, name):
            return None

    def real_primary_failure():
        """One real HTTP attempt at the dead primary; return the classified reason."""
        client = OpenAI(base_url=DEAD_BASE, api_key="e2e", timeout=5, max_retries=0)
        exc = None
        try:
            client.chat.completions.create(
                model=DEAD_MODEL, messages=[{"role": "user", "content": "ping"}])
        except Exception as e:  # any transport error is the point
            exc = e
        if exc is None:
            raise SystemExit("FSSS e2e: dead port answered?! unexpected")
        cls = classify_api_error(exc, provider="custom", model=DEAD_MODEL, base_url=DEAD_BASE)
        return exc, cls

    agent = StubAgent(chain)

    # ── Turns 1-2: real failures count; turn 2 arms (trigger=2) ──────────────
    for turn in (1, 2):
        exc, cls = real_primary_failure()
        availability = fsss.is_availability_reason(cls.reason)
        check(f"turn {turn}: real connection error classifies as availability",
              availability, f"{type(exc).__name__} → {cls.reason}")
        _fsss_count_availability_failure(
            agent, entry, cls.reason, DEAD_MODEL, "custom", live_model, "custom")
        st = fsss.status()
        check(f"turn {turn}: streak counted in real state file",
              st["consecutive_failures"] == turn, f"streak {st['consecutive_failures']}/{st['trigger_failures']}")

    st = fsss.status()
    check("window ARMED at threshold", st["active"], f"remaining {st['remaining_seconds']:.0f}s")
    route = st.get("sticky_route") or {}
    check("sticky route persisted = fallback entry",
          route.get("provider") == "custom" and route.get("model") == live_model
          and LIVE_BASE.rstrip("/") in str(route.get("base_url", "")),
          f"{route.get('provider')} {str(route.get('model'))[:36]}")
    check("arm notice announced", any("FSSS armed" in n for n in agent.notices),
          agent.notices[-1][:80] if agent.notices else "none")

    # ── Turn 3: window open — decisions must skip the dead primary ──────────
    from agent.fallback_cooldown import _on_primary_route

    check("turn 3: agent detected on primary route", _on_primary_route(agent))
    matched = fsss.find_chain_entry(agent._fallback_chain, fsss.sticky_route())
    check("turn 3: sticky route matches a chain entry", matched is entry)
    check("turn 3: hold gate active", helpers._fsss_holds_route(agent))
    mid_session = StubAgent(chain, on_primary=False, fallback_activated=True)
    check("turn 3: restore_primary_runtime held (no primary-first restore)",
          helpers.restore_primary_runtime(mid_session) is False)

    # Real inference on the sticky route proves the window serves prompts.
    t0 = time.time()
    live = OpenAI(base_url=LIVE_BASE, api_key="e2e", timeout=120, max_retries=0)
    resp = live.chat.completions.create(
        model=live_model,
        messages=[{"role": "user", "content": "Reply with exactly one word: PONG"}],
    )
    text = (resp.choices[0].message.content or "").strip()
    check("turn 3: sticky route serves real inference", bool(text),
          f"{text[:40]!r} in {time.time() - t0:.1f}s")

    # ── CLI surface on the same home ─────────────────────────────────────────
    env = {**os.environ, "HERMES_HOME": E2E_HOME}
    status = subprocess.run(["hermes", "fallback", "sticky", "status"],
                            capture_output=True, text=True, timeout=120, env=env, check=False)
    check("CLI: status shows ARMED + route", status.returncode == 0
          and "ARMED" in status.stdout and live_model[:20] in status.stdout,
          status.stdout.strip().splitlines()[5].strip() if len(status.stdout.splitlines()) > 5 else "")
    deact = subprocess.run(["hermes", "fallback", "sticky", "deactivate"],
                           capture_output=True, text=True, timeout=120, env=env, check=False)
    check("CLI: deactivate clears window", deact.returncode == 0 and "cleared" in deact.stdout.lower(),
          "")
    st = fsss.status()
    check("state: window closed, streak reset", not st["active"] and st["consecutive_failures"] == 0,
          f"active={st['active']} streak={st['consecutive_failures']}")

    # ── Fresh cycle after deactivate ─────────────────────────────────────────
    _, cls = real_primary_failure()
    _fsss_count_availability_failure(agent, entry, cls.reason, DEAD_MODEL, "custom", live_model, "custom")
    st = fsss.status()
    check("fresh cycle: new streak starts at 1", st["consecutive_failures"] == 1 and not st["active"],
          f"streak {st['consecutive_failures']}")

    failed = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{'ALL PASS' if not failed else 'FAILURES: ' + ', '.join(failed)}"
          f"  ({len(RESULTS) - len(failed)}/{len(RESULTS)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())