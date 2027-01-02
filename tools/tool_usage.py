"""Read-only tool usage analytics over Hermes' canonical session history."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from typing import Any

PRUNE_THRESHOLD = 10


def _history(db: Any, sessions: list[dict]) -> Iterator[dict[str, Any]]:
    from persistence.conversation.messages import TranscriptRead, TranscriptView

    for session in sessions:
        after = None
        while True:
            request = TranscriptRead(view=TranscriptView.ALL, limit=256, after_id=after)
            rows = db.messages.read_transcript(session["id"], request)
            for row in rows:
                if row.role in ("assistant", "tool"):
                    yield row.as_wire_row()
            if len(rows) < 256:
                break
            after = rows[-1].id


def _messages(db: Any, history: list[dict]) -> Iterator[dict[str, Any]]:
    current_session = None
    names: dict[str, str] = {}
    for row in _history(db, history):
        if row["session_id"] != current_session:
            names.clear()
            current_session = row["session_id"]
        if row["role"] == "assistant":
            calls = row["tool_calls"]
            for call in calls if isinstance(calls, list) else []:
                function = call.get("function") if isinstance(call, dict) else None
                name = function.get("name") if isinstance(function, dict) else None
                if not isinstance(name, str) or not name:
                    continue
                if isinstance(call.get("id"), str):
                    names[call["id"]] = name
                yield {**row, "tool_name": name, "content": ""}
        else:
            name = row["tool_name"] or names.get(row["tool_call_id"])
            if name:
                yield {**row, "tool_name": name}


def _usage(db: Any, history: list[dict]) -> dict[str, dict[str, int]]:
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    failures, tokens, sessions = Counter(), Counter(), defaultdict(set)
    for row in _messages(db, history):
        name, sid = row["tool_name"], row["session_id"]
        counts[(sid, name)][row["role"]] += 1
        sessions[name].add(sid)
        if row["role"] != "tool":
            continue
        content = row.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content)
        try:
            payload = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            payload = None
        failed = content.startswith("[TOOL_ERROR]") or (
            isinstance(payload, dict) and (bool(payload.get("error")) or payload.get("success") is False)
        )
        failures[name] += int(failed)
        tokens[name] += len(content) // 4
    calls = Counter()
    # Same calls have two persisted representations. Reconcile PER session, as InsightsEngine does.
    for (_, name), roles in counts.items():
        calls[name] += max(roles["assistant"], roles["tool"])
    return {
        name: {"calls": count, "failures": failures[name], "estimated_output_tokens": tokens[name],
               "sessions": len(sessions[name])}
        for name, count in calls.items()
    }


def tool_summary(db: Any) -> dict[str, Any]:
    tools = _usage(db, db.usage_analytics.insight_sessions(started_since=0))
    return {
        "total_calls": sum(v["calls"] for v in tools.values()),
        "tools": [{"tool": n, **v} for n, v in sorted(tools.items(), key=lambda x: (-x[1]["calls"], x[0]))],
    }


def _toolsets() -> tuple[str, dict[str, set[str]]]:
    from hermes_cli.config import load_config_readonly
    from hermes_cli.tools_config import _get_platform_tools
    from tools.toolsets import TOOLSETS, resolve_toolset

    enabled = _get_platform_tools(load_config_readonly(), "cli")
    return "cli", {name: set(resolve_toolset(name)) if name in TOOLSETS else set() for name in sorted(enabled)}


def generate_prune_diff(db: Any) -> dict[str, Any]:
    platform, groups = _toolsets()
    history = db.usage_analytics.insight_sessions(started_since=0, source=platform)
    observed = len(history)
    if observed < PRUNE_THRESHOLD:
        return {
            "platform": platform, "suggestions": [], "toolsets": [],
            "diff_hint": f"Not enough {platform} session history for pruning ({observed}/{PRUNE_THRESHOLD}). No configuration changed.",
        }
    usage = _usage(db, history)
    universe = set().union(*groups.values()) if groups else set()
    cold = [name for name, members in sorted(groups.items()) if members and all(
        usage.get(tool, {}).get("sessions", 0) < PRUNE_THRESHOLD for tool in members)]
    suggestions = [{"tool": t, "sessions": usage.get(t, {}).get("sessions", 0)} for t in sorted(universe)
                   if usage.get(t, {}).get("sessions", 0) < PRUNE_THRESHOLD]
    return {
        "platform": platform, "suggestions": suggestions, "toolsets": cold,
        "diff_hint": "Suggestions only; no configuration was changed.\n"
        f"platform_toolsets:\n  {platform}:\n" + "".join(f"    - {name}\n" for name in groups) +
        ("\n# Cold toolsets to consider removing:\n" + "".join(f"#   - {name}\n" for name in cold) if cold else ""),
    }


def _open_db():
    from hermes_constants import get_hermes_home
    from contextlib import nullcontext
    from persistence_assembly import open_persistence_reader, profile_scope, store_exists

    scope = profile_scope(home=get_hermes_home())
    return open_persistence_reader(scope.profile_dir) if store_exists(scope) else nullcontext(None)


def is_enabled() -> bool:
    from hermes_cli.config import load_config_readonly

    tools = load_config_readonly().get("tools")
    return isinstance(tools, dict) and tools.get("analytics") is True


def cmd_analytics(args=None) -> None:
    if not is_enabled():
        print("Tool analytics are disabled. Set tools.analytics: true in config.yaml.")
        return
    with _open_db() as db:
        if db is None:
            print("No session history found.")
            return
        report = tool_summary(db)
        print(f"Tool usage from existing session history ({report['total_calls']} calls)")
        for item in report["tools"]:
            print(f"  {item['tool']}: {item['calls']} calls, {item['failures']} failures, "
                  f"~{item['estimated_output_tokens']} estimated output tokens, {item['sessions']} sessions")


def cmd_prune(args=None) -> None:
    if not is_enabled():
        print("Tool analytics are disabled. Set tools.analytics: true in config.yaml.")
        return
    with _open_db() as db:
        if db is None:
            print("No session history found; no configuration changed.")
            return
        report = generate_prune_diff(db)
        for item in report["suggestions"]:
            print(f"  {item['tool']}: used in {item['sessions']} recorded sessions")
        print(report["diff_hint"])
        print("Cold toolsets: " + (", ".join(report["toolsets"]) or "none"))
