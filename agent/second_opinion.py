"""``/review second <provider:model>`` — a reproducible, read-only second opinion on one explicit route.

The packet is frozen before any model sees it: the repository HEAD, the selected diff, the named
tests with the result a command run in this session reported for them, the user's constraints, the
primary agent's latest answer and the route that wrote it. Every line carries an anchor (``D12``, ``T1``, ``C1``, ``P``) and the
packet id is the SHA-256 of its text, so a second route can be asked about the exact same
revision later (``--packet <id>``) even after the working tree moved.

The second route gets ONE tool-less completion — it cannot read, write or run anything — on the
route the user named: one physical attempt through the shared auxiliary request shaping, hooks and
usage accounting, with no retry, no smaller-cap re-send and no fallback provider. ``auto``/``moa``
(routes picked by policy) and agent-backed routes (``external_process`` providers, which run an
agent with its own workspace access; judged by the resolver's canonical name) are refused, as are sessions whose
terminal runs on a remote backend (the diff is read with local git). Nothing is sent without ``--yes``; ``--max-cost`` skips the
call when the estimate is above the cap or unknown. The primary agent, its model and its prompt
cache are untouched. The reply is parsed into agreements, disagreements and the cheapest check
that would discriminate between the two fixes; each claim is shown with the packet lines it cites,
and which tests never ran is computed from the packet, not taken from the model. A test counts as
run only when a command-running tool's output reports a result on a line naming exactly that test;
file reads and searches that merely mention the name do not, and a skip is reported but not executed.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

SUBCOMMAND = "second"

_MAX_DIFF_CHARS = 80_000
_PRIMARY_CHAR_CAP = 12_000
_TEST_EXCERPT_LINES = 40
_MAX_OUTPUT_TOKENS = 3_000
_SAFE_RANGE = re.compile(r"^[A-Za-z0-9_./~^@{}:+-]+$")
_ANCHOR = re.compile(r"^(P|D\d+|T\d+|C\d+)$")
# Tools whose output is a command's own output (a test run), not a file read or a search.
_COMMAND_TOOLS = frozenset({"terminal", "execute_code"})
# Match the runner's identity field, never arbitrary text in a failure reason or search hit.
_PYTEST_NODE = r"(?:[A-Za-z]:)?[^:\s]+(?:::[^:\s\[]+)+(?:\[.*?\])?"
_RUNNER_RECORDS = (
    re.compile(rf"(?P<name>{_PYTEST_NODE})\s+(?P<status>PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b"),
    re.compile(rf"(?P<status>FAILED|ERROR|PASSED)\s+(?P<name>{_PYTEST_NODE})(?=\s|$)"),
    re.compile(r"(?P<name>\w+)\s+\((?P<qualified>[\w.]+)\)\s+\.\.\. (?P<status>ok|FAIL|ERROR|skipped)\b"),
    re.compile(r"--- (?P<status>PASS|FAIL|SKIP): (?P<name>\S+)(?=\s|$)"),
)
# Results where the runner reported the test but never executed its body.
_NOT_EXECUTED = frozenset({"SKIPPED", "SKIP"})
# Provider names that pick a route by policy rather than naming one.
_SELECTION_POLICIES = frozenset({"auto", "moa"})
_TASK = "second_opinion"

USAGE = (
    "/review second <provider>:<model> [--diff <range>] [--test <id>]... "
    "[--constraint <text>]... [--packet <id>] [--max-cost <usd>] [--yes] [focus]"
)


def _t(key: str, **kwargs: Any) -> str:
    from agent.i18n import t
    return t(f"gateway.review.so_{key}", **kwargs)


def _refuse(key: str, **kwargs: Any) -> ValueError:
    return ValueError(_t(key, usage=USAGE, **kwargs))

_SYSTEM_PROMPT = (
    "You are a second, independent code reviewer. You get a frozen review packet: numbered diff lines (D<n>), "
    "tests with any captured output (T<n>), constraints (C<n>) and the primary agent's proposed fix (P). You "
    "have no tools; judge only from the packet. Propose your own fix, then compare it with the primary's. "
    "Cite packet anchors as evidence for every point; never invent anchors. Reply with ONE JSON object and "
    "nothing else, shaped exactly: {\"verdict\": str, \"second_fix\": str, \"agreements\": [{\"point\": str, "
    "\"evidence\": [anchor]}], \"disagreements\": [{\"point\": str, \"primary\": str, \"second\": str, "
    "\"evidence\": [anchor]}], \"cheapest_check\": {\"command\": str, \"why\": str, \"evidence\": [anchor]}}. "
    "The cheapest check is the single cheapest command or observation whose outcome tells which fix is right."
)


@dataclass(frozen=True)
class SecondOpinionRequest:
    """Parsed ``/review second`` arguments."""

    provider: str
    model: str
    diff_range: str = ""
    tests: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    packet_id: str = ""
    max_cost_usd: Optional[Decimal] = None
    confirmed: bool = False
    focus: str = ""


@dataclass(frozen=True)
class TestEvidence:
    test_id: str
    ran: bool
    excerpt: str = ""
    result: str = ""


@dataclass(frozen=True)
class FrozenPacket:
    repo: str
    head: str
    diff_range: str
    diff_lines: tuple[str, ...]
    tests: tuple[TestEvidence, ...]
    constraints: tuple[str, ...]
    primary: str
    focus: str = ""
    author_route: str = ""
    packet_id: str = field(default="", compare=False)

    def render(self) -> str:
        """The exact text the second route reads; its hash is the packet id."""
        def state(test: TestEvidence) -> str:
            if test.ran:
                return f"{test.result} in a command this session ran"
            if test.result:
                return f"{test.result} in a command this session ran (reported, not executed)"
            return "NOT RUN in this session (no runner output for it)"

        lines = [f"REPO {self.repo}", f"HEAD {self.head}", f"DIFF {self.diff_range or 'working tree vs HEAD'}",
                 f"PROPOSAL WRITTEN BY {self.author_route or 'unknown'}", ""]
        lines += ["[P] Primary agent's proposal:", self.primary, ""]
        lines += [f"[C{i}] {text}" for i, text in enumerate(self.constraints, 1)]
        for i, test in enumerate(self.tests, 1):
            lines.append(f"[T{i}] test {test.test_id}: {state(test)}")
            if test.excerpt:
                lines.append(test.excerpt)
        if self.focus:
            lines += ["", f"Reviewer focus from the user: {self.focus}"]
        lines += ["", "Diff:"]
        lines += [f"[D{i}] {text}" for i, text in enumerate(self.diff_lines, 1)]
        return "\n".join(lines)

    def anchors(self) -> dict[str, str]:
        """Anchor -> the packet text it points at (what a citation is shown with)."""
        out = {"P": _t("anchor_primary")}
        out.update({f"C{i}": text for i, text in enumerate(self.constraints, 1)})
        out.update({f"T{i}": _t("anchor_ran", test=t.test_id, result=t.result) if t.ran
                    else _t("anchor_skipped", test=t.test_id, result=t.result) if t.result
                    else _t("anchor_not_run", test=t.test_id) for i, t in enumerate(self.tests, 1)})
        out.update({f"D{i}": text for i, text in enumerate(self.diff_lines, 1)})
        return out


def is_second_opinion(arg: str) -> bool:
    """True when a ``/review`` argument selects the second-opinion mode."""
    words = (arg or "").split(maxsplit=1)
    return bool(words) and words[0].lower() == SUBCOMMAND


def parse_request(arg: str) -> SecondOpinionRequest:
    """Parse ``second <provider>:<model> [flags] [focus]``; ValueError carries the usage line."""
    try:
        words = shlex.split(arg or "")
    except ValueError as exc:
        raise _refuse("bad_quoting", error=exc) from None
    if len(words) < 2 or ":" not in words[1] or words[1].startswith("-"):
        raise _refuse("need_route")
    provider, _, model = words[1].partition(":")
    if not provider.strip() or not model.strip():
        raise _refuse("need_route")
    opts: dict[str, Any] = {"tests": [], "constraints": [], "focus": []}
    rest = iter(words[2:])
    for word in rest:
        if word == "--yes":
            opts["confirmed"] = True
        elif word in _VALUE_FLAGS:
            value = next(rest, None)
            if value is None:
                raise _refuse("needs_value", option=word)
            _VALUE_FLAGS[word](opts, value)
        elif word.startswith("--"):
            raise _refuse("unknown_option", option=word)
        else:
            opts["focus"].append(word)
    return SecondOpinionRequest(
        provider=provider.strip(), model=model.strip(), diff_range=opts.get("diff_range", ""),
        tests=tuple(opts["tests"]), constraints=tuple(opts["constraints"]), packet_id=opts.get("packet_id", ""),
        max_cost_usd=opts.get("max_cost_usd"), confirmed=bool(opts.get("confirmed")), focus=" ".join(opts["focus"]),
    )


def _set_diff(opts: dict[str, Any], value: str) -> None:
    if value.startswith("-") or not _SAFE_RANGE.match(value):
        raise _refuse("bad_diff", value=value)
    opts["diff_range"] = value


def _set_max_cost(opts: dict[str, Any], value: str) -> None:
    try:
        amount = Decimal(value.lstrip("$"))
    except InvalidOperation:
        raise _refuse("bad_max_cost", value=value) from None
    if amount < 0:
        raise _refuse("bad_max_cost", value=value)
    opts["max_cost_usd"] = amount


def _set_packet(opts: dict[str, Any], value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{12}", value):
        raise _refuse("bad_packet", value=value)
    opts["packet_id"] = value


_VALUE_FLAGS = {
    "--diff": _set_diff,
    "--test": lambda opts, value: opts["tests"].append(value),
    "--constraint": lambda opts, value: opts["constraints"].append(value),
    "--max-cost": _set_max_cost,
    "--packet": _set_packet,
}


# ── freezing ────────────────────────────────────────────────────────────────

def _text_of(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _primary_answer(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            text = _text_of(message).strip()
            if text:
                return text if len(text) <= _PRIMARY_CHAR_CAP else text[:_PRIMARY_CHAR_CAP] + "\n[... truncated ...]"
    raise _refuse("no_primary")


def _tool_names(messages: list[dict[str, Any]]) -> dict[str, str]:
    """tool_call_id -> the tool the assistant called."""
    names: dict[str, str] = {}
    for message in messages or []:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict) and call.get("id"):
                    names[str(call["id"])] = str((call.get("function") or {}).get("name") or "")
    return names


def _command_output(message: dict[str, Any]) -> str:
    """A command tool's printed output (the ``output`` field of its JSON result, else the raw text)."""
    text = _text_of(message)
    try:
        data = json.loads(text)
    except ValueError:
        return text
    return str(data.get("output") or "") if isinstance(data, dict) else text


def _test_evidence(test_id: str, messages: list[dict[str, Any]]) -> TestEvidence:
    """The newest result a command-running tool reported for ``test_id``; ``ran=False`` when none did.

    Only output of a command the session ran counts, and only a line naming exactly this test (not
    a longer name it prefixes, such as ``test_x_y`` for ``test_x``) WITH a runner result on it: a
    ``read_file`` of the test, a search hit or an ``echo`` of its name is not a run. A skip is
    reported (``result``) but not executed (``ran=False``)."""
    names = _tool_names(messages)
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        if (message.get("name") or names.get(str(message.get("tool_call_id") or ""))) not in _COMMAND_TOOLS:
            continue
        lines = _command_output(message).splitlines()
        for i in reversed(range(len(lines))):
            line = lines[i].strip()
            for record in _RUNNER_RECORDS:
                match = record.match(line)
                if not match:
                    continue
                name = match["name"]
                if test_id not in (name, name.rsplit("::", 1)[-1], match.groupdict().get("qualified")):
                    continue
                start = max(0, i - 5)
                result = match["status"].upper()
                return TestEvidence(test_id, result not in _NOT_EXECUTED,
                                    "\n".join(lines[start:start + _TEST_EXCERPT_LINES]), result)
    return TestEvidence(test_id, False)


def _git(cwd: Path, args: list[str]) -> str:
    """Hardened ``git`` in *cwd* (repo config never executes code); ValueError on failure."""
    from agent.context_references import _run_quiet
    from hermes_cli._subprocess_compat import harden_git_argv, workspace_git

    guarded = workspace_git(cwd)
    if guarded is None:
        raise _refuse("git_failed", path=cwd, error="git unavailable")
    git, env = guarded
    result = _run_quiet([git, *harden_git_argv(args)], cwd, 30, env=env)
    if result.returncode != 0:
        raise _refuse("git_failed", path=cwd, error=(result.stderr or "").strip()[:300])
    return result.stdout


def session_workspace() -> Path:
    """The session's working directory, when Hermes can read its repository with local git.

    A docker/ssh/modal/... terminal backend runs the session's commands somewhere else, so the
    local path may be a different (or no) checkout: refuse instead of freezing the wrong tree."""
    from agent.runtime_cwd import resolve_agent_cwd
    from terminal_backends.terminal_scope import terminal_env
    from tools.terminal_tool import _ensure_terminal_env_bridged

    _ensure_terminal_env_bridged()
    backend = (terminal_env("TERMINAL_ENV", "local") or "local").strip().lower()
    if backend != "local":
        raise _refuse("remote_backend", backend=backend)
    return resolve_agent_cwd()


def freeze_packet(request: SecondOpinionRequest, messages: list[dict[str, Any]], cwd: Path,
                  author_route: str = "") -> FrozenPacket:
    """Snapshot HEAD, the selected diff, test evidence, constraints and the primary's answer."""
    repo = Path(_git(cwd, ["rev-parse", "--show-toplevel"]).strip())
    head = _git(repo, ["rev-parse", "HEAD"]).strip()
    diff = _git(repo, ["diff", "--no-color", *([request.diff_range] if request.diff_range else ["HEAD"]), "--"])
    if not diff.strip():
        raise _refuse("empty_diff", diff=request.diff_range or _t("working_tree"))
    if len(diff) > _MAX_DIFF_CHARS:
        raise _refuse("diff_too_large", size=f"{len(diff):,}", limit=f"{_MAX_DIFF_CHARS:,}")
    packet = FrozenPacket(
        repo=str(repo), head=head, diff_range=request.diff_range, diff_lines=tuple(diff.splitlines()),
        tests=tuple(_test_evidence(t, messages) for t in request.tests), constraints=request.constraints,
        primary=_primary_answer(messages), focus=request.focus, author_route=author_route,
    )
    return _with_id(packet)


def _with_id(packet: FrozenPacket) -> FrozenPacket:
    return replace(packet, packet_id=hashlib.sha256(packet.render().encode("utf-8")).hexdigest()[:12])


def _packet_from_dict(data: dict[str, Any]) -> FrozenPacket:
    return FrozenPacket(
        repo=str(data["repo"]), head=str(data["head"]), diff_range=str(data["diff_range"]),
        diff_lines=tuple(str(x) for x in data["diff_lines"]),
        tests=tuple(TestEvidence(str(t["test_id"]), bool(t["ran"]), str(t.get("excerpt") or ""), str(t.get("result") or ""))
                    for t in data["tests"]),
        constraints=tuple(str(x) for x in data["constraints"]), primary=str(data["primary"]),
        focus=str(data.get("focus") or ""), author_route=str(data.get("author_route") or ""),
    )


def _packet_dir() -> Path:
    from hermes_constants import get_hermes_home, mkdir_under_hermes_home
    return mkdir_under_hermes_home(get_hermes_home() / "cache" / "second_opinion")


def save_packet(packet: FrozenPacket) -> Path:
    """Publish a NEW packet atomically (readers never see a partial file). Loaded packets are never
    written back: the file is the only copy of a revision the tree may no longer have."""
    from utils.files import atomic_json_write

    path = _packet_dir() / f"{packet.packet_id}.json"
    atomic_json_write(path, asdict(packet), indent=1)
    return path


def load_packet(packet_id: str) -> FrozenPacket:
    path = _packet_dir() / f"{packet_id}.json"
    try:
        packet = _with_id(_packet_from_dict(json.loads(path.read_text(encoding="utf-8-sig"))))
    except (OSError, ValueError, KeyError, TypeError):
        raise _refuse("packet_missing", packet_id=packet_id) from None
    if packet.packet_id != packet_id:
        raise _refuse("packet_tampered", packet_id=packet_id)
    return packet


# ── consent ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Estimate:
    input_tokens: int
    output_tokens: int
    cost_usd: Optional[Decimal]
    label: str


def estimate(request: SecondOpinionRequest, packet: FrozenPacket) -> Estimate:
    from agent.model_metadata import estimate_tokens_rough
    from agent.usage_pricing import CanonicalUsage, estimate_usage_cost

    tokens = estimate_tokens_rough(_SYSTEM_PROMPT) + estimate_tokens_rough(packet.render())
    cost = estimate_usage_cost(request.model, CanonicalUsage(input_tokens=tokens, output_tokens=_MAX_OUTPUT_TOKENS),
                               provider=request.provider)
    amount = cost.amount_usd
    return Estimate(tokens, _MAX_OUTPUT_TOKENS, amount, _t("cost_unknown") if amount is None else _t("cost_up_to", cost=cost.label))


def consent_refusal(request: SecondOpinionRequest, est: Estimate) -> str:
    """Why the call must not be sent, or ``""`` when the user consented within budget."""
    if request.max_cost_usd is not None:
        if est.cost_usd is None:
            return _t("reason_cost_unknown", cap=request.max_cost_usd)
        if est.cost_usd > request.max_cost_usd:
            return _t("reason_over_cap", estimate=est.label, cap=request.max_cost_usd)
    if not request.confirmed:
        return _t("reason_consent")
    return ""


def _primary_route(parent_agent) -> str:
    provider = str(getattr(parent_agent, "provider", "") or "").strip()
    model = str(getattr(parent_agent, "model", "") or "").strip()
    return f"{provider}:{model}" if provider else (model or "unknown")


def _bare_model(route: str) -> str:
    """``openrouter:anthropic/x-1`` and ``x-1`` name the same model."""
    model = route.partition(":")[2] if ":" in route else route
    return model.rsplit("/", 1)[-1].strip().lower()


def _same_model_note(request: SecondOpinionRequest, packet: FrozenPacket) -> list[str]:
    """A warning when the second route runs the model that wrote the proposal: not an independent opinion."""
    if packet.author_route and _bare_model(packet.author_route) == _bare_model(request.model):
        return ["  " + _t("same_model", route=packet.author_route)]
    return []


def _packet_line(packet: FrozenPacket) -> str:
    unrun = sum(1 for t in packet.tests if not t.ran)
    return _t("packet_line", packet_id=packet.packet_id, head=packet.head[:12], diff=packet.diff_range or _t("working_tree"),
              lines=len(packet.diff_lines), tests=len(packet.tests), unrun=unrun)


def render_skipped(request: SecondOpinionRequest, packet: FrozenPacket, est: Estimate, reason: str, primary: str) -> str:
    return "\n".join([
        _t("skipped", reason=reason),
        "  " + _t("route_line", route=f"{request.provider}:{request.model}", primary=primary),
        *_same_model_note(request, packet),
        "  " + _t("would_send", packet=_packet_line(packet)),
        "  " + _t("size_line", tokens_in=f"{est.input_tokens:,}", tokens_out=f"{est.output_tokens:,}", cost=est.label),
        "  " + _t("frozen_line", packet_id=packet.packet_id),
    ])


# ── the call and the report ─────────────────────────────────────────────────

def refuse_agent_backed_route(request: SecondOpinionRequest) -> None:
    """Only one concrete, plain completion endpoint can promise packet-only review. The name is
    judged in the form the resolver will use (lower-cased, aliases applied), so ``Copilot-ACP``
    cannot slip past a check made on ``copilot-acp``. ``auto``/``moa`` pick routes by policy, so
    they are refused. An ``external_process`` provider runs an agent (ACP) in the session workspace
    with its own file bridge, so leaving out ``tools`` would not stop it reading a newer tree or
    writing files: refused before resolving (resolving starts the process)."""
    from agent.auxiliary_client import _normalize_aux_provider
    from hermes_cli.auth import PROVIDER_REGISTRY
    from providers import get_provider_profile

    route = f"{request.provider}:{request.model}"
    canonical = _normalize_aux_provider(request.provider)
    if canonical in _SELECTION_POLICIES:
        raise _refuse("not_concrete", route=route)
    kinds = {getattr(get_provider_profile(canonical), "auth_type", ""),
             getattr(PROVIDER_REGISTRY.get(canonical), "auth_type", "")}
    if "external_process" in kinds:
        raise _refuse("agent_route", route=route)


def _single_attempt(provider: str, model: str, messages: list[dict[str, Any]]) -> Any:
    """Exactly one physical request on exactly the named route, through the shared auxiliary request
    shaping (per-model token field, api_mode), ``pre/post_auxiliary_call`` hooks and usage accounting
    — but none of ``call_llm``'s transient retries, recovery ladder or fallback providers, and not
    the shared create path's second sends either (a credit-limited 402 re-sent with a smaller cap,
    a rejected stream re-sent plain): the route's first answer, or its error, is the result. The
    route must resolve first, so the unavailable-client fallbacks never substitute another provider."""
    from agent import auxiliary_client as aux

    if aux.resolve_provider_client(provider, model=model)[0] is None:
        raise _refuse("route_missing", route=f"{provider}:{model}")
    with aux._relay_aux_call_scope((_TASK,), {}):
        req, _, _ = aux._plan_aux_call(
            _TASK, async_mode=False, provider=provider, model=model, base_url=None, api_key=None,
            main_runtime=None, messages=messages, temperature=None, max_tokens=_MAX_OUTPUT_TOKENS, tools=None,
            timeout=None, extra_body=None, reasoning_config=None, extra_headers=None, api_mode=None, route_info=None,
        )
        client, via = req.client, req.request_provider
        response = aux._relay_sync_completion(
            client, req.kwargs, provider=via, api_mode=req.resolved_api_mode,
            # force_stream whenever this send streams: that mode surfaces a rejected stream instead of re-sending.
            create=lambda body: aux._create_with_progress_once(
                client, body, _TASK, provider=via,
                force_stream=aux._aux_progress_active()
                or aux._provider_requires_stream(via, req.base_info or req.resolved_base_url)),
        )
        return aux._validate_llm_response(response, _TASK, provider=via, base_url=req.base_info, client=client)


def call_route(request: SecondOpinionRequest, packet: FrozenPacket) -> str:
    """One tool-less completion on exactly the named route (one attempt, no fallback)."""
    from agent.auxiliary_client import extract_content_or_reasoning

    refuse_agent_backed_route(request)
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": packet.render()}]
    return extract_content_or_reasoning(_single_attempt(request.provider, request.model, messages))


def _parse_reply(text: str) -> dict[str, Any]:
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`").split("\n", 1)[-1]
    start, end = body.find("{"), body.rfind("}")
    try:
        data = json.loads(body[start:end + 1]) if 0 <= start < end else None
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise _refuse("bad_reply")
    return data


def _cite(evidence: Any, anchors: dict[str, str]) -> tuple[list[str], list[str]]:
    linked, unknown = [], []
    for raw in evidence if isinstance(evidence, list) else []:
        anchor = str(raw).strip().strip("[]")
        (linked if _ANCHOR.match(anchor) and anchor in anchors else unknown).append(anchor)
    return linked, unknown


def _evidence_line(evidence: Any, anchors: dict[str, str], unlinked: list[str]) -> str:
    linked, unknown = _cite(evidence, anchors)
    unlinked.extend(unknown)
    if not linked:
        return "      " + _t("no_evidence")
    shown = [f"{a} `{anchors[a][:100]}`" if a.startswith("D") else f"{a} {anchors[a][:100]}" for a in linked]
    return "      " + _t("evidence", items="; ".join(shown))


def _items(reply: dict[str, Any], key: str) -> list[dict[str, Any]]:
    raw = reply.get(key)
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def render_report(request: SecondOpinionRequest, packet: FrozenPacket, reply: dict[str, Any], primary: str) -> str:
    anchors = packet.anchors()
    unlinked: list[str] = []
    none_given = _t("none_given")
    out = [
        _t("report_header", route=f"{request.provider}:{request.model}", primary=primary),
        *_same_model_note(request, packet),
        "  " + _packet_line(packet),
        "",
        _t("verdict", text=str(reply.get("verdict") or none_given).strip()),
        _t("second_fix", text=str(reply.get("second_fix") or none_given).strip()),
        "",
        _t("agreements"),
    ]
    agreements = _items(reply, "agreements")
    for item in agreements:
        out += [f"  ✓ {item.get('point', '')}", _evidence_line(item.get("evidence"), anchors, unlinked)]
    out += [] if agreements else ["  " + _t("none")]
    out.append(_t("disagreements"))
    disagreements = _items(reply, "disagreements")
    for item in disagreements:
        out += [f"  ✗ {item.get('point', '')}", "      " + _t("primary_said", text=item.get("primary", "")),
                "      " + _t("second_said", text=item.get("second", "")), _evidence_line(item.get("evidence"), anchors, unlinked)]
    out += [] if disagreements else ["  " + _t("none")]
    raw_check = reply.get("cheapest_check")
    check: dict[str, Any] = raw_check if isinstance(raw_check, dict) else {}
    out += ["", _t("check", command=check.get("command") or none_given)]
    if check.get("why"):
        out.append("      " + _t("why", text=check["why"]))
    out.append(_evidence_line(check.get("evidence"), anchors, unlinked))
    if unrun := [t.test_id for t in packet.tests if not t.ran]:
        out += ["", _t("unrun", tests=", ".join(unrun))]
    if unlinked:
        out += ["", _t("unlinked", anchors=", ".join(sorted(set(unlinked))))]
    out += ["", _t("reask", packet_id=packet.packet_id)]
    return "\n".join(out)


def run_second_opinion(parent_agent, messages: list[dict[str, Any]], arg: str) -> str:
    """Parse, freeze, gate on consent, then (only then) call the second route. Returns the note to show.
    ValueError carries user-facing refusals (bad arguments, nothing to review, route unavailable)."""
    from agent.message_metadata import data_use_requirement

    request = parse_request(arg)
    if data_use_requirement(messages):
        raise _refuse("data_use")
    refuse_agent_backed_route(request)
    primary = _primary_route(parent_agent)
    if request.packet_id:
        packet = load_packet(request.packet_id)
    else:
        packet = freeze_packet(request, messages, session_workspace(), author_route=primary)
        save_packet(packet)
    est = estimate(request, packet)
    if reason := consent_refusal(request, est):
        return render_skipped(request, packet, est, reason, primary)
    return render_report(request, packet, _parse_reply(call_route(request, packet)), primary)
