"""``/review second <provider:model>`` — a reproducible, read-only second opinion on one explicit route.

The packet is frozen before any model sees it: the repository HEAD, the selected diff, the named
tests with whatever output this session already captured for them, the user's constraints and the
primary agent's latest answer. Every line carries an anchor (``D12``, ``T1``, ``C1``, ``P``) and the
packet id is the SHA-256 of its text, so a second route can be asked about the exact same
revision later (``--packet <id>``) even after the working tree moved.

The second route gets ONE tool-less completion — it cannot read, write or run anything — on the
route the user named, called directly (no auxiliary fallback chain, so a failing route never
silently spends on another provider). Nothing is sent without ``--yes``; ``--max-cost`` skips the
call when the estimate is above the cap or unknown. The primary agent, its model and its prompt
cache are untouched. The reply is parsed into agreements, disagreements and the cheapest check
that would discriminate between the two fixes; each claim is shown with the packet lines it cites,
and which tests never ran is computed from the packet, not taken from the model.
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

USAGE = (
    "Usage: /review second <provider>:<model> [--diff <range>] [--test <id>]... "
    "[--constraint <text>]... [--packet <id>] [--max-cost <usd>] [--yes] [focus]"
)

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
    packet_id: str = field(default="", compare=False)

    def render(self) -> str:
        """The exact text the second route reads; its hash is the packet id."""
        lines = [f"REPO {self.repo}", f"HEAD {self.head}", f"DIFF {self.diff_range or 'working tree vs HEAD'}", ""]
        lines += ["[P] Primary agent's proposal:", self.primary, ""]
        lines += [f"[C{i}] {text}" for i, text in enumerate(self.constraints, 1)]
        for i, test in enumerate(self.tests, 1):
            state = "output captured in session" if test.ran else "NOT RUN in this session (no output captured)"
            lines.append(f"[T{i}] test {test.test_id}: {state}")
            if test.excerpt:
                lines.append(test.excerpt)
        if self.focus:
            lines += ["", f"Reviewer focus from the user: {self.focus}"]
        lines += ["", "Diff:"]
        lines += [f"[D{i}] {text}" for i, text in enumerate(self.diff_lines, 1)]
        return "\n".join(lines)

    def anchors(self) -> dict[str, str]:
        """Anchor -> the packet text it points at (what a citation is shown with)."""
        out = {"P": "primary proposal"}
        out.update({f"C{i}": text for i, text in enumerate(self.constraints, 1)})
        out.update({f"T{i}": f"{t.test_id} ({'ran' if t.ran else 'not run'})" for i, t in enumerate(self.tests, 1)})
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
        raise ValueError(f"{exc}. {USAGE}") from None
    if len(words) < 2 or ":" not in words[1] or words[1].startswith("-"):
        raise ValueError(f"Name the second route explicitly. {USAGE}")
    provider, _, model = words[1].partition(":")
    if not provider.strip() or not model.strip():
        raise ValueError(f"Name the second route explicitly. {USAGE}")
    opts: dict[str, Any] = {"tests": [], "constraints": [], "focus": []}
    rest = iter(words[2:])
    for word in rest:
        if word == "--yes":
            opts["confirmed"] = True
        elif word in _VALUE_FLAGS:
            value = next(rest, None)
            if value is None:
                raise ValueError(f"{word} needs a value. {USAGE}")
            _VALUE_FLAGS[word](opts, value)
        elif word.startswith("--"):
            raise ValueError(f"Unknown option {word}. {USAGE}")
        else:
            opts["focus"].append(word)
    return SecondOpinionRequest(
        provider=provider.strip(), model=model.strip(), diff_range=opts.get("diff_range", ""),
        tests=tuple(opts["tests"]), constraints=tuple(opts["constraints"]), packet_id=opts.get("packet_id", ""),
        max_cost_usd=opts.get("max_cost_usd"), confirmed=bool(opts.get("confirmed")), focus=" ".join(opts["focus"]),
    )


def _set_diff(opts: dict[str, Any], value: str) -> None:
    if value.startswith("-") or not _SAFE_RANGE.match(value):
        raise ValueError(f"--diff takes a revision or range such as HEAD~1 or main...HEAD, not {value!r}.")
    opts["diff_range"] = value


def _set_max_cost(opts: dict[str, Any], value: str) -> None:
    try:
        amount = Decimal(value.lstrip("$"))
    except InvalidOperation:
        raise ValueError(f"--max-cost takes a dollar amount, not {value!r}.") from None
    if amount < 0:
        raise ValueError("--max-cost cannot be negative.")
    opts["max_cost_usd"] = amount


def _set_packet(opts: dict[str, Any], value: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{12}", value):
        raise ValueError(f"--packet takes the 12-character id a previous second opinion printed, not {value!r}.")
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
    raise ValueError("No primary answer to compare yet — ask the primary agent for a fix first.")


def _test_evidence(test_id: str, messages: list[dict[str, Any]]) -> TestEvidence:
    """The newest tool output that mentions ``test_id``; ``ran=False`` when none does."""
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        lines = _text_of(message).splitlines()
        hit = next((i for i, line in enumerate(lines) if test_id in line), None)
        if hit is not None:
            start = max(0, hit - 5)
            return TestEvidence(test_id, True, "\n".join(lines[start:start + _TEST_EXCERPT_LINES]))
    return TestEvidence(test_id, False)


def _git(cwd: Path, args: list[str]) -> str:
    """Hardened ``git`` in *cwd* (repo config never executes code); ValueError on failure."""
    from agent.context_references import _run_quiet
    from hermes_cli._subprocess_compat import harden_git_argv, workspace_git

    guarded = workspace_git(cwd)
    if guarded is None:
        raise ValueError(f"git is unavailable for {cwd}.")
    git, env = guarded
    result = _run_quiet([git, *harden_git_argv(args)], cwd, 30, env=env)
    if result.returncode != 0:
        raise ValueError(f"git {' '.join(args[:2])} failed in {cwd}: {(result.stderr or '').strip()[:300]}")
    return result.stdout


def freeze_packet(request: SecondOpinionRequest, messages: list[dict[str, Any]], cwd: Path) -> FrozenPacket:
    """Snapshot HEAD, the selected diff, test evidence, constraints and the primary's answer."""
    repo = Path(_git(cwd, ["rev-parse", "--show-toplevel"]).strip())
    head = _git(repo, ["rev-parse", "HEAD"]).strip()
    diff = _git(repo, ["diff", "--no-color", *([request.diff_range] if request.diff_range else ["HEAD"]), "--"])
    if not diff.strip():
        raise ValueError(f"Nothing to review: the diff ({request.diff_range or 'working tree vs HEAD'}) is empty.")
    if len(diff) > _MAX_DIFF_CHARS:
        raise ValueError(f"The diff is {len(diff):,} characters (limit {_MAX_DIFF_CHARS:,}); "
                         "narrow it with --diff <range>.")
    packet = FrozenPacket(
        repo=str(repo), head=head, diff_range=request.diff_range, diff_lines=tuple(diff.splitlines()),
        tests=tuple(_test_evidence(t, messages) for t in request.tests), constraints=request.constraints,
        primary=_primary_answer(messages), focus=request.focus,
    )
    return _with_id(packet)


def _with_id(packet: FrozenPacket) -> FrozenPacket:
    return replace(packet, packet_id=hashlib.sha256(packet.render().encode("utf-8")).hexdigest()[:12])


def _packet_from_dict(data: dict[str, Any]) -> FrozenPacket:
    return FrozenPacket(
        repo=str(data["repo"]), head=str(data["head"]), diff_range=str(data["diff_range"]),
        diff_lines=tuple(str(x) for x in data["diff_lines"]),
        tests=tuple(TestEvidence(str(t["test_id"]), bool(t["ran"]), str(t.get("excerpt") or "")) for t in data["tests"]),
        constraints=tuple(str(x) for x in data["constraints"]), primary=str(data["primary"]),
        focus=str(data.get("focus") or ""),
    )


def _packet_dir() -> Path:
    from hermes_constants import get_hermes_home, mkdir_under_hermes_home
    return mkdir_under_hermes_home(get_hermes_home() / "cache" / "second_opinion")


def save_packet(packet: FrozenPacket) -> Path:
    path = _packet_dir() / f"{packet.packet_id}.json"
    path.write_text(json.dumps(asdict(packet), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_packet(packet_id: str) -> FrozenPacket:
    path = _packet_dir() / f"{packet_id}.json"
    try:
        packet = _with_id(_packet_from_dict(json.loads(path.read_text(encoding="utf-8"))))
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(f"No readable frozen packet {packet_id} in this profile.") from None
    if packet.packet_id != packet_id:
        raise ValueError(f"Frozen packet {packet_id} was modified on disk; refusing to send it.")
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
    try:
        cost = estimate_usage_cost(request.model, CanonicalUsage(input_tokens=tokens, output_tokens=_MAX_OUTPUT_TOKENS),
                                   provider=request.provider)
        amount, label = cost.amount_usd, cost.label
    except Exception:
        amount, label = None, "n/a"
    return Estimate(tokens, _MAX_OUTPUT_TOKENS, amount, "unknown" if amount is None else f"up to {label}")


def consent_refusal(request: SecondOpinionRequest, est: Estimate) -> str:
    """Why the call must not be sent, or ``""`` when the user consented within budget."""
    if request.max_cost_usd is not None:
        if est.cost_usd is None:
            return f"the cost of this route is unknown and --max-cost ${request.max_cost_usd} is set"
        if est.cost_usd > request.max_cost_usd:
            return f"the estimate ({est.label}) is above --max-cost ${request.max_cost_usd}"
    if not request.confirmed:
        return "it needs your consent: re-run with --yes to send it"
    return ""


def _primary_route(parent_agent) -> str:
    provider = str(getattr(parent_agent, "provider", "") or "").strip()
    model = str(getattr(parent_agent, "model", "") or "").strip()
    return f"{provider}:{model}" if provider else (model or "unknown")


def _packet_line(packet: FrozenPacket) -> str:
    unrun = sum(1 for t in packet.tests if not t.ran)
    return (f"packet {packet.packet_id} · HEAD {packet.head[:12]} · "
            f"{packet.diff_range or 'working tree vs HEAD'} · {len(packet.diff_lines)} diff lines · "
            f"{len(packet.tests)} test(s), {unrun} not run")


def render_skipped(request: SecondOpinionRequest, packet: FrozenPacket, est: Estimate, reason: str, primary: str) -> str:
    return "\n".join([
        f"Second opinion not sent: {reason}.",
        f"  Route: {request.provider}:{request.model} (primary stays {primary}; nothing was changed)",
        f"  Would send: {_packet_line(packet)}",
        f"  Size: ~{est.input_tokens:,} tokens in, at most {est.output_tokens:,} out · estimated cost {est.label}",
        f"  Frozen: re-use this exact packet later with --packet {packet.packet_id}",
    ])


# ── the call and the report ─────────────────────────────────────────────────

def call_route(request: SecondOpinionRequest, packet: FrozenPacket) -> str:
    """One tool-less completion on exactly the named route (no fallback chain)."""
    from agent.auxiliary_client import extract_content_or_reasoning, resolve_provider_client

    client, model = resolve_provider_client(request.provider, model=request.model)
    if client is None:
        raise ValueError(f"Route {request.provider}:{request.model} is not configured in this profile.")
    response = client.chat.completions.create(
        model=model or request.model, max_tokens=_MAX_OUTPUT_TOKENS,
        messages=[{"role": "system", "content": _SYSTEM_PROMPT}, {"role": "user", "content": packet.render()}],
    )
    return extract_content_or_reasoning(response)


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
        raise ValueError("The second route did not return the requested JSON; nothing was compared.")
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
        return "      evidence: none cited in the packet"
    shown = [f"{a} `{anchors[a][:100]}`" if a.startswith("D") else f"{a} {anchors[a][:100]}" for a in linked]
    return "      evidence: " + "; ".join(shown)


def render_report(request: SecondOpinionRequest, packet: FrozenPacket, reply: dict[str, Any], primary: str) -> str:
    anchors = packet.anchors()
    unlinked: list[str] = []
    out = [
        f"Second opinion from {request.provider}:{request.model} (read-only, no tools) · primary stays {primary}",
        f"  {_packet_line(packet)}",
        "",
        f"Verdict: {str(reply.get('verdict') or '(none given)').strip()}",
        f"Second route's fix: {str(reply.get('second_fix') or '(none given)').strip()}",
        "",
        "Agreements:",
    ]
    for item in reply.get("agreements") or []:
        if isinstance(item, dict):
            out += [f"  ✓ {item.get('point', '')}", _evidence_line(item.get("evidence"), anchors, unlinked)]
    if out[-1] == "Agreements:":
        out.append("  (none)")
    out.append("Disagreements:")
    for item in reply.get("disagreements") or []:
        if isinstance(item, dict):
            out += [f"  ✗ {item.get('point', '')}", f"      primary: {item.get('primary', '')}",
                    f"      second:  {item.get('second', '')}", _evidence_line(item.get("evidence"), anchors, unlinked)]
    if out[-1] == "Disagreements:":
        out.append("  (none)")
    raw_check = reply.get("cheapest_check")
    check: dict[str, Any] = raw_check if isinstance(raw_check, dict) else {}
    out += ["", f"Cheapest discriminating check: {check.get('command') or '(none given)'}"]
    if check.get("why"):
        out.append(f"      why: {check['why']}")
    out.append(_evidence_line(check.get("evidence"), anchors, unlinked))
    unrun = [t.test_id for t in packet.tests if not t.ran]
    if unrun:
        out += ["", "Not run in this session (no output in the packet): " + ", ".join(unrun)]
    if unlinked:
        out += ["", "Unlinked citations (not in the packet, ignored): " + ", ".join(sorted(set(unlinked)))]
    out += ["", f"Re-ask another route on the same revision: /review second <provider>:<model> --packet {packet.packet_id} --yes"]
    return "\n".join(out)


def run_second_opinion(parent_agent, messages: list[dict[str, Any]], arg: str) -> str:
    """Parse, freeze, gate on consent, then (only then) call the second route. Returns the note to show.
    ValueError carries user-facing refusals (bad arguments, nothing to review, route unavailable)."""
    from agent.message_metadata import data_use_requirement

    request = parse_request(arg)
    if data_use_requirement(messages):
        raise ValueError("This conversation holds connector data with use restrictions; "
                         "a second opinion would send it to another provider, so it is not offered here.")
    if request.packet_id:
        packet = load_packet(request.packet_id)
    else:
        from agent.runtime_cwd import resolve_agent_cwd
        packet = freeze_packet(request, messages, resolve_agent_cwd())
    save_packet(packet)
    primary = _primary_route(parent_agent)
    est = estimate(request, packet)
    if reason := consent_refusal(request, est):
        return render_skipped(request, packet, est, reason, primary)
    return render_report(request, packet, _parse_reply(call_route(request, packet)), primary)
