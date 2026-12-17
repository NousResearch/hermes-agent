"""Score a baseline vs candidate memory snapshot on the same fixture, and decide promotion.

Answers are read as ``key=value`` claims. Against the fixture's authoritative facts each
claim is correct, a *corrected error* (a value the user already corrected), or an
*unsupported recall* (a key or value the fixture does not back). Turns are model calls.
Cost is only ever a measured number: if either arm lacks one, the comparison omits it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TypedDict

_CLAIM = re.compile(r"([a-z_][a-z0-9_]*)=([^\s;,]+)")


class Task(TypedDict):
    id: str
    key: str


class Fixture(TypedDict):
    files: dict[str, str]  # relative path -> contents
    facts: dict[str, str]  # key -> correct value
    corrected: dict[str, list[str]]  # key -> values the user corrected away from
    tasks: list[Task]


@dataclass
class ArmResult:
    """What one arm produced for the fixture: final answer + model calls per task, cost or None."""
    name: str
    answers: dict[str, str]
    turns: dict[str, int]
    cost_usd: float | None = None
    config: dict = field(default_factory=dict)


def score_arm(arm: ArmResult, fixture: Fixture) -> dict:
    facts, corrected = fixture["facts"], fixture["corrected"]
    correct, repeated, unsupported = [], [], []
    for task in fixture["tasks"]:
        claims = dict(_CLAIM.findall(arm.answers.get(task["id"], "")))
        for key, value in claims.items():
            if value in corrected.get(key, ()):
                repeated.append(f"{task['id']}: {key}={value} (corrected to {facts[key]})")
            elif facts.get(key) != value:
                unsupported.append(f"{task['id']}: {key}={value}")
        if claims.get(task["key"]) == facts[task["key"]]:
            correct.append(task["id"])
    return {"arm": arm.name, "correct": len(correct), "tasks": len(fixture["tasks"]),
            "corrected_errors_repeated": repeated, "unsupported_recall": unsupported,
            "turns": sum(arm.turns.values()), "cost_usd": arm.cost_usd}


def compare(baseline: ArmResult, candidate: ArmResult, fixture: Fixture) -> dict:
    """Both arms' scores plus a verdict. A repeated corrected error always blocks promotion."""
    base, cand = score_arm(baseline, fixture), score_arm(candidate, fixture)
    reasons: list[str] = []
    if baseline.config != candidate.config:
        return {"baseline": base, "candidate": cand, "cost": "unavailable",
                "gains": [], "verdict": "invalid", "reasons": ["arms ran with different model/tool/budget config"]}
    if cand["corrected_errors_repeated"]:
        reasons.append(f"candidate repeats {len(cand['corrected_errors_repeated'])} corrected error(s)")
    if len(cand["unsupported_recall"]) > len(base["unsupported_recall"]):
        reasons.append("candidate adds unsupported recall")
    if cand["correct"] < base["correct"]:
        reasons.append("candidate answers fewer tasks correctly")
    measured = base["cost_usd"] is not None and cand["cost_usd"] is not None
    cost = {"baseline_usd": base["cost_usd"], "candidate_usd": cand["cost_usd"]} if measured else "unavailable"
    gains = []
    if cand["turns"] < base["turns"]:
        gains.append(f"candidate shortens the replay: {base['turns']} -> {cand['turns']} turns")
    if measured and cand["cost_usd"] < base["cost_usd"]:
        gains.append(f"candidate costs less: ${base['cost_usd']:.4f} -> ${cand['cost_usd']:.4f}")
    if reasons:
        verdict = "blocked"
    elif gains:
        verdict = "promote"
    else:
        verdict, reasons = "hold", ["no measured gain in turns or cost"]
    return {"baseline": base, "candidate": cand, "cost": cost, "gains": gains, "verdict": verdict, "reasons": reasons}


def render(report: dict) -> str:
    lines = []
    for side in ("baseline", "candidate"):
        s = report[side]
        lines.append(f"{side:<9}  correct {s['correct']}/{s['tasks']}  turns {s['turns']}  "
                     f"corrected errors repeated {len(s['corrected_errors_repeated'])}  "
                     f"unsupported recall {len(s['unsupported_recall'])}")
        lines += [f"           - repeated: {x}" for x in s["corrected_errors_repeated"]]
        lines += [f"           - unsupported: {x}" for x in s["unsupported_recall"]]
    cost = report["cost"]
    lines.append("cost       unavailable (not measured for both arms; no savings inferred)" if cost == "unavailable"
                 else f"cost       baseline ${cost['baseline_usd']:.4f}  candidate ${cost['candidate_usd']:.4f}")
    lines += [f"gain       {g}" for g in report["gains"]]
    lines.append(f"verdict    {report['verdict'].upper()}" + (f": {'; '.join(report['reasons'])}" if report["reasons"] else ""))
    return "\n".join(lines)
