"""Budgeted recall packet: relevance, budget and empty states."""

from __future__ import annotations

from plugins.memagent.recall import build_packet, terms
from plugins.memagent.thoughts import STATUS_OPEN, Thought

NOW = 1_000_000.0


def _entry(entry_id: str, text: str, **overrides) -> dict:
    payload = {
        "id": entry_id, "kind": "fact", "text": text, "hits": 0,
        "confidence": 0.6, "created_at": NOW, "updated_at": NOW,
    }
    payload.update(overrides)
    return payload


def test_empty_inputs_produce_no_packet() -> None:
    packet = build_packet(
        project="proj", task=store_task(), thoughts=[], project_entries=[],
        global_entries=[], query="anything", budget_chars=800, now=NOW,
    )

    assert packet.text == ""
    assert packet.project_ids == ()


def store_task() -> dict:
    return {"goal": "", "turn": 1}


def test_packet_stays_within_the_budget() -> None:
    entries = [_entry(f"p-{i}", f"fact number {i} " + "x" * 80) for i in range(40)]

    packet = build_packet(
        project="proj", task=store_task(), thoughts=[], project_entries=entries,
        global_entries=[], query="fact", budget_chars=600, now=NOW,
    )

    assert len(packet.text) <= 600
    assert packet.text.startswith("<memagent-memory")
    assert packet.text.rstrip().endswith("</memagent-memory>")


def test_query_terms_choose_what_is_remembered() -> None:
    entries = [
        _entry("p-a", "Deploys go through the staging cluster."),
        _entry("p-b", "The invoice ledger rounds half-up."),
    ]

    packet = build_packet(
        project="proj", task=store_task(), thoughts=[], project_entries=entries,
        global_entries=[], query="fix the invoice ledger bug", budget_chars=360, now=NOW,
    )

    assert "invoice ledger" in packet.text
    assert "staging cluster" not in packet.text
    assert packet.project_ids == ("p-b",)


def test_task_thoughts_and_goal_appear() -> None:
    thoughts = [
        Thought(id="t1", subproblem="wire the CLI", outcome="done", status="resolved"),
        Thought(id="t2", subproblem="add docs", status=STATUS_OPEN),
    ]

    packet = build_packet(
        project="proj", task={"goal": "ship v1", "turn": 3}, thoughts=thoughts,
        project_entries=[], global_entries=[], query="", budget_chars=800, now=NOW,
    )

    assert "goal: ship v1" in packet.text
    assert "wire the CLI" in packet.text
    assert "add docs" in packet.text


def test_cjk_text_is_searchable_without_a_segmenter() -> None:
    assert "项目" in terms("这个项目需要修复")

    entries = [
        _entry("p-a", "项目使用 pnpm 安装依赖"),
        _entry("p-b", "部署脚本位于 infra 目录"),
    ]
    packet = build_packet(
        project="proj", task=store_task(), thoughts=[], project_entries=entries,
        global_entries=[], query="项目依赖怎么装", budget_chars=360, now=NOW,
    )

    assert "pnpm" in packet.text
    assert "部署脚本" not in packet.text
