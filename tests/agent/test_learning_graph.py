"""Behavior contracts for the learning-graph assembler.

Asserts invariants (edges resolve to real nodes, clusters cover every node,
memory cards are represented consistently), never a snapshot of the live skill
catalog — that catalog grows every release and a count assertion would be a
change-detector.
"""

from __future__ import annotations

import pytest

from agent import learning_graph
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def _node(name: str, category: str, related=None):
    n = learning_graph.SkillNode(name=name, category=category)
    n.related = list(related or [])
    return n


def test_density_stats_count_isolated_nodes():
    nodes = {
        "a": _node("a", "x", related=["b"]),
        "b": _node("b", "x", related=["a"]),
        "c": _node("c", "y"),
    }
    stats = learning_graph.density_stats(nodes, learning_graph.build_edges(nodes))

    assert stats["nodes"] == 3
    assert stats["linked_nodes"] == 2
    assert stats["isolated_pct"] == round(100 / 3, 1)


def test_memory_is_cards_split_on_separator(tmp_path):
    home = tmp_path / ".hermes"
    (home / "memories").mkdir(parents=True)
    (home / "memories" / "MEMORY.md").write_text(
        "Project uses pytest with xdist\n§\nUser prefers concise responses",
        encoding="utf-8",
    )
    token = set_hermes_home_override(home)
    try:
        graph = learning_graph.build_learning_graph()
    finally:
        reset_hermes_home_override(token)

    titles = [c["title"] for c in graph["memory"]]
    assert "Project uses pytest with xdist" in titles
    assert "User prefers concise responses" in titles
    # Memory cards remain typed cards and also appear as memory-kind nodes.
    assert all(c["source"] in {"memory", "profile"} for c in graph["memory"])
    assert all("timestamp" in c for c in graph["memory"])
    # Every card's date comes from the file's save time, not the entry itself: Settings files
    # them under "unverified dates" rather than presenting the date as when the fact was learned.
    assert all(c["dateSource"] == "file" for c in graph["memory"])
    assert any(n["kind"] == "memory" for n in graph["nodes"])


def test_full_memory_sends_whole_entries_and_journey_keeps_its_cap(tmp_path):
    # Settings searches an entry's whole text; the Journey payload stays capped at 1200 chars.
    home = tmp_path / ".hermes"
    (home / "memories").mkdir(parents=True)
    entry = "Home lab notes. " + "racks and cables " * 120 + "tailmatch backup drive"
    (home / "memories" / "MEMORY.md").write_text(entry, encoding="utf-8")
    token = set_hermes_home_override(home)
    try:
        journey = learning_graph.build_learning_graph()
        settings = learning_graph.build_learning_graph(full_memory=True)
        other = home / "memories" / "USER.md"
        other.write_text("first\n§\nsecond", encoding="utf-8")
        cards = learning_graph._memory_cards(full_body=True)
        assert len(cards) == 3 and cards[1]["timestamp"] == cards[2]["timestamp"]
        other.write_bytes(b"\xff")
        with pytest.raises(OSError):
            learning_graph.build_learning_graph(full_memory=True)
    finally:
        reset_hermes_home_override(token)

    assert settings["stats"]["full_memory"] is True and "full_memory" not in journey["stats"]
    assert len(entry) > 1200
    assert journey["memory"][0]["body"] == entry[:1200]
    assert settings["memory"][0]["body"] == entry
    # Same entry identity either way, so open/edit ids match across both payloads.
    assert [n["id"] for n in journey["nodes"]] == [n["id"] for n in settings["nodes"]]


def test_full_payload_shape_and_edge_integrity(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    token = set_hermes_home_override(home)
    try:
        graph = learning_graph.build_learning_graph()
    finally:
        reset_hermes_home_override(token)

    ids = {n["id"] for n in graph["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in graph["edges"])
    # Every node's category appears in the cluster list.
    cluster_cats = {c["category"] for c in graph["clusters"]}
    assert all(n["category"] in cluster_cats for n in graph["nodes"])
    skill_nodes = [n for n in graph["nodes"] if n["kind"] == "skill"]
    assert graph["stats"]["nodes"] == len(skill_nodes)
    assert graph["stats"]["memory_nodes"] == len(graph["memory"])
    assert all("timestamp" in n for n in graph["nodes"])


def test_build_skill_nodes_skips_profile_install_swap_leftover(tmp_path):
    """A locked old tree a force install left in ``.hermes-dist`` is not a second copy."""
    from agent.skill_utils import DIST_SWAP_DIR

    skills = tmp_path / "skills"
    for skill_dir, body in ((skills / "demo", "new"), (skills / DIST_SWAP_DIR / "demo.old-1", "old")):
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(f"---\nname: demo-{body}\n---\n", encoding="utf-8")

    assert set(learning_graph.build_skill_nodes([("profile", skills)])) == {"demo-new"}


def test_foreground_created_skill_is_in_journey_before_first_use(tmp_path):
    """A skill created in the foreground (/learn, skill_manage) shows in the journey with zero
    uses, while an unmarked never-used local skill (hand-written) stays out."""
    from tools import skill_usage

    home = tmp_path / ".hermes"
    for name in ("fresh-learn-skill", "hand-written"):
        (home / "skills" / "demo" / name).mkdir(parents=True)
        (home / "skills" / "demo" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d.\n---\n\n# {name}\n", encoding="utf-8")
    token = set_hermes_home_override(home)
    try:
        skill_usage.record_created("fresh-learn-skill", agent_created=False)
        skill_nodes = {n["id"] for n in learning_graph.build_learning_graph()["nodes"] if n["kind"] == "skill"}
    finally:
        reset_hermes_home_override(token)

    assert "fresh-learn-skill" in skill_nodes
    assert "hand-written" not in skill_nodes
