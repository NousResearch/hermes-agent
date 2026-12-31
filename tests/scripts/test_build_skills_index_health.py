"""Invariants for scripts/build_skills_index.py's health-check guard.

Regression context (June 2026): a GitHub API rate limit zeroed every
api.github.com-backed source (github / well-known) at
once during the docs deploy crawl. The build's health check fired and exited
non-zero — but it had ALREADY written the degenerate index to disk, and
deploy-site.yml swallowed the exit code with ``|| echo non-fatal``. The
partial index (missing the OpenAI/Anthropic/HuggingFace/NVIDIA tabs) shipped
to the live Skills Hub.

These tests pin the two contracts that prevent a recurrence:
  1. A degenerate crawl exits non-zero AND does NOT write the output file
     (so extract-skills.py falls back instead of reading a broken index).
  2. A healthy crawl exits zero AND writes the file with every source present.
"""

import types

import pytest

import scripts.build_skills_index as build_mod


def _meta(name, src):
    return build_mod.SkillMeta(
        name=name, description="d", source=src,
        identifier=f"{src}/{name}", trust_level="community",
    )


class _FakeSource:
    def __init__(self, src, n, rate_limited=False):
        self._src = src
        self._n = n
        self.is_rate_limited = rate_limited

    def search(self, query, limit=10):
        return [_meta(f"{self._src}-{i}", self._src) for i in range(self._n)]


def _install_fake_sources(monkeypatch, *, github_count,
                          well_known_count=10, github_rate_limited=False):
    monkeypatch.setattr(build_mod, "OptionalSkillSource", lambda: _FakeSource("official", 95))
    monkeypatch.setattr(build_mod, "WellKnownSkillSource", lambda: _FakeSource("well-known", well_known_count))
    monkeypatch.setattr(
        build_mod, "GitHubSource",
        lambda auth: _FakeSource("github", github_count, rate_limited=github_rate_limited),
    )
    monkeypatch.setattr(build_mod, "LobeHubSource", lambda: _FakeSource("lobehub", 500))
    monkeypatch.setattr(build_mod, "BrowseShSource", lambda: _FakeSource("browse-sh", 380))
    monkeypatch.setattr(
        build_mod, "GitHubAuth",
        lambda: types.SimpleNamespace(auth_method=lambda: "token"),
    )


def test_degenerate_crawl_exits_nonzero_and_writes_no_file(tmp_path, monkeypatch):
    """A collapsed GitHub crawl must fail loud and leave OUTPUT_PATH unwritten."""
    out = tmp_path / "skills-index.json"
    monkeypatch.setattr(build_mod, "OUTPUT_PATH", str(out))
    _install_fake_sources(monkeypatch, github_count=0,
                          well_known_count=0, github_rate_limited=True)

    with pytest.raises(SystemExit) as exc:
        build_mod.main()

    assert exc.value.code != 0
    # The degenerate index must NOT have been written — extract-skills.py
    # relies on the file's absence to fall back instead of reading garbage.
    assert not out.exists()


def test_healthy_crawl_writes_index_with_all_sources(tmp_path, monkeypatch):
    out = tmp_path / "skills-index.json"
    monkeypatch.setattr(build_mod, "OUTPUT_PATH", str(out))
    _install_fake_sources(monkeypatch, github_count=950)

    build_mod.main()  # exit 0 (no SystemExit)

    assert out.exists()
    import json
    data = json.loads(out.read_text())
    sources = {s["source"] for s in data["skills"]}
    # Every GitHub-API-backed source that vanished in the regression is present.
    assert sources == {"github", "well-known", "official", "lobehub", "browse-sh"}
    assert data["skill_count"] == len(data["skills"])


def test_retained_scale_crawl_without_well_known_succeeds(tmp_path, monkeypatch):
    """A ~2,386-row crawl matching the retained sources (well-known empty) is accepted."""
    out = tmp_path / "skills-index.json"
    monkeypatch.setattr(build_mod, "OUTPUT_PATH", str(out))
    monkeypatch.setattr(build_mod, "OptionalSkillSource", lambda: _FakeSource("official", 142))
    monkeypatch.setattr(build_mod, "WellKnownSkillSource", lambda: _FakeSource("well-known", 0))
    monkeypatch.setattr(build_mod, "GitHubSource", lambda auth: _FakeSource("github", 1260))
    monkeypatch.setattr(build_mod, "LobeHubSource", lambda: _FakeSource("lobehub", 505))
    monkeypatch.setattr(build_mod, "BrowseShSource", lambda: _FakeSource("browse-sh", 479))
    monkeypatch.setattr(build_mod, "GitHubAuth", lambda: types.SimpleNamespace(auth_method=lambda: "token"))

    build_mod.main()

    import json
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["skill_count"] == 2386
    assert {s["source"] for s in data["skills"]} == {"github", "official", "lobehub", "browse-sh"}


@pytest.mark.parametrize("bad_meta", [
    build_mod.SkillMeta(name="x", description="d", source="skills.sh", identifier="skills-sh/o/r/x", trust_level="community"),
    build_mod.SkillMeta(name="y", description="d", source="github", identifier="clawhub/example", trust_level="community"),
    build_mod.SkillMeta(name="z", description="d", source="github", identifier="skills-sh/o/r/z", trust_level="community"),
])
def test_retired_source_or_identifier_prefix_fails_health_check(tmp_path, monkeypatch, capsys, bad_meta):
    out = tmp_path / "skills-index.json"
    monkeypatch.setattr(build_mod, "OUTPUT_PATH", str(out))
    _install_fake_sources(monkeypatch, github_count=950)

    class _InjectedSource(_FakeSource):
        def search(self, query, limit=10):
            return super().search(query, limit) + [bad_meta]

    monkeypatch.setattr(build_mod, "GitHubSource", lambda auth: _InjectedSource("github", 950))

    with pytest.raises(SystemExit) as exc:
        build_mod.main()

    assert exc.value.code == 2
    assert "retired" in capsys.readouterr().err
    assert not out.exists()
