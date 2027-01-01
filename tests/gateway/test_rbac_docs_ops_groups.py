"""Docs and regression contracts for the toolset RBAC authorization policy.

Covers requirement 24 (ops roles carry no cron toolset, shared group sessions use only
``default_role``) and holds the documentation surface in place: the English and zh-Hans
authorization-policy pages, the security pages, ``SECURITY.md`` section 2.7 and the
coverage matrix of the stage-E audit.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sys
from pathlib import Path

from gateway import toolset_access

ROOT = Path(__file__).resolve().parents[2]
CONTENT = ROOT / "apps" / "docs" / "content"
EN_PAGE = CONTENT / "en" / "user-guide" / "authorization-policy.md"
ZH_PAGE = CONTENT / "zh-Hans" / "user-guide" / "authorization-policy.md"
EN_SECURITY = CONTENT / "en" / "user-guide" / "security.md"
ZH_SECURITY = CONTENT / "zh-Hans" / "user-guide" / "security.md"
EN_META = CONTENT / "en" / "user-guide" / "meta.json"
SECURITY_MD = ROOT / "SECURITY.md"

SERVE_SENTENCE = (
    "Even single-user deployments need a login (the dashboard login) while gating is "
    "active: without a login verified=False means deny, with no fallback to local:owner."
)

MATRIX_SURFACES = (
    "TUI-RPC",
    "TUI second paths",
    "ACP",
    "Cron",
    "Subagents",
    "Tickets",
    "CLI/Batch",
    "Messaging",
    "api_server",
    "Hosted Rooms",
    "Proxy/Forward",
    "Control Socket",
    "Shell Hooks",
)
OPEN_ITEMS = ("B6", "V4", "V1/V2", "D1-1", "D1-2", "R36")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(path: Path) -> str:
    """Page text with every whitespace run collapsed, so wrapped prose stays searchable."""
    return re.sub(r"\s+", " ", _read(path))


def _section(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    return text[start:end]


def _load_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        # The probe must not leave a test module registered under an alias.
        sys.modules.pop(name, None)
    return module


def test_authorization_policy_page_exists_in_en_and_zh():
    assert EN_PAGE.is_file(), EN_PAGE
    assert ZH_PAGE.is_file(), ZH_PAGE
    assert len(_read(EN_PAGE)) > 2000
    assert len(_read(ZH_PAGE)) > 2000
    zh = _read(ZH_PAGE)
    for needle in ("toolset_rbac", "toolset_roles", "subjects", "default_role"):
        assert needle in zh, f"zh-Hans page is missing {needle}"


def test_page_is_listed_in_en_user_guide_meta():
    meta = json.loads(_read(EN_META))
    pages = meta["pages"]
    assert "authorization-policy" in pages
    assert pages.index("authorization-policy") == pages.index("security") + 1


def test_page_names_the_policy_block_keys_and_activation():
    text = _read(EN_PAGE)
    flat = _flat(EN_PAGE)
    for needle in ("toolset_rbac", "toolset_roles", "subjects", "default_role"):
        assert needle in text, f"EN page is missing {needle}"
    assert "fail-closed" in flat.lower()
    assert "deny" in flat and "WARN" in flat
    assert "WARNING" in flat
    # No block keeps today's behavior: no filter, no deny.
    assert "behaves exactly as it does today" in flat
    assert "no filtering, no deny" in flat
    # A present block is never treated as off.
    assert "never treated as" in flat


def test_page_documents_subject_formats_per_surface():
    flat = _flat(EN_PAGE)
    assert "auth:v1:[provider,issuer,user]" in flat
    assert "local:<os-subject>" in flat
    assert "SessionSource.user_id" in flat
    assert "subjects.local" in flat
    # Stage-1 closed surfaces have no subject key.
    assert "Closed in stage 1" in flat
    assert "api_server" in flat and "hosted_room" in flat
    # Cron has no own subjects entry; the key sits on the origin surface.
    assert "No `subjects.cron`" in flat
    assert "subjects.<origin_platform>" in flat
    assert "origin.user_id" in flat


def test_page_lists_positive_toolsets_and_owner_only_ones():
    text = _read(EN_PAGE)
    flat = _flat(EN_PAGE)
    for name in sorted(toolset_access.NON_OWNER_POSITIVE_TOOLSETS):
        assert f"`{name}`" in text, f"positive toolset {name} missing from the page"
    for name in sorted(toolset_access.PROFILE_WRITE_TOOLSETS):
        assert f"`{name}`" in text, f"read-only toolset {name} missing from the page"
    assert "Owner-only: `browser`, `session_search`" in flat
    assert "mcp-<server>" in text
    assert "plugin toolset" in flat.lower()
    for name in sorted(toolset_access.OS_EQUAL_TOOLSETS):
        assert f"`{name}`" in text, f"OS-equivalent toolset {name} missing from the page"
    assert "entire configuration is rejected" in flat
    assert "OS-equivalent" in flat
    assert "not in the non-owner allowlist" in flat
    # A toolset outside the allowlist is not filtered: it rejects the whole configuration.
    assert "rejects the entire configuration" in flat
    assert "for the owner as well" in flat
    assert "`kanban`" in text
    assert "unknown toolset name" in flat


def test_non_owner_role_outside_the_allowlist_rejects_the_whole_configuration(caplog):
    en = _flat(EN_PAGE)
    zh = _read(ZH_PAGE)
    assert "is not filtered out" in en
    assert "拒绝整份配置" in zh
    assert "所有者同样如此" in zh
    config = {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web", "browser"]},
            "subjects": {"telegram": {"12345": "member", "99999": "owner"}},
        }
    }
    with caplog.at_level(logging.WARNING, logger="gateway.toolset_access"):
        policy = toolset_access.load_toolset_policy(config)
    assert policy is not None and policy.invalid is True
    warnings = [
        record for record in caplog.records
        if record.name == "gateway.toolset_access" and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    for subject_id in ("12345", "99999"):
        subject = toolset_access.AccessSubject("telegram", subject_id, True, "test")
        assert toolset_access.permits(policy, subject, "web") is False


def test_page_states_os_boundary():
    flat = _flat(EN_PAGE)
    assert "tool surface, not the filesystem" in flat
    assert "separate OS accounts" in flat
    assert "sandboxing and containers" in flat
    assert "same-user boundary" in flat
    assert "control socket" in flat.lower()


def test_serve_without_login_text_on_page_and_security_page():
    for path in (EN_PAGE, EN_SECURITY):
        flat = _flat(path)
        assert "verified=False" in flat, path
        assert "deny" in flat, path
        assert "single-user" in flat, path
        assert SERVE_SENTENCE in flat, f"required paragraph missing in {path}"
    zh_security = _read(ZH_SECURITY)
    assert "## 工具集授权策略（RBAC）" in zh_security
    assert "RBAC" in zh_security
    assert "verified=False" in zh_security
    assert "authorization-policy.md" in zh_security


def test_cron_migration_documented():
    flat = _flat(EN_PAGE)
    assert "origin.user_id" in flat
    assert "adopt_job_origin" in flat
    assert "origin_migration_audit.jsonl" in flat
    assert "explicit_owner_takeover" in flat
    assert "one-time" in flat
    assert "no automatic fallback to the owner" in flat
    # No invented CLI/RPC surface for the migration.
    assert "hermes cron migrate" not in flat
    assert "hermes cron adopt" not in flat


def test_ops_roles_contain_no_cron_toolset():
    flat = _flat(EN_PAGE)
    assert re.search(r"ops.?role[^.]{0,240}(cronjob|`cron`)", flat, flags=re.IGNORECASE)
    assert "cronjob" not in toolset_access.NON_OWNER_ALLOWED_TOOLSETS
    assert "kanban" not in toolset_access.NON_OWNER_ALLOWED_TOOLSETS
    zh = _read(ZH_PAGE)
    assert "RBAC" in zh and "cronjob" in zh


def test_shared_group_session_uses_default_role_only():
    flat = _flat(EN_PAGE)
    assert "shared group session" in flat.lower()
    assert "default_role" in flat
    assert "no per-speaker lookup" in flat.lower()
    surfaces = _load_module(
        "test_rbac_surfaces_docs_probe", "tests/gateway/test_rbac_surfaces.py"
    )
    assert callable(surfaces.test_shared_group_session_uses_default_role_only)


def test_kanban_worker_note_for_subjects_local():
    text = _read(EN_PAGE)
    flat = _flat(EN_PAGE)
    assert "subjects.local" in flat
    assert "kanban_complete" in flat and "kanban_comment" in flat
    assert "stays `running`" in flat
    assert "`kanban` lifecycle toolset" in flat
    # A non-owner role cannot be handed `kanban`: only an owner entry works.
    assert "cannot be given `kanban`" in flat
    assert "owner entry" in flat
    assert "unreadable or invalid configuration" in flat
    assert "keeps gating active (deny)" in flat
    local_section = _section(text, "## Local surfaces", "## Limits of the role check")
    lowered = local_section.lower()
    # The OS process subject has no expiry attribute: no stale/expired identity case.
    assert "stale" not in lowered
    assert "expired" not in lowered


def test_coverage_matrix_matches_the_audit():
    text = _read(EN_PAGE)
    flat = _flat(EN_PAGE)
    matrix = _section(flat, "## Coverage matrix and open items", "### Open items")
    open_items = flat[flat.index("### Open items"):]
    assert "| Surface | Identity source | Policy test | Bypass test |" in matrix
    for keyword in MATRIX_SURFACES:
        assert keyword in matrix, f"coverage matrix is missing {keyword}"
    for keyword in OPEN_ITEMS:
        assert keyword in open_items, f"open items table is missing {keyword}"
    lowered = matrix.lower()
    for invented in ("graphql", "grpc"):
        assert invented not in lowered
    # Identical surface set in both languages.
    zh = _read(ZH_PAGE)
    for keyword in ("TUI-RPC", "Hosted Rooms", "Shell Hooks", "R36"):
        assert keyword in zh
    assert text.count("| Surface |") >= 1


def test_positioned_as_generic_authorization_policy():
    text = _read(EN_PAGE)
    flat = _flat(EN_PAGE)
    assert text.splitlines()[0] == "---"
    assert "# Authorization Policy" in text.splitlines()
    assert 'title: "Authorization Policy"' in text
    assert "per-user tool restrictions" not in flat.lower()
    assert "multi-user" in flat
    assert "multi-tenant" in flat
    assert "stage 2" in flat.lower()


def test_security_md_has_authorization_policy_threat_model():
    text = _read(SECURITY_MD)
    flat = _flat(SECURITY_MD)
    heading = "### 2.7 Authorization policy (toolset RBAC)"
    assert heading in text
    assert text.index(heading) < text.index("## 3. Scope")
    section = _section(flat, heading, "## 3. Scope")
    for needle in (
        "toolset_rbac",
        "auth:v1:",
        "local:<",
        "verified=False",
        "api_server",
        "Hosted Rooms",
        "hermes serve",
        "OS boundary",
        "Stage 2",
        "authorization-policy.md",
    ):
        assert needle in section, f"SECURITY.md 2.7 is missing {needle}"
