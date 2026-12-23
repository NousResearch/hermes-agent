"""Tests for the unified two-regime context budget resolver and wired surfaces."""

from __future__ import annotations

import concurrent.futures
import inspect
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import context_budget as cb
from agent import hook_output_spill as hos
from agent.subagents import results as subagent_results
from cron import scheduler_prompt as sp
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kb_connect
from hermes_cli import kanban_db_context as kbc
from tools.builtin.files import tool as file_tool


WINDOWS = (32_000, 128_000, 200_000, 1_000_000)


class TestRegimeAPrefixBudgets:
    def test_monotonic_scaling_across_windows(self):
        resolved = [cb.resolve_prefix_budgets(w, overrides={}) for w in WINDOWS]
        for field in ("plugin_section_chars", "plugin_sections_total_chars", "context_file_chars"):
            values = [getattr(b, field) for b in resolved]
            assert values == sorted(values), f"{field} not monotonic: {values}"
            assert values[0] < values[-1], f"{field} did not scale up: {values}"

    def test_floors_and_ceilings(self):
        tiny = cb.resolve_prefix_budgets(1_000, overrides={})
        huge = cb.resolve_prefix_budgets(10_000_000, overrides={})
        assert tiny.plugin_section_chars == 4_000
        assert tiny.plugin_sections_total_chars == 8_000
        assert tiny.context_file_chars == 16_000
        assert huge.plugin_section_chars == 32_000
        assert huge.plugin_sections_total_chars == 64_000
        assert huge.context_file_chars == 200_000

    def test_prompt_cache_determinism_no_used_tokens_param(self):
        sig = inspect.signature(cb.resolve_prefix_budgets)
        assert "used_tokens" not in sig.parameters
        b1 = cb.resolve_prefix_budgets(200_000, overrides={})
        b2 = cb.resolve_prefix_budgets(200_000, overrides={})
        assert b1 == b2
        with pytest.raises(AttributeError):
            b1.plugin_section_chars = 999  # type: ignore[misc]

    def test_prefix_overrides(self):
        b = cb.resolve_prefix_budgets(
            32_000,
            overrides={"prefix": {"plugin_section_chars": 12_000, "context_file_chars": 50_000}},
        )
        assert b.plugin_section_chars == 12_000
        # Total automatically stays >= per-section when total wasn't explicitly set.
        assert b.plugin_sections_total_chars >= 12_000
        assert b.context_file_chars == 50_000


class TestRegimeBRoomLeftAndDynamicBudget:
    def test_room_left_turn_one_unknown_usage_never_zero_or_none(self):
        for w in WINDOWS:
            room = cb.room_left_tokens(w, used_tokens=None, max_output_tokens=4_000)
            assert isinstance(room, int)
            assert room > 0
            assert room == int(w * (1.0 - cb.DEFAULT_RESERVE_FRACTION)) - 4_000

    def test_room_left_shrinks_under_pressure(self):
        w = 200_000
        fresh = cb.room_left_tokens(w, used_tokens=None)
        mid = cb.room_left_tokens(w, used_tokens=int(w * 0.50))
        tight_78 = cb.room_left_tokens(w, used_tokens=int(w * 0.78))
        full_90 = cb.room_left_tokens(w, used_tokens=int(w * 0.90))
        assert fresh > mid > tight_78 > full_90 == 0

    @pytest.mark.parametrize("surface", sorted(cb.SURFACE_SPECS.keys()))
    def test_all_surfaces_monotonic_and_bounded(self, surface):
        spec = cb.SURFACE_SPECS[surface]
        values = [cb.resolve_dynamic_budget(surface, context_length=w, overrides={}) for w in WINDOWS]
        assert values == sorted(values), f"{surface} not monotonic: {values}"
        assert values[0] < values[-1], f"{surface} did not scale up: {values}"
        for val in values:
            assert spec.floor_chars <= val <= spec.ceiling_chars

    @pytest.mark.parametrize("surface", sorted(cb.SURFACE_SPECS.keys()))
    def test_all_surfaces_shrink_at_78_and_floor_at_90_percent_full(self, surface):
        spec = cb.SURFACE_SPECS[surface]
        w = 200_000
        fresh = cb.resolve_dynamic_budget(surface, context_length=w, used_tokens=None, overrides={})
        at_78 = cb.resolve_dynamic_budget(surface, context_length=w, used_tokens=int(w * 0.78), overrides={})
        at_90 = cb.resolve_dynamic_budget(surface, context_length=w, used_tokens=int(w * 0.90), overrides={})
        assert at_78 < fresh, f"{surface} did not shrink at 78% full: fresh={fresh}, at_78={at_78}"
        assert at_90 == spec.floor_chars

    def test_omitted_context_length_uses_backward_compatible_defaults(self):
        for name, spec in cb.SURFACE_SPECS.items():
            assert cb.resolve_dynamic_budget(name, overrides={}) == spec.default_chars

    def test_count_splits_budget_with_floor(self):
        single = cb.resolve_dynamic_budget("subagent_summary", context_length=200_000, count=1, overrides={})
        four = cb.resolve_dynamic_budget("subagent_summary", context_length=200_000, count=4, overrides={})
        many = cb.resolve_dynamic_budget("subagent_summary", context_length=200_000, count=500, overrides={})
        assert single > four >= many == cb.SURFACE_SPECS["subagent_summary"].floor_chars

    def test_unknown_surface_raises(self):
        with pytest.raises(ValueError, match="Unknown context budget surface"):
            cb.resolve_dynamic_budget("nonexistent_surface", context_length=128_000, overrides={})

    def test_config_yaml_overrides_and_fail_open(self):
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"context_budget": {"surfaces": {"hook_context": 18_500}}},
        ):
            assert cb.resolve_dynamic_budget("hook_context", context_length=200_000) == 18_500

        with patch(
            "hermes_cli.config.load_config_readonly",
            side_effect=RuntimeError("boom"),
        ):
            assert cb.load_context_budget_overrides() == {}
            assert cb.resolve_dynamic_budget("hook_context") == cb.SURFACE_SPECS["hook_context"].default_chars


class TestWiredSurfaces:
    def test_hook_output_spill_scaling_and_explicit_override(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with patch("hermes_cli.config.load_config", return_value={}), patch(
            "hermes_cli.config.load_config_readonly", return_value={}
        ):
            default_cfg = hos.get_spill_config()
            assert default_cfg["max_chars"] == hos.DEFAULT_MAX_CHARS

            cfg_32k = hos.get_spill_config(context_length=32_000)
            cfg_1m = hos.get_spill_config(context_length=1_000_000)
            cfg_tight = hos.get_spill_config(context_length=200_000, used_tokens=156_000)
            assert cfg_32k["max_chars"] < hos.DEFAULT_MAX_CHARS < cfg_1m["max_chars"]
            assert cfg_tight["max_chars"] < hos.get_spill_config(context_length=200_000)["max_chars"]

            # 20K payload fits in 1M window without spilling, but spills on 32K window.
            payload = "A" * 20_000
            assert hos.spill_if_oversized(payload, context_length=1_000_000) == payload
            spilled = hos.spill_if_oversized(payload, session_id="s1", context_length=32_000)
            assert "output truncated" in spilled

        # Explicit hooks.output_spill.max_chars wins over dynamic scaling.
        with patch(
            "hermes_cli.config.load_config",
            return_value={"hooks": {"output_spill": {"max_chars": 7_777}}},
        ):
            assert hos.get_spill_config(context_length=1_000_000)["max_chars"] == 7_777

    def test_subagent_summary_scales_on_1m_parent_unless_pinned(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        parent_1m = SimpleNamespace(
            context_compressor=SimpleNamespace(context_length=1_000_000, max_tokens=8_000),
            _last_turn_usage={"prompt_tokens": 20_000},
        )
        # Without explicit max_summary_chars pin, a 60K summary fits on a 1M parent.
        with patch.object(subagent_results.delegate_tool_config, "_load_config", return_value={}), patch(
            "hermes_cli.config.load_config_readonly", return_value={}
        ):
            batch = [{"task_index": 0, "summary": "S" * 60_000, "status": "completed"}]
            subagent_results._apply_summary_budget(batch, parent_1m)
            assert "summary_truncated" not in batch[0]

        # With explicit pin, the pin is honored.
        with patch.object(
            subagent_results.delegate_tool_config, "_load_config", return_value={"max_summary_chars": 10_000}
        ):
            batch = [{"task_index": 0, "summary": "S" * 20_000, "status": "completed"}]
            subagent_results._apply_summary_budget(batch, parent_1m)
            assert batch[0]["summary_truncated"] is True

    def test_kanban_worker_context_scales_with_context_length(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        kb.init_db()
        conn = kb_connect.connect()
        try:
            task_id = kb.create_task(
                conn,
                title="Scale test",
                body="B" * 25_000,
                assignee="khan",
                workspace_kind="dir",
                workspace_path=str(tmp_path),
            )
            kb.add_comment(conn, task_id, author="eva", body="C" * 6_000)

            with patch("hermes_cli.config.load_config_readonly", return_value={}):
                ctx_default = kbc.build_worker_context(conn, task_id)
                ctx_32k = kbc.build_worker_context(conn, task_id, context_length=32_000)
                ctx_1m = kbc.build_worker_context(conn, task_id, context_length=1_000_000)

            # Default keeps legacy 8 KiB body cap (truncated); 32K is even tighter; 1M fits all 25K.
            assert "[truncated," in ctx_default
            assert "[truncated," in ctx_32k
            assert len(ctx_32k) < len(ctx_default) < len(ctx_1m)
            assert "B" * 25_000 in ctx_1m
            assert "C" * 6_000 in ctx_1m
        finally:
            conn.close()

    def test_cron_context_scaling_and_multimb_script_spill(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            # _clip_to_context_budget backward compat + scaling
            medium = "X" * 12_000
            assert "chars omitted" in sp._clip_to_context_budget(medium)
            assert sp._clip_to_context_budget(medium, context_length=200_000) == medium

            # Multi-MB pre-run script output is bounded + spilled to cache/spillover
            big_lines = ["HEAD_LINE_START"] + [f"row {i}: " + ("Z" * 120) for i in range(20_000)] + ["TAIL_LINE_END"]
            multi_mb = "\n".join(big_lines)
            assert len(multi_mb) > 2_000_000

            job = {"id": "ab12cd34", "name": "big-script", "prompt": "Summarize.", "script": "collect.py"}
            prompt = sp._build_job_prompt(job, prerun_script=(True, multi_mb), context_length=128_000)
            assert prompt is not None
            assert len(prompt) < 70_000
            assert "HEAD_LINE_START" in prompt
            assert "TAIL_LINE_END" in prompt
            assert "cron script output truncated" in prompt
            assert "read_file(" in prompt

            match = re.search(r"Full script output saved to: (.+)", prompt)
            assert match is not None
            spill_path = Path(match.group(1).strip())
            assert spill_path.exists()
            assert spill_path.parent == tmp_path / "cache" / "spillover"
            assert spill_path.read_text(encoding="utf-8").rstrip("\n") == multi_mb

    def test_cron_script_spill_refuses_symlink_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir(parents=True)
        target_dir = tmp_path / "escape"
        target_dir.mkdir()
        os.symlink(target_dir, cache_dir / "spillover")

        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            big = "H\n" + ("Y" * 50_000) + "\nT"
            bounded = sp._bound_script_output(big, "job1", context_length=32_000)
            assert "cron script output truncated" in bounded
            assert "could not be saved to disk" in bounded
            assert list(target_dir.iterdir()) == []

    def test_file_read_max_chars_scaling_and_override(self):
        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            assert file_tool._get_max_read_chars() == file_tool._DEFAULT_MAX_READ_CHARS
            cap_32k = file_tool._get_max_read_chars(32_000)
            cap_1m = file_tool._get_max_read_chars(1_000_000)
            assert cap_32k < 30_000  # prevents 100K-char reads from eating 78% of a 32K window
            assert cap_1m > file_tool._DEFAULT_MAX_READ_CHARS

        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"file_read_max_chars": 42_000},
        ):
            assert file_tool._get_max_read_chars(32_000) == 42_000
            assert file_tool._get_max_read_chars(1_000_000) == 42_000


class TestReviewRegressions:
    def test_cron_script_spill_force_redacts_and_fails_closed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        fake_secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
        payload = f"ok line\ntoken={fake_secret}\nend\n"
        # Even with redact_secrets disabled in config, spill must force-redact.
        with patch("hermes_cli.config.load_config_readonly", return_value={"security": {"redact_secrets": False}}):
            saved = sp._spill_cron_script_output(payload, "job-secret")
        assert saved is not None
        spilled_text = Path(saved).read_text(encoding="utf-8")
        assert fake_secret not in spilled_text
        assert "ok line" in spilled_text

        # Fail-closed: if redaction raises, nothing is written and None is returned.
        spill_dir = tmp_path / "cache" / "spillover"
        before = set(spill_dir.iterdir())
        with patch("agent.redact.redact_sensitive_text", side_effect=RuntimeError("redactor down")):
            assert sp._spill_cron_script_output("unique-raw-payload-" + fake_secret, "job-fail") is None
        assert set(spill_dir.iterdir()) == before

    def test_cron_script_spill_concurrent_atomic_and_non_private(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        spill_dir = tmp_path / "cache" / "spillover"
        spill_dir.mkdir(parents=True)
        os.chmod(spill_dir, 0o755)
        payload = "line\n" * 500

        def _worker(_: int) -> str | None:
            return sp._spill_cron_script_output(payload, "same-job")

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(_worker, range(16)))

        assert all(p is not None for p in paths)
        assert len(set(paths)) == 1
        # Shared cache/spillover must not be tightened to 0o700 once force-redacted.
        assert (os.stat(spill_dir).st_mode & 0o777) == 0o755
        # No leftover temp files after atomic replace.
        assert [p.name for p in spill_dir.iterdir() if p.name.endswith(".tmp")] == []
        assert Path(paths[0]).read_text(encoding="utf-8") == payload

    @pytest.mark.parametrize("budget", [10, 50, 200, 8_000])
    def test_bound_script_output_never_exceeds_budget(self, tmp_path, monkeypatch, budget):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        single_line = "X" * (budget + 1)
        multi_line = "\n".join(f"row {i}" for i in range(budget + 50))
        with patch("agent.context_budget.resolve_dynamic_budget", return_value=budget):
            out_single = sp._bound_script_output(single_line, "job-b1", context_length=32_000)
            out_multi = sp._bound_script_output(multi_line, "job-bm", context_length=32_000)
        assert len(out_single) <= budget
        assert len(out_multi) <= budget

    @pytest.mark.parametrize(
        ("context_length", "used_tokens", "long_len"),
        [
            # 128K: headroom 24K tok -> 48K batch chars (12K/child), ceiling 30,720 (count=1)
            (128_000, 100_000, 25_000),
            # 200K: headroom 40K tok -> 80K batch chars (20K/child), ceiling 48,000 (count=1)
            (200_000, 156_000, 40_000),
        ],
    )
    def test_subagent_sibling_redistribution_works_on_128k_and_200k(
        self, tmp_path, monkeypatch, context_length, used_tokens, long_len
    ):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        parent = SimpleNamespace(
            context_compressor=SimpleNamespace(context_length=context_length, max_tokens=4_000),
            _last_turn_usage={"prompt_tokens": used_tokens},
        )
        batch = [
            {"task_index": 0, "summary": "a" * 1_000, "status": "completed"},
            {"task_index": 1, "summary": "b" * 1_000, "status": "completed"},
            {"task_index": 2, "summary": "c" * 1_000, "status": "completed"},
            {"task_index": 3, "summary": "d" * long_len, "status": "completed"},
        ]
        with patch.object(subagent_results.delegate_tool_config, "_load_config", return_value={}), patch(
            "hermes_cli.config.load_config_readonly", return_value={}
        ):
            subagent_results._apply_summary_budget(batch, parent)
        assert not any(entry.get("summary_truncated") for entry in batch)

    def test_subagent_summary_ceiling_ignores_bool_context_length(self):
        parent_bool = SimpleNamespace(
            context_compressor=SimpleNamespace(context_length=True, max_tokens=0),
            _last_turn_usage={"prompt_tokens": 100},
        )
        with patch.object(subagent_results.delegate_tool_config, "_load_config", return_value={}):
            assert subagent_results._resolve_summary_ceiling(parent_bool) == subagent_results.DEFAULT_MAX_SUMMARY_CHARS
            assert subagent_results._parent_summary_char_budget(parent_bool, 1) is None

    def test_kanban_db_build_worker_context_delegates_context_length(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        kb.init_db()
        conn = kb_connect.connect()
        try:
            task_id = kb.create_task(
                conn,
                title="Delegation test",
                body="D" * 20_000,
                assignee="khan",
                workspace_kind="dir",
                workspace_path=str(tmp_path),
            )
            with patch("hermes_cli.config.load_config_readonly", return_value={}):
                via_kb_default = kb.build_worker_context(conn, task_id)
                via_kbc_default = kbc.build_worker_context(conn, task_id)
                via_kb_1m = kb.build_worker_context(conn, task_id, context_length=1_000_000)

            assert via_kb_default == via_kbc_default
            assert "[truncated," in via_kb_default
            assert "D" * 20_000 in via_kb_1m
        finally:
            conn.close()

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_nan_and_inf_safety(self, bad):
        assert cb._positive_int(bad) is None
        assert cb._positive_float(bad) is None
        assert cb.room_left_tokens(bad, used_tokens=None) == 0  # type: ignore[arg-type]
        assert cb.room_left_tokens(128_000, used_tokens=bad, max_output_tokens=bad, reserve_fraction=bad) > 0  # type: ignore[arg-type]
        ov = {
            "prefix": {"plugin_section_chars": bad, "context_file_chars": bad},
            "surfaces": {
                "hook_context": {
                    "max_chars": bad,
                    "window_fraction": bad,
                    "room_fraction": bad,
                    "floor_chars": bad,
                    "ceiling_chars": bad,
                }
            },
        }
        prefix = cb.resolve_prefix_budgets(128_000, overrides=ov)
        assert prefix.plugin_section_chars >= 4_000
        assert cb.resolve_dynamic_budget("hook_context", context_length=128_000, overrides=ov) >= 4_000

        with patch("hermes_cli.config.load_config_readonly", return_value={"file_read_max_chars": bad}):
            assert file_tool._get_max_read_chars() == file_tool._DEFAULT_MAX_READ_CHARS
            assert file_tool._get_max_read_chars(32_000) < 30_000
