import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import cli as cli_module
from agent.i18n import t
from approval.schedule_card import DISMISSED_BY_INPUT
from cli import HermesCLI
from hermes_cli.cli_modal_mixin import ClarifyLine
from tests.waiting import wait_until


class _FakeBuffer:
    def __init__(self, text="", cursor_position=None):
        self.text = text
        self.cursor_position = len(text) if cursor_position is None else cursor_position

    def reset(self, append_to_history=False):
        self.text = ""
        self.cursor_position = 0


def _make_cli_stub():
    cli = HermesCLI.__new__(HermesCLI)
    cli._approval_state = None
    cli._approval_deadline = 0
    cli._approval_lock = threading.Lock()
    cli._clarify_line = ClarifyLine()
    cli._sudo_state = None
    cli._sudo_deadline = 0
    cli._modal_input_snapshot = None
    cli._invalidate = MagicMock()
    cli._app = SimpleNamespace(invalidate=MagicMock(), current_buffer=_FakeBuffer())
    return cli


def _make_background_cli_stub():
    cli = _make_cli_stub()
    cli._background_task_counter = 0
    cli._background_tasks = {}
    cli._ensure_runtime_credentials = MagicMock(return_value=True)
    cli._resolve_turn_agent_config = MagicMock(return_value={
        "model": "test-model",
        "runtime": {
            "api_key": "test-key",
            "base_url": "https://example.test/v1",
            "provider": "test",
            "api_mode": "chat_completions",
        },
        "request_overrides": None,
    })
    cli.max_turns = 90
    cli.enabled_toolsets = []
    cli._session_db = None
    cli.ignore_rules = False
    cli.reasoning_config = {}
    cli.service_tier = None
    cli._providers_only = None
    cli._providers_ignore = None
    cli._providers_order = None
    cli._provider_sort = None
    cli._provider_require_params = None
    cli._provider_data_collection = None
    cli._openrouter_min_coding_score = None
    cli._fallback_model = None
    cli._agent_running = False
    cli._spinner_text = ""
    cli.bell_on_complete = False
    cli.final_response_markdown = "strip"
    return cli


class TestCliApprovalUi:
    def test_smart_denied_callback_offers_only_once_and_deny(self):
        cli = _make_cli_stub()
        result = {}

        def _run_callback():
            result["value"] = cli._approval_callback(
                "rm -rf /tmp/example",
                "recursive delete",
                allow_permanent=False,
                smart_denied=True,
            )

        thread = threading.Thread(target=_run_callback, daemon=True)
        thread.start()

        deadline = time.time() + 2
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)

        assert cli._approval_state is not None
        assert cli._approval_state["choices"] == ["once", "deny"]

        cli._approval_state["response_queue"].put("deny")
        thread.join(timeout=2)
        assert result["value"] == "deny"

    def test_schedule_card_shows_the_job_not_the_synthetic_command(self):
        """kind=schedule draws a schedule card whose body is the description; command cards are unchanged."""
        import shutil as _shutil

        synthetic = "<cronjob_manage> (schedule a new job)"
        description = 'Schedule "water" (every 2h, first run 10:00 AM PST, forever): remind me to drink water'

        def _render(**kw):
            cli = _make_cli_stub()
            thread = threading.Thread(
                target=cli._approval_callback, args=(synthetic + " " * 80, description), kwargs=kw, daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((100, 40))):
                rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put("deny")
            thread.join(timeout=2)
            return rendered

        schedule = _render(kind="schedule")
        assert t("cli.tui.approval_title_schedule") in schedule
        assert synthetic not in schedule and t("cli.tui.approval_view") not in schedule
        assert "remind me to drink water" in schedule
        for key in ("approval_schedule_once", "approval_schedule_session", "approval_schedule_always",
                    "approval_deny"):
            assert t(f"cli.tui.{key}") in schedule

        edit = _render(kind="schedule_edit", allow_session=False, allow_permanent=False)
        assert t("cli.tui.approval_title_schedule_edit") in edit and synthetic not in edit
        assert t("cli.tui.approval_schedule_session") not in edit

        command = _render()
        assert t("cli.tui.approval_title") in command and synthetic in command
        assert t("cli.tui.approval_once") in command and t("cli.tui.approval_view") in command

    def test_a_cut_schedule_card_printed_the_job_above(self):
        """A short pane cuts even a one-line job; whenever the panel says "full job printed above", the
        whole job really went to scrollback first (100x18, a 380-char job on one line)."""
        import shutil as _shutil

        job = 'Schedule "trip" (once at 09:00): ' + "pack the bags and check the train times " * 9
        assert len(job) >= 380 and "\n" not in job
        printed = []
        cli = _make_cli_stub()
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((100, 18))), \
                patch("cli._cprint", side_effect=printed.append):
            thread = threading.Thread(target=cli._approval_callback, args=("<cronjob_manage>", job),
                                      kwargs={"kind": "schedule"}, daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert t("cli.tui.approval_schedule_truncated") in rendered
        assert any(job in line for line in printed), printed

    def test_a_batched_card_that_fits_shows_its_jobs_once_and_a_deny_says_jobs(self):
        """Live CLI run on 8c316c53: a three-job card (over 4 lines) was printed above the panel and again
        inside it, and its deny summary said "the job was not created". Shown once; the summary is plural."""
        import shutil as _shutil

        rows = [{"index": i, "name": n, "summary": f'"{n}" (once, Wed Dec 23 0{i}:00 PST): remind the user.'}
                for i, n in enumerate(("Taxi", "Check-in", "Pack"), 1)]
        description = "\n".join(["Schedule these 3 jobs:", *(f"{r['index']}. {r['summary']}" for r in rows),
                                 'Why: you said "flying Thursday"'])
        printed, summaries = [], []
        cli = _make_cli_stub()
        cli._persist_prompt_summary = lambda *a: summaries.append(a)
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((200, 50))), \
                patch("cli._cprint", side_effect=printed.append):
            thread = threading.Thread(target=cli._approval_callback, args=("<cronjob_manage>", description),
                                      kwargs={"kind": "schedule", "jobs": rows}, daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert "Check-in" in rendered and not any("Check-in" in line for line in printed), printed
        assert summaries and summaries[-1][-1] == t("cli.approval.schedule_outcome_deny_batch"), summaries

    def test_a_resize_never_claims_an_unprinted_job_was_printed_above(self):
        """The job fit when the card opened (so nothing went to scrollback); a later shrink cuts it,
        and the panel must not say "full job printed above" (PR #158289 review)."""
        import shutil as _shutil

        job = 'Schedule "trip" (once at 09:00): ' + "pack the bags and check the train times " * 9
        printed = []
        cli = _make_cli_stub()
        size = {"value": _shutil.os.terminal_size((100, 40))}
        with patch("cli.shutil.get_terminal_size", side_effect=lambda *a, **k: size["value"]), \
                patch("cli._cprint", side_effect=printed.append):
            thread = threading.Thread(target=cli._approval_callback, args=("<cronjob_manage>", job),
                                      kwargs={"kind": "schedule"}, daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            size["value"] = _shutil.os.terminal_size((100, 18))
            rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert not any(job in line for line in printed), printed
        assert t("cli.tui.approval_schedule_truncated") not in rendered
        assert t("cli.approval.schedule_truncated_enlarge") in rendered

    def test_nine_long_jobs_keep_every_checkbox_on_a_24_row_terminal(self):
        """greptile on e1e6ee1f: each row was the job's full summary, so a 24-row panel cut the later
        checkboxes and the user toggled them blind. Rows are short names; the full text follows them."""
        import shutil as _shutil

        jobs = [{"index": i, "name": f"job {i}", "summary": f'"job {i}" (daily 0{i}:00): ' + "long text " * 20}
                for i in range(1, 10)]
        description = "\n".join(["Schedule these 9 jobs:", *(f"{j['index']}. {j['summary']}" for j in jobs)])
        cli = _make_cli_stub()
        thread = threading.Thread(target=cli._approval_callback, args=("<cronjob_manage>", description),
                                  kwargs={"kind": "schedule", "jobs": jobs}, daemon=True)
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((100, 24))), \
                patch("cli._cprint"):
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert all(f"[x] {i}. job {i}" in rendered for i in range(1, 10)), rendered

    def test_the_card_kinds_import_on_every_supported_python(self):
        """greptile P1 on e1e6ee1f: a MappingProxyType dataclass default is unhashable, and Python 3.11's
        dataclass refuses it at import, so the classic CLI failed to start."""
        import dataclasses
        from types import MappingProxyType
        from hermes_cli.cli_approval_kinds import _CARDS
        for card in _CARDS.values():  # 3.11 refuses a dict or mappingproxy default ("use default_factory")
            for f in dataclasses.fields(card):
                assert not isinstance(f.default, (dict, list, set, MappingProxyType)), f.name

    def test_batched_schedule_card_toggles_jobs_and_returns_the_kept_ones(self):
        """Number keys toggle jobs ([x]/[ ]); the approve answer carries ``include``; none kept = deny."""
        import shutil as _shutil

        jobs = [{"index": 1, "name": "water", "summary": '"water" (every 2h): drink water'},
                {"index": 2, "name": "walk", "summary": '"walk" (daily 18:00): go for a walk'},
                {"index": 3, "name": "read", "summary": '"read" (daily 21:00): read a chapter'}]
        description = "\n".join(["Schedule these 3 jobs (uncheck any you don't want):",
                                 *(f"{j['index']}. {j['summary']}" for j in jobs), "You asked for reminders."])
        event = SimpleNamespace(app=SimpleNamespace(invalidate=MagicMock()))

        summaries = []

        def _answer(toggles, choice="once"):
            cli = _make_cli_stub()
            cli._persist_prompt_summary = lambda *a: summaries.append(a[-1])
            out = {}
            thread = threading.Thread(
                target=lambda: out.update(value=cli._approval_callback(
                    "<cronjob_manage>", description, kind="schedule", jobs=jobs)), daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            for idx in toggles:
                cli._tui_make_approval_number_handler(idx)(event)
            with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((100, 40))):
                rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            cli._approval_state["response_queue"].put(choice)
            thread.join(timeout=2)
            return out["value"], rendered

        value, rendered = _answer([1])  # key "2" drops the walk
        assert value == "once" and value.include == [1, 3]
        # The summary says what was answered (how many were selected), never that a job was saved.
        assert summaries[-1].startswith(t("cli.approval.outcome_once")) and "2/3" in summaries[-1], summaries
        assert "[x] 1. water" in rendered and "[ ] 2. walk" in rendered and "[x] 3. read" in rendered
        assert rendered.count('"walk" (daily 18:00)') == 1  # the description's own list is not repeated
        # A card listing several jobs is titled for several, not "Schedule this job?" over "Schedule these 3 jobs".
        assert t("cli.tui.approval_title_schedule_batch") in rendered
        assert t("cli.tui.approval_title_schedule") not in rendered

        value, _ = _answer([])
        assert value == "once" and value.include == [1, 2, 3]

        value, rendered = _answer([0, 1, 2])
        assert value == "deny" and getattr(value, "include", None) is None
        assert t("cli.approval.jobs_none_kept") in rendered

        value, _ = _answer([1], choice="deny")
        assert value == "deny" and getattr(value, "include", None) is None
        assert summaries[-1] == t("cli.approval.schedule_outcome_deny_batch")

    def test_a_card_with_more_jobs_than_digits_pages_so_every_job_can_be_dropped(self):
        """Digits 1-9 toggle the jobs of the page shown and 0 turns the page: job 11 of 12 can be dropped
        (the keys used to reach only jobs 1-10)."""
        jobs = [{"index": i, "name": f"job{i}", "summary": f'"job{i}" (daily): step {i}'} for i in range(1, 13)]
        description = "\n".join(["Schedule these 12 jobs:", *(f"{j['index']}. {j['summary']}" for j in jobs)])
        event = SimpleNamespace(app=SimpleNamespace(invalidate=MagicMock()))
        cli = _make_cli_stub()
        out = {}
        thread = threading.Thread(target=lambda: out.update(value=cli._approval_callback(
            "<cronjob_manage>", description, kind="schedule", jobs=jobs)), daemon=True)
        thread.start()
        wait_until(lambda: cli._approval_state is not None, what="the approval panel")
        from hermes_cli.cli_approval_kinds import jobs_page
        state = cli._approval_state
        size = state.get("page_size", 9)  # the panel sizes its page to the rows it can draw
        while 11 not in [j.index for j in jobs_page(state["jobs"], state.get("page", 0), size)]:
            cli._tui_make_approval_number_handler(9)(event)  # "0": the next page
        shown = [j.index for j in jobs_page(state["jobs"], state["page"], size)]
        cli._tui_make_approval_number_handler(shown.index(11))(event)  # job 11's digit on that page
        cli._approval_state["response_queue"].put("once")
        thread.join(timeout=2)
        assert out["value"] == "once" and out["value"].include == [i for i in range(1, 13) if i != 11]

    def test_session_less_gate_offers_only_once_and_deny(self):
        """A gate that re-asks every time must not advertise a session scope.

        The protected agent-instruction gate (tools/builtin/files/tool.py) grants one
        operation and persists nothing, so offering "session" here makes every
        later write re-prompt and reads as a broken gate (#81887).
        """
        cli = _make_cli_stub()
        result = {}

        def _run_callback():
            result["value"] = cli._approval_callback(
                "<write to AGENTS.md>",
                "protected agent-instruction file",
                allow_permanent=False,
                allow_session=False,
            )

        thread = threading.Thread(target=_run_callback, daemon=True)
        thread.start()

        deadline = time.time() + 2
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)

        assert cli._approval_state is not None
        assert cli._approval_state["choices"] == ["once", "deny"]

        cli._approval_state["response_queue"].put("once")
        thread.join(timeout=2)
        assert result["value"] == "once"


    def test_sudo_prompt_restores_existing_draft_after_response(self):
        cli = _make_cli_stub()
        cli._app.current_buffer = _FakeBuffer("draft command", cursor_position=5)
        result = {}

        def _run_callback():
            result["value"] = cli._sudo_password_callback()

        with patch.object(cli_module, "_cprint"):
            thread = threading.Thread(target=_run_callback, daemon=True)
            thread.start()

            deadline = time.time() + 2
            while cli._sudo_state is None and time.time() < deadline:
                time.sleep(0.01)

            assert cli._sudo_state is not None
            assert cli._app.current_buffer.text == ""

            cli._app.current_buffer.text = "secret"
            cli._app.current_buffer.cursor_position = len("secret")
            cli._sudo_state["response_queue"].put("secret")

            thread.join(timeout=2)

        assert result["value"] == "secret"
        assert cli._app.current_buffer.text == "draft command"
        assert cli._app.current_buffer.cursor_position == 5


    def test_handle_approval_selection_view_expands_in_place(self):
        cli = _make_cli_stub()
        cli._approval_state = {
            "command": "sudo dd if=/tmp/in of=/usr/share/keyrings/githubcli-archive-keyring.gpg bs=4M status=progress",
            "description": "disk copy",
            "choices": ["once", "session", "always", "deny", "view"],
            "selected": 4,
            "response_queue": queue.Queue(),
        }

        cli._handle_approval_selection()

        assert cli._approval_state is not None
        assert cli._approval_state["show_full"] is True
        assert "view" not in cli._approval_state["choices"]
        assert cli._approval_state["selected"] == 3
        assert cli._approval_state["response_queue"].empty()






    @pytest.mark.parametrize("command, description, cut", [
        ("\n".join(f"rm f{i}" for i in range(11)), "recursive delete", True),
        ("rm -rf build", "\n".join(f"reason {i}" for i in range(14)), True),
        ("rm -rf build", "recursive delete", False),
    ])
    def test_show_full_command_prints_what_the_panel_cuts(self, command, description, cut):
        """The panel cut a short command of many lines, or a long description, with no way to read the
        rest (#77764). The full view is offered for those and prints both above the panel, escaped."""
        import shutil as _shutil

        command += " \x1b[8mhidden"
        printed, rendered = [], []
        cli = _make_cli_stub()
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((60, 20))), \
                patch("cli._cprint", side_effect=printed.append):
            thread = threading.Thread(target=cli._approval_callback, args=(command, description), daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            state = cli._approval_state
            assert ("view" in state["choices"]) is cut
            if cut:
                state["selected"] = state["choices"].index("view")
                cli._handle_approval_selection()
            rendered = "".join(text for _style, text in cli._get_approval_display_fragments())
            above = "\n".join(printed)
            state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert t("cli.tui.approval_deny") in rendered
        if cut:
            assert all(line in above for line in [*command.split("\n")[:-1], *description.split("\n")])
            assert "\x1b[8m" not in above
            assert "above" in rendered and "/logs" not in rendered

    def test_a_cut_command_never_looks_complete(self):
        """In a short pane the panel showed only "echo ok" of a command whose next line deletes files."""
        from hermes_cli.cli_approval_panel import approval_panel_layout

        for show_full in (False, True):
            for rows in range(6, 20):
                state = {"command": "echo ok\n" * 9 + "rm -rf /tmp/x", "description": "recursive delete",
                         "choices": ["once", "session", "always", "deny"], "show_full": show_full}
                shown = approval_panel_layout(state, rows).body_rows
                assert "rm -rf /tmp/x" in shown or "…" in "".join(shown), (rows, shown)

    @pytest.mark.parametrize("command", ["git status", "\n".join(["pwd"] * 8), "echo " + "x" * 3000],
                             ids=["short", "many-lines", "long"])
    @pytest.mark.parametrize("size", [(80, 12), (80, 17), (80, 18), (80, 20), (80, 24), (32, 18), (40, 20)])
    def test_a_cut_description_always_says_so(self, command, size):
        """At 80x18 the "Show full command" row took the description's last row: the panel showed neither
        the reason for the prompt nor that there was one. Checked on open and again after the full view."""
        import shutil as _shutil
        from hermes_cli.cli_render import _cells

        reasons = [f"reason {i}" for i in range(12)]
        cli = _make_cli_stub()
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size(size)), patch("cli._cprint"):
            thread = threading.Thread(target=cli._approval_callback, args=(command, "\n".join(reasons)), daemon=True)
            thread.start()
            wait_until(lambda: cli._approval_state is not None, what="the approval panel")
            state = cli._approval_state
            opened = "".join(text for _style, text in cli._get_approval_display_fragments())
            offered = list(state["choices"])
            state["selected"] = offered.index("view")
            cli._handle_approval_selection()
            expanded = "".join(text for _style, text in cli._get_approval_display_fragments())
            state["response_queue"].put("deny")
            thread.join(timeout=2)
        assert offered == ["once", "session", "always", "deny", "view"]
        for panel, choices in ((opened, 5), (expanded, 4)):
            lines = panel.splitlines()
            last_choice = max(i for i, line in enumerate(lines) if f"{choices}. " in line)
            below = " ".join(line.strip("│ ") for line in lines[last_choice + 1:])
            assert all(f"{n}. " in panel for n in range(1, choices + 1))
            assert any(said in f"{lines[0]} {below}" for said in ("… (description truncated", "… (choose")), panel
            assert len({_cells(line) for line in lines}) == 1, panel  # the borders stay aligned

    def test_the_full_view_row_does_not_push_out_a_description_that_fits(self):
        """A one-line reason at 80x18 disappeared for the row that offers to show it."""
        import shutil as _shutil

        cli = _make_cli_stub()
        cli._approval_state = {"command": "git status", "description": "publishes the branch", "selected": 0,
                               "choices": ["once", "session", "always", "deny", "view"], "response_queue": queue.Queue()}
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((80, 18))):
            lines = "".join(text for _style, text in cli._get_approval_display_fragments()).splitlines()
        assert any("publishes the branch" in line for line in lines) and len(lines) <= 12

    @pytest.mark.parametrize("command, reason", [
        ("pwd\n" * 7 + "echo END", "reason"), ("git status", "\n".join(f"reason {i}" for i in range(8)))],
        ids=["command", "description"])
    def test_shrinking_an_open_panel_offers_the_full_text(self, command, reason):
        """The choice was added only on opening: a window made smaller cut the text with no way to read it."""
        import shutil as _shutil

        cli = _make_cli_stub()
        event = SimpleNamespace(app=SimpleNamespace(invalidate=MagicMock(), current_buffer=_FakeBuffer()))
        decisions = ["once", "session", "always", "deny"]
        with patch("cli.shutil.get_terminal_size") as size, patch("cli._cprint") as printed:
            def draw(rows):
                size.return_value = _shutil.os.terminal_size((80, rows))
                return "".join(text for _style, text in cli._get_approval_display_fragments())

            size.return_value = _shutil.os.terminal_size((80, 28))
            answers = []
            thread = threading.Thread(target=lambda: answers.append(cli._approval_callback(command, reason)), daemon=True)
            thread.start()
            state = wait_until(lambda: cli._approval_state, what="the approval panel")
            assert "Show full command" not in draw(28) and state["choices"] == decisions
            state["selected"] = 3
            size.return_value = _shutil.os.terminal_size((80, 18))
            cli._tui_make_approval_number_handler(4)(event)  # 5, before the smaller window is drawn
            assert cli._approval_state is state and state["selected"] == 3 and not printed.called

            shrunk = draw(18)
            assert "❯ 4. Deny" in shrunk and "5. Show full command" in shrunk
            assert state["choices"] == [*decisions, "view"]
            assert "5. Show full command" in draw(28)  # growing keeps it
            draw(18)
            assert state["choices"] == [*decisions, "view"]

            cli._tui_make_approval_number_handler(4)(event)
            assert printed.call_count == 1 and all(line in printed.call_args.args[0]
                                                   for line in (command.splitlines()[-1], reason.splitlines()[-1]))
            assert "Show full command" not in draw(18) + draw(14) and state["choices"] == decisions
            cli._tui_make_approval_number_handler(3)(event)
            thread.join(timeout=5)
        assert answers == ["deny"]

    def test_shrinking_a_schedule_card_adds_no_choice(self):
        """Its body is the description, which has its own notice and its own way to scrollback."""
        import shutil as _shutil

        cli = _make_cli_stub()
        cli._approval_state = {"command": "<cronjob_manage>", "description": "remind me\n" * 30, "kind": "schedule",
                               "choices": ["once", "deny"], "selected": 0, "response_queue": queue.Queue()}
        with patch("cli.shutil.get_terminal_size", return_value=_shutil.os.terminal_size((80, 18))):
            cli._get_approval_display_fragments()
        assert cli._approval_state["choices"] == ["once", "deny"]

    def test_approval_display_truncates_giant_command_in_view_mode(self):
        """If the user hits /view on a massive command, choices still render.

        The command gets truncated with a marker; the description gets dropped
        if there's no remaining row budget.
        """
        cli = _make_cli_stub()
        # 50 lines of command when wrapped at ~64 chars.
        giant_cmd = "bash -c 'echo " + ("x" * 3000) + "'"
        cli._approval_state = {
            "command": giant_cmd,
            "description": "shell command via -c/-lc flag",
            "choices": ["once", "session", "always", "deny"],
            "selected": 0,
            "show_full": True,
            "response_queue": queue.Queue(),
        }

        import shutil as _shutil

        with patch("cli.shutil.get_terminal_size",
                   return_value=_shutil.os.terminal_size((100, 24))):
            fragments = cli._get_approval_display_fragments()

        rendered = "".join(text for _style, text in fragments)

        # All four choices visible even with a huge command.
        for key in ("approval_once", "approval_session", "approval_always", "approval_deny"):
            label = t(f"cli.tui.{key}")
            assert label in rendered, f"choice {label!r} missing"

        # Command got truncated with a marker.
        assert t("cli.tui.approval_command_truncated") in rendered

    def test_background_task_registers_thread_local_approval_callbacks(self):
        """Background /btw tasks must use the prompt_toolkit approval UI.

        The foreground chat path registers dangerous-command callbacks inside
        its worker thread because tools.terminal_tool stores them in
        threading.local(). /background used to skip that, so dangerous commands
        fell back to raw input() in a background thread and timed out under
        prompt_toolkit.
        """
        cli = _make_background_cli_stub()
        seen = {}

        class FakeAgent:
            def __init__(self, **kwargs):
                self._print_fn = None
                self.thinking_callback = None

            def run_conversation(self, **kwargs):
                from tools.terminal_tool import (
                    _get_approval_callback,
                    _get_sudo_password_callback,
                )

                seen["approval"] = _get_approval_callback()
                seen["sudo"] = _get_sudo_password_callback()
                return {
                    "final_response": "done",
                    "messages": [],
                    "completed": True,
                    "failed": False,
                }

        with patch("run_agent.AIAgent", FakeAgent), \
             patch.object(cli_module, "_cprint"), \
             patch.object(cli_module, "ChatConsole") as chat_console:
            chat_console.return_value.print = MagicMock()
            cli._handle_background_command("/bg check weather")

            # Join the worker thread deterministically rather than polling a
            # wall-clock deadline — under load the thread's finally-block pop
            # of _background_tasks can lag a fixed timeout, which flaked CI.
            for _thread in list(cli._background_tasks.values()):
                _thread.join(timeout=10)

        assert seen["approval"].__self__ is cli
        assert seen["approval"].__func__ is HermesCLI._approval_callback
        assert seen["sudo"].__self__ is cli
        assert seen["sudo"].__func__ is HermesCLI._sudo_password_callback
        assert not cli._background_tasks


def _make_real_paint_cli_stub():
    """A stub whose modal repaint path runs the REAL _paint_now / _invalidate.

    Both gates are set adversarially: _resize_recovery_pending=True and a recent
    _last_invalidate inside the throttle window. A throttled _invalidate() would
    be dropped under these conditions — _paint_now must paint regardless.
    """
    cli = HermesCLI.__new__(HermesCLI)
    cli._approval_state = None
    cli._approval_deadline = 0
    cli._approval_lock = threading.Lock()
    cli._sudo_state = None
    cli._sudo_deadline = 0
    cli._clarify_state = None
    cli._clarify_freetext = False
    cli._clarify_deadline = 0
    cli._modal_input_snapshot = None
    # Real methods, not mocks.
    cli._paint_now = HermesCLI._paint_now.__get__(cli, HermesCLI)
    cli._invalidate = HermesCLI._invalidate.__get__(cli, HermesCLI)
    cli._resize_recovery_pending = True       # gate 1: resize in flight
    cli._last_invalidate = time.monotonic()   # gate 2: inside throttle window
    cli._app = SimpleNamespace(invalidate=MagicMock(), current_buffer=_FakeBuffer())
    return cli


class TestModalPaintNow:
    """Regression for #41098 — modal prompts must paint immediately.

    The dangerous-command approval, clarify, and sudo prompts run their wait
    loop on a background thread, set modal state a ConditionalContainer reads,
    then must repaint so the panel becomes visible. They used the throttled
    _invalidate(), whose paint is silently dropped on a 250ms window collision
    or while a resize is pending — so the prompt timed out unseen. They now use
    _paint_now(), which paints directly like the modal key-binding handlers.
    """

    def test_paint_now_bypasses_throttle_and_resize_guard(self):
        cli = _make_real_paint_cli_stub()
        # A bare _invalidate() is suppressed under both gates...
        cli._invalidate()
        assert not cli._app.invalidate.called
        # ...but _paint_now() always paints.
        cli._paint_now()
        assert cli._app.invalidate.called


    def test_secret_response_teardown_paints(self):
        """_submit_secret_response tears the secret panel down via _paint_now,
        so the panel clears immediately rather than being held by the throttle."""
        cli = _make_real_paint_cli_stub()
        cli._secret_state = {"response_queue": queue.Queue()}
        cli._secret_deadline = 0
        cli._submit_secret_response("hunter2")
        assert cli._secret_state is None
        assert cli._app.invalidate.called
        assert cli._secret_state is None  # cleared


class TestApprovalCallbackThreadLocalWiring:
    """Regression guard for the thread-local callback freeze (#13617 / #13618).

    After 62348cff made _approval_callback / _sudo_password_callback thread-local
    (ACP GHSA-qg5c-hvr5-hjgr), the CLI agent thread could no longer see callbacks
    registered in the main thread — the dangerous-command prompt silently fell
    back to stdin input() and deadlocked against prompt_toolkit. The fix is to
    register the callbacks INSIDE the agent worker thread (matching the ACP
    pattern). These tests lock in that invariant.
    """

    def test_main_thread_registration_is_invisible_to_child_thread(self):
        """Confirms the underlying threading.local semantics that drove the bug.

        If this ever starts passing as "visible", the thread-local isolation
        is gone and the ACP race GHSA-qg5c-hvr5-hjgr may be back.
        """
        from tools.terminal_tool import (
            set_approval_callback,
            _get_approval_callback,
        )

        def main_cb(_cmd, _desc):
            return "once"

        set_approval_callback(main_cb)
        try:
            seen = {}

            def _child():
                seen["value"] = _get_approval_callback()

            t = threading.Thread(target=_child, daemon=True)
            t.start()
            t.join(timeout=2)
            assert seen["value"] is None
        finally:
            set_approval_callback(None)

class TestPersistPromptSummary:
    """display.persist_prompts — one-line scrollback record of resolved modals."""

    def _resolve_approval(self, cli, answer, command="rm -rf /tmp/scratch"):
        result = {}

        def _run():
            result["value"] = cli._approval_callback(command, "danger")

        t = threading.Thread(target=_run, daemon=True)
        t.start()
        deadline = time.time() + 2
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)
        cli._approval_state["response_queue"].put(answer)
        t.join(timeout=2)
        return result["value"]

    def test_approval_resolution_prints_summary_line(self):
        cli = _make_cli_stub()
        printed = []
        with patch.object(cli_module, "_cprint", printed.append):
            verdict = self._resolve_approval(cli, "session")
        assert verdict == "session"
        summary = "\n".join(printed)
        assert "Approval" in summary
        assert "rm -rf /tmp/scratch" in summary
        assert "allowed for session" in summary


    def test_persist_prompts_false_suppresses_summary(self):
        cli = _make_cli_stub()
        printed = []
        with patch.dict(cli_module.CLI_CONFIG.get("display", {}), {"persist_prompts": False}), \
             patch.object(cli_module, "_cprint", printed.append):
            verdict = self._resolve_approval(cli, "once")
        assert verdict == "once"
        assert not any("Approval" in p for p in printed)

    def test_clarify_resolution_prints_summary_line(self):
        cli = _make_cli_stub()
        cli._clarify_state = None
        cli._clarify_freetext = False
        cli._clarify_deadline = 0
        printed = []
        result = {}

        def _run():
            result["value"] = cli._clarify_callback([{
                "qid": "q0", "question": "Pick a path?", "choices": ["A", "B"],
                "choices_offered": ["A", "B"], "multi_select": False}])

        with patch.object(cli_module, "_cprint", printed.append):
            t = threading.Thread(target=_run, daemon=True)
            t.start()
            deadline = time.time() + 2
            while cli._clarify_state is None and time.time() < deadline:
                time.sleep(0.01)
            cli._clarify_batch_lock(cli._clarify_state, "B")
            t.join(timeout=2)

        assert result["value"] == {"answers": {"q0": "B"}, "outcome": "submitted"}
        summary = "\n".join(printed)
        assert "Clarify" in summary
        assert "Pick a path?" in summary
        assert "B" in summary


class TestClearOverlaysForInterrupt:
    """Regression tests for #14026 — interrupting a running agent must clear
    every input-blocking overlay (approval/clarify/sudo/secret) so the CLI
    isn't left frozen with no thread servicing the prompt."""

    def _make_cli(self):
        cli = _make_cli_stub()
        # Attributes the helper touches that the base stub doesn't set.
        cli._clarify_state = None
        cli._clarify_freetext = False
        cli._secret_state = None
        cli._secret_deadline = 0
        cli._paint_now = MagicMock()
        return cli

    def test_clears_all_four_overlays_and_unblocks_queues(self):
        cli = self._make_cli()
        approval_q = queue.Queue()
        clarify_q = queue.Queue()
        sudo_q = queue.Queue()
        secret_q = queue.Queue()
        cli._approval_state = {"response_queue": approval_q}
        cli._clarify_state = {"response_queue": clarify_q}
        cli._clarify_freetext = True
        cli._sudo_state = {"response_queue": sudo_q, "timeout": 60}
        cli._sudo_deadline = 99999.0
        cli._secret_state = {"response_queue": secret_q, "var_name": "X"}

        cli._clear_active_overlays_for_interrupt()

        # All states nilled out.
        assert cli._approval_state is None
        assert cli._clarify_state is None
        assert cli._clarify_freetext is False
        assert cli._sudo_state is None
        assert cli._sudo_deadline == 0
        assert cli._secret_state is None

        # Each blocked thread would have received a terminal value.
        assert approval_q.get_nowait() == "deny"
        assert clarify_q.get_nowait() is None
        assert sudo_q.get_nowait() == ""
        assert secret_q.get_nowait() == ""


    def test_dead_queue_does_not_block_clearing_others(self):
        """A queue that raises on put() must not prevent the remaining
        overlays from being cleared."""
        cli = self._make_cli()

        class _DeadQueue:
            def put(self, *_a, **_k):
                raise RuntimeError("queue gone")

        clarify_q = queue.Queue()
        cli._approval_state = {"response_queue": _DeadQueue()}
        cli._clarify_state = {"response_queue": clarify_q}

        cli._clear_active_overlays_for_interrupt()

        assert cli._approval_state is None  # cleared despite dead queue
        assert cli._clarify_state is None
        assert clarify_q.get_nowait() is None


@pytest.mark.parametrize("choices, typed, optional, dismissed", [
    (["once", "session", "always", "deny"], "actually, what about Friday?", False, True),  # an older gateway's suggestion
    (["once", "session", "always", "deny"], "", True, False),       # nothing typed: Enter answers as before
    (["once", "deny"], "actually, what about Friday?", False, False),  # a job that acts outward: required
    (["once", "deny"], "actually, what about Friday?", True, True),  # an offered job that can: still optional
])
def test_typing_a_message_dismisses_a_job_suggestion_and_sends_it(choices, typed, optional, dismissed):
    """Classic CLI: a job suggestion's panel is optional. A typed message dismisses it (nothing saved; a
    digit goes into the message) and Enter then sends the message as usual; a required card keeps Enter =
    answer and its digit keys."""
    from prompt_toolkit.buffer import Buffer
    cli = HermesCLI.__new__(HermesCLI)
    cli._connection_state = cli._sudo_state = cli._secret_state = None
    answers = queue.Queue()
    cli._approval_state = {"kind": "schedule", "choices": choices, "selected": 0, "response_queue": answers,
                           "optional": optional, "command": "<cronjob_manage>", "description": "Schedule \"Pack\""}
    buf = Buffer()
    buf.text, buf.cursor_position = typed, len(typed)
    later = []  # what runs once the key's handler, which sends the message, is done
    loop = SimpleNamespace(call_soon=lambda fn, *args: later.append(lambda: fn(*args)))
    event = SimpleNamespace(app=SimpleNamespace(current_buffer=buf, invalidate=MagicMock(), loop=loop))
    if typed:
        cli._tui_make_approval_number_handler(1)(event)  # the key "2"
        assert (buf.text.endswith("2") and cli._approval_state is not None) is dismissed
        buf.text = typed
        cli._approval_state = cli._approval_state or {"kind": "schedule", "choices": choices, "selected": 0,
                                                      "response_queue": answers, "optional": optional}
        while not answers.empty():
            answers.get_nowait()
    handled = cli._tui_enter_overlay(event)
    # The message goes out first: a gateway session's owner withdraws the card on it, before our answer.
    assert handled is not dismissed and answers.empty() is dismissed
    for run in later:
        run()
    answer = answers.get_nowait()
    assert answer == ("cancelled" if dismissed else "once")  # never "deny": nobody declined
    assert not dismissed or answer.cause == DISMISSED_BY_INPUT
    assert cli._approval_state is None and buf.text == typed  # the message is still there to be sent
