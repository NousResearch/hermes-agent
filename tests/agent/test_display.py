"""Tests for agent/display.py — build_tool_preview() and inline diff previews."""

import base64
import hashlib
import json
import re
import time
from unittest.mock import MagicMock
from urllib.parse import quote

import pytest

import agent.display as display_module
from agent.display import (
    build_tool_preview,
    capture_local_edit_snapshot,
    extract_edit_diff,
    get_cute_tool_message,
    prepare_tool_preview,
    redact_preview_text,
    redact_tool_args_for_display,
    set_tool_preview_max_len,
    _summarize_rendered_diff_sections,
    render_edit_diff_with_delta,
)


@pytest.fixture(autouse=True)
def reset_tool_preview_max_len():
    set_tool_preview_max_len(0)
    yield
    set_tool_preview_max_len(0)


def test_cute_tool_message_falls_back_when_renderer_raises(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("cosmetic failure")

    monkeypatch.setattr(display_module, "_get_cute_tool_message", _boom)

    result = get_cute_tool_message("web_extract", {"urls": []}, 0.25)
    assert isinstance(result, str) and result


TOKEN = "ghp_" + "Ab3dE6fG9hI2jK5mN8pQ1rS4tU7vW0xY3zA6"
# Fake key: deterministic base64 in PEM's 64-column layout, with one line opening on ``/`` like a path.
PEM_LINES = [
    lead + base64.b64encode(hashlib.sha512(lead.encode() + bytes([i])).digest()).decode()[: 64 - len(lead)]
    for i, lead in enumerate(("MIIEvQIBADAN", "", "/", "", "", ""))
]


def _assert_no_token_stub(preview: str, token: str) -> None:
    """The redactor's masked form keeps at most 12 body characters before an ellipsis; a raw
    clip-before-redact leaves 13+ contiguous body characters when the window is wider."""
    assert token not in preview, f"raw token leaked: {preview}"
    body = token[4:]
    for start in range(len(body) - 12):
        chunk = body[start : start + 13]
        assert chunk not in preview, f"token body stub {chunk!r} leaked: {preview}"


class TestBuildToolPreview:
    """Tests for build_tool_preview defensive handling and normal operation."""

    def test_none_args_returns_none(self):
        """PR #453: None args should not crash, should return None."""
        assert build_tool_preview("terminal", None) is None


    def test_memory_patch_preview_shows_the_span_being_edited(self):
        args = {"action": "patch", "target": "memory", "old_text": "port 8080", "content": "port 9090"}
        assert build_tool_preview("memory", args) == '~memory: "port 8080"'
        assert '~memory: "port 8080"' in get_cute_tool_message("memory", args, 0.1)

    def test_memory_operations_batch_previews_its_first_op_and_the_rest_count(self):
        # operations[] is the memory tool's only advertised shape, so progress lines read it.
        one = {"target": "user", "operations": [{"action": "add", "content": "Name: Alice"}]}
        assert build_tool_preview("memory", one) == '+user: "Name: Alice"'
        assert '+user: "Name: Alice"' in get_cute_tool_message("memory", one, 0.1)
        three = {"target": "memory", "operations": [
            {"action": "remove", "old_text": "port 8080"}, {"action": "add", "content": "a"},
            {"action": "patch", "old_text": "b", "content": "c"}]}
        assert build_tool_preview("memory", three) == '-memory: "port 8080" (2 more)'
        assert '-memory: "port 8080" (2 more)' in get_cute_tool_message("memory", three, 0.1)

    def test_generic_previews_redact_credentials(self):
        """Every builder path — including the primary-argument fallback used by MCP/plugin
        tools — goes through the display redactor before truncation."""
        token = TOKEN
        cases = [
            ("web_search", {"query": f"token {token}"}),
            ("memory", {"action": "add", "target": "notes", "content": f"key {token}"}),
            ("delegate_task", {"goal": f"use token {token}"}),
            ("mcp__db__query", {"query": f"select '{token}'"}),
            ("execute_code", {"code": f'API_KEY="{token}"\nprint(1)'}),
            ("terminal", {"command": f'curl -H "Authorization: Bearer {token}" https://x'}),
        ]
        for name, args in cases:
            preview = build_tool_preview(name, args, 80)
            assert preview is not None, name
            _assert_no_token_stub(preview, token)
            assert "***" in preview or "..." in preview or "…" in preview, f"{name} not masked: {preview}"

    def test_fixed_clip_builders_redact_before_their_own_clip(self):
        """Builders that clip to a small fixed width (session_search 25, send_message 20,
        memory 25/20, process_manage 20, browser_exec comment 80, delegate goals 40) must redact
        the source first — clipping first leaves a token stub the redactor cannot match."""
        token = TOKEN
        cases = [
            ("session_search", {"query": token}),
            ("send_message", {"target": "x", "message": token}),
            ("memory", {"action": "add", "target": "notes", "content": token}),
            ("memory", {"action": "patch", "target": "notes", "old_text": token}),
            ("process_manage", {"action": "wait", "session_id": "s1", "data": token}),
            ("browser_exec", {"code": f"# {'a' * 48} {token}\nprint(1)"}),
            ("delegate_task", {"tasks": [{"goal": token}]}),
        ]
        for name, args in cases:
            preview = build_tool_preview(name, args, 80)
            assert preview is not None, name
            _assert_no_token_stub(preview, token)

    def test_each_builder_redacts_its_source_before_its_own_clip(self):
        """Call the builders directly on raw arguments: a builder that clips before redacting
        leaves 13+ contiguous token-body characters (the mask keeps 12 then ``...``)."""
        token = TOKEN
        body13 = token[4:17]
        builders = [
            lambda: display_module._PREVIEW_BUILDERS["session_search"]({"query": token}, 80),
            lambda: display_module._preview_send_message({"target": "x", "message": token}, 80),
            lambda: display_module._preview_memory({"action": "add", "target": "notes", "content": token}, 80),
            lambda: display_module._preview_memory(
                {"action": "patch", "target": "notes", "old_text": token}, 80
            ),
            lambda: display_module._preview_process_manage(
                {"action": "wait", "session_id": "s1", "data": token}, 80
            ),
            lambda: display_module._preview_delegate_task({"tasks": [{"goal": token}]}, 80),
            lambda: display_module._preview_clarify(
                {"questions": [{"question": token}]}, 80
            ),
            lambda: display_module._preview_delegate_task({"goal": token}, 80),
            lambda: display_module._PREVIEW_BUILDERS["tool_search"]({"queries": [token]}, 80),
            lambda: display_module._PREVIEW_BUILDERS["terminal"]({"command": token}, 80),
            lambda: display_module._PREVIEW_BUILDERS["execute_code"]({"code": token}, 80),
        ]
        for build in builders:
            preview = build()
            assert preview is not None
            assert body13 not in preview, f"builder clipped raw token before redacting: {preview}"
            assert token not in preview, f"raw token: {preview}"

    def test_delegate_task_still_shows_every_goal_after_redaction(self):
        preview = build_tool_preview("delegate_task", {"tasks": [{"goal": "A" * 100}, {"goal": "B" * 20}]}, 80)
        assert preview is not None
        assert "B" * 8 in preview, f"second goal starved: {preview}"

    def test_unlimited_preview_also_redacts(self):
        token = TOKEN
        preview = build_tool_preview("web_search", {"query": f"token {token}"}, 0)
        assert preview is not None
        _assert_no_token_stub(preview, token)

    def test_preview_token_straddling_the_cap_is_masked_not_cut(self):
        token = TOKEN
        preview = build_tool_preview("web_search", {"query": "x" * 50 + " " + token}, 80)
        assert preview is not None
        assert len(preview) <= 80
        _assert_no_token_stub(preview, token)
        assert "***" in preview or "..." in preview or "…" in preview, f"not masked: {preview}"

    def test_unterminated_pem_in_a_preview_never_shows_its_body(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        preview = build_tool_preview("web_search", {"query": f"key -----BEGIN RSA PRIVATE KEY----- {body}"}, 80)
        assert preview is not None
        assert "BEGIN RSA PRIVATE KEY" not in preview
        assert body[:12] not in preview

    def test_process_manage_session_id_is_redacted_before_its_clip(self):
        token = "github_pat_" + "Ab3dE6fG9hI2jK5mN8pQ1rS4tU7vW0xY3zA6bCd"
        preview = build_tool_preview("process_manage", {"action": "wait", "session_id": token}, 80)
        assert preview is not None
        assert "github_pat_" not in preview
        assert token[11:19] not in preview

    def test_memory_whitespace_old_text_still_shows_the_missing_label(self):
        preview = build_tool_preview("memory", {"action": "patch", "target": "notes", "old_text": "   "})
        assert preview is not None and '""' not in preview

    def test_clarify_skill_view_and_read_file_redact_before_clipping(self):
        token = TOKEN
        cases = [
            ("clarify", {"questions": [{"question": "is this key valid? " + token + " " + "x" * 200}]}),
            ("skill_view", {"name": "skill-" + token}),
            ("read_file", {"path": "/tmp/" + token + "/file.txt"}),
            ("delegate_task", {"action": "steer", "subagent_id": token}),
        ]
        for name, args in cases:
            preview = build_tool_preview(name, args, 80)
            assert preview is not None, name
            _assert_no_token_stub(preview, token)

    def test_nested_bridge_labels_are_redacted_too(self):
        from agent.display import tool_labels_for_call
        token = TOKEN
        args = {"calls": [{"name": "web_search", "arguments": {"query": f"token {token}"}}]}
        preview = build_tool_preview("tool_call", args, 80)
        assert preview is not None
        labels = tool_labels_for_call("tool_call", args)
        assert labels
        for label in labels:
            _assert_no_token_stub(preview, token)
            if label.preview:
                _assert_no_token_stub(label.preview, token)

    def test_public_certificate_end_does_not_hide_an_unterminated_private_key(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        preview = build_tool_preview(
            "web_search",
            {"query": f"-----END CERTIFICATE----- -----BEGIN PRIVATE KEY----- {body}"},
            80,
        )
        assert preview is not None
        assert "BEGIN PRIVATE KEY" not in preview
        assert body[:12] not in preview

    def test_tool_search_label_payload_action_is_redacted(self):
        from agent.display import tool_labels_for_call
        token = TOKEN
        labels = tool_labels_for_call("tool_search", {"queries": [f"find {token}"]})
        assert labels and labels[0].action
        _assert_no_token_stub(labels[0].action, token)

    def test_unterminated_pgp_private_key_block_is_masked(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        preview = build_tool_preview(
            "web_search", {"query": f"-----BEGIN PGP PRIVATE KEY BLOCK----- {body}"}, 80
        )
        assert preview is not None
        assert "BEGIN PGP" not in preview
        assert body[:12] not in preview

    def test_complete_private_key_blocks_are_masked_for_pem_and_pgp(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        for header in ("RSA PRIVATE KEY", "PGP PRIVATE KEY BLOCK"):
            text = f"-----BEGIN {header}----- {body} -----END {header}-----"
            preview = build_tool_preview("web_search", {"query": text}, 0)
            assert preview is not None
            assert header not in preview and "BEGIN" not in preview
            assert body[:12] not in preview

    def test_stray_pem_header_does_not_hide_a_following_command(self):
        preview = build_tool_preview(
            "terminal", {"command": "echo '-----BEGIN PRIVATE KEY-----'; rm -rf build"}, 80
        )
        assert preview is not None
        assert "+ 1 command" in preview
        assert "BEGIN PRIVATE KEY" not in preview

    def test_memory_target_with_token_is_redacted_before_the_remove_prefix(self):
        token = TOKEN
        preview = build_tool_preview(
            "memory", {"action": "remove", "target": token, "old_text": "old"}, 80
        )
        assert preview is not None
        _assert_no_token_stub(preview, token)

    def test_pgp_armor_headers_and_newlines_do_not_escape_the_guard(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        query = f"-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: GnuPG v2\n\n{body}"
        preview = build_tool_preview("web_search", {"query": query}, 80)
        assert preview is not None
        assert "BEGIN PGP" not in preview and body[:12] not in preview
        cmd = f"cat <<EOF\n-----BEGIN PRIVATE KEY-----\n{body}\nEOF"
        preview = build_tool_preview("terminal", {"command": cmd}, 80)
        assert preview is not None
        assert "BEGIN PRIVATE KEY" not in preview and body[:12] not in preview
        assert "EOF" in preview

    def test_connector_alias_is_redacted_in_the_label_action(self):
        from agent.display import tool_labels_for_call
        token = TOKEN
        labels = tool_labels_for_call(
            "connectors__github__search", {"connector_alias": "work-" + token}
        )
        assert labels
        _assert_no_token_stub(labels[0].action, token)

    def test_escaped_newlines_and_quoted_private_key_headers_are_masked(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        for query in (
            f"-----BEGIN PRIVATE KEY-----\\n{body}",
            f'"-----BEGIN PRIVATE KEY-----" "{body}"',
        ):
            preview = build_tool_preview("web_search", {"query": query}, 80)
            assert preview is not None
            assert "BEGIN PRIVATE KEY" not in preview
            assert body[:12] not in preview

    def test_tool_search_label_action_masks_private_key_material(self):
        from agent.display import tool_labels_for_call
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        labels = tool_labels_for_call(
            "tool_search", {"queries": [f"-----BEGIN PRIVATE KEY----- {body}"]}
        )
        assert labels
        assert "BEGIN PRIVATE KEY" not in labels[0].action
        assert body[:12] not in labels[0].action

    def test_plus_concatenated_and_continued_private_keys_are_masked(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        for query in (
            f'"-----BEGIN PRIVATE KEY-----" + "{body}"',
            f"-----BEGIN PRIVATE KEY-----\\\n{body}",
        ):
            preview = build_tool_preview("web_search", {"query": query}, 80)
            assert preview is not None
            assert "BEGIN PRIVATE KEY" not in preview
            assert body[:12] not in preview

    def test_armor_header_branch_does_not_hide_a_shell_command(self):
        preview = build_tool_preview(
            "terminal",
            {"command": "grep -l '-----BEGIN PRIVATE KEY-----' C:/keys/*; rm -rf build"},
            80,
        )
        assert preview is not None
        assert "+ 1 command" in preview
        assert "BEGIN PRIVATE KEY" not in preview

    def test_fixed_clip_builder_with_private_key_header_masks_its_body(self):
        body = "".join(chr(ord("A") + (i % 26)) * 4 for i in range(80))
        preview = build_tool_preview(
            "session_search", {"query": f"key -----BEGIN PRIVATE KEY----- {body}"}, 80
        )
        assert preview is not None
        assert "BEGIN PRIVATE KEY" not in preview
        assert body[:8] not in preview

    def test_bytes_prefixed_private_key_concatenation_is_masked(self):
        body = "AAAABBBBCCCC" * 20
        query = 'b"-----BEGIN PRIVATE KEY-----\\n" b"' + body + '"'
        preview = build_tool_preview("web_search", {"query": query}, 80)
        assert preview is not None
        assert "BEGIN PRIVATE KEY" not in preview
        assert body[:12] not in preview

    def test_comment_armor_stops_at_shell_punctuation(self):
        command = "echo '-----BEGIN PRIVATE KEY-----' 'Comment: x'; rm -rf build"
        assert redact_preview_text(command) == "echo '[REDACTED PRIVATE KEY]' 'Comment: x'; rm -rf build"
        preview = build_tool_preview("terminal", {"command": command}, 80)
        assert preview is not None and "+ 1 command" in preview

    @pytest.mark.parametrize("suffix", ["", "-----END CERTIFICATE-----", "-----END PRIVATE KEY-----"])
    @pytest.mark.parametrize("header", ["PRIVATE KEY", "PGP PRIVATE KEY BLOCK"])
    def test_many_private_key_headers_scan_in_linear_time(self, header, suffix):
        def cost(count: int) -> float:
            # An END ahead of the headers opens every "is there an END at all" gate too.
            query = f"-----END {header}----- " + f"-----BEGIN {header}----- " * count + suffix
            best = float("inf")
            for _ in range(3):
                start = time.process_time()
                preview = build_tool_preview("web_search", {"query": query}, 80)
                best = min(best, time.process_time() - start)
                assert preview is not None and "BEGIN" not in preview
            return best

        # 8x the input: linear costs about 8x, quadratic about 64x.
        assert cost(8000) < 24 * max(cost(1000), 0.002)  # floor: a coarse clock can read 0

    @pytest.mark.parametrize("template", [
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nComment: Alice; work key\n\n{key}",
        "-----BEGIN PGP PRIVATE KEY BLOCK----- Comment: Alice; work key {flat}",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nX-Custom: a & b | c\n\n{key}",
        "-----BEGIN PRIVATE KEY-----%0A{flat}",
        "-----BEGIN+PRIVATE+KEY-----%0A{url}",
        "-----BEGIN%20RSA%20PRIVATE%20KEY-----%0D%0A{url}",
        "-----BEGIN PRIVATE KEY-----\\n{escaped}",
        "{escaped}\\n-----END PRIVATE KEY-----",
        'key = "-----BEGIN PRIVATE KEY-----\n{key}"',
        '"-----BEGIN PRIVATE KEY-----" +\n{concatenated}',
        "  1|-----BEGIN PRIVATE KEY-----\n{gutter}",
    ])
    def test_unterminated_private_key_body_is_masked_in_every_wrapping(self, template):
        lines = PEM_LINES
        query = template.format(
            key="\n".join(lines), flat="".join(lines), url=quote("\n".join(lines), safe=""),
            escaped="\\n".join(lines), concatenated=" +\n".join(f'"{line}"' for line in lines),
            gutter="\n".join(f"  {i}|{line}" for i, line in enumerate(lines, 2)),
        )
        for limit in (80, 0):
            preview = build_tool_preview("web_search", {"query": query}, limit)
            assert preview is not None and "[REDACTED PRIVATE KEY]" in preview
            assert "BEGIN" not in preview and "-----END" not in preview
            for line in lines:
                assert not any(line[i:i + 12] in preview for i in range(len(line) - 11)), preview

    @pytest.mark.parametrize("last", ["/yY5HFrbUOrvhtfYfFRbrOJiwlnSWEjssQs", "ISjIGMfZEhobFcmWgbOabLTbdUSXrwpZDY"])
    def test_last_line_of_a_quoted_key_is_masked(self, last):
        text = redact_preview_text('key = "-----BEGIN PRIVATE KEY-----\n' + "\n".join([*PEM_LINES, last]) + '"')
        assert text == 'key = "[REDACTED PRIVATE KEY]"'

    @pytest.mark.parametrize("text", [
        # An encrypted key is ciphertext, so its body can open on ``/``; so can a slice of any key.
        "-----BEGIN RSA PRIVATE KEY-----\\nProc-Type: 4,ENCRYPTED\\n\\n" + PEM_LINES[2],
        "tail '" + PEM_LINES[2] + " -----END PRIVATE KEY-----'",
        "-----BEGIN PRIVATE KEY-----\\nQwErTyUiOpAsDfGhJkLz",
        # Credential rules take ``-----BEGIN`` as the value and would leave the body without its armor line.
        "AccountKey=-----BEGIN PRIVATE KEY----- " + PEM_LINES[2],
        "deploy --password -----BEGIN PRIVATE KEY----- " + PEM_LINES[2],
        "APP_SECRET=-----BEGIN PRIVATE KEY----- " + PEM_LINES[2],
    ])
    def test_private_key_fragment_is_masked(self, text):
        masked = redact_preview_text(text)
        assert not any(piece in masked for piece in (PEM_LINES[2][:12], "QwErTyUi")), masked

    @pytest.mark.parametrize("credential", [
        "APP_SECRET=Qw3rTy7uIoP9aSdF5g!Zx8cVb2Nm4.Lk6Jh3Gf1",
        "AIzaSy" + "Ab3dE6fG9hI2jK5m-8pQ1rS4tU7vW0xY_4R",
        "https://user:Qw3rTy7uIoP9aSdF5g!Zx8c@host/path",
        TOKEN,
    ])
    def test_private_key_header_does_not_weaken_other_credential_rules(self, credential):
        header = "echo '-----BEGIN PRIVATE KEY-----'; "
        alone = redact_preview_text(credential + " ./run")
        assert credential not in alone
        assert redact_preview_text(header + credential + " ./run") == "echo '[REDACTED PRIVATE KEY]'; " + alone

    @pytest.mark.parametrize("command, visible", [
        ("grep -r '-----BEGIN PRIVATE KEY-----' /home/user/project", "/home/user/project"),
        ("grep -r '-----BEGIN PRIVATE KEY-----' /Users/Jason/Project2024", "/Users/Jason/Project2024"),
        ("grep -r '-----BEGIN PRIVATE KEY-----' $HOME/Projects/Hermes2", "$HOME/Projects/Hermes2"),
        ("grep -r '-----BEGIN PRIVATE KEY-----' createUserProfileService", "createUserProfileService"),
        ("echo '-----BEGIN PRIVATE KEY-----' 'Comment: x' && rm -rf build", "rm -rf build"),
        ("echo '-----BEGIN PRIVATE KEY-----' | rm -rf build", "rm -rf build"),
        ("echo '-----BEGIN PRIVATE KEY-----'\n/opt/Tools/cleanup --all", "'\n/opt/Tools/cleanup --all"),
        ("grep -r '-----BEGIN PRIVATE KEY-----' src/Project2024/Keys", "src/Project2024/Keys"),
        ("echo '-----BEGIN PRIVATE KEY-----'; Scripts/Deploy2Prod", "Scripts/Deploy2Prod"),
        ("grep -r '-----BEGIN PRIVATE KEY-----' /DATA/PROJECTS/CUSTOMERS/ARCHIVE/BACKUPS/OLD",
         "/DATA/PROJECTS/CUSTOMERS/ARCHIVE/BACKUPS/OLD"),
        (f"echo '-----BEGIN PRIVATE KEY-----' '{PEM_LINES[1]}'\nPATH=$PWD/x:$PATH make", "'\nPATH=$PWD/x:$PATH make"),
        ("echo '-----BEGIN PRIVATE KEY-----'\n/usr/local/bin/cleanup", "echo '[REDACTED PRIVATE KEY]'\n/usr/local/bin/cleanup"),
        (f"rm -rf build; echo '-----BEGIN PRIVATE KEY-----\n{PEM_LINES[0]}\n{PEM_LINES[1]}'", "rm -rf build; echo '"),
        (f"printf '\n{PEM_LINES[0]}\n-----END PRIVATE KEY-----' > k; rm -rf build", "' > k; rm -rf build"),
        ("echo '-----BEGIN PRIVATE KEY-----'; rm -rf build; echo '-----END PRIVATE KEY-----'", "; rm -rf build; echo '"),
        ("echo '-----BEGIN PRIVATE KEY-----'\nPATH=/opt/go/bin make", "'\nPATH=/opt/go/bin make"),
        ("echo '-----BEGIN PRIVATE KEY-----'; PATH=/usr/bin/env make", "'; PATH=/usr/bin/env make"),
        ("curl 'https://h/?q=-----BEGIN+PRIVATE+KEY-----&p=%2Fusr%2Fbin%2Fenv'", "%2Fusr%2Fbin%2Fenv"),
    ])
    def test_command_around_a_private_key_header_stays_visible(self, command, visible):
        assert visible in redact_preview_text(command)
        preview = build_tool_preview("terminal", {"command": command}, 0)
        assert preview is not None and "BEGIN PRIVATE KEY" not in preview

    def test_command_after_a_pasted_private_key_stays_visible(self):
        text = redact_preview_text(f"echo '-----BEGIN PRIVATE KEY-----' '{''.join(PEM_LINES)}' && rm -rf build")
        assert text == "echo '[REDACTED PRIVATE KEY]' && rm -rf build"

    def test_browser_type_preview_redacts_api_key(self):
        secret = "sk-proj-ABCD1234567890EFGH"
        result = build_tool_preview("browser_type", {"ref": "@e3", "text": secret})
        assert result is not None
        assert secret not in result
        assert "sk-pro" in result and "..." in result

    def test_browser_type_preview_keeps_normal_text(self):
        text = "hello world search query"
        result = build_tool_preview("browser_type", {"ref": "@e3", "text": text})
        assert result is not None
        assert text in result

    @pytest.mark.parametrize("code", [
        "fill_input('input[type=password]', 'Hunter2Correct!')",
        "js(\"document.querySelector('#pwd').value='Hunter2Correct!'\")",
        "cdp('Input.insertText', text='Hunter2Correct!')",
        "fill_input('#p', 'abc\\'Hunter2Correct!')",
        "fill_input('#p', \"\"\"Hunter2Correct!\"\"\")",
        "fill_input('#p', 'Hunter2Correct!",
        "type_text('Hunter2Correct!')",
        "fill_input('input[type=password]:not(.x)', 'Hunter2Correct!')",
        "fill_input('#a, #pass', 'Hunter2Correct!')",
        "fill_input('#p', f'Hunter2Correct!')",
        "fill_input('#p', r'Hunter2Correct!')",
        "pw = 'Hunter2Correct!'\nfill_input('#p', pw)",
        "params = {'text': 'Hunter2Correct!'}\ncdp('Input.insertText', **params)",
        "params = {\"text\": \"Hunter2Correct!\"}\ncdp('Input.insertText', params)",
        "params = {'text': 'Hunter2Correct!'}\ncdp('Input.insertText', {**params})",
        "params = {'text': 'Hunter2Correct!'}\nparams = {**params}\ncdp('Input.insertText', **params)",
        "fill_input('#p', ('Hunter2Correct!'))",
        "fill_input('#p', '' 'Hunter2Correct!')",
        "fill_input(text='Hunter2Correct!', selector='#p')",
        "fill_input('#p', f'{1}Hunter2Correct!')",
        "pw = ('Hunter2Correct!')\nfill_input('#p', pw)",
        "fill_input('#p', ('Hunter2Correct!'",
        # the parser ends a line at \r and \r\n as well as \n: spans must count the same lines
        "x = 1\rfill_input('#p', 'Hunter2Correct!')",
        "x = 1\r\nfill_input('#p', 'Hunter2Correct!')",
        "x = 1\rfill_input('#p', 'Hunter2Correct!')\nprint('hello world, a longer line here')",
        "s = '''a\rb'''\r\nfill_input('#p', 'Hunter2Correct!')\rprint('kept')\n",
        # names bound by unpacking, loops, splats and calls to a function the snippet defines
        "sel, pw = '#p', 'Hunter2Correct!'\nfill_input(sel, pw)",
        "fill_input(*('#p', 'Hunter2Correct!'))",
        "fill_input(**{'selector': '#p', 'text': 'Hunter2Correct!'})",
        "for pw in ['Hunter2Correct!']:\n    fill_input('#p', pw)",
        "def go(pw):\n    fill_input('#p', pw)\ngo('Hunter2Correct!')",
        # the raw-text fallback (unparsed: extra ')') ends a literal at \r and skips comments, so the
        # quote in "# it's" cannot swallow the typed value
        "fill_input('#p',\r  # it's here\r  'Hunter2Correct!'))\r",
        # a long concatenation makes the walk give up: the whole-pass fallback must hold too
        pytest.param("# don't echo the password\rcss = " + " + ".join(f"'.c{i}{{}}'" for i in range(900))
                     + "\rfill_input('#password', 'Hunter2Correct!')\r", id="cr-comment-quote-walk-fallback"),
    ])
    def test_browser_exec_typed_password_never_reaches_display(self, code):
        """#72298: an ordinary password typed by a browser_exec snippet matches no secret shape,
        yet every display surface (preview, verbose args, cute row) must mask it; the selector stays."""
        args = {"code": code}
        shown = (build_tool_preview("browser_exec", args, max_len=0),
                 str(redact_tool_args_for_display("browser_exec", args)),
                 get_cute_tool_message("browser_exec", args, 0.1))
        assert all("Hunter2Correct!" not in s and "***" in s for s in shown)
        assert args["code"] == code

    def test_browser_exec_display_keeps_selectors_urls_and_untyped_strings(self):
        """Only typed values are masked: a selector, a URL, a text= kwarg outside insertText and a
        .value comparison all read as written."""
        code = ("new_tab(url='https://example.com/login', text='Search page')\n"
                "fill_input('input[type=password]:not(.x)', 'Hunter2Correct!')\n"
                "cdp('Input.insertText', text='Hunter2Correct!')\n"
                "js(\"document.querySelector('#u').value == 'admin'\")")
        shown = redact_tool_args_for_display("browser_exec", {"code": code})["code"]
        assert "Hunter2Correct!" not in shown
        for kept in ("https://example.com/login", "text='Search page'",
                     "input[type=password]:not(.x)", ".value == 'admin'"):
            assert kept in shown

    def test_browser_type_display_args_redact_api_key(self):
        secret = "ghp_ABCDEFGHIJ1234567890"
        safe_args = redact_tool_args_for_display(
            "browser_type", {"ref": "@e3", "text": secret}
        )
        assert secret not in str(safe_args)
        assert safe_args["ref"] == "@e3"
        assert safe_args["text"].startswith("ghp_AB")


    def test_delegate_task_batch_preview_respects_max_len(self):
        result = build_tool_preview(
            "delegate_task",
            {"tasks": [{"goal": "A" * 80}, {"goal": "B" * 80}]},
            max_len=30,
        )
        assert result is not None and len(result) <= 30


    @pytest.mark.parametrize("max_len", [1, 2, 3, 4])
    def test_tiny_max_len_never_exceeded(self, max_len):
        """max_len is a hard cap on every preview path — dedicated builder (terminal), generic
        fallback key (web_search), and the cute head-truncated path (#9439)."""
        from agent.display import _cute_path, set_tool_preview_max_len
        long = "abcdefghijklmnopqrstuvwxyz"
        for tool, args in (("terminal", {"command": long}), ("web_search", {"query": long})):
            preview = build_tool_preview(tool, args, max_len=max_len)
            assert preview and len(preview) <= max_len, (tool, preview)
        set_tool_preview_max_len(max_len)
        try:
            assert len(_cute_path("/" + long + "/file.py")) <= max_len
        finally:
            set_tool_preview_max_len(0)


class TestPrepareToolPreview:
    def test_recovers_and_describes_truncated_url(self):
        url = "https://example.com/a/very/long/path/to/a/page"
        set_tool_preview_max_len(20)

        preview = prepare_tool_preview(
            "web_extract",
            {"urls": [url]},
            fallback=url[:17] + "...",
            max_len=20,
        )

        assert preview.text == url[:17] + "..."
        assert preview.truncated is True
        assert preview.url == url

    def test_untruncated_url_has_no_link_target(self):
        url = "https://example.com/page"
        preview = prepare_tool_preview(
            "browser_navigate", None, fallback=url, max_len=40
        )

        assert preview.text == url
        assert preview.truncated is False
        assert preview.url is None

    def test_truncated_non_url_has_no_link_target(self):
        preview = prepare_tool_preview(
            "web_search",
            {"query": "how to parse a URL"},
            fallback="how to parse a URL",
            max_len=12,
        )

        assert preview.truncated is True
        assert preview.url is None


class TestCuteToolMessagePreviewLength:


    def test_search_files_preview_uses_positive_configured_limit_not_default(self):
        set_tool_preview_max_len(80)
        pattern = "function.formatToolCall.context.preview.compactPreview.maxLength.truncate"

        line = get_cute_tool_message("search_files", {"pattern": pattern}, 0.1)

        assert pattern in line
        assert "..." not in line


    def test_browser_type_cute_message_redacts_api_key(self):
        secret = "sk-proj-ABCD1234567890EFGH"
        line = get_cute_tool_message(
            "browser_type",
            {"ref": "@password", "text": secret},
            0.1,
            result='{"success": true, "typed": "sk-pro...EFGH"}',
        )

        assert secret not in line
        assert "sk-pro" in line

    def test_browser_type_cute_message_keeps_normal_text(self):
        text = "hello world"
        line = get_cute_tool_message(
            "browser_type",
            {"ref": "@search", "text": text},
            0.1,
            result='{"success": true, "typed": "hello world"}',
        )

        assert text in line


class TestEditDiffPreview:


    def test_extract_edit_diff_uses_local_snapshot_for_write_file(self, tmp_path):
        target = tmp_path / "note.txt"
        target.write_text("old\n", encoding="utf-8")

        snapshot = capture_local_edit_snapshot("write_file", {"path": str(target)}, task_id="default")

        target.write_text("new\n", encoding="utf-8")

        diff = extract_edit_diff(
            "write_file",
            '{"bytes_written": 4}',
            function_args={"path": str(target)},
            snapshot=snapshot,
        )

        assert diff is not None
        assert "--- a/" in diff
        assert "+++ b/" in diff
        assert "-old" in diff
        assert "+new" in diff


    def test_render_edit_diff_with_delta_handles_renderer_errors(self, monkeypatch):
        printer = MagicMock()

        monkeypatch.setattr("agent.display._summarize_rendered_diff_sections", MagicMock(side_effect=RuntimeError("boom")))

        rendered = render_edit_diff_with_delta(
            "patch",
            '{"diff": "--- a/x\\n+++ b/x\\n"}',
            print_fn=printer,
        )

        assert rendered is False
        assert printer.call_count == 0


    def test_removed_double_dash_comment_is_content_not_a_file_header(self):
        from difflib import unified_diff

        from acp_adapter.tools import _parse_unified_diff_content
        from agent.turn_summary import _extract_line_deltas

        before = ["-- old note\n", "SELECT 1;\n", "-- keep\n"]
        after = ["-- new note\n", "SELECT 1;\n", "++ plus\n"]
        diff = "".join("".join(unified_diff(before, after, f"a/{n}.sql", f"b/{n}.sql")) for n in ("one", "two"))

        shown = "\n".join(_summarize_rendered_diff_sections(diff))
        assert shown.count("--- old note") == shown.count("+++ plus") == 2
        assert shown.count("→") == 2  # one header per real file
        assert _extract_line_deltas("patch", json.dumps({"diff": diff})) == (4, 4)
        blocks = _parse_unified_diff_content(diff)
        assert [(b.path, b.old_text, b.new_text) for b in blocks] == [
            (f"{n}.sql", "".join(before).rstrip(), "".join(after).rstrip()) for n in ("one", "two")]

    def test_file_after_one_without_a_final_newline_keeps_its_header(self):
        from difflib import unified_diff

        from acp_adapter.tools import _parse_unified_diff_content

        files = {"a.json": (['{"v":1}'], ['{"v":2}']), "b.txt": (["old\n"], ["new\n"])}
        diff = "\n".join("".join(unified_diff(b, a, f"a/{n}", f"b/{n}")) for n, (b, a) in files.items())

        assert any("a/b.txt → b/b.txt" in line for line in _summarize_rendered_diff_sections(diff))
        assert [block.path for block in _parse_unified_diff_content(diff)] == ["a.json", "b.txt"]

    def test_summarize_rendered_diff_sections_limits_file_count(self):
        diff = "".join(
            f"--- a/file{i}.py\n+++ b/file{i}.py\n+line{i}\n"
            for i in range(8)
        )

        rendered = _summarize_rendered_diff_sections(diff, max_files=3, max_lines=50)

        assert any("a/file0.py" in line for line in rendered)
        assert any("a/file1.py" in line for line in rendered)
        assert any("a/file2.py" in line for line in rendered)
        assert not any("a/file7.py" in line for line in rendered)
        assert "additional file" in rendered[-1]

    def test_file_control_bytes_reach_the_terminal_only_as_visible_symbols(self):
        """File text in a preview never drives the terminal (title, clear, bell, C1 CSI)."""
        diff = ("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-t \x1b]0;PWNED\x07\n"
                "+t\there \x1b[2J\x08\x9b31m\x7f\n")
        rendered = _summarize_rendered_diff_sections(diff)
        # Strip only the renderer's own colour codes; anything left must be printable or tab.
        body = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in rendered]
        assert all(ch == "\t" or ch.isprintable() for line in body for ch in line), body
        assert "-t ␛]0;PWNED␇" in body and "+t\there ␛[2J␈\\x9b31m␡" in body
        # Controls that ``splitlines`` treats as line ends are shown too; a CRLF line end is not one of them.
        diff = "--- a/x\n+++ b/x\n@@ -1 +1,5 @@\n-old\r\n+a\x0b+b\x0c+c\x1c+d\x85+e\rf\n"
        body = [re.sub(r"\x1b\[[0-9;]*m", "", line) for line in _summarize_rendered_diff_sections(diff)]
        assert body[2:] == ["-old", "+a␋", "+b␌", "+c␜", "+d\\x85", "+e␍", "f"]


class TestBuildToolLabel:
    """Friendly human-phrased tool labels for built-in tools."""

    @pytest.fixture(autouse=True)
    def _enable_friendly(self):
        from agent.display import set_friendly_tool_labels
        set_friendly_tool_labels(True)
        yield
        set_friendly_tool_labels(True)


    def test_disabled_falls_back_to_preview(self):
        from agent.display import (
            build_tool_label,
            build_tool_preview,
            set_friendly_tool_labels,
        )
        set_friendly_tool_labels(False)
        args = {"query": "weather in NYC"}
        label = build_tool_label("web_search", args)
        # With the feature off, must match the raw preview exactly
        assert label == build_tool_preview("web_search", args)
        assert "Searching the web" not in (label or "")


class TestBuildStatusPhrase:
    """build_status_phrase — live working-state text for Slack's status line."""


    def test_caps_length_for_slack_status_line(self):
        from agent.display import build_status_phrase
        phrase = build_status_phrase(
            "terminal", {"command": "x" * 300}, max_len=49
        )
        assert phrase is not None and len(phrase) <= 49
        assert phrase.endswith("…")


    def test_respects_friendly_labels_toggle(self):
        from agent.display import build_status_phrase, set_friendly_tool_labels
        set_friendly_tool_labels(False)
        try:
            assert build_status_phrase("terminal", {"command": "ls"}) is None
        finally:
            set_friendly_tool_labels(True)


class TestEditSnapshotFileLimits:
    """The preview snapshot reads only regular files of bounded size."""

    @pytest.mark.platforms("posix")
    def test_fifo_target_returns_promptly_without_content(self, tmp_path):
        import os
        import threading

        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        out = {}
        worker = threading.Thread(
            target=lambda: out.update(snapshot=capture_local_edit_snapshot(
                "write_file", {"path": str(fifo)}, task_id="default")),
            daemon=True,
        )
        worker.start()
        worker.join(5)
        blocked = worker.is_alive()
        if blocked:  # release the reader so the thread does not outlive the test
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            worker.join(5)
        assert not blocked
        assert out["snapshot"].before == {str(fifo): None}

    def test_oversized_file_is_not_read_and_not_shown_as_deleted(self, tmp_path):
        big = tmp_path / "big.txt"
        big.write_text("x" * (2 * 1024 * 1024), encoding="utf-8")
        assert capture_local_edit_snapshot("write_file", {"path": str(big)}, task_id="default").before == {str(big): None}

        grown = tmp_path / "grown.txt"
        grown.write_text("small\n", encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(grown)}, task_id="default")
        grown.write_text("y\n" * (1024 * 1024), encoding="utf-8")

        assert extract_edit_diff("write_file", '{"bytes_written": 1}',
                                 function_args={"path": str(grown)}, snapshot=snapshot) is None

    def test_oversized_file_rewritten_small_is_not_shown_as_all_new(self, tmp_path):
        shrunk = tmp_path / "shrunk.txt"
        shrunk.write_text("x\n" * (1024 * 1024), encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(shrunk)}, task_id="default")
        shrunk.write_text("small\n", encoding="utf-8")

        assert extract_edit_diff("write_file", '{"bytes_written": 6}',
                                 function_args={"path": str(shrunk)}, snapshot=snapshot) is None

    @pytest.mark.platforms("linux")
    def test_file_that_reports_size_zero_is_capped_by_what_is_read(self, monkeypatch):
        monkeypatch.setattr(display_module, "_MAX_SNAPSHOT_BYTES", 64)  # /proc/self/status: st_size 0, ~1 KiB read

        snapshot = capture_local_edit_snapshot("write_file", {"path": "/proc/self/status"}, task_id="default")

        assert list(snapshot.before.values()) == [None] and len(snapshot.skipped) == 1

    def test_new_file_is_still_shown_as_all_new(self, tmp_path):
        created = tmp_path / "created.txt"
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(created)}, task_id="default")
        created.write_text("fresh\n", encoding="utf-8")

        diff = extract_edit_diff("write_file", '{"bytes_written": 6}',
                                 function_args={"path": str(created)}, snapshot=snapshot)
        assert diff is not None and "+fresh" in diff


class TestEditSnapshotNeedsAKnownLocalBackend:
    """A host snapshot is taken only when the call's backend is positively the local one."""

    @pytest.fixture
    def host_file(self, tmp_path, monkeypatch):
        from tools import terminal_tool

        for name in ("_active_environments", "_last_activity", "_creation_locks", "_task_env_overrides",
                     "_session_cwd", "_container_aliases"):
            monkeypatch.setattr(terminal_tool, name, {})
        monkeypatch.setenv("TERMINAL_ENV", "local")
        target = tmp_path / "notes.txt"
        target.write_text("host copy\n", encoding="utf-8")
        return target

    def test_unparseable_scoped_settings_of_a_non_local_backend_take_no_snapshot(self, host_file):
        from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope

        token = set_terminal_scope({"TERMINAL_ENV": "docker", "TERMINAL_DOCKER_ENV": "{"})
        try:
            snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")
        finally:
            reset_terminal_scope(token)

        assert snapshot is None

    def test_edit_routed_to_the_users_device_takes_no_snapshot(self, host_file):
        args = {"path": str(host_file), "device": "user"}

        assert capture_local_edit_snapshot("write_file", args, task_id="turn") is None

    def test_call_without_a_task_id_takes_no_snapshot(self, host_file):
        assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}) is None

    def test_hosted_scope_takes_no_snapshot_even_under_a_local_config(self, host_file):
        from agent.runtime_scope import bind_state
        from terminal_backends.conformance import hosted_scope_for

        # Every other check reads this as local; the file is the hosting server's, not the agent's.
        with bind_state(hosted_scope_for("agent-1")):
            assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn") is None

    def test_local_backend_with_a_task_id_is_snapshotted(self, host_file):
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")

        assert list(snapshot.before.values()) == ["host copy\n"]

    def test_non_local_env_cached_for_the_task_takes_no_snapshot_under_a_local_plan(self, host_file):
        from tools import terminal_tool

        class SandboxEnv:  # a slotted provider env carries no backend tag; the file tools reuse it
            __slots__ = ("cwd",)

        terminal_tool._active_environments[terminal_tool._resolve_container_task_id("turn")] = SandboxEnv()

        assert capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn") is None

    def test_env_cached_only_under_the_raw_task_id_does_not_block_the_snapshot(self, host_file):
        from tools import terminal_tool

        class SandboxEnv:
            __slots__ = ("cwd",)

        assert terminal_tool._resolve_container_task_id("turn") != "turn"
        terminal_tool._active_environments["turn"] = SandboxEnv()  # not where the file tools look

        snapshot = capture_local_edit_snapshot("write_file", {"path": str(host_file)}, task_id="turn")

        assert list(snapshot.before.values()) == ["host copy\n"]

    def test_completion_does_not_reopen_a_file_whose_before_state_was_skipped(self, tmp_path, monkeypatch):
        target = tmp_path / "big.txt"
        target.write_text("x\n" * (1024 * 1024), encoding="utf-8")
        snapshot = capture_local_edit_snapshot("write_file", {"path": str(target)}, task_id="default")
        target.write_text("small\n", encoding="utf-8")
        reads = []
        real = display_module._snapshot_text
        monkeypatch.setattr(display_module, "_snapshot_text", lambda path: reads.append(path) or real(path))

        assert extract_edit_diff("write_file", '{"bytes_written": 6}', snapshot=snapshot) is None
        assert reads == []
