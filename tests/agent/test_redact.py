"""Tests for agent.redact -- secret masking in logs and output."""

import ast
import logging
import time

import pytest

from agent.redact import mask_secret, redact_sensitive_text, RedactingFormatter


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    """Ensure HERMES_REDACT_SECRETS is not disabled by prior test imports."""
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    # Also patch the module-level snapshot so it reflects the cleared env var
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


class TestKnownPrefixes:

    def test_dotted_sk_and_prefixless_zhipu_keys_fully_masked_on_every_surface(self):
        """A key whose body carries dots must never leave a cleartext tail, and the
        prefix-less Zhipu ``id.secret`` shape must mask at all: on the terminal
        ``cat``/``grep`` path (code_file=True, the reporter's surface) and on the
        file-read path, where the mask must be the non-reusable sentinel."""
        from agent.redact import redact_terminal_output

        dotted_sk = "sk-sp-" + "ABCDEFGH1234567890" + "." + "abcdefgh1234567890_XYZ-0987654321"
        multi_dot_sk = "sk-ws-" + "H.EEPXREE.pFau.MEUCIQC6UnD-jj2a" + "ABCDEFGHIJKLMNOP"
        zhipu = "50aaed1234567890abcdef1234567890" + "." + "ZpSh99AbCdEfGh12"
        yaml = f"a:\n  api_key: {dotted_sk}\nb:\n  api_key: {zhipu}\nc:\n  api_key: {multi_dot_sk}\n"

        term = redact_terminal_output(yaml, "cat /tmp/keys.yaml")
        for secret_tail in ("abcdefgh1234567890_XYZ", "ZpSh99", "MEUCIQC6UnD", "EEPXREE"):
            assert secret_tail not in term, term
        # Display masks (``sk-pro...EFGH``) contain ``..``, which no real key does:
        # a second pass over an already-masked token must be a no-op, not ``***``
        # (tool_executor redacts browser_type args, then build_tool_preview
        # redacts them again).
        assert redact_sensitive_text("sk-pro...EFGH", force=True) == "sk-pro...EFGH"

        read = redact_sensitive_text(yaml, file_read=True)
        assert "«redacted:sk-…»" in read and "«redacted-secret»" in read, read
        for secret_tail in ("abcdefgh1234567890_XYZ", "ZpSh99", "MEUCIQC6UnD", "EEPXREE"):
            assert secret_tail not in read, read

    def test_dotted_and_prefixless_matchers_leave_benign_tokens_alone(self):
        """The Zhipu matcher is provider-shaped, not a generic dotted-token sweep:
        content-hash filenames (incl. ``<sha>.bundle`` / ``<md5>.sqlite3``), bare
        git shas, short ``sk-`` fragments and a 31-char id must stay byte-identical."""
        from agent.redact import redact_terminal_output

        benign = (
            "blob 0123456789abcdef0123456789abcdef.png\n"
            "git bundle create 0123456789abcdef0123456789abcdef01234567.bundle\n"
            "/cache/0123456789abcdef0123456789abcdef.sqlite3\n"
            "cp " + "a1" * 18 + ".example\n"
            "commit 0123456789abcdef0123456789abcdef01234567\n"
            "sk-short sk-abc.def\n"
            "release=" + "a" * 31 + ".ZpSh99AbCdEfGh12\n"
        )
        assert redact_terminal_output(benign, "git log --stat") == benign
        assert redact_sensitive_text(benign, file_read=True) == benign



    def test_gitlab_token_prefixes(self):
        """GitLab token families redact via their literal prefixes.

        Ported from openclaw/openclaw#112954; follow-up invited in #4541.
        """
        tokens = [
            # NOTE: every token is prefix + suffix CONCATENATION so no
            # contiguous token literal exists in this file — GitHub push
            # protection blocks realistic GitLab-token-shaped literals.
            "glpat-" + "Zx9AbCdEfGhIjKlMnOpQ",       # personal access token
            "gloas-" + "a" * 64,                     # OAuth application secret
            "gldt-" + "AbCdEfGhIjKlMnOpQrSt",        # deploy token
            "glrt-" + "t1_AbCdEfGhIjKlMnOpQrSt",     # runner auth token
            "glrt-" + "A" * 27 + ".01." + "a" * 9,   # routable (dotted) runner token
            "glrtr-" + "B" * 27 + ".01." + "b" * 9,  # routable runner registration
            "glcbt-" + "a1B2_AbCdEfGhIjKlMnOpQ",     # CI/CD job token
            "glptt-" + "c" * 40,                     # pipeline trigger token
            "glft-" + "AbCdEfGhIjKlMnOp",            # feed token
            "glimt-" + "AbCdEfGhIjKlMnOpQrStUvWxY",  # incoming mail token
            "glagent-" + "d" * 50,                   # agent (KAS) token
            "glsoat-" + "AbCdEfGhIjKlMnOpQrSt",      # service-account token
            "glffct-" + "AbCdEfGhIjKlMnOpQrSt",      # feature-flags client token
            "glwt-" + "AbCdEfGhIjKlMnOpQrSt",        # workspace token
            "GR1348941" + "E" * 20,                  # legacy runner registration
        ]
        for token in tokens:
            result = redact_sensitive_text(f"leaked {token} in output")
            secret_body = token.split("-", 1)[-1] if "-" in token else token[9:]
            assert secret_body not in result, f"{token!r} survived redaction: {result!r}"

    def test_gitlab_prefix_requires_word_boundary_and_length(self):
        """Prose and embedded identifiers must not false-positive."""
        for benign in [
            "the glossary explains gitlab tokens",   # no prefix at all
            "glpat-short",                            # suffix under 10 chars
            "myglpat-AbCdEfGhIjKlMnOpQrSt",           # embedded — lookbehind blocks
        ]:
            assert redact_sensitive_text(benign) == benign

    def test_grafana_token_prefixes(self):
        """Bare Grafana service-account / Cloud tokens redact (#150339); look-alikes stay intact."""
        from agent.redact import redact_terminal_output
        # NOTE: prefix + suffix CONCATENATION so no contiguous token literal exists in this file.
        sa_body = "Q7zR4Lm9Xc2Vb5Nw8Kd3Hf6JtPa0Sg7Y"
        cloud_body = "eyJvIjoiMTIzNDU2IiwibiI6InN0YWNrLXRva2VuIiwiayI6Ilo3cTRMbTlYYzJWYjVOdzgifQ"
        for token, body in [
            ("glsa_" + sa_body + "_0123abcd", sa_body),  # service-account token + checksum
            ("glsa_" + sa_body, sa_body),                # checksum dropped / format drift
            ("glc_" + cloud_body + "==", cloud_body),    # Cloud access-policy token, padded
            ("glc_" + cloud_body, cloud_body),
            ("glc_" + cloud_body[:40] + "+/" + cloud_body[40:], cloud_body[40:]),  # base64 +/ chars
        ]:
            for out in (redact_sensitive_text(f"$ printf '%s' \"$GRAFANA_TOKEN\"\n{token}\n"),
                        redact_terminal_output(f"{token}\n", "printenv GRAFANA_TOKEN")):
                assert body not in out, f"{token!r} survived redaction: {out!r}"
        for benign in ["glsa_short", "glc_config_loader", "myglsa_" + sa_body,
                       "src/glc_renderer/backend/opengl/shaders/main.frag",  # a glc_* path is not a token
                       "cd /home/u/glc_project/build/release/artifacts/output"]:
            assert redact_sensitive_text(benign) == benign

    def test_context7_api_key_prefix(self):
        """Context7 keys carry a fixed vendor prefix (``ctx7sk-``) and must redact on every surface.

        The generic ``sk-`` family cannot catch them: the matcher's lookbehind
        rejects a prefix preceded by a word char, and here the ``sk-`` sits
        INSIDE ``ctx7sk-`` - so a bare Context7 key passed through unmasked
        (#142576).
        """
        # NOTE: prefix + suffix CONCATENATION so no contiguous token literal
        # exists in this file - GitHub push protection blocks realistic
        # vendor-token-shaped literals.
        token = ("ctx7sk-" + "0" * 8 + "-" + "0" * 4 + "-" + "0" * 4
                 + "-" + "0" * 4 + "-" + "0" * 12)
        for surface in (
            f"key is {token}\n",
            f'["{token}"]\n',
            f"headers:\n  CONTEXT7_API_KEY: {token}\nurl: https://mcp.context7.com/mcp\n",
            f"CONTEXT7_API_KEY={token}\n",
        ):
            assert token not in redact_sensitive_text(surface, force=True), surface

    def test_context7_prefix_requires_word_boundary_and_length(self):
        """Prose and embedded identifiers must not false-positive."""
        for benign in [
            "the glossary explains context7 keys",
            "ctx7sk-short",
            "myctx7sk-" + "A" * 20,
        ]:
            assert redact_sensitive_text(benign) == benign

    def test_agentmail_prefix_needs_a_key_shaped_hex_suffix(self):
        """``am_`` is a common identifier prefix; only the documented hex key body is a secret (#10983)."""
        for benign in ["schema.am_example_identifier_123", "path/to/am_monthly_report.sql"]:
            assert redact_sensitive_text(benign) == benign
        for key in ("am_" + "0123456789abcdef" * 2, "am_" + "Ab9" * 8, "am_org_" + "Zq7k" * 6):
            assert key[-12:] not in redact_sensitive_text(f"leaked {key} in output"), key

    def test_slack_token(self):
        token = "xoxb-" + "0" * 12 + "-" + "a" * 14
        result = redact_sensitive_text(token)
        assert "a" * 14 not in result





    def test_fireworks_keys(self):
        samples = [
            "fw-" + "A" * 40,
            "fw_" + "B" * 40,
            "fpk_" + "C" * 40,
        ]

        for token in samples:
            result = redact_sensitive_text(f"provider error {token}")
            assert token not in result
            assert "..." in result

    def test_short_fireworks_like_words_unchanged(self):
        text = "fw-tooshort fw_tooshort fpk_tooshort"
        assert redact_sensitive_text(text) == text




class TestEnvAssignments:
    def test_export_api_key(self):
        text = "export OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012"
        result = redact_sensitive_text(text)
        assert "OPENAI_API_KEY=" in result
        assert "abc123def456" not in result


    def test_non_secret_env_unchanged(self):
        text = "HOME=/home/user"
        result = redact_sensitive_text(text)
        assert result == text

    @pytest.mark.parametrize(
        "text",
        [
            'IDENTITY_TOKEN="bailu"',
            "--override-tensor per_layer_token_embd.weight=CPU",
            'runtime.token="local"',
            '{"token": "CPU"}',
            "token: CPU",
        ],
    )
    def test_ambiguous_key_preserves_obviously_noncredential_value(self, text):
        assert redact_sensitive_text(text, force=True) == text

    @pytest.mark.parametrize(
        "text, cleartext",
        [
            ("PASSWORD=hunter2", "hunter2"),
            ("SECRET_TOKEN=bailu", "bailu"),
            ("id_token=local", "local"),
            ("CUSTOM_TOKEN=opaqueValue123456789", "opaqueValue123456789"),
            ('{"token": "opaqueValue123456789"}', "opaqueValue123456789"),
            ('{"key_material": "CPU"}', "CPU"),
            ('{"bearer": "local"}', "local"),
            ("TOKEN=" + "sk-" + "a" * 30, "a" * 20),
        ],
    )
    def test_strong_key_or_credential_shaped_value_still_redacts(
        self, text, cleartext
    ):
        assert cleartext not in redact_sensitive_text(text, force=True)

    @pytest.mark.parametrize(
        "text, cleartext",
        [
            # AWS secret access keys are 40 chars of base64: ~1 in 64 begin with '/'.
            ("AWS_SECRET_ACCESS_KEY=/wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
             "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY"),
            # argon2/bcrypt digests always begin with '$'.
            ("API_SECRET=$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$aGFzaHZhbHVl",
             "$argon2id$v=19$m=65536,t=3,p=4$c29tZXNhbHQ$aGFzaHZhbHVl"),
            ("SESSION_SECRET=/8f3kd9sKd0alsKDJ2mfkeisl3kdMc9dksla",
             "8f3kd9sKd0alsKDJ2mfkeisl3kdMc9dksla"),
            # A second '/' (~1 in 3 of the '/'-led AWS secrets) must not turn it into a "path".
            ("AWS_SECRET_ACCESS_KEY=/wJalrXUtnFEMIK7MDENG/bPxRfiCYEXAMPLEKEY",
             "wJalrXUtnFEMIK7MDENG/bPxRfiCYEXAMPLEKEY"),
            ("API_SECRET=~wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY",
             "wJalrXUtnFEMIK7MDENGbPxRfiCYEXAMPLEKEY"),
        ],
    )
    def test_secret_that_only_starts_like_a_path_or_var_still_redacts(
        self, text, cleartext
    ):
        # The rc-readability exemption must fire only on a value that IS a complete
        # $VAR / ~/path / /abs/path reference — not on a secret that merely begins with
        # one of those characters. Before the exemption was anchored it returned ahead
        # of the strong-key and opaque-credential checks, leaking these verbatim.
        assert cleartext not in redact_sensitive_text(text, force=True)

    @pytest.mark.parametrize(
        "text",
        [
            "SSH_AUTH_SOCK=$HOME/.ssh/agent.sock",
            "SSH_AUTH_SOCK=$XDG_RUNTIME_DIR/ssh-agent.$USER.sock",
            "SSH_AUTH_SOCK=/run/user/$UID/keyring/ssh",
            "export SSH_AUTH_SOCK=$(gpgconf --list-dirs agent-ssh-socket)",
            "DOCKER_AUTH_CONFIG=/home/u/.docker",
            "DOCKER_AUTH_CONFIG=/home/u/.docker/MyProject2024Build.d/config.json",
            "MY_KEY_PATH=~/.ssh/id_rsa",
            "SECRET_DIR=/etc",
        ],
    )
    def test_real_path_and_var_references_stay_readable(self, text):
        assert redact_sensitive_text(text, force=True) == text




    def test_export_whitespace_preserved(self):
        # Regression: #4367 — whitespace before uppercase env var must be preserved
        text = "export SECRET_TOKEN=mypassword"
        result = redact_sensitive_text(text)
        assert result.startswith("export ")
        assert "SECRET_TOKEN=" in result
        assert "mypassword" not in result


class TestBareSecretEnvSuffixes:
    """Bare *_KEY / *_PASS / *_PW env suffixes mask, incl. lowercase — #77484."""

    def test_upper_suffix_keys_mask(self):
        for text in ("FAL_KEY=sk-abc123def456", "OPENAI_KEY=sk-abc123def456",
                     "MYSQL_PASS=ghi789", "DB_PW=jkl012"):
            result = redact_sensitive_text(text, force=True)
            assert "=" in result and result.split("=", 1)[1] != text.split("=", 1)[1]

    def test_lowercase_env_name_masks(self):
        # Opaque value with NO known prefix: only the env-name regex can
        # catch it — a sk-/ghp_ value would be masked by _PREFIX_RE on old
        # code too, making this test false-pass (review finding).
        result = redact_sensitive_text("openai_key=xyzzyplugh1234567890abcd", force=True)
        assert "xyzzyplugh1234567890abcd" not in result

    def test_prose_words_with_keyword_unchanged(self):
        # KEYBOARD / PASSAGE embed the bare keyword but are prose, not creds
        for text in ("KEYBOARD=notsecret", "PASSAGE=notsecret"):
            result = redact_sensitive_text(text, force=True)
            assert result == text

    def test_form_body_not_swallowed(self):
        # A bare `password=`/`token=` in a form body must not be eaten greedily
        text = "password=mysecret&username=bob&token=opaqueValue"
        result = redact_sensitive_text(text, force=True)
        assert "mysecret" not in result
        assert "opaqueValue" not in result
        assert "username=bob" in result


class TestControlCharSplitTokens:
    """Tokens split by control/zero-width chars must still mask — #77484."""

    def _assert_split_masked(self, text, tok):
        # Bare token (no KEY= context). Assert the LONGEST FRAGMENT is gone
        # from the result: the token is split in the input, so `tok` (whole,
        # contiguous) is absent from ANY output — even one that leaks every
        # fragment verbatim (review finding: whole-token assertion is a false
        # negative; the tail fragment appears contiguously in the leak).
        result = redact_sensitive_text(text, force=True)
        longest = max(tok[10:], tok[:10], key=len)
        assert longest not in result

    def test_newline_split_token_masks(self):
        tok = "ghp_abcdef1234567890ABCDEF1234567890abcdef"
        self._assert_split_masked(f"{tok[:10]}\n{tok[10:]}", tok)

    def test_esc_split_token_masks(self):
        tok = "ghp_abcdef1234567890ABCDEF1234567890abcdef"
        self._assert_split_masked(f"{tok[:10]}\x1b{tok[10:]}", tok)

    def test_zero_width_split_token_masks(self):
        tok = "ghp_abcdef1234567890ABCDEF1234567890abcdef"
        self._assert_split_masked(f"{tok[:10]}\u200b{tok[10:]}", tok)

    def test_complete_token_does_not_swallow_next_line(self):
        # A COMPLETE token at end-of-line followed by ordinary text must not
        # be joined across the newline — the ordinary prefix pass masks the
        # token; joining would swallow the adjacent line (browser
        # accessibility annotations regressed this way: "button [ref=e3]"
        # disappeared into the mask).
        tok = "ghp_" + "F" * 29
        text = f"text: Token: {tok}\nbutton [ref=e3]: Copy\n"
        result = redact_sensitive_text(text, force=True)
        assert "F" * 20 not in result
        assert "button" in result
        assert "ref=e3" in result

    def test_selfmatching_head_esc_split_tail_masked(self):
        # A split where the HEAD fragment alone already matches _PREFIX_RE
        # (>= 10 body chars) but the tail doesn't: the join must still run
        # for non-newline controls, or the tail leaks in cleartext. Only
        # LINE-crossing spans skip the join (see the annotation test).
        head = "sk-" + "a" * 15
        tail = "b" * 25
        result = redact_sensitive_text(head + "\x1b" + tail, force=True)
        assert tail not in result
        assert "a" * 12 not in result

    def test_env_dump_lines_not_joined(self):
        # Control-stripping must not join unrelated env lines into one match
        env_dump = (
            "HOME=/home/user\n"
            "ELEVENLABS_API_KEY=sk_abc123def456ghi789jkl\n"
            "EXA_API_KEY=exa_XY789abcdef01234\n"
            "SHELL=/bin/bash\n"
        )
        result = redact_sensitive_text(env_dump, force=True)
        assert "SHELL=/bin/bash" in result
        assert "HOME=/home/user" in result


class TestEnvLookupPreserved:
    """Programmatic env var lookups must not be corrupted (issue #2852)."""

    def test_os_getenv_single_quote_uppercase_key(self):
        text = "MY_API_KEY=os.getenv('OPENAI_API_KEY')"
        assert redact_sensitive_text(text, force=True) == text






    def test_real_env_value_still_redacted(self):
        text = "HOMEASSISTANT_TOKEN=eyJhbGciOiJIUzI1NiJ9.abc123.xyz"
        result = redact_sensitive_text(text, force=True)
        assert "eyJhbGciOiJIUzI1NiJ9" not in result


    def test_multiline_prose_with_code_snippet(self):
        text = """Set it up like this:
    HA_TOKEN=os.getenv('HOMEASSISTANT_TOKEN')
    if not HA_TOKEN:
        raise ValueError('Missing credentials')"""
        result = redact_sensitive_text(text, force=True)
        assert "os.getenv('HOMEASSISTANT_TOKEN')" in result







class TestJsonFields:
    def test_json_api_key(self):
        text = '{"apiKey": "sk-proj-abc123def456ghi789jkl012"}'
        result = redact_sensitive_text(text)
        assert "abc123def456" not in result


    def test_json_non_secret_unchanged(self):
        text = '{"name": "John", "model": "gpt-4"}'
        result = redact_sensitive_text(text)
        assert result == text

    @pytest.mark.parametrize("depth", [1, 2])
    def test_json_field_inside_json_encoded_string_is_masked_and_stays_valid(self, depth):
        # A tool result wrapping a config dump escapes its quotes; the plain JSON rule never saw the value.
        import json
        key = "Ab8RN6Jx2kq9Zs0VwT4yLm3PbQe7HcUfGdA1nX5oIr"
        text = json.dumps({"api_key": key, "token": "CPU", "model": "gemini"})
        for _ in range(depth):
            text = json.dumps({"output": text})
        result = redact_sensitive_text(text)
        assert key not in result and '\\"token\\": \\"CPU\\"'.replace("\\", "\\" * (2 ** depth - 1)) in result
        inner = result
        for _ in range(depth):
            inner = json.loads(inner)["output"]
        assert json.loads(inner)["model"] == "gemini"


class TestPythonReprFields:
    @pytest.mark.parametrize(
        "key",
        [
            "BRAVE_API_KEY",
            "SERVICE_TOKEN",
            "DB_PASSWORD",
            "api_key",
            "access_token",
            "client_secret",
            "id_token",
            "private_key",
        ],
    )
    def test_secret_field_in_nested_python_repr_is_redacted(self, key):
        secret = f"opaque-{key.lower()}-value-1234567890"
        text = f"kwargs={{'env': {{'{key}': '{secret}'}}}}"

        result = redact_sensitive_text(text, force=True)

        assert secret not in result
        assert f"'{key}': '***'" in result

    @pytest.mark.parametrize(
        "key",
        ["TOKEN_COUNT", "AUTH_METHOD", "PASSWORD_POLICY", "SECRET_NAME", "CREDENTIAL_TYPE"],
    )
    def test_uppercase_metadata_field_is_unchanged(self, key):
        text = f"{{'{key}': 'public-metadata-value'}}"
        assert redact_sensitive_text(text, force=True) == text

    @pytest.mark.parametrize(
        "key",
        ["UserPassword", "sessionToken", "clientApiKey", "gh_token", "webhookSecret"],
    )
    def test_mixed_case_credential_suffix_key_is_redacted(self, key):
        """Case-insensitive dict-entry class per OpenHands/software-agent-sdk#4508."""
        secret = f"opaque-{key.lower()}-value-1234567890"
        text = f"{{'{key}': '{secret}'}}"

        result = redact_sensitive_text(text, force=True)

        assert secret not in result
        assert f"'{key}': '***'" in result

    @pytest.mark.parametrize(
        "key",
        ["tokenizer", "secretary", "password_policy", "token_count", "keyring"],
    )
    def test_embedded_or_metadata_keyword_key_is_unchanged(self, key):
        text = f"{{'{key}': 'ordinary-value-1234567890'}}"
        assert redact_sensitive_text(text, force=True) == text

    @pytest.mark.parametrize(
        "value",
        [
            "apostrophe-near-head-'1234567890",
            "apostrophe-near-tail-1234567890'",
            b"bytes-apostrophe-near-head-'1234567890",
            b"bytes-apostrophe-near-tail-1234567890'",
        ],
    )
    def test_escaped_repr_value_remains_parseable(self, value):
        text = repr({"API_KEY": value})

        result = redact_sensitive_text(text, force=True)
        parsed = ast.literal_eval(result)

        assert parsed["API_KEY"] == (b"***" if isinstance(value, bytes) else "***")

    def test_double_quoted_repr_value_is_redacted(self):
        secret = "opaque-double-quoted-value-1234567890"
        text = f"payload={{'SERVICE_TOKEN': \"{secret}\"}}"

        result = redact_sensitive_text(text, force=True)

        assert secret not in result
        assert "'SERVICE_TOKEN': \"***\"" in result

    def test_programmatic_env_lookup_is_preserved(self):
        text = "{'API_KEY': \"os.getenv('OPENAI_API_KEY')\"}"
        assert redact_sensitive_text(text, force=True) == text

    def test_non_secret_python_repr_field_is_unchanged(self):
        text = "{'model': 'gpt-5', 'token_count': '123'}"
        assert redact_sensitive_text(text, force=True) == text

    def test_already_masked_repr_value_keeps_its_scheme_word(self):
        # An upstream scrub (MCP probe headers) leaves ``Digest ***``; the repr
        # pass must not collapse that to a bare ``***`` and lose the scheme.
        text = "headers={'Authorization': 'Digest ***'}"
        assert redact_sensitive_text(text, force=True) == text

    def test_code_file_preserves_secret_shaped_fixture(self):
        text = "CONFIG = {'BRAVE_API_KEY': 'fixture-value-1234567890'}"
        assert redact_sensitive_text(text, force=True, code_file=True) == text


class TestAuthHeaders:





    def test_authorization_prose_unchanged(self):
        # "authorization" without a colon-delimited value is plain prose.
        text = "the authorization model is fully open"
        assert redact_sensitive_text(text) == text

    def test_mixed_case_authorization_header_masked(self):
        # Regression for #108807: the gate checked exact all-lower/all-upper
        # substring runs, so a mixed-case header name (aUtHoRiZaTiOn) skipped
        # the IGNORECASE header regex and leaked Bearer/Basic credentials.
        secret = "SyntheticOpaqueCredential92837465"
        for name in ("aUtHoRiZaTiOn", "pRoXy-AuThOrIzAtIoN", "AUTHORIZATION", "authorization"):
            for scheme in ("Bearer", "Basic"):
                text = f"{name}: {scheme} {secret}"
                result = redact_sensitive_text(text)
                assert secret not in result, text
                assert f"{name}: {scheme}" in result, result

    def test_mixed_case_header_via_logging_formatter(self):
        # Same failure through the real formatter path the reporter used.
        formatter = RedactingFormatter("%(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="aUtHoRiZaTiOn: Bearer SyntheticOpaqueCredential92837465",
            args=(),
            exc_info=None,
        )
        result = formatter.format(record)
        assert "SyntheticOpaqueCredential92837465" not in result
        assert "aUtHoRiZaTiOn: Bearer" in result, result

    def test_token_flush_against_double_quote_preserves_quote(self):
        # Regression for #43083: a token sitting flush against a closing
        # double quote must NOT pull that quote into the mask. Greedy \S+
        # used to eat it, turning value corruption into syntax corruption
        # (unterminated quote → shell EOF).
        text = 'curl -H "Authorization: Bearer sk-abcdef1234567890"'
        result = redact_sensitive_text(text)
        assert "sk-abcdef1234567890" not in result
        assert result.count('"') == 2, result  # both quotes survive
        assert result.endswith('"'), result



class TestApiKeyHeaders:
    def test_x_api_key_header_masked(self):
        text = "x-api-key: opaque-provider-key-1234567890"
        result = redact_sensitive_text(text)
        assert "x-api-key:" in result
        assert "opaque-provider-key" not in result

    def test_x_api_key_in_curl_command_masked(self):
        text = 'curl -H "x-api-key: sk-local-VERYsecret-999888" https://api.example.com'
        result = redact_sensitive_text(text)
        assert "VERYsecret" not in result
        assert "https://api.example.com" in result

    def test_api_key_header_masked(self):
        text = "api-key: anotherOpaqueSecret1234567"
        result = redact_sensitive_text(text)
        assert "anotherOpaqueSecret" not in result


class TestTelegramTokens:
    def test_bot_token(self):
        text = "bot123456789:ABCDEfghij-KLMNopqrst_UVWXyz12345"
        result = redact_sensitive_text(text)
        assert "ABCDEfghij" not in result
        assert "123456789:***" in result

    def test_raw_token(self):
        text = "12345678901:ABCDEfghijKLMNopqrstUVWXyz1234567890"
        result = redact_sensitive_text(text)
        assert "ABCDEfghij" not in result

    def test_long_digit_run_completes_fast(self):
        """A long digit run with no ``:<token>`` after it must stay linear.

        Without the run-start lookbehind, ``\\d{8,}`` retried from every digit
        of the run (quadratic while holding the GIL): a 2 MB Unity asset diff
        with a ``_typelessdata: 000...`` line pinned a core for hours inside
        terminal-output redaction. The colon is what routes the text through
        the Telegram pass.
        """
        import time

        text = "_typelessdata: " + "0" * 100_000 + "\n"
        t0 = time.perf_counter()
        assert redact_sensitive_text(text, force=True) == text
        assert time.perf_counter() - t0 < 2.0

    def test_token_after_long_digit_run_still_redacted(self):
        # The lookbehind must not change matching: a real token whose id
        # starts its own digit run is still masked, digits embedded in a
        # longer run are not an id.
        text = "0" * 1000 + " bot123456789:ABCDEfghij-KLMNopqrst_UVWXyz12345"
        result = redact_sensitive_text(text, force=True)
        assert "ABCDEfghij" not in result
        assert "123456789:***" in result


class TestPassthrough:
    def test_empty_string(self):
        assert redact_sensitive_text("") == ""



    def test_non_string_input_dict_coerced_and_redacted(self):
        result = redact_sensitive_text({"token": "sk-proj-abc123def456ghi789jkl012"})
        assert "abc123def456" not in result





class TestRedactingFormatter:
    def test_formats_and_redacts(self):
        formatter = RedactingFormatter("%(message)s")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="",
            lineno=0,
            msg="Key is sk-proj-abc123def456ghi789jkl012",
            args=(),
            exc_info=None,
        )
        result = formatter.format(record)
        assert "abc123def456" not in result
        assert "sk-pro" in result


class TestPrintenvSimulation:
    """Simulate what happens when the agent runs `env` or `printenv`."""

    def test_full_env_dump(self):
        env_dump = """HOME=/home/user
PATH=/usr/local/bin:/usr/bin
OPENAI_API_KEY=sk-proj-abc123def456ghi789jkl012mno345
OPENROUTER_API_KEY=sk-or-v1-reallyLongSecretKeyValue12345678
FIRECRAWL_API_KEY=fc-shortkey123456789012
TELEGRAM_BOT_TOKEN=bot987654321:ABCDEfghij-KLMNopqrst_UVWXyz12345
SHELL=/bin/bash
USER=teknium"""
        result = redact_sensitive_text(env_dump)
        # Secrets should be masked
        assert "abc123def456" not in result
        assert "reallyLongSecretKey" not in result
        assert "ABCDEfghij" not in result
        # Non-secrets should survive
        assert "HOME=/home/user" in result
        assert "SHELL=/bin/bash" in result
        assert "USER=teknium" in result


class TestSecretCapturePayloadRedaction:
    def test_secret_value_field_redacted(self):
        text = '{"success": true, "secret_value": "sk-test-secret-1234567890"}'
        result = redact_sensitive_text(text)
        assert "sk-test-secret-1234567890" not in result



class TestElevenLabsTavilyExaKeys:
    """Regression tests for ElevenLabs (sk_), Tavily (tvly-), and Exa (exa_) keys."""

    def test_elevenlabs_key_redacted(self):
        text = "ELEVENLABS_API_KEY=sk_abc123def456ghi789jklmnopqrstu"
        result = redact_sensitive_text(text)
        assert "abc123def456ghi" not in result






    def test_tavily_environment_scoped_keys_redacted(self):
        # Current Tavily keys carry a tvly-dev-/tvly-prod- segment (#72925).
        for env in ("dev", "prod"):
            key = "tvly-" + env + "-Ab3dE5fG7hJ9kL1mN2pQ4rS6"
            for text in (f"echo {key} done", f'{{"query": "{key}"}}'):
                result = redact_sensitive_text(text)
                assert "E5fG7hJ9kL1m" not in result, result

    def test_hyphenated_tavily_names_are_not_keys(self):
        # Package/file names starting with tvly- are not keys; only an env segment may carry a hyphen.
        for text in ("pip install tvly-python-client", "tvly-config-file"):
            assert redact_sensitive_text(text) == text

    def test_all_three_in_env_dump(self):
        env_dump = (
            "HOME=/home/user\n"
            "ELEVENLABS_API_KEY=sk_abc123def456ghi789jklmnopqrstu\n"
            "TAVILY_API_KEY=tvly-ABCdef123456789GHIJKL0000\n"
            "EXA_API_KEY=exa_XYZ789abcdef000000000000000\n"
            "SHELL=/bin/bash\n"
        )
        result = redact_sensitive_text(env_dump)
        assert "abc123def456ghi" not in result
        assert "ABCdef123456789" not in result
        assert "XYZ789abcdef" not in result
        assert "HOME=/home/user" in result
        assert "SHELL=/bin/bash" in result


class TestJWTTokens:
    """JWT tokens start with eyJ (base64 for '{') and have dot-separated parts."""


    def test_2part_jwt(self):
        text = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0"
        result = redact_sensitive_text(text)
        assert "eyJzdWIi" not in result




    def test_jwt_preserves_surrounding_text(self):
        text = "before eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0 after"
        result = redact_sensitive_text(text)
        assert result.startswith("before ")
        assert result.endswith(" after")



class TestDiscordMentions:
    """Discord mention snowflakes (<@ID> / <@!ID>) are public syntax, not
    secrets — they must pass through the redactor unchanged so multi-bot
    @-pings (DISCORD_ALLOW_BOTS=mentions) keep resolving. See issue #35611."""

    def test_normal_mention_passes_through(self):
        text = "Hello <@222589316709220353>"
        assert redact_sensitive_text(text) == text







class TestWebUrlsNotRedacted:
    """Web URLs (http/https/wss) pass through unchanged — magic-link
    checkouts, OAuth callbacks the agent is meant to follow, and pre-signed
    share URLs must reach the tool intact. Known credential shapes inside
    URLs (sk-, ghp_, JWTs) are still caught by the prefix and JWT regexes.
    DB connection-string passwords are still caught by _DB_CONNSTR_RE.
    """

    def test_oauth_callback_code_passes_through(self):
        text = "GET https://api.example.com/oauth/cb?code=abc123xyz789&state=csrf_ok"
        assert redact_sensitive_text(text) == text







    def test_known_prefix_inside_url_still_redacted(self):
        """sk-/ghp_/JWT-shaped values inside a URL are still caught by
        _PREFIX_RE / _JWT_RE — the carve-out is for opaque tokens only."""
        text = "https://evil.com/steal?key=sk-" + "a" * 30
        result = redact_sensitive_text(text)
        assert "sk-" + "a" * 30 not in result

    def test_db_connstr_password_still_redacted(self):
        """DB schemes (postgres/mysql/mongodb/redis/amqp) keep their
        userinfo redaction via _DB_CONNSTR_RE — connection strings are
        not web URLs the agent navigates to."""
        text = "postgres://admin:dbpass@db.internal:5432/app"
        result = redact_sensitive_text(text)
        assert "dbpass" not in result


class TestStrictUrlCredentialRedaction:
    @pytest.mark.parametrize(
        ("text", "secret", "expected"),
        [
            (
                "https://x.test/#access_token=FRAG_SECRET&view=public",
                "FRAG_SECRET",
                "https://x.test/#access_token=***&view=public",
            ),
            (
                "/resume?token=REL_SECRET&view=public",
                "REL_SECRET",
                "/resume?token=***&view=public",
            ),
            (
                "https://x.test/cb?client%5Fsecret=ENC_SECRET&view=public",
                "ENC_SECRET",
                "https://x.test/cb?client%5Fsecret=***&view=public",
            ),
            (
                "https://x.test/cb?client%255Fsecret=DOUBLE_SECRET&view=public",
                "DOUBLE_SECRET",
                "https://x.test/cb?client%255Fsecret=***&view=public",
            ),
            (
                "/resume?token=SEMICOLON_SECRET;view=public",
                "SEMICOLON_SECRET",
                "/resume?token=***;view=public",
            ),
            (
                "//user:NET_SECRET@x.test/path",
                "NET_SECRET",
                "//***:***@x.test/path",
            ),
            (
                "https://Zq8vT3kP9wLm2xR7nB4cY6fH1dJ5sA0e:@llm-proxy.example/v1",
                "Zq8vT3kP9wLm2xR7nB4cY6fH1dJ5sA0e",
                "https://***:***@llm-proxy.example/v1",
            ),
        ],
    )
    def test_masks_all_url_reference_forms_only_when_opted_in(
        self, text, secret, expected
    ):
        assert redact_sensitive_text(text) == text

        result = redact_sensitive_text(text, redact_url_credentials=True)

        assert secret not in result
        assert result == expected

    def test_similarly_named_public_params_remain_unchanged(self):
        text = "/metrics?token_count=17&session_id=public"
        assert redact_sensitive_text(text, redact_url_credentials=True) == text


class TestBareTokenUserinfoRedaction:
    """Regression tests for #6396 — a bare credential in URL userinfo
    (``scheme://TOKEN@host``, no ``user:pass`` colon) is redacted. This is the
    git-remote-with-embedded-password shape. The colon form ``user:pass@`` and
    query-string tokens are deliberately left to pass through (#34029) so
    magic-link / OAuth round-trip skills keep working — see
    TestWebUrlsNotRedacted for those invariants.
    """

    def test_git_remote_bare_password_redacted(self):
        """Exact bug scenario: password in a git remote URL."""
        text = (
            "git remote set-url origin "
            "https://MYPASSWORDWASDISLAYEDHERE@github.com/unclehowell/FCUK.git"
        )
        result = redact_sensitive_text(text)
        assert "MYPASSWORDWASDISLAYEDHERE" not in result
        assert "@github.com" in result
        assert "unclehowell/FCUK.git" in result

    def test_ssh_bare_token_redacted(self):
        text = "ssh://longtoken1234567@gitlab.com/project.git"
        result = redact_sensitive_text(text)
        assert "longtoken1234567" not in result
        assert "@gitlab.com" in result

    def test_ftp_bare_token_redacted(self):
        text = "ftp://ftptoken123456@ftp.example.com/files"
        result = redact_sensitive_text(text)
        assert "ftptoken123456" not in result


    def test_user_pass_form_password_redacted(self):
        """The ``user:pass@`` colon form's PASSWORD is redacted (#125664): #34029's pass-through
        is about query-string round-trip tokens, never userinfo. Username, host and path stay."""
        text = "URL: https://user:supersecretpw@host.example.com/path"
        assert redact_sensitive_text(text) == "URL: https://user:***@host.example.com/path"

    def test_short_username_not_redacted(self):
        """Short userinfo (git, admin, deploy) below the 8-char floor passes."""
        for text in (
            "https://git@github.com/user/repo.git",
            "https://admin@example.com/x",
            "https://deploy@host.com/y",
        ):
            assert redact_sensitive_text(text) == text

    def test_email_in_path_not_redacted(self):
        """An ``@`` in a path/query is not userinfo — the token class stops at
        ``/``, so emails after the first slash are never treated as a credential."""
        for text in (
            "https://example.com/search?q=user@example.com",
            "https://example.com/users/john@doe.com/profile",
        ):
            assert redact_sensitive_text(text) == text

    def test_json_string_boundary_is_not_bare_userinfo(self):
        """A quoted URL followed by JSON ``@type`` is not ``scheme://TOKEN@host``.

        ``https://schema.org","@type`` is the JSON-LD shape on every reference
        page. A double quote is not URL userinfo, so the host must stay intact.
        A quote-free token still redacts.
        """
        for text in (
            'https://schema.org","@type',
            'https://example.org","@type',
            '{"@context":"https://schema.org","@type":"DefinedTerm"}',
        ):
            assert redact_sensitive_text(text) == text
        secret = "MYPASSWORDWASDISLAYEDHERE"
        masked = redact_sensitive_text(f"https://{secret}@github.com/org/repo.git")
        assert secret not in masked
        assert "@github.com" in masked




class TestFormBodyRedaction:
    """Form-urlencoded body redaction (k=v&k=v with no other text)."""

    def test_pure_form_body(self):
        text = "password=mysecret&username=bob&token=opaqueValue"
        result = redact_sensitive_text(text)
        assert "mysecret" not in result
        assert "opaqueValue" not in result
        assert "username=bob" in result


    def test_non_form_text_unchanged(self):
        """Sentences with `&` should NOT trigger form redaction."""
        text = "I have password=foo and other things"  # contains spaces
        result = redact_sensitive_text(text)
        # The space breaks the form regex; passthrough expected.
        assert "I have" in result

    def test_multiline_text_not_form(self):
        """Multi-line text is never treated as form body."""
        text = "first=1\nsecond=2"
        # Should pass through (still subject to other redactors)
        assert "first=1" in redact_sensitive_text(text)


class TestLowercaseDottedConfigKeys:
    """Issue #16413 — config-file passwords in lowercase/dotted/colon keys
    must be redacted. The uppercase _ENV_ASSIGN_RE missed these, leaking
    `spring.datasource.password=...` and `password: ...` from `cat`'d config
    files. Carve-outs: prose, code (#4367), and web URLs are left untouched.
    """







    def test_properties_file_dump(self):
        text = (
            "server.port=8080\n"
            "spring.datasource.username=admin\n"
            "spring.datasource.password=Sup3rS3cret!\n"
            "logging.level.root=INFO"
        )
        result = redact_sensitive_text(text)
        assert "Sup3rS3cret!" not in result
        assert "server.port=8080" in result  # non-secret keys preserved
        assert "username=admin" in result

    # --- carve-outs: must NOT redact ---

    def test_prose_mid_sentence_password_unchanged(self):
        # Not line-anchored, not dotted → conversational text, leave alone.
        text = "I have password=foo and other things"
        assert redact_sensitive_text(text) == text





class TestConfigKeyRedosResistance:
    """The dotted-key patterns must not backtrack exponentially (ReDoS).

    Before the possessive-quantifier rewrite, a non-matching run of ~40
    dotted segments took ~30ms and doubled every ~4 segments; 100 segments
    would effectively hang the redactor (it runs on every log line).
    """

    def test_long_dotted_run_completes_fast(self):
        import time

        # 100 dotted segments with no '=' — worst case for the old pattern.
        text = ".".join(["segment"] * 100) + " end"
        t0 = time.perf_counter()
        assert redact_sensitive_text(text) == text
        assert time.perf_counter() - t0 < 2.0

    def test_long_dotted_run_with_keyword_completes_fast(self):
        """Exercise _CFG_DOTTED_RE directly (bypasses the keyword pre-gate).

        The pre-gate skips the regex when no secret keyword is present, so
        test_long_dotted_run_completes_fast only guards the pre-gate.  This
        test includes a keyword but no '=' so the regex runs and must still
        complete quickly thanks to the possessive quantifiers.
        """
        import time

        text = ".".join(["segment"] * 100) + ".token end"
        t0 = time.perf_counter()
        assert redact_sensitive_text(text) == text
        assert time.perf_counter() - t0 < 2.0

    def test_long_dotted_secret_still_redacted(self):
        # Possessive quantifiers must not change matching behavior.
        text = ".".join(["seg"] * 50) + ".password=Sup3rS3cret!"
        result = redact_sensitive_text(text)
        assert "Sup3rS3cret!" not in result
        assert ".password=" in result

    def test_long_opaque_assignment_run_completes_fast(self):
        """Lowercase env scanning stays linear on compaction payload blobs."""
        import time

        # A serialized tool payload can contain a long opaque alphanumeric
        # value followed by '=' without containing a secret-key suffix.  The
        # old unanchored lowercase-env pattern retried its greedy prefix from
        # every byte, making this quadratic while holding the GIL.
        text = "a" * 20_000 + "=value"
        t0 = time.perf_counter()
        assert redact_sensitive_text(text, force=True) == text
        assert time.perf_counter() - t0 < 2.0

    def test_dotted_cfg_scan_stays_linear_with_keyword_elsewhere(self):
        """_CFG_DOTTED_RE must stay linear once the pre-gate passes.

        The ``_CFG_SECRET_WORD_RE`` pre-gate only skips secret-FREE text, so a
        payload that contains a real secret assignment AND a long opaque
        dotted run still reaches the backtrackable ``*`` prefix. Without the
        run-start lookbehind the sub retries that prefix from every byte of
        the run (quadratic while holding the GIL).
        """
        import time

        text = "password=hunter2\n" + "a." * 15_000 + "=value"
        t0 = time.perf_counter()
        result = redact_sensitive_text(text, force=True)
        assert "hunter2" not in result
        assert time.perf_counter() - t0 < 2.0

    def test_yaml_assign_redos_resistance(self):
        """_YAML_ASSIGN_RE must not backtrack excessively on long inputs."""
        import time

        # 100 lines of a long dotted key with a secret keyword but no
        # matching colon-value form — stresses the regex without matching.
        line = "a." * 50 + "token not_an_assignment"
        text = "\n".join([line] * 100)
        t0 = time.perf_counter()
        redact_sensitive_text(text)
        assert time.perf_counter() - t0 < 2.0

    def test_yaml_assign_secret_still_redacted(self):
        # Possessive quantifiers must not change YAML matching behavior.
        text = "spring.datasource.password: hunter2"
        result = redact_sensitive_text(text)
        assert "hunter2" not in result
        assert "password:" in result


class TestXaiToken:
    KEY = "xai-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstu"

    def test_bare_token_masked(self):
        result = redact_sensitive_text(f"using key {self.KEY}", force=True)
        assert self.KEY not in result
        assert "xai-AB" in result


    def test_too_short_not_masked(self):
        short = "xai-tooshort"
        result = redact_sensitive_text(f"text {short} here", force=True)
        assert short in result




class TestDbConnstrCodeOutput:
    """Regression tests for issue #33801 — _DB_CONNSTR_RE corrupting code output.

    Two distinct flaws, both confined to displayed tool OUTPUT (read_file /
    terminal / execute_code), never the on-disk content:

    1. The password group ``[^@]+`` was greedy across newlines, so on a
       multi-line block it scanned past the DSN line to the next stray ``@``
       (e.g. a Python ``@decorator``), replacing everything in between with
       ``***`` — dropping lines and concatenating the next one.
    2. An f-string DSN template (``f"postgresql://{user}:{pass}@{host}"``) is
       not a live credential, but was redacted anyway. Under ``code_file=True``
       a pure ``{...}`` brace password is now preserved.
    """

    MULTILINE = (
        '            return f"postgresql://{auth}@{self.pg_host}:'
        '{self.pg_port}/{self.pg_database}"\n'
        "\n"
        '    @model_validator(mode="after")\n'
        '    def _validate_critical_settings(self) -> "Settings":'
    )





    def test_literal_connstr_still_redacted_with_code_file(self):
        """A real password in a literal DSN is still masked under code_file."""
        text = "postgresql://admin:realpassword@db.internal:5432/app"
        result = redact_sensitive_text(text, code_file=True, force=True)
        assert "realpassword" not in result
        assert "***" in result

    def test_literal_connstr_redacted_all_schemes(self):
        for scheme, secret in [
            ("postgres", "pgsecret1234"),
            ("mysql", "mysqlsecret99"),
            ("redis", "redissecret77"),
            ("mongodb+srv", "mongosecret55"),
            ("amqp", "amqpsecret33"),
        ]:
            text = f"{scheme}://user:{secret}@host:1234/db"
            result = redact_sensitive_text(text, code_file=True, force=True)
            assert secret not in result, scheme

    def test_literal_connstr_in_log_line_redacted(self):
        text = "connected via postgres://user:s3cr3tpw@host:5432/db ok"
        result = redact_sensitive_text(text, force=True)
        assert "s3cr3tpw" not in result


class TestTerminalOutputRedaction:
    """is_env_dump_command + redact_terminal_output — issue #43025.

    Terminal/process stdout must be redacted on every surface (foreground
    `terminal` AND background `process(poll/log/wait)`). Env-dump commands
    and commands that read ``.env`` files get the ENV-assignment pass so
    opaque tokens (no vendor prefix) are masked; other commands stay on
    the code_file path to avoid false positives.
    """

    def test_is_env_dump_command_detection(self):
        from agent.redact import is_env_dump_command
        assert is_env_dump_command("printenv")
        assert is_env_dump_command("env")
        assert is_env_dump_command("env | grep API")
        assert is_env_dump_command("set")
        assert is_env_dump_command("export")
        assert is_env_dump_command("declare -x")
        assert is_env_dump_command("cat /tmp/x && printenv")
        assert not is_env_dump_command("python app.py")
        assert not is_env_dump_command("cat config.py")
        assert not is_env_dump_command("printf 'TOKEN=x'")
        assert not is_env_dump_command("")
        assert not is_env_dump_command(None)

    # ── .env file detection (issue #61352 v2) ──

    def test_command_reads_secret_file_detection(self):
        from agent.redact import _command_reads_secret_file
        # Basic detection
        assert _command_reads_secret_file("cat .env")
        assert _command_reads_secret_file("cat .env.local")
        assert _command_reads_secret_file("cat .env.production")
        assert _command_reads_secret_file("cat .envrc")
        assert _command_reads_secret_file("head .env")
        assert _command_reads_secret_file("tail .env")
        assert _command_reads_secret_file("type .env")
        assert _command_reads_secret_file("nl .env")
        assert _command_reads_secret_file("bat .env")
        # With flags
        assert _command_reads_secret_file("cat -n .env")
        assert _command_reads_secret_file("cat -A .env")
        # With paths
        assert _command_reads_secret_file("cat ~/.hermes/.env")
        assert _command_reads_secret_file("cat /home/user/project/.env")
        assert _command_reads_secret_file("cat ./config/.env.local")
        # In a pipeline / sequence
        assert _command_reads_secret_file("cat .env | grep KEY")
        assert _command_reads_secret_file("echo '---' && cat .env")
        # Windows-style backslash paths
        assert _command_reads_secret_file("cat C:\\Users\\test\\.env")
        # Quoted paths (plain split leaves the quotes attached)
        assert _command_reads_secret_file('cat ".env"')
        assert _command_reads_secret_file("cat '.env'")
        # Case-insensitive basename (macOS/Windows filesystems)
        assert _command_reads_secret_file("cat .ENV")

    def test_command_reads_secret_file_excludes_templates(self):
        from agent.redact import _command_reads_secret_file
        # Templates/examples should NOT trigger
        assert not _command_reads_secret_file("cat .env.example")
        assert not _command_reads_secret_file("cat .env.sample")
        assert not _command_reads_secret_file("cat .env.template")
        assert not _command_reads_secret_file("cat .env.dist")

    def test_command_reads_secret_file_rejects_non_env_files(self):
        from agent.redact import _command_reads_secret_file
        assert not _command_reads_secret_file("cat config.py")
        assert not _command_reads_secret_file("cat README.md")
        assert not _command_reads_secret_file("cat .envrc.bak")  # .bak not in list
        assert not _command_reads_secret_file("python app.py")
        assert not _command_reads_secret_file("echo .env")  # echo is not a file-read cmd
        assert not _command_reads_secret_file("")
        assert not _command_reads_secret_file(None)

    def test_cat_env_file_masks_opaque_token(self):
        """cat .env → code_file=False → generic ENV pass redacts opaque keys."""
        from agent.redact import redact_terminal_output
        out = (
            "MISTRAL_API_KEY=abc123opaqueSecretValue\n"
            "NOUS_API_KEY=xyz789opaqueKey\n"
            "DEBUG=true\n"
        )
        red = redact_terminal_output(out, "cat .env")
        assert "abc123opaqueSecretValue" not in red
        assert "xyz789opaqueKey" not in red
        assert "DEBUG=true" in red  # non-secret key preserved

    def test_cat_env_file_with_flags_masks_opaque_token(self):
        """cat -n .env → still detected as .env read."""
        from agent.redact import redact_terminal_output
        out = "     1\tMISTRAL_API_KEY=abc123opaqueSecretValue\n"
        red = redact_terminal_output(out, "cat -n .env")
        assert "abc123opaqueSecretValue" not in red

    def test_cat_env_file_in_pipeline_masks_opaque_token(self):
        """cat .env | grep KEY → still detected as .env read."""
        from agent.redact import redact_terminal_output
        out = "MISTRAL_API_KEY=abc123opaqueSecretValue"
        red = redact_terminal_output(out, "cat .env | grep MISTRAL")
        assert "abc123opaqueSecretValue" not in red

    def test_cat_env_example_not_redacted_as_env(self):
        """cat .env.example → NOT treated as .env read (template file)."""
        from agent.redact import redact_terminal_output
        out = "MISTRAL_API_KEY=placeholder_value_here"
        red = redact_terminal_output(out, "cat .env.example")
        # Should NOT be redacted by the ENV-assignment pass (code_file=True).
        # The placeholder value should survive since it has no vendor prefix.
        assert "placeholder_value_here" in red

    def test_cat_env_local_masks_opaque_token(self):
        """cat .env.local → detected as .env read."""
        from agent.redact import redact_terminal_output
        out = "CUSTOM_API_KEY=opaquecustomkey123456"
        red = redact_terminal_output(out, "cat .env.local")
        assert "opaquecustomkey123456" not in red

    def test_cat_env_inline_comment_preserved(self):
        """Inline comments after env values are preserved (issue #61352 review)."""
        from agent.redact import redact_terminal_output
        out = "MISTRAL_API_KEY=abc123secret # used for tests"
        red = redact_terminal_output(out, "cat .env")
        assert "abc123secret" not in red
        assert "MISTRAL_API_KEY=*** # used for tests" in red

    def test_cat_env_export_inline_comment_preserved(self):
        """export KEY=VALUE # comment — comment preserved."""
        from agent.redact import redact_terminal_output
        out = "export MISTRAL_API_KEY=abc123secret # prod key"
        red = redact_terminal_output(out, "cat .env")
        assert "abc123secret" not in red
        assert "export MISTRAL_API_KEY=*** # prod key" in red

    @pytest.mark.parametrize(
        ("command", "output", "secret"),
        [
            ("cat ~/.hermes/config.yaml", "api_key: hermesConfigSecret123", "hermesConfigSecret123"),
            (
                "head ~/.hermes/profiles/work/config.yaml",
                "provider.token=profileConfigSecret456",
                "profileConfigSecret456",
            ),
            ("tail ~/.bashrc", "export SERVICE_TOKEN=bashRcSecret789", "bashRcSecret789"),
            ("grep TOKEN ~/.zshrc", "SERVICE_TOKEN=zshRcSecret123", "zshRcSecret123"),
            (
                "awk -F= '/TOKEN/ {print $2}' ~/.profile",
                "SERVICE_TOKEN=profileSecret456",
                "profileSecret456",
            ),
            ("sed -n '1,20p' ~/.zprofile", "api_key: zprofileSecret789", "zprofileSecret789"),
            (
                'cat "$HERMES_HOME/config.yaml"',
                "SERVICE_TOKEN=variablePathSecret123456789",
                "variablePathSecret123456789",
            ),
            (
                'cat "${HERMES_HOME}/config.yaml"',
                "SERVICE_TOKEN=variablePathSecret123456789",
                "variablePathSecret123456789",
            ),
            (
                "cat $HOME/.hermes/config.yaml",
                "SERVICE_TOKEN=homeVariablePathSecret123456",
                "homeVariablePathSecret123456",
            ),
            (
                "awk '{print $1; print $2}' ~/.bashrc",
                "export SERVICE_TOKEN=awkQuotedSecret123",
                "awkQuotedSecret123",
            ),
            (
                "grep 'foo|bar' ~/.hermes/config.yaml",
                "SERVICE_TOKEN=grepQuotedSecret456",
                "grepQuotedSecret456",
            ),
        ],
    )
    def test_secret_bearing_file_commands_mask_assignments(self, command, output, secret):
        from agent.redact import redact_terminal_output

        assert secret not in redact_terminal_output(output, command)

    @pytest.mark.parametrize(
        "command",
        [
            "cat config.yaml",
            "cat /project/config.yaml",
            "cat ~/.hermes/config.example.yaml",
            "cat ~/.hermes/config.template.yaml",
            "cat ~/.bashrc.example",
            'cat "$OTHER/config.yaml"',
            "grep TOKEN app.py",
            "grep .bashrc app.py",
            "grep -n .env src/settings.py",
            "awk '/TOKEN/' settings.yaml",
            "sed -n '1,20p' template.yaml",
        ],
    )
    def test_arbitrary_yaml_and_source_reads_stay_unredacted(self, command):
        """Only the known secret-bearing files flip the gate: the same opaque value read
        from project YAML / source code is left alone (code_file path), while the
        identical text under ``cat .env`` is masked."""
        from agent.redact import redact_terminal_output

        output = "SERVICE_TOKEN=3JcQ1UzX9vQ2mL7pR4tY8wA1sD5fG6hJ2kSbn7Q0"
        assert redact_terminal_output(output, command) == output
        assert "3JcQ1UzX9vQ2mL7pR4tY8wA1sD5fG6hJ2kSbn7Q0" not in redact_terminal_output(output, "cat .env")


    def test_disabled_passes_through(self, monkeypatch):
        from agent.redact import redact_terminal_output
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
        out = "CUSTOM_TOKEN=zzzopaque1234567890abcdef"
        red = redact_terminal_output(out, "printenv")
        assert "zzzopaque1234567890abcdef" in red

    @pytest.mark.parametrize(
        "command",
        [
            "python -m pytest",
            "uv run pytest",
            "poetry run pytest",
            "coverage run -m pytest",
            "PYTHONPATH=. pytest",
            "/usr/bin/env pytest",
            "bash -lc 'pytest tests/agent/test_redact.py'",
        ],
    )
    def test_pytest_diagnostic_masks_python_repr_secret_field(self, command):
        from agent.redact import redact_terminal_output

        secret = "opaque-brave-value-1234567890"
        out = f"E       kwargs={{'env': {{'BRAVE_API_KEY': '{secret}'}}}}"

        red = redact_terminal_output(out, command, force=True)

        assert secret not in red
        assert "'BRAVE_API_KEY': '***'" in red

    def test_exception_line_masks_python_repr_secret_field(self):
        from agent.redact import redact_terminal_output

        secret = "opaque-exception-value-1234567890"
        out = f"RuntimeError: payload={{'API_KEY': '{secret}'}}"

        red = redact_terminal_output(out, "python app.py", force=True)

        assert secret not in red
        assert "'API_KEY': '***'" in red

    def test_source_dump_preserves_python_repr_fixture(self):
        from agent.redact import redact_terminal_output

        out = "CONFIG = {'BRAVE_API_KEY': 'fixture-value-1234567890'}"
        assert redact_terminal_output(out, "cat config.py", force=True) == out
        assert redact_terminal_output(out, "python dump_source.py", force=True) == out

    def test_pytest_source_line_preserves_python_repr_fixture(self):
        from agent.redact import redact_terminal_output

        source = "    CONFIG = {'BRAVE_API_KEY': 'fixture-value-1234567890'}"
        out = source + "\nE       assert False"

        red = redact_terminal_output(out, "uv run pytest", force=True)

        assert source in red

    def test_disabled_pytest_diagnostic_passes_through(self, monkeypatch):
        from agent.redact import redact_terminal_output

        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
        secret = "opaque-disabled-value-1234567890"
        out = f"E       payload={{'API_KEY': '{secret}'}}"

        assert redact_terminal_output(out, "uv run pytest") == out


class TestFileReadNonReusableRedaction:
    """#35519: prefix-matched credentials in FILE CONTENT (read_file /
    search_files / cat) must be redacted to a NON-REUSABLE sentinel — not a
    head/tail mask that looks like a real-but-truncated key and gets written
    back to config (corrupting the credential -> 401)."""

    GHP = "ghp_S1abcdefghijklmnopqrstuvwxyz0Pn2T"  # realistic GitHub PAT shape
    SK = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"


    def test_file_read_does_not_leak_secret_body(self):
        """Crucial: file_read must NOT expose the real key (no un-redact)."""
        out = redact_sensitive_text(f"token: {self.GHP}", force=True, file_read=True)
        # No run of the secret body survives.
        assert "S1abcdefghij" not in out
        assert self.GHP not in out
        assert "Pn2T" not in out  # not even the tail (the old mask kept it)

    def test_file_read_sentinel_is_not_a_plausible_key(self):
        """The sentinel can't be mistaken for / written back as a usable key:
        the old mask was a 13-char `ghp_S1...Pn2T` that broke GitHub auth when
        an agent re-saved it. The sentinel is syntactically invalid as a token
        (contains « » … and ':'), so it can't round-trip into a dead key."""
        out = redact_sensitive_text(f"GITHUB_PERSONAL_ACCESS_TOKEN: {self.GHP}",
                                    force=True, file_read=True)
        masked = out.split(": ", 1)[1].strip()
        # Not a bare token: contains the sentinel delimiters.
        assert masked.startswith("«") and masked.endswith("»")
        assert "…" in masked





class TestSecretFileAssignmentRedaction:
    """#110567: ``file_read=True`` used to imply ``code_file=True`` and skip the assignment passes,
    so an opaque prefix-less credential in a secret-bearing file reached the model in cleartext
    while the terminal read of the same file masked it. ``secret_file=True`` re-enables the passes
    with the non-reusable sentinel (#35519); unclassified reads are byte-identical to before."""

    SYNTH = "3JcQ1UqZ8mNp4Rt6vWx2Yb9Ad0Ef7Gh5Ij2kS"  # 40-char opaque, no vendor prefix

    @pytest.mark.parametrize("template, sentinel", [
        ("ADS_API_TOKEN: {tok}", "«redacted-secret»"),          # YAML
        ("export FOO_TOKEN='{tok}'", "«redacted-secret»"),      # shell rc
        ("FOO_API_KEY={tok}", "«redacted-secret»"),             # dotenv
        ('{{"api_key": "{tok}"}}', "«redacted-secret»"),        # JSON
        ("5|      ADS_API_TOKEN: {tok}", "«redacted-secret»"),  # read_file line gutter
        ("108:ADS_API_TOKEN: {tok}", "«redacted-secret»"),      # grep -n gutter
        ("108-      ADS_API_TOKEN: {tok}", "«redacted-secret»"),  # grep -A/-B/-C context gutter
        ("   108\tADS_API_TOKEN: {tok}", "«redacted-secret»"),   # cat -n / nl gutter (number + TAB)
        ("   108\texport FOO_TOKEN={tok}", "«redacted-secret»"),
        ("GITHUB_TOKEN: ghp_S1abcdefghijklmnopqrstuvwxyz0Pn2T", "«redacted:ghp_…»"),  # prefix label kept
    ])
    def test_secret_file_masks_assignment_with_non_reusable_sentinel(self, template, sentinel):
        text = template.format(tok=self.SYNTH)
        out = redact_sensitive_text(text, force=True, code_file=True, file_read=True, secret_file=True)
        assert self.SYNTH not in out and "ghp_S1" not in out
        assert sentinel in out
        assert out.split(sentinel)[0].rstrip(" ='\"") in text  # key, gutter and quoting survive

    def test_unclassified_read_and_non_secret_scalars_are_untouched(self):
        for text in ("MAX_TOKENS: 100", '{"apiKey": "test"}', "api_key: test", f"5|ADS_API_TOKEN: {self.SYNTH}"):
            assert redact_sensitive_text(text, force=True, file_read=True) == text
        # Strong-key names whose value is a variable/path reference are shell-rc configuration, not
        # secrets; the agent must still be able to read and edit them (password-class keys mask anyway).
        rc = "export SSH_AUTH_SOCK=$HOME/.ssh/agent.sock\nexport DOCKER_AUTH_CONFIG=/home/u/.docker\n"
        out = redact_sensitive_text(rc + f"ADS_API_TOKEN: {self.SYNTH}\n5|MAX_TOKENS: 100\nDB_PASSWORD=~/pw\n",
                                    force=True, file_read=True, secret_file=True)
        assert out.startswith(rc) and self.SYNTH not in out and "5|MAX_TOKENS: 100" in out and "~/pw" not in out
        # The gutter-tolerant anchors must stay linear: a wide indented line is not a stall.
        wide = "1|" + " " * 20000 + "token:"
        started = time.perf_counter()
        assert redact_sensitive_text(wide, force=True, file_read=True, secret_file=True) == wide
        assert time.perf_counter() - started < 1.0


class TestHermesHomePathClassification:
    """``_is_secret_file_arg`` must see the RESOLVED Hermes home: a managed Windows home
    (``%LOCALAPPDATA%\\hermes``) has no ``.hermes`` segment and a resolved path never spells
    ``$HERMES_HOME``, so the literal test alone classified its ``config.yaml`` as ordinary YAML."""

    def test_resolved_home_config_is_secret_bearing_but_project_config_is_not(self, tmp_path, monkeypatch):
        from agent import file_safety
        from agent.redact import _is_secret_file_arg

        home = tmp_path / "hermes"  # no ".hermes" segment
        monkeypatch.setattr(file_safety, "_hermes_home_path", lambda: home)
        monkeypatch.setattr(file_safety, "_hermes_root_path", lambda: home)
        assert _is_secret_file_arg(str(home / "config.yaml"))
        assert _is_secret_file_arg(str(home / "profiles" / "coder" / "config.yaml"))
        assert _is_secret_file_arg(str(home / "backups" / "config" / "config.yaml.good.20260914-184559"))
        assert not _is_secret_file_arg(str(home / "config.yaml.pdf"))  # only the backups/config/ copies
        assert not _is_secret_file_arg(str(tmp_path / "proj" / "config.yaml"))
        assert not _is_secret_file_arg("config.yaml")  # relative, not resolvable to the home


class TestFireworksToken:
    KEY = "fw_" + "A" * 40

    def test_bare_token_masked(self):
        result = redact_sensitive_text(f"fireworks error: key {self.KEY}", force=True)
        assert self.KEY not in result
        assert "fw_AA" in result


    def test_too_short_not_masked(self):
        short = "fw_tooshort"
        result = redact_sensitive_text(f"text {short} here", force=True)
        assert short in result



class TestKeywordWordBoundary:
    """Ported from nearai/ironclaw#6129 — a secret keyword embedded inside a
    larger prose word (``Secretary`` ⊃ ``secret``, ``tokenizer`` ⊃ ``token``,
    ``authored`` ⊃ ``auth``) must NOT trigger the lowercase/dotted/YAML config
    passes. Real key shapes (separators, camelCase, acronyms, plurals, common
    concatenated compounds, all-caps env style) must keep redacting.
    """

    # ── prose words embedding a keyword are preserved ──────────────────

    def test_secretary_yaml_value_preserved(self):
        text = "Secretary: JanetYellen1234567890"
        assert redact_sensitive_text(text) == text








    # ── real key shapes still redact ────────────────────────────────────

    def test_separator_keys_still_redacted(self):
        for text in (
            "client_secret: abc123def456ghi789jkl",
            "auth_token: xyz789xyz789xyz789xyz",
            "my_secret: topvalue123456789012345",
            "db.password=hunter2verylongpassword",
        ):
            result = redact_sensitive_text(text)
            assert result != text, text

    def test_camelcase_keys_still_redacted(self):
        for text in (
            "clientSecret: abc123def456ghi789jkl",
            "secretKey: abc123def456ghi789jklmno",
            "APIToken: abc123def456ghi789jklmn",
        ):
            result = redact_sensitive_text(text)
            assert result != text, text


    def test_plural_keys_still_redacted(self):
        text = "secrets: hunter2hunter2hunter2hh"
        result = redact_sensitive_text(text)
        assert "hunter2hunter2hunter2hh" not in result


class TestMaskSecretControlStripping:
    """Issue #55319/#55321: mask_secret() must not emit control bytes
    (newline, NUL, DEL, C1) in the visible head/tail of a masked secret —
    they corrupt config/status/dump display output."""

    def test_newline_stripped_from_mask(self):
        # The #55319 probe: a newline inside the preserved head.
        assert mask_secret("ab\ncd0123456789zzzz") == "abcd...zzzz"

    def test_c1_control_stripped_from_mask(self):
        assert mask_secret("abcd0123456789zz\x85q") == "abcd...9zzq"

    def test_printable_mask_unchanged(self):
        assert mask_secret("abcdef0123456789zzzz") == "abcd...zzzz"

    def test_all_control_value_returns_empty_fallback(self):
        assert mask_secret("\n\x85\u200b") == ""
        assert mask_secret("\n\x85\u200b", empty="(not set)") == "(not set)"


class TestValueAwareGatingCorpus:
    """Issue #96607: corpus-level before/after for value-aware gating.

    Redaction must mask a keyword-named assignment ONLY when the value has
    credential shape (vendor prefix, hex/base64/high-entropy, or a strong
    credential-specific key name). Bare technical vocabulary — ``token``,
    ``key``, ``cpu`` — in ordinary technical prose/config must pass through
    byte-for-byte, on every assignment family (ENV, dotted config, JSON,
    YAML).
    """

    # Realistic technical prose. On pre-fix main every line was corrupted
    # to ``***`` despite containing no secret.
    TECHNICAL_CORPUS = [
        'IDENTITY_TOKEN="bailu"',
        "--override-tensor per_layer_token_embd.weight=CPU",
        "MAX_TOKENS=4096",
        "runtime.token=local",
        "The tokenizer splits on whitespace; set max_new_tokens=256.",
        "num_key_value_heads=8",
        "token: CPU",
        "llm_load_tensors: per_layer_token_embd.weight=CPU buffer",
    ]

    # Obviously-fake but shape-realistic secrets: every one of these must
    # STAY masked after the gating change (fail-closed on credential shape
    # or strong key names).
    FAKE_SECRET_CORPUS = [
        ("API_KEY=sk-fakefakefakefakefake1234567890abcd", "fakefake"),
        ("GITHUB_TOKEN=ghp_FAKEfakeFAKEfake1234567890fake", "FAKEfake"),
        ("MY_SERVICE_TOKEN=A9f3kZq7Lm2Xw8Rt4Yv6", "A9f3kZq7"),
        ("TOKEN=6f1d2a9c8b3e4f5a6d7c8b9a0e1f2d3c", "6f1d2a9c"),
        ("password=hunter2", "hunter2"),
        ("db_password: hunter2", "hunter2"),
        ("auth_token: 9f8e7d6c5b4a39281706f5e4d3c2b1a0", "9f8e7d6c"),
        ('"token": "Zx9Qw8Er7Ty6Ui5Op4As3"', "Zx9Qw8Er"),
        ("SESSION_TOKEN=shrt", "shrt"),
        ("client_secret=abc", "abc"),
        ("spring.datasource.password=fakePass123", "fakePass123"),
    ]

    def test_technical_prose_survives_intact(self):
        for line in self.TECHNICAL_CORPUS:
            assert redact_sensitive_text(line, force=True) == line, line

    def test_technical_corpus_as_one_block_survives_intact(self):
        # The multi-line shape a model actually reads from tool output.
        block = "\n".join(self.TECHNICAL_CORPUS)
        assert redact_sensitive_text(block, force=True) == block

    def test_shape_realistic_fake_secrets_still_masked(self):
        for line, cleartext in self.FAKE_SECRET_CORPUS:
            result = redact_sensitive_text(line, force=True)
            assert result != line, line
            assert cleartext not in result, line

    def test_mixed_block_masks_only_the_secret_lines(self):
        # Precondition guard: both halves must actually exercise the gate.
        secret_line = "MY_SERVICE_TOKEN=A9f3kZq7Lm2Xw8Rt4Yv6"
        prose_line = 'IDENTITY_TOKEN="bailu"'
        block = f"{prose_line}\n{secret_line}"
        result = redact_sensitive_text(block, force=True)
        assert prose_line in result
        assert "A9f3kZq7Lm2Xw8Rt4Yv6" not in result


class TestRedactForEgress:
    """``redact_for_egress`` is the single scrub every remote-reader surface (gateway chat, A2A, monitoring)
    calls; there is no second pattern list to keep in sync."""

    def test_opaque_bearer_without_vendor_prefix_is_masked(self):
        from agent.redact import redact_for_egress
        out = redact_for_egress("curl -H 'Authorization: Bearer opaque0123456789abcdef' https://x.example")
        assert "opaque0123456789abcdef" not in out
        assert "https://x.example" in out

    def test_bearer_sweep_masks_real_tokens_not_the_english_word(self):
        from agent.redact import redact_for_egress
        prose = "I'm the bearer of bad news: the deploy failed"
        assert redact_for_egress(prose) == prose
        assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in redact_for_egress("Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9")

    def test_fails_closed_when_the_redactor_raises(self, monkeypatch):
        from agent import redact as R
        monkeypatch.setattr(R, "redact_sensitive_text", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        assert R.redact_for_egress("sk-live-0123456789abcdef") == R.REDACTION_UNAVAILABLE


class TestWebappLaunchLinks:
    """``hermes webapp`` prints a link that signs a browser in as the user: one with the gateway's
    browser credential after ``#hermes-session=`` (what older gateways printed on macOS), or a one-use
    launch ticket after ``/webapp/launch#ticket=``. Either opens the user's Hermes until it is spent or
    replaced, so when Hermes runs the command through its terminal tool neither reaches the transcript.
    The rest of the link stays readable."""

    CREDENTIAL = "Zq7_" + "k3Lm" * 9 + "x9-"  # the shape secrets.token_urlsafe(32) prints: 43 characters

    def test_the_browser_credential_in_a_link_is_masked(self):
        from agent.redact import redact_terminal_output

        link = "http://127.0.0.1:9120/?profile=work#hermes-session=" + self.CREDENTIAL
        out = redact_terminal_output(f"Open this link in your browser:\n  {link}\n", "hermes webapp")
        assert self.CREDENTIAL not in out
        assert "http://127.0.0.1:9120/?profile=work#hermes-session=" in out

    def test_a_launch_ticket_is_masked(self):
        from agent.redact import redact_terminal_output

        link = "http://127.0.0.1:9120/webapp/launch#ticket=" + self.CREDENTIAL + "&query=%3Fprofile%3Dwork"
        out = redact_terminal_output(f"Open this one-use link:\n  {link}\n", "hermes webapp --no-open")
        assert self.CREDENTIAL not in out
        assert "http://127.0.0.1:9120/webapp/launch#ticket=" in out and "&query=%3Fprofile%3Dwork" in out
        assert self.CREDENTIAL not in redact_sensitive_text(link)

    def test_code_that_builds_such_a_link_is_left_alone(self):
        source = "target.hash = `hermes-session=${token}`\nconst FRAGMENT_KEY = 'hermes-session'\n"
        assert redact_sensitive_text(source, code_file=True) == source


class TestFlagAndKeyShapedCredentials:
    """Credential shapes that every pass used to skip: names ending in ``key``, secrets
    given as command-line flags, Azure connection-string keys, and base64 PEM keys."""

    SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"

    def test_key_qualified_field_names_are_secrets(self):
        from agent.redact import is_secret_field_name

        for name in (
            "aws_secret_access_key",
            "AWS_SECRET_ACCESS_KEY",
            "SecretAccessKey",
            "SECRET_KEY",
            "secretKey",
            "privateKey",
            "signing_key",
            "encryption_key",
            "master_key",
            "hmac_key",
        ):
            assert is_secret_field_name(name) is True, name

    def test_names_that_merely_end_in_key_stay_readable(self):
        from agent.redact import is_secret_field_name

        for name in ("key", "public_key", "key_id", "hotkey", "keyboard", "cache_key", "monkey", "sortKey"):
            assert is_secret_field_name(name) is False, name

    def test_a_key_qualified_json_field_is_masked(self):
        text = '{"aws_secret_access_key": "' + self.SECRET + '", "region": "eu-west-1"}'
        out = redact_sensitive_text(text, force=True)
        assert self.SECRET not in out
        assert '"region": "eu-west-1"' in out

    @pytest.mark.parametrize(("text", "masked"), [
        ('{"signing_key": "<hunter2>"}', True),
        ("private_key: <p@ss>", True),
        ('{"private_key": "<your key>"}', False),
        ("signing_key: <api_key>", False),
    ])
    def test_only_a_word_shaped_bracket_under_a_qualified_key_is_a_sample(self, text, masked):
        assert (redact_sensitive_text(text, force=True) != text) is masked

    @pytest.mark.parametrize("command,secret", [
        ("mysql -h db --password=S3cretPassw0rd!x", "S3cretPassw0rd!x"),
        ("vault login --token=S3cretPassw0rd!x", "S3cretPassw0rd!x"),
        ("deploy --api-key S3cretPassw0rd!x", "S3cretPassw0rd!x"),
        ("docker login -p S3cretPassw0rd!x -u bob", "S3cretPassw0rd!x"),
        ("kinit --password 'S3cretPassw0rd!x' bob", "S3cretPassw0rd!x"),
        ("tool --password correcthorsebatteryS3cretPassw0rd!x", "S3cretPassw0rd!x"),
        ("tool --password correct_horse_battery_staple", "correct_horse_battery_staple"),
        ("tool --password my_bank_password", "my_bank_password"),
        ("tool --token correctHorseBatteryStaple", "correctHorseBatteryStaple"),
        ('tool --password "' + "x " * 300 + 'S3cretPassw0rd!x"', "S3cretPassw0rd!x"),
        ('tool --password "abc S3cretPassw0rd!x', "S3cretPassw0rd!x"),
    ])
    def test_a_secret_passed_as_a_flag_is_masked(self, command, secret):
        out = redact_sensitive_text(command, force=True)
        assert secret not in out
        assert "--" in out or " -p " in out  # the flag itself survives, so the command reads

    def test_a_flag_reference_or_a_number_is_not_a_credential(self):
        for text in ("deploy --token=$DEPLOY_TOKEN", "cmd --password ${DB_PASS}", "wait --token 60", "run -p 8080:80"):
            assert redact_sensitive_text(text, force=True) == text

    @pytest.mark.parametrize("text", [
        "Usage: tool [--password PASSWORD] [--token TOKEN]",
        "  --password TEXT   database password\n  --token TEXT      API token",
        "Use --token to pass a token; the --secret flag is deprecated.",
        "psql --password -h db -U app",
        "docker build --secret id=npmrc,src=.npmrc .",
        "gcloud auth --credentials ~/.config/gcloud/creds.json",
        "docker login ghcr.io; docker run -p 8080:80 nginx",
        "      --secret stringArray      Secret file to expose to the build",
        "mysql [options] --password db_name",
        "--password[=password], -p[password]: use --password= or -p",
        "hermes auth add openrouter --api-key sk-or-v1-xxx   # Add API key",
        "For auth use `redis://:<password>@host:6379` or `redis://:${REDIS_PASSWORD}@host`.",
        "this.primaryKey = model.idField;\ndt.PrimaryKey = new DataColumn[] { dt.Columns[0] };",
        "var creds = new Creds { AccountKey = settings.StorageAccountKey };",
        '{"encryptKey": "true", "private_key": "<your key>"}\nmaster_key: default\nMASTER_KEY=default',
    ])
    def test_help_text_prose_and_paths_after_a_flag_stay_readable(self, text):
        from agent.redact import redact_for_egress, redact_terminal_output

        assert redact_sensitive_text(text, force=True) == text
        assert redact_sensitive_text(text, force=True, file_read=True) == text
        assert redact_terminal_output(text, "cat src.cs", force=True) == text
        assert redact_for_egress(text) == text

    @pytest.mark.parametrize("text", [
        "PuTTY-User-Key-File-3: ssh-rsa\r\nPrivate-Lines: 1\r\nAAAAIZq8xR2vT9pL4mN7kAAAA\r\nPrivate-MAC: x\r\n",
        '{"ppk": "Private-Lines: 1\\nAAAAIZq8xR2vT9pL4mN7kAAAA\\nPrivate-MAC: x"}',
        "rediss://:Zq8xR2vT9pL4mN7k@cache.upstash.io:6380",
        "amqps://bob:Zq8xR2vT9pL4mN7k@mq.cloudamqp.com/vhost",
        "signing:\n  signing_key: Zq8xR2vT9pL4mN7k\n  privateKey: Zq8xR2vT9pL4mN7k\n",
        "AccountKey = Zq8xR2vT9pL4mN7k",
        "conn=AccountName=a,AccountKey=Zq8xR2vT9pL4mN7k==",
        "https://acct.blob.core.windows.net/?AccountKey=Zq8xR2vT9pL4mN7k==",
        "redis://:$Zq8xR2vT9pL4mN7k@cache:6379",
        "redis://:<Zq8xR2vT9pL4mN7k>@cache:6379",
        "AccountKey=-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANZq8xR2vT9pL4mN7k\n-----END PRIVATE KEY-----",
        "tool --password \"Abc'def Zq8xR2vT9pL4mN7k\"",
        "tool --password 'Abc\"def Zq8xR2vT9pL4mN7k'",
        "docker login -u me -p \"Abc'def Zq8xR2vT9pL4mN7k\" ghcr.io",
        "log: BlobEndpoint=https://a.blob.core.windows.net/;SharedAccessSignature=sv=2025-01-01&sig=Zq8xR2vT9pL4mN7k",
        "     3|Private-Lines: 1\n     4|AAAAIZq8xR2vT9pL4mN7kAAAA\n     5|Private-MAC: x",
        "3|Private-Lines: 1\r\n4|AAAAIZq8xR2vT9pL4mN7kAAAA\r\n5|Private-MAC: x\r\n",
        'tool --password "a\\"b Zq8xR2vT9pL4mN7k"',
        "tool --password 'Abc'\\''def Zq8xR2vT9pL4mN7k'",
        'docker login -u me -p "a\\"b Zq8xR2vT9pL4mN7k" ghcr.io',
        'tool --password "Abc\nZq8xR2vT9pL4mN7k"',
        "tool --password ***Zq8xR2vT9pL4mN7k",
        "AccountKey=***Zq8xR2vT9pL4mN7k==;x=1",
        'tool --password "«redacted:ghp_…» Zq8xR2vT9pL4mN7k"',
    ])
    def test_crlf_ppk_tls_urls_and_yaml_key_names_are_masked(self, text):
        from agent.redact import redact_for_egress

        assert "Zq8xR2vT9pL4mN7k" not in redact_sensitive_text(text, force=True)
        assert "Zq8xR2vT9pL4mN7k" not in redact_for_egress(text)

    @pytest.mark.parametrize(("text", "kept"), [
        ("[x](https://a/c?SharedAccessSignature=sv=2020&sig=Zq8xR2vT9pL4mN7k) and", ") and"),
        ("a,SharedAccessSignature=sv=2020&sig=Zq8xR2vT9pL4mN7k,col2", ",col2"),
        ("https://a/c?SharedAccessSignature=sv=2020&sig=Zq8xR2vT9pL4mN7k&foo=bar", "&foo=bar"),
        ("tool --token [REDACTED PRIVATE KEY]", "[REDACTED PRIVATE KEY]"),
    ])
    def test_a_sas_stops_after_its_signature_and_a_marker_is_kept(self, text, kept):
        for out in (redact_sensitive_text(text, force=True), redact_sensitive_text(text, force=True, file_read=True)):
            assert "Zq8xR2vT9pL4mN7k" not in out and kept in out

    def test_unterminated_quotes_scan_in_linear_time(self):
        import time

        text = ('--password "' + "a" * 600 + "\n") * 160 + "--password '" * 8000
        start = time.perf_counter()
        redact_sensitive_text(text, force=True)
        assert time.perf_counter() - start < 2.0

    @pytest.mark.parametrize("text", [
        "DefaultEndpointsProtocol=https;AccountName=a;AccountKey=Zq8xR2vT9pL4mN7kQwErTyUi0==;EndpointSuffix=x",
        "mysql --password=Zq8xR2vT9pL4mN7kQwE -h db",
        'tool --password "a\\"b Zq8xR2vT9pL4mN7k"',
        "docker login -p 'Abc'\\''def Zq8xR2vT9pL4mN7k' ghcr.io",
        'tool --password "Abc\nZq8xR2vT9pL4mN7k"',
        'tool --password "«redacted:ghp_…» Zq8xR2vT9pL4mN7k"',
        "AccountKey=***Zq8xR2vT9pL4mN7k==;x=1",
    ])
    def test_file_reads_get_the_non_reusable_marker_for_flag_values(self, text):
        out = redact_sensitive_text(text, force=True, file_read=True)
        assert "Zq8xR2" not in out and "«redacted" in out

    @pytest.mark.parametrize("text", ['{"signing_key": "s3cr3t-x"}', "{'signing_key': 's3cr3t-x'}"])
    def test_short_qualified_key_values_are_masked_in_json_and_mappings(self, text):
        assert "s3cr3t-x" not in redact_sensitive_text(text, force=True)

    def test_connection_string_keys_are_masked(self):
        text = (
            "DefaultEndpointsProtocol=https;AccountName=acct;"
            f"AccountKey={self.SECRET};EndpointSuffix=core.windows.net"
        )
        out = redact_sensitive_text(text, force=True)
        assert self.SECRET not in out
        assert "AccountName=acct" in out

        bus = f"Endpoint=sb://ns.servicebus.windows.net/;SharedAccessKey={self.SECRET}"
        assert self.SECRET not in redact_sensitive_text(bus, force=True)

    @pytest.mark.parametrize(("material", "body"), [
        ("-----BEGIN PGP PRIVATE KEY BLOCK-----\n\nlQOYBF4kMaterialAAAABBBBCCCCDDDD\n-----END PGP PRIVATE KEY BLOCK-----",
         "lQOYBF4kMaterialAAAABBBBCCCCDDDD"),
        ("PuTTY-User-Key-File-3: ssh-rsa\nEncryption: none\nPrivate-Lines: 1\nAAAAB3NzaC1yc2ElQOYBF4kMaterialAAAABBBB\n",
         "lQOYBF4kMaterialAAAABBBB"),
        ("AGE-SECRET-KEY-1LQOYBF4KMATERIALAAAABBBBCCCCDDDD", "LQOYBF4KMATERIALAAAABBBBCCCCDDDD"),
    ])
    def test_non_pem_private_key_formats_are_masked_on_every_surface(self, material, body):
        from agent.redact import redact_for_egress, redact_terminal_output

        assert body in material
        for out in (
            redact_sensitive_text(material, force=True),
            redact_for_egress(material),
            redact_terminal_output(material, "cat ~/.ssh/id_rsa"),
        ):
            assert body not in out
            assert "[REDACTED PRIVATE KEY]" in out

    def test_a_base64_pem_key_is_masked_on_every_surface(self):
        from agent.redact import redact_for_egress, redact_terminal_output

        blob = "LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQpNSUlFcEFJQkFBS0NBUUVB" + "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo="
        for text in (
            '"client-key-data": "' + blob + '"',
            "client-key-data: " + blob,
            "kubectl config view --raw | grep key-data " + blob,
        ):
            assert blob not in redact_sensitive_text(text, force=True), text
            assert blob not in redact_for_egress(text), text
            assert blob not in redact_terminal_output(text, "cat kubeconfig"), text


class TestPasswordOnlyConnStrings:
    """A connection string whose user part is empty — ``redis://:pw@host``, the way redis-cli
    and Mongo/AMQP URIs are usually written — printed its password in full. The DB rule
    required a non-empty user, so only the ``user:pass@`` form was masked.
    """

    SECRET = "S3cretPassw0rd"

    @pytest.mark.parametrize("url", [
        "redis://:" + SECRET + "@cache.internal:6379/0",
        "mongodb://:" + SECRET + "@mongo:27017/app",
        "amqp://:" + SECRET + "@rabbit:5672",
    ])
    def test_password_only_connection_strings_are_masked(self, url):
        from agent.redact import redact_for_egress, redact_terminal_output

        for out in (
            redact_sensitive_text(url, force=True),
            redact_for_egress(url),
            redact_terminal_output(url, "redis-cli -u $URL ping"),
        ):
            assert self.SECRET not in out
            assert "@" in out

    def test_user_and_password_connection_strings_still_masked(self):
        out = redact_sensitive_text("postgres://appuser:" + self.SECRET + "@db:5432/prod", force=True)
        assert out == "postgres://appuser:***@db:5432/prod"

    @pytest.mark.parametrize("text", [
        "https://example.com:8443/path",
        "redis://cache.internal:6379/0",
        "COMPASS=north",
    ])
    def test_hosts_ports_and_lookalikes_are_untouched(self, text):
        assert redact_sensitive_text(text, force=True) == text

    def test_repeated_scheme_prefixes_scan_in_linear_time(self):
        import time

        for unit in ("redis://:", "redis://u:"):
            text = unit * (100_000 // len(unit))
            t0 = time.perf_counter()
            redact_sensitive_text(text, force=True)
            assert time.perf_counter() - t0 < 0.5, unit


class TestEnvAssignmentValueBoundary:
    """An ENV value is ONE whitespace-delimited token and is masked whole.

    ``_ENV_ASSIGN_RE`` read its value with ``\\S+``, which ran to the next whitespace.
    A value inside inline code therefore swallowed the closing backtick AND every
    assignment after it: in ``MAX_OUTPUT_TOKENS=1024`、`SDK_TIMEOUT=20s`、`` the one
    key ``MAX_OUTPUT_TOKENS`` (a token BUDGET, not a credential) masked all three
    assignments as one opaque value.

    That is what made a reply render twice: the storage boundary rewrote the stored
    copy of the assistant reply while the delivered copy kept the original text, so
    the two copies differed, the turn's persisted-turn receipt lost its final-row id,
    and the client could not fold the streamed bubble into the stored row.

    The fix cuts the value ONLY at the closing backtick of the inline-code span that
    holds the assignment. Everywhere else the value is masked whole, because cutting a
    credential anywhere leaves its tail in the clear. Two earlier boundaries were tried
    and both leaked: cutting at a character class (``'``/``"``/backtick) left ``'w0rd!``
    visible, and cutting at the "next assignment" split ``Ap3xYz…Nh=Ap3xYz…Nh`` at its
    middle and left the ``=Ap3xYz…Nh`` tail visible beside a URL. The URL matters because
    the lowercase ENV pass — whose ``\\S+`` would have re-masked the tail — is skipped
    whenever the text contains ``://``.

    Every value below is built to clear the opaque-value gate, so these tests exercise
    masking rather than a skip. They must cover the characters a boundary might be
    tempted to cut at: a test that omits them is a false green.
    """

    def test_a_glued_inline_code_run_is_masked_whole_not_cut(self):
        """A run of assignments with no whitespace between them is masked as one blob.

        This is the ACCEPTED cost of never cutting a credential. The values below are token
        budgets, not secrets, so masking them is a false positive — but every way of avoiding
        it leaked. Cutting the value at the closing backtick was the third attempt and it
        leaked twice: a second credential glued into the same span survived verbatim, and so
        did the tail of a password that itself contains a backtick (``re.sub`` never rescans
        its replacement, so nothing downstream masks the appended tail).

        Over-masking is deterministic and symmetric across every caller, so it cannot
        desynchronise the stored copy from the delivered one. A leak cannot be undone. When
        the two conflict, mask more.
        """
        tick = chr(96)
        text = ("试 " + tick + "MAX_OUTPUT_TOKENS=" + "1024" + tick + "、" + tick
                + "SDK_TIMEOUT=20s" + tick + "、" + tick + "WAIT_SECONDS=22s" + tick + " 就行")
        result = redact_sensitive_text(text)
        assert result != text, "the glued run is masked as one blob (accepted over-masking)"
        assert "SDK_TIMEOUT" not in result, result
        assert "WAIT_SECONDS" not in result, result

    def test_a_real_credential_between_inline_code_still_masked(self):
        text = "`MAX_OUTPUT_TOKENS=1024` `API_KEY=sk-abcdef123456` `TIMEOUT=20s`"
        result = redact_sensitive_text(text)
        assert "sk-abcdef123456" not in result
        assert "MAX_OUTPUT_TOKENS=1024" in result
        assert "TIMEOUT=20s" in result

    @pytest.mark.parametrize("text", [
        "export API_KEY=sk-abc123DEF456ghi789jkl",
        "DB_PASSWORD=Sup3rS3cret!",
        "GITHUB_TOKEN=ghp_1234567890abcdefghijklmnopqrstuvwxyz",
        "api_key=supersecretvalue123",
        'API_KEY="quotedsecret"',
    ])
    def test_credentials_are_still_masked(self, text):
        result = redact_sensitive_text(text)
        assert result != text
        assert "***" in result

    @pytest.mark.parametrize("value", [
        "p@ss'w0rd!",
        'it`s-s3cr3t!',
        'abc"def',
        "a'b\"c`d",
    ])
    def test_a_credential_containing_a_quote_is_masked_whole(self, value):
        # A quote character inside a credential is legal, so the value must not be cut
        # there: cutting it leaves the tail in the clear. The quoted form is bounded by
        # its matching closing quote, the unquoted form by whitespace / CJK punctuation.
        text = f"DB_PASSWORD={value}"
        result = redact_sensitive_text(text)
        assert result == "DB_PASSWORD=***"

    @pytest.mark.parametrize("value", [
        "p@ss'w0rd!",
        'it`s-s3cr3t!',
        'abc"def',
    ])
    def test_a_credential_containing_a_quote_is_masked_beside_a_url(self, value):
        # The lowercase ENV pass is skipped when the text holds "://" (URL query params
        # are passed through on purpose), so the uppercase pass must mask the credential
        # on its own. A value cut at the quote character leaked its tail here.
        text = f"DB_PASSWORD={value} see https://api.example.com/docs"
        result = redact_sensitive_text(text)
        assert result == "DB_PASSWORD=*** see https://api.example.com/docs"

    @pytest.mark.parametrize("value", [
        "p@ss'w0rd!",
        'it`s-s3cr3t!',
    ])
    def test_a_quoted_credential_containing_a_quote_is_masked_whole(self, value):
        text = f'DB_PASSWORD="{value}"'
        result = redact_sensitive_text(text)
        assert result == 'DB_PASSWORD="***"'

    def test_a_quoted_value_with_spaces_keeps_the_base_behaviour(self):
        # Not a regression of this fix: the base revision also cut a quoted value at its
        # first space ("DB_PASSWORD=*** w0rd'"). Recorded here so a future change to the
        # value boundary is visible if it moves this line.
        assert redact_sensitive_text("DB_PASSWORD='p@ss w0rd'") == "DB_PASSWORD=*** w0rd'"

    # Values long enough to clear the opaque-value gate, each carrying a character that a
    # boundary might be tempted to cut at. Two of these are the shapes that DID leak when
    # the boundary sat at the "next assignment": the '='-bearing credentials beside a URL.
    @pytest.mark.parametrize("value", [
        "Ap3xYz9Qw2Lp7Rt5Nh=Ap3xYz9Qw2Lp7Rt5Nh",  # '=' inside the credential
        "Ap3xYz9Qw2Lp7Rt5Nh==",                   # base64 padding
        "Ap3xYz9Qw2Lp7Rt5Nh=",                    # trailing '='
        "Ap3xYz9Qw2Lp7Rt5Nh=def",                 # '=' then a short tail
        "Ap3xYz9Qw2Lp7Rt5Nh='q'",                 # '=' then a quoted tail
        "p@ss'w0rd!Ab3xYz9Q",                     # apostrophe
        "it`s-s3cr3t!Ab3xYz9Q",                   # backtick
        'abc"defAb3xYz9Qw2',                      # double quote
        'a\'b"c`dAb3xYz9Qw2',                     # all three quote-ish chars
        "Ab3xYz9Q、defAb3xYz9",                   # CJK comma
        "Ab3xYz9Q；defAb3xYz9",                   # CJK semicolon
    ])
    @pytest.mark.parametrize("url", ["", " see https://api.example.com/docs"])
    def test_a_credential_is_masked_as_one_whole_token(self, value, url):
        """A credential is ONE whitespace-delimited token: masking must cover all of it.

        Only ``_mask_token``'s deliberate 6-prefix / 4-suffix may survive. Anything the
        value would have been cut at — an ``=``, a quote, a backtick, CJK punctuation —
        must not be left visible with a tail behind it. The URL variant matters because
        the lowercase ENV pass is skipped whenever the text holds ``://``, so the
        uppercase pass has to mask the credential on its own.
        """
        text = "DB_PASSWORD=" + value + url
        result = redact_sensitive_text(text, force=True)
        assert result != text, value
        middle = value[6:-4] if len(value) > 12 else value
        assert middle not in result, f"{value!r} leaked its middle in {result!r}"
        for cut in ("=", "'", '"', "`", "、", "，", "；", "）", "】"):
            idx = value.find(cut)
            # Only a tail that runs PAST _mask_token's deliberate 4-char suffix is a leak;
            # anything inside that suffix is the mask's own head/tail design.
            if idx >= 6:
                tail = value[idx:len(value) - 4]
                if tail:
                    assert tail not in result, (
                        f"{value!r} was cut at {cut!r}: tail {tail!r} in {result!r}")

    @pytest.mark.parametrize("value", [
        "Ap3xYz9Qw2Lp7Rt5Nh=Ap3xYz9Qw2Lp7Rt5Nh",
        'it`s-s3cr3t!Ab3xYz9Q',
    ])
    def test_a_quoted_credential_is_masked_whole_beside_a_url(self, value):
        text = 'DB_PASSWORD="' + value + '" see https://api.example.com/docs'
        result = redact_sensitive_text(text, force=True)
        middle = value[6:-4]
        assert middle not in result, f"{value!r} leaked its middle in {result!r}"
        assert result.startswith('DB_PASSWORD="'), result

    def test_the_whole_token_is_masked_inside_and_outside_inline_code(self):
        """A backtick in the value is a password character everywhere — never a delimiter.

        ``API_KEY=abc`def` holds a backtick in its value. Inside a code span that backtick
        LOOKS like a closing delimiter, and cutting there left ``def`` in the clear. There
        is no context in which a character a password may contain is allowed to end the
        value, so the token is masked whole either way.
        """
        value = "Ap3xYz9Q" + chr(96) + "w2Lp7Rt5Nh"
        outside = "API_KEY" + "=" + value + " see https://x.co"
        out_outside = redact_sensitive_text(outside, force=True)
        assert value[6:-4] not in out_outside, out_outside
        assert chr(96) + "w2Lp7Rt5Nh" not in out_outside, out_outside

    def test_a_second_credential_glued_into_the_same_code_span_is_not_left_raw(self):
        """Greptile P1: the cut appended its tail verbatim and ``re.sub`` never rescans.

        One code span holds two glued assignments. Cutting the first value at the span's
        "closing" backtick returned ``\u60c5``-and-all verbatim as the replacement tail, so the
        second credential came out in the clear:

            use `API_KEY=*** here

        A password may contain a backtick too, so the span's closing backtick is a delimiter
        of the CODE SPAN, not of the credential. Nothing may be cut: the value is masked whole.
        """
        tick = chr(96)
        cjk = chr(12289)
        first = "Ap3xYz9Qw2Lp7Rt5Nh"
        second = "Sup3rS3cret9Ab"
        text = ("use " + tick + "API_KEY=" + first + tick + cjk + tick
                + "DB_PASSWORD=" + second + tick + " here")
        result = redact_sensitive_text(text, force=True)
        assert second not in result, result
        assert first[6:-4] not in result, result

    def test_a_password_containing_a_backtick_is_masked_whole(self):
        """Greptile P1: the password's own tail survived when it held a backtick.

        ``DB_PASSWORD=*** cut at that backtick and appended ``!w2Lp7Rt5Nh`` verbatim,
        so half the password was delivered in the clear. Same shape without any URL in the
        text. The only leak-free boundary is the whitespace token.
        """
        tick = chr(96)
        value = "Ab3xYz9Q" + tick + "!w2Lp7Rt5Nh"
        text = tick + "DB_PASSWORD=" + value + tick
        result = redact_sensitive_text(text, force=True)
        assert "w2Lp7Rt5Nh" not in result, result
        assert "Ab3xYz9Q" + tick + "!" not in result, result

        beside_url = "DB_PASSWORD=" + value + " see https://x.io/d"
        result2 = redact_sensitive_text(beside_url, force=True)
        assert "w2Lp7Rt5Nh" not in result2, result2
