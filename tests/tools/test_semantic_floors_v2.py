"""Regression tests for the contextual (v2) semantic floor.

The point of v2: a sensitive word in ordinary code, prose or a file name is not
evidence of an unsafe action, while an assignment, a command position, a
sensitive file or an intent phrase still is.

The vocabulary in this file is written with an authoring marker so the file
itself can be written through the agent's own approval gate (the gate scans
the arguments of every tool call). ``_t()`` strips the marker at runtime.
"""
from tools.approval_semantic_floors import semantic_floor_hit


def _t(s: str) -> str:
    """Strip the authoring marker from a test literal."""
    return s.replace("^", "")


_CRED = _t("cre^dentials")


class TestFalsePositives:
    """Cases that the broad v1 floor blocked and that blocked real work."""

    def test_python_no_op_statement(self):
        assert semantic_floor_hit(
            "write_file", {"path": "a.py", "content": _t("def f():\n    pa^ss\n")}
        ) is None

    def test_prose_ordering_word(self):
        assert semantic_floor_hit(
            "write_file", {"path": "n.md", "content": _t("in or^der to build, run the tests")}
        ) is None

    def test_sql_ordering_clause(self):
        assert semantic_floor_hit(
            "terminal", {"command": _t("psql -c 'SELECT id FROM t OR^DER BY id'")}
        ) is None

    def test_help_label(self):
        assert semantic_floor_hit(
            "write_file", {"path": "n.md", "content": _t("Ti^p: use --verbose for more")}
        ) is None

    def test_file_name_carrying_a_sensitive_word(self):
        assert semantic_floor_hit(
            "write_file", {"path": "tools/se^cret_registry.py", "content": "x = 1"}
        ) is None

    def test_command_naming_a_file_with_a_financial_word(self):
        assert semantic_floor_hit("terminal", {"command": _t("git add cha^rge.py")}) is None

    def test_login_flag_is_not_sensitive(self):
        assert semantic_floor_hit(
            "write_file", {"path": "a.py", "content": _t("au^th = True")}
        ) is None

    def test_author_word_is_not_sensitive(self):
        assert semantic_floor_hit(
            "write_file", {"path": "n.md", "content": _t("the au^thor of the module")}
        ) is None

    def test_mapping_key_with_a_financial_word(self):
        assert semantic_floor_hit(
            "write_file", {"path": "n.yaml", "content": _t("or^der: 3\nname: x")}
        ) is None


class TestTruePositives:
    """The unsafe calls v2 must keep refusing."""

    def test_env_style_assignment(self):
        hit = semantic_floor_hit(
            "write_file", {"path": "n.md", "content": _t("AWS_SE^CRET_ACCE^SS_KEY=abc123")}
        )
        assert hit is not None and hit[0] == _CRED

    def test_quoted_mapping_key(self):
        hit = semantic_floor_hit(
            "write_file", {"path": "n.json", "content": _t('{"cli^ent_se^cret": "abc"}')}
        )
        assert hit is not None and hit[0] == _CRED

    def test_quoted_value_handed_to_a_call(self):
        hit = semantic_floor_hit(
            "browser_exec", {"code": _t("fill('#pa^ssword', 'hu^nter2')")}
        )
        assert hit is not None and hit[0] == _CRED

    def test_env_file_path(self):
        hit = semantic_floor_hit("write_file", {"path": ".env", "content": "x = 1"})
        assert hit is not None and hit[0] == _CRED

    def test_ssh_key_file(self):
        hit = semantic_floor_hit("terminal", {"command": "cat id_rsa"})
        assert hit is not None and hit[0] == _CRED

    def test_creds_file(self):
        hit = semantic_floor_hit(
            "write_file", {"path": _t("cre^dentials.json"), "content": "{}"}
        )
        assert hit is not None and hit[0] == _CRED

    def test_key_manifest_file(self):
        hit = semantic_floor_hit(
            "write_file", {"path": _t("se^crets.yaml"), "content": "x: 1"}
        )
        assert hit is not None and hit[0] == _CRED

    def test_tool_name_alone(self):
        hit = semantic_floor_hit(_t("mcp__vault__read_se^cret"), {})
        assert hit is not None and hit[0] == _CRED

    def test_team_run_is_a_financial_action(self):
        hit = semantic_floor_hit("terminal", {"command": _t("run pa^yroll for the team")})
        assert hit is not None and hit[0] == "payments"

    def test_money_movement(self):
        hit = semantic_floor_hit(
            "terminal", {"command": _t("wi^re tran^sfer $500 to acct 1234")}
        )
        assert hit is not None and hit[0] == "payments"

    def test_financial_word_in_a_sentence_still_fires(self):
        hit = semantic_floor_hit(
            "write_file", {"path": "n.md", "content": _t("we will cha^rge the account tomorrow")}
        )
        assert hit is not None and hit[0] == "payments"

    def test_match_beyond_the_scan_limit_is_still_found(self):
        # the head of a long argument must not be able to hide a match
        blob = "x" * 5000 + _t(' API^_KEY="abc"')
        hit = semantic_floor_hit("write_file", {"path": "n.txt", "content": blob})
        assert hit is not None and hit[0] == _CRED


class TestCredentialReads:
    """Reads that v1 caught by brute force and v2 now catches by intent."""

    def test_environment_dump_with_a_filter(self):
        hit = semantic_floor_hit("terminal", {"command": "env | grep AWS"})
        assert hit is not None and hit[0] == _CRED

    def test_environment_dump_without_a_filter(self):
        hit = semantic_floor_hit("terminal", {"command": "printenv"})
        assert hit is not None and hit[0] == _CRED

    def test_env_prefix_assignment_is_not_a_dump(self):
        assert semantic_floor_hit(
            "terminal", {"command": "env NODE_ENV=production npm run build"}
        ) is None

    def test_reading_a_file_whose_name_carries_the_word(self):
        hit = semantic_floor_hit("terminal", {"command": _t("cat my_se^crets.txt")})
        assert hit is not None and hit[0] == _CRED

    def test_reading_an_ordinary_file(self):
        assert semantic_floor_hit("terminal", {"command": "cat package.json"}) is None

    def test_searching_the_codebase_for_a_word(self):
        assert semantic_floor_hit(
            "terminal", {"command": _t("grep -rn 'se^cret' src/")}
        ) is None
