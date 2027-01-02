"""Remote repository writes with nobody present to approve them (#60056).

A Kanban card's completion wakes its subscriber's chat session. Nobody typed that turn (nor a
background process's or delegation's result turn), so it resolves from ``approvals.unattended_mode``
like a webhook turn, and in every context Hermes started itself (cron, unattended platforms, these
turns) in deny mode a merge, release, GitHub API write or default-branch push is refused. A turn a
person asked for (attended, or their own ``hermes chat -q``) runs the same commands as before.
"""
import pytest

from approval import context as approval_context
from approval.gate import check_all_command_guards, check_execute_code_guard
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.config import Platform
from gateway.session_context import clear_session_vars, set_session_vars

REMOTE_WRITES = [
    "gh pr merge 60 --squash --delete-branch", "gh -R o/r pr merge 5", "timeout 30 gh pr merge 1",
    "sh -c 'cd repo && gh pr merge 1'", "gh release create v1.0", "gh release delete v1 -y",
    "gh release edit v1 --draft=false", "gh -R o/r release edit v1 --tag v2",
    "gh release new v1.0", "gh -R o/r release new v1.0",  # gh's alias of `release create`
    # Destructive and administrative subcommands (#170608); `remove` is gh's alias of `delete`.
    "gh repo delete o/r --yes", "gh repo edit o/r --visibility public", "gh repo archive o/r -y",
    "gh repo rename new-name", "gh -R o/r repo edit --enable-wiki=false",
    "gh secret set TOKEN --body x", "gh secret delete TOKEN", "gh secret remove TOKEN",
    "gh secret --env prod set TOKEN", "gh variable set NAME --body x", "gh variable delete NAME",
    "gh variable remove NAME", "gh issue delete 5 --yes", "gh issue transfer 5 o/other",
    "gh workflow run ci.yml", "gh workflow -R o/r run ci.yml --ref main", "gh run rerun 123 --failed",
    "gh run cancel 123", "cd repo && gh repo delete o/r --yes", "timeout 30 gh workflow run ci.yml",
    "gh workflow -R run-llama/llama_index run ci.yml", "gh release -R new-org/x new v1",
    "gh release delete-asset v1 app.zip -y", "gh release -R o/r delete-asset v1 a",
    "gh -R o/r release delete-asset v1 app.zip -y", "gh repo unarchive o/r --yes", "gh -R o/r repo unarchive -y",
    "gh run delete 123",
    # A quoted option value before the verb is one word, spaces included.
    "gh secret --env \"production us\" set TOKEN --body x", "gh secret --env 'production us' set TOKEN --body x",
    "gh secret --env=\"production us east\" set TOKEN --body x", "gh secret --env production\\ us set TOKEN --body x",
    "gh secret --env \"a & b\" delete TOKEN", "bash -c 'gh secret --env \"production us\" set TOKEN'",
    "bash -c \"gh secret --env \\\"production us\\\" set TOKEN\"", "bash -c \"gh pr -R \\\"o/r\\\" merge 1\"",
    # The text the rules read has its escapes removed; what looks like a quote then does not hide the verb.
    "gh pr -t a\\\\ merge 5", "gh pr -t \"a\\\\\" merge 5 -b \"x\"", "cd x && gh pr -t it\\'s merge 5 -b 'x y'",
    "cd x && gh pr -t 5\\\" merge 5 -b \"x y\"", "(gh pr -b it\\'s merge 5 -t 'a b')",
    "cd x && gh pr -t it\\'s -b \"a b\" merge 5",
    # A quoted value before the `graphql` endpoint does not hide a mutation.
    "gh api -f query='mutation { a }' graphql", "gh api --jq '.data | keys' graphql -f query='mutation { a }'",
    "gh api -H \"Accept: application/json; charset=utf-8\" graphql -f query='mutation { a }'",
    "gh api -X POST repos/o/r/merges", "gh api --method=DELETE repos/o/r/git/refs/heads/x",
    "gh api repos/o/r/issues -f title=x",
    "gh api graphql -f query='mutation { resolveReviewThread(input:{threadId:\"x\"}) { thread { id } } }'",
    # GraphQL queries loaded from a file or stdin cannot be inspected for mutations (#173837).
    "gh api graphql --input reply.json",
    "gh api graphql --input=reply.json",
    "gh api graphql --input - < reply.json",
    "gh api --input reply.json graphql",
    "gh api 'graphql' --input reply.json",
    "gh api graphql -F query=@reply.graphql",
    "gh api graphql -F query=@-",
    "gh api graphql -Fquery=@reply.graphql",
    "gh api graphql -F 'query=@reply.graphql'",
    "gh api graphql --field query=@reply.graphql",
    "gh api graphql --field=query=@reply.graphql",
    "gh api -F query=@reply.graphql graphql",
    "gh api graphql -F=query=@reply.graphql",
    "gh api graphql -iF query=@reply.graphql",
    # The shell reads the file, so `-f` hides the query as well as `-F` does.
    "gh api graphql -f query=\"$(cat reply.graphql)\"",
    "gh api graphql -F query=\"$(<reply.graphql)\"",
    "gh api graphql -f query=\"`cat reply.graphql`\"",
    "gh api graphql -f query=$(cat reply.graphql)",
    "gh api graphql -f \"query=$(cat reply.graphql)\"",
    "gh api graphql -fquery=\"$( /bin/cat reply.graphql )\"",
    "gh api graphql -f=query=\"$(cat - < reply.graphql)\"",
    "gh api graphql -if query=\"$(cat reply.graphql)\"",
    "gh api graphql --field query=\"$(cat reply.graphql)\"",
    "gh api graphql --raw-field=query=\"$(cat reply.graphql)\"",
    "cd r && gh api graphql -f query=`cat reply.graphql`",
    "gh api graphql -f query=\"$(cat <<'EOF'\nmutation($id: ID!) { a(id: $id) { b } }\nEOF\n)\"",
    # The same here-document behind a wrapper, an assignment or a carried command string.
    *(f"{prefix} gh api graphql -f query=\"$(cat <<'EOF'\nmutation {{ a {{ b }} }}\nEOF\n)\""
      for prefix in ("timeout 30", "GH_TOKEN=x", "nice", "command", "cd r && timeout 30")),
    *(f"{carrier} \"{prefix}gh api graphql -f query=\\\"\\$(cat <<'EOF'\nmutation {{ a {{ b }} }}\nEOF\n)\\\"\""
      for carrier, prefix in (("su bob -c", ""), ("runuser -u bob -c", ""), ("bash -lc", "timeout 5 "))),
    "timeout 30 gh api graphql -fquery=\"$(cat <<'EOF'\nmutation { a { b } }\nEOF\n)\"",
    "timeout 30 gh api graphql -f query=\"$(\n  cat <<'EOF'\nmutation { a { b } }\nEOF\n)\"",
    # `-i` (print the headers) and a field flag in one word.
    "gh api repos/o/r/issues -iF title=x", "gh api repos/o/r/issues -if title=x",
    "gh api /graphql -iF query=@reply.graphql", "gh api -H 'GraphQL-Features: x' graphql -iF query=@reply.graphql",
    "git push origin main", "git push -u origin HEAD:main", "git push origin :master", "git push origin --delete main",
    "git -C /repo push origin refs/heads/main", "git push --all origin", "git push --mirror",
    # Text that only looks like an exception: a field value, a comment, a push option's value.
    "gh api repos/o/r/issues -f title=graphql", "git push origin main # --dry-run", "git push -o -n origin main",
    "git push origin main -o 'ci --dry-run'", "gh api repos/o/r/issues -f title=x # -X GET",
    "git push origin HEAD:main>/dev/null", "git push origin main 2>&1", "git push --repo=origin main",
    "git push -o ci.skip origin main", "git push origin 2>/dev/null main", "git push 2>&1 origin main",
    "git push origin>/dev/null main",
]
NOT_REMOTE_WRITES = [
    "gh pr view 60", "gh pr list --search merge", "gh release list", "gh release view v1", "gh api repos/o/r/pulls",
    "gh api -X GET repos/o/r/issues -f state=open", "gh api graphql -f query='query { viewer { login } }'",
    # Reads of the same groups, and the collaboration work unattended jobs do, are not refused (#170608).
    "gh repo view o/r", "gh repo list", "gh repo clone o/r", "gh repo create o/new --private",
    "gh secret list", "gh variable list", "gh variable get NAME", "gh issue view 5", "gh issue list --search delete",
    "gh issue create --title t --body b", "gh issue comment 5 --body 'gh issue delete 5'", "gh issue close 5",
    "gh issue edit 5 --add-label bug", "gh pr create --fill", "gh pr comment 5 --body ok",
    "gh pr review 5 --approve", "gh pr edit 5 --title t", "gh pr close 5", "gh label create bug",
    "gh workflow list", "gh workflow view ci.yml", "gh run list --workflow ci.yml", "gh run view 123 --log",
    "gh run watch 123", "gh run download 123", "gh search repos delete", "echo 'gh repo delete o/r'",
    # `-R`'s value before the verb is a repository, also when its owner's name starts like a refused verb.
    "gh workflow -R run-llama/llama_index list", "gh release -R new-org/x view v1", "gh secret -R set-org/x list",
    "gh run -R cancel-org/x list", "gh issue -R delete/x list", "gh repo -R rename-me/x view",
    "gh release -R delete-asset/x view v1", "gh release -R delete-org/x view v1", "gh repo sync owner/fork",
    "echo 'gh pr merge 5'", "git push origin feature-x", "git push -u origin fix/main-menu", "git push origin main-fix",
    "git push --dry-run origin main", "git pull origin main", "git checkout main", "grep -r 'git push origin main' docs",
    # A quoted GraphQL endpoint is still a read; a remote or option value named main is not a branch.
    "gh api 'graphql' -f query='query { viewer { login } }'",
    "gh api graphql -F pr=42 -f query='query($pr: Int!) { viewer { login } }'",
    "gh api graphql -f query='query { viewer { login } }' -F body=@notes.md",
    "gh api graphql -f query=@reply.graphql",  # `-f` sends the text `@reply.graphql`, it reads no file
    # A substitution in single quotes is text; a here-document or printf shows the query; other fields are no query.
    "gh api graphql -f query='$(cat reply.graphql)'", "gh api graphql -f 'query=$(cat reply.graphql)'",
    "gh api graphql -f query=\"$(cat <<'EOF'\nquery { viewer { login } }\nEOF\n)\"",
    "gh api graphql -f query=\"$(cat - <<'EOF'\nquery { viewer { login } }\nEOF\n)\"",
    "gh api graphql -f query=\"$(cat -- <<'EOF'\nquery { viewer { login } }\nEOF\n)\"",
    "timeout 30 gh api graphql -f query=\"$(cat <<'EOF'\nquery { viewer { login } }\nEOF\n)\"",
    "bash -lc \"timeout 5 gh api graphql -f query=\\\"\\$(cat <<'EOF'\nquery { viewer { login } }\nEOF\n)\\\"\"",
    # The word in a here-document that is not the query: a comment or a note after an inline read.
    "timeout 30 gh api graphql -f query='query { a }' && gh pr comment 5 --body \"$(cat <<'EOF'\na mutation (new)\nEOF\n)\"",
    "su bob -c \"gh api graphql -f query='query { a }' && gh pr comment 5 --body \\\"\\$(cat <<'EOF'\na mutation\nEOF\n)\\\"\"",
    "timeout 30 gh api graphql -f query='query { a }' && curl -G x.io --data-urlencode query=\"$(cat q.txt)\" && "
    "gh pr comment 5 --body \"$(cat <<'EOF'\na mutation (new)\nEOF\n)\"",
    "gh api graphql -f query=\"$(cat <<<'query { viewer { login } }')\"",
    "gh api graphql -f query=\"$(printf 'query { viewer { login } }')\"",
    "gh api graphql -f query='query { viewer { login } }' -f body=\"$(cat notes.md)\"",
    "gh api -X GET repos/o/r/issues -if state=open", "gh api -i repos/o/r/issues",
    "gh api graphql --field owner=o -f query='query { viewer { login } }'",
    "gh api graphql -f query='query { search(query: \"--input x -F query=@y\") { issueCount } }'",
    "git push main feature-x",
    "git push --push-option main origin feature-x", "git push origin -o main feature-x",
]


@pytest.mark.parametrize("command", REMOTE_WRITES)
def test_remote_writes_are_detected(command):
    from approval.detection.remote_vcs import detect_remote_writes
    assert detect_remote_writes(command)


@pytest.mark.parametrize("command", NOT_REMOTE_WRITES)
def test_reads_and_feature_branch_pushes_are_not_remote_writes(command):
    from approval.detection.remote_vcs import detect_remote_writes
    assert detect_remote_writes(command) == []


@pytest.fixture
def chat_turn(monkeypatch):
    """A gateway chat turn on Telegram (an approval surface exists), bound like the turn runner binds it.
    ``kanban=True`` makes it the turn a Kanban completion woke."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    tokens = []

    def bind(*, kanban: bool, origin: str = "kanban_wake"):
        event = MessageEvent(text="wake", source=SessionSource(platform=Platform.TELEGRAM, chat_id="1"),
                             internal=kanban)
        if kanban:
            event.set_turn_origin(origin)
        tokens.append(set_session_vars(platform="telegram", chat_id="1", session_key="agent:main:telegram:dm:1",
                                       turn_event=event))
    yield bind
    for token in tokens:
        clear_session_vars(token)


@pytest.mark.asyncio
async def test_a_kanban_wake_without_a_session_authority_names_its_origin():
    """The adapter fallback (no authority serves the route) still marks the wake turn."""
    from gateway.wake import deliver_wake

    class Adapter:
        seen = []

        async def handle_message(self, event):
            event._gateway_accepted = True
            self.seen.append(event)

    adapter = Adapter()
    await deliver_wake(adapter, text="[kanban] done", source=SessionSource(platform=Platform.TELEGRAM, chat_id="1"))
    assert [e.turn_origin() for e in adapter.seen] == ["kanban_wake"]


def test_kanban_wake_turn_refuses_a_merge_and_a_default_branch_push(chat_turn):
    chat_turn(kanban=True)
    for command in ("gh pr merge 60 --squash --delete-branch", "git push origin main"):
        result = check_all_command_guards(command, "local")
        assert result["approved"] is False, command
        assert "Kanban notification" in result["message"] and "approvals.unattended_mode" in result["message"]
        assert result.get("status") != "pending_approval"
    # A feature-branch push is ordinary work: it still runs.
    assert check_all_command_guards("git push origin feature-x", "local")["approved"] is True


@pytest.mark.parametrize("origin", ["process_notification", "delegation_result"])
def test_a_background_result_turn_cannot_run_the_write_its_wake_was_refused(chat_turn, origin):
    """A wake turn that starts a background process or delegation must not get the write through on
    the result turn that process or delegation starts later."""
    chat_turn(kanban=True, origin=origin)
    result = check_all_command_guards("gh pr merge 62 --squash", "local")
    assert result["approved"] is False and "approvals.unattended_mode" in result["message"]


def test_kanban_wake_turn_resolves_flagged_code_without_a_card(chat_turn):
    """No approval card nobody can answer: execute_code and a flagged command deny at once."""
    chat_turn(kanban=True)
    code = check_execute_code_guard("from hermes_tools import terminal\nterminal('gh pr merge 1')", "local")
    assert code["approved"] is False and code.get("status") != "pending_approval"
    flagged = check_all_command_guards("rm -rf /tmp/some-dir", "local")
    assert flagged["approved"] is False and flagged.get("status") != "pending_approval"


def test_unattended_mode_approve_trusts_the_kanban_wake(chat_turn, monkeypatch):
    chat_turn(kanban=True)
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "approve")
    assert check_all_command_guards("gh pr merge 60 --squash", "local")["approved"] is True


def test_a_person_typed_turn_on_the_same_chat_is_unchanged(chat_turn):
    chat_turn(kanban=False)
    for command in ("gh pr merge 60 --squash --delete-branch", "git push origin main"):
        assert check_all_command_guards(command, "local")["approved"] is True, command


def test_interactive_cli_push_runs_unprompted(monkeypatch):
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    asked = []
    result = check_all_command_guards("git push origin main", "local", approval_callback=lambda *a, **k: asked.append(a))
    assert result["approved"] is True and not asked


def test_cron_refuses_a_merge_but_pushes_a_feature_branch(monkeypatch):
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    tokens = set_session_vars(cron_session="1")
    try:
        merge = check_all_command_guards("gh pr merge 7 --squash", "local")
        assert merge["approved"] is False and "approvals.cron_mode" in merge["message"]
        assert check_all_command_guards("git push origin nightly-notes", "local")["approved"] is True
    finally:
        clear_session_vars(tokens)


def test_cron_refuses_admin_subcommands_but_reviews_and_opens_pull_requests(monkeypatch):
    """Deleting a repository, changing a secret or starting a workflow needs a person; reviewing,
    commenting and opening a pull request are what a cron job is for (#170608)."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    tokens = set_session_vars(cron_session="1")
    try:
        for command in ("gh repo delete o/r --yes", "gh repo edit o/r --visibility public",
                        "gh secret set TOKEN --body x", "gh variable delete NAME", "gh issue delete 5 --yes",
                        "gh workflow run ci.yml", "gh run rerun 123", "gh release new v1.0",
                        "gh release delete-asset v1 app.zip -y", "gh secret --env \"production us\" set TOKEN --body x"):
            result = check_all_command_guards(command, "local")
            assert result["approved"] is False and "approvals.cron_mode" in result["message"], command
        for command in ("gh pr review 5 --approve", "gh pr comment 5 --body ok", "gh pr create --fill",
                        "gh issue close 5", "gh run view 123 --log", "gh secret list"):
            assert check_all_command_guards(command, "local")["approved"] is True, command
    finally:
        clear_session_vars(tokens)


def test_a_run_rerun_key_does_not_carry_a_repository_delete(chat_turn, monkeypatch):
    """Each group has its own rule key, so allowing a job to rerun CI allows nothing else."""
    from approval import gate
    from approval.detection.remote_vcs import GH_RUN_CONTROL_DESCRIPTION
    chat_turn(kanban=True)
    monkeypatch.setattr(gate, "_permanent_set", lambda: {GH_RUN_CONTROL_DESCRIPTION})
    assert check_all_command_guards("gh run rerun 123 --failed", "local")["approved"] is True
    for command in ("gh repo delete o/r --yes", "gh workflow run ci.yml", "gh secret set TOKEN --body x",
                    "gh run rerun 123 && gh issue delete 5 --yes"):
        assert check_all_command_guards(command, "local")["approved"] is False, command


def test_an_allowlisted_rule_key_lets_the_unattended_turn_run_it(chat_turn, monkeypatch):
    from approval import gate
    from approval.detection.remote_vcs import GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION
    chat_turn(kanban=True)
    monkeypatch.setattr(gate, "_permanent_set", lambda: {GIT_PUSH_DEFAULT_BRANCH_DESCRIPTION})
    assert check_all_command_guards("git push origin main", "local")["approved"] is True
    assert check_all_command_guards("gh pr merge 3", "local")["approved"] is False
    # The push's key does not carry a merge chained to it.
    assert check_all_command_guards("git push origin main && gh pr merge 3", "local")["approved"] is False


def test_a_persons_own_single_query_run_merges_and_pushes_as_before(monkeypatch):
    """`hermes chat -q` is a request a person typed: only a turn Hermes started refuses remote writes."""
    for name in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_SESSION_PLATFORM",
                 "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_single_query_approval_mode", lambda: "deny")
    for command in ("gh pr merge 60 --squash --delete-branch", "git push origin main"):
        assert check_all_command_guards(command, "local")["approved"] is True, command
    # Its dangerous-command handling is unchanged: still the single_query_mode deny.
    assert check_all_command_guards("rm -rf /tmp/some-dir", "local")["approved"] is False


def test_an_allowlisted_release_key_still_carries_the_asset_delete(chat_turn, monkeypatch):
    """`gh release delete-asset` has always answered to the `gh release create/delete` key."""
    from approval import gate
    from approval.detection.remote_vcs import GH_RELEASE_DESCRIPTION
    chat_turn(kanban=True)
    monkeypatch.setattr(gate, "_permanent_set", lambda: {GH_RELEASE_DESCRIPTION})
    assert check_all_command_guards("gh release delete-asset v1 app.zip -y", "local")["approved"] is True


def test_a_long_run_of_redirections_reads_in_one_pass():
    """Each `2>x` has one reading: an ambiguous grammar would take exponential time on this."""
    from approval.detection.remote_vcs import detect_remote_writes
    assert detect_remote_writes("git push " + "2>x " * 200 + "origin feature-x") == []
    assert detect_remote_writes("git push " + "2>x " * 200 + "origin main")


def test_cron_refuses_file_and_stdin_graphql_queries(monkeypatch):
    """Unattended deny refuses opaque GraphQL file/stdin inputs while still allowing inline reads (#173837)."""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK",
                 "HERMES_INTERACTIVE", "HERMES_SESSION_PLATFORM", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    tokens = set_session_vars(cron_session="1")
    try:
        for cmd in (
            "gh api graphql --input reply.json",
            "gh api graphql -F query=@reply.graphql",
            "gh api graphql -f query=\"$(cat reply.graphql)\"",
            "gh api graphql --input - < reply.json",
        ):
            res = check_all_command_guards(cmd, "local")
            assert res["approved"] is False, cmd
        assert check_all_command_guards(
            "gh api graphql -f query='query { viewer { login } }'", "local"
        )["approved"] is True
    finally:
        clear_session_vars(tokens)
