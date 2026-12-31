"""Git commands that destroy like ``reset --hard`` / ``push --force`` ask like them.

``git checkout --force`` and ``git switch --discard-changes`` throw away uncommitted edits, and
``git push --mirror`` / ``--prune`` / ``--delete`` delete remote branches. The everyday
spellings next to them, rehearsals, and text that only mentions them never ask.
"""

import pytest

from approval import gate
from approval.detection.patterns import _approval_key_aliases
from approval.gate import check_all_command_guards, detect_dangerous_command
from hermes_cli.approvals_test import evaluate_command

CHECKOUT = "git checkout --force (discards uncommitted changes)"
MIRROR = "git push --mirror/--prune (deletes remote branches missing locally)"
DELETE = "git push --delete (deletes a remote branch or tag)"
FORCE = "git force push (rewrites remote history)"
SWITCH = "git switch --discard-changes (discards uncommitted changes)"
PUSH_ALL = "git push --all/--mirror (includes the default branch)"


@pytest.fixture
def cron(monkeypatch):
    """A cron job under the default ``cron_mode: deny``; saved approvals are dropped afterwards."""
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    gate._permanent_approved.clear()
    yield
    gate._permanent_approved.clear()


@pytest.mark.parametrize("command", [
    "git push --mirror origin",
    "git push origin --mirr",
    "git push --prune origin 'refs/heads/*'",
    "git fetch && git push origin --prune",
    "git push origin --delete old",
    "git push --dele origin old",
    "git push -d origin old",
    "git push -qd origin old",
    "git push origin :old",
    "git push --push-opt --dry-run origin :old",
    "git push origin main ':refs/tags/v1'",
    "git push -- origin :old",
    "git push origin :old --no-delete",
    "git -C /r -c user.name=x --no-pager push origin --delete old",
    "git --git-dir /r/.git push origin :old",
    "ssh host 'cd app && git push origin -d old'",
    "git checkout -f",
    "git checkout '--force' main",
    "git checkout main -qf",
    "git -C \"/my repo\" checkout -f main",
    "cd /r && git switch main --discard-changes",
    "git --no-pager switch -f main",
    "git switch --force main",
    "timeout 60 sudo -nu app git checkout -f",
    "ssh host 'cd app && git checkout -f'",
    "ssh host <<'EOF'\ncd app\ngit checkout -f\nEOF",
    "cat <<'EOF' | ssh host 'cd app && bash -s'\ngit checkout -f\nEOF",
    "bash -s <<'EOF'\ngit checkout -f\nEOF",
    "bash -x <<'EOF'\ngit checkout -f\nEOF",
    "bash +n <<'EOF'\ngit checkout -f\nEOF",
    "bash -in <<'EOF'\ngit checkout -f\nEOF",
    "ssh host \"bash <<'EOF'\ngit checkout -f\nEOF\"",
    "ssh host \"sudo -i <<'EOF'\ngit checkout -f\nEOF\"",
    "ssh host \"cat <<'EOF' | docker exec -i app sh\ngit checkout -f\nEOF\"",
    "ssh host \"cat > d <<'EOF'\ngit checkout -f\nEOF\nmv d e.sh; bash e.sh\"",
    "ssh host \"cat > n <<'EOF'\nit's\nEOF\ngit checkout -f\"",
    "bash -c \"$(cat <<'EOF'\ngit checkout -f\nEOF\n)\"",
    # The shell runs `$(...)` and backticks of a body with an unquoted marker before any program reads it.
    "cat <<EOF\n$(git checkout -f)\nEOF",
    "cat <<-EOF\n\tdon't `git checkout -f` or `date -n`\n\tEOF",
    "cat <<EOF\n$((1 + $(git checkout -f)))\nEOF",
    "cat <<EOF\n$( (cd app; ls)\ngit checkout -f\n)\nEOF",
    "cat <<EOF\n$(echo \"$(git checkout -f)\")\nEOF",
    "cat <<'A' <<B\nplain\nA\n$(git checkout -f)\nB",
    "ssh host 'cat > notes.md' <<EOF\n$(git checkout -f)\nEOF",
    "ssh host \"cat > notes.md <<'EOF'\n$(git checkout -f)\nEOF\"",  # double quotes: expanded here, before the marker is read
    "git commit -m \"$(cat <<EOF\n$(git checkout -f)\nEOF\n)\"",
    "cat <<EOF\n$(echo it's)\nEOF\ngit checkout -f",
    "git checkout --no-force -f main",
    "git switch --discard-changes --no-force main",
    "find . -name .git -execdir git checkout -f \\;",
    "git commit -m \"$(git checkout -f)\"",
])
def test_destructive_git_forms_ask(command):
    assert detect_dangerous_command(command)[0] is True


@pytest.mark.parametrize("command", [
    "git push --mirror --dry-run origin",
    "git push -vn --prune origin",
    "git push --prune --no-prune origin",
    "git push -o --prune origin main",
    "git push --dry-run origin --delete old",
    "git push -nd origin old",
    "git push -n origin :old",
    "git push -d --no-delete origin topic",
    "git push -o :old origin topic",
    "git push --push-opt :old origin topic",
    "git push -od origin topic",
    "git push origin :",
    "git push origin topic:topic HEAD:refs/heads/x",
    "git push --dry-run origin -- topic",
    "git push origin topic && git branch -d old",
    "git checkout -d main",
    "git checkout :/fix",
    "git commit -m 'git push origin --delete old'",
    "git push origin main # --prune old refs",
    "git fetch --all --prune",
    "git checkout -bf",
    "git checkout -f --no-force main",
    "git checkout -qf --no-force main",
    "git switch -f --no-force main",
    "ssh host 'git commit -F -' <<'EOF'\ngit checkout -f\nEOF",
    "ssh host 'cd app; cat > notes.md' <<'EOF'\ngit push --mirror origin\nEOF",
    "cat <<'EOF' | ssh host 'cat > notes.md'\ngit checkout -f\nEOF",
    "bash -n <<'EOF'\ngit checkout -f\nEOF",
    "sh -nv script <<'EOF'\ngit checkout -f\nEOF",
    "ssh host 'bash -n' <<'EOF'\ngit checkout -f\nEOF",
    "ssh host \"cat > notes.md <<'EOF'\ngit checkout -f\nEOF\"",
    "ssh host \"cd app && git commit -F - <<'EOF'\ngit checkout -f\nEOF\"",
    "su -c \"cat > notes.md <<'EOF'\ngit checkout -f\nEOF\" app",
    "cat <<'EOF'\n$(git checkout -f)\nEOF",
    "cat <<\\EOF\n`git checkout -f`\nEOF",
    "cat <<EOF\n\\$(git checkout -f) \\`git checkout -f\\` $((1+2))\nEOF",
    "git commit -F - <<EOF\ndon't run\ngit checkout -f\nbuilt $(git rev-parse HEAD) on `date`\nEOF",
    "cat <<EOF\n$(cat <<'X'\n$(git checkout -f)\nX\n)\nEOF",
    "git checkout main && rm -f build.log",
    "git checkout-index -f -- app.py",
    "git switch --force-create tmp",
    "git checkout $(cut -d' ' -f1 ref.txt)",
    "git checkout -- -file",
    "git commit -m 'git checkout -f and git push --mirror'",
    "git commit -m \"$(cat <<'EOF'\nfix: ask first\n\ngit checkout -f\ngit push --mirror origin\nEOF\n)\"",
    "git commit -F - <<'EOF'\nfix: ask first\n\ngit checkout -f\nEOF",
    "gh pr create --title t --body 'use git switch --discard-changes'",
    "ssh host \"echo 'git checkout -f'\"",
    "echo 'a; git checkout -f'",
])
def test_everyday_git_forms_do_not_ask(command):
    assert detect_dangerous_command(command)[0] is False


def test_an_approved_force_push_does_not_cover_deleting_branches():
    for command in ("git push --mirror origin", "git push --force --mirror origin"):
        key = detect_dangerous_command(command)[1]
        assert "deletes remote branches" in key
        assert r"git\s+push" not in _approval_key_aliases(key)  # the key older versions stored for force pushes


def test_a_saved_prune_approval_does_not_cover_the_force_in_the_same_push(cron):
    command = "git push --force --prune origin topic"
    gate.load_permanent({MIRROR})
    refused = check_all_command_guards(command, "local")
    assert refused["approved"] is False and FORCE in refused["message"] and MIRROR not in refused["message"]
    assert check_all_command_guards("git push --prune origin", "local")["approved"] is True
    gate.load_permanent({FORCE})
    assert MIRROR in check_all_command_guards(command, "local")["message"]
    gate.load_permanent({MIRROR, FORCE})
    assert check_all_command_guards(command, "local")["approved"] is True


@pytest.mark.parametrize("command, other", [
    ("git push --force origin topic :old", FORCE),
    ("git push origin +:old", FORCE),
    ("git push --prune origin :old", MIRROR),
    ("git push origin -d old && git checkout -f main", CHECKOUT),
])
def test_deleting_a_branch_and_what_comes_with_it_each_need_their_entry(command, other, cron):
    for saved, missing in ((DELETE, other), (other, DELETE)):
        gate._permanent_approved.clear()
        gate.load_permanent({saved})
        refused = check_all_command_guards(command, "local")
        assert refused["approved"] is False and missing in refused["message"] and saved not in refused["message"]
    gate.load_permanent({DELETE, other})
    assert check_all_command_guards(command, "local")["approved"] is True


@pytest.fixture
def verdict(cron, monkeypatch):
    """``verdict(command, context)`` -> True when it runs with nobody asked."""
    monkeypatch.setattr(gate, "load_permanent_allowlist", lambda: None)

    def run(command, context):
        monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
        monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        if context == "test":
            return evaluate_command(command)["verdict"] == "allow"
        monkeypatch.setenv(context, "1")
        asked = []
        result = check_all_command_guards(command, "local", approval_callback=lambda *a, **_k: asked.append(a) or "deny")
        return result["approved"] and not asked
    return run


CONTEXTS = pytest.mark.parametrize(
    "context", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "test"])


@CONTEXTS
def test_the_documented_push_entry_keeps_a_mirror_job_running(context, verdict):
    commands = ("git push --mirror backup", "git -C /srv/r push backup --mirror", "cd r && git push --mirror backup")
    assert not any(verdict(command, context) for command in commands)
    gate.load_permanent({PUSH_ALL})
    assert all(verdict(command, context) for command in commands)


@CONTEXTS
@pytest.mark.parametrize("command", [
    "git push --prune backup",
    "git push --mirror --prune backup",
    "git push --mirror a && git push --prune b",
    "git push --force backup topic",
    "git push --force --mirror backup",
    "git push --mirror a; git push -f b topic",
    "git push --mirror backup && git checkout -f main",
    "git push --mirror backup && git switch -f main",
    "git push --mirror backup && rm -rf build",
])
def test_the_push_entry_covers_nothing_beside_the_mirror(command, context, verdict):
    gate.load_permanent({PUSH_ALL})
    assert not verdict(command, context)


@CONTEXTS
def test_what_a_mirror_push_comes_with_needs_only_its_own_entry(context, verdict):
    for entry, command in ((CHECKOUT, "git push --mirror backup && git checkout -f main"),
                           (SWITCH, "git push --mirror backup && git switch -f main"),
                           (FORCE, "git push --force --mirror backup")):
        gate._permanent_approved.clear()
        gate.load_permanent({MIRROR, PUSH_ALL})
        assert not verdict(command, context)
        gate._permanent_approved.clear()
        gate.load_permanent({PUSH_ALL, entry})
        assert verdict(command, context)


@pytest.mark.parametrize("marker", ["HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION"])
@pytest.mark.parametrize("command, saved, entries", [
    ("git push --mirror backup", (), (PUSH_ALL,)),
    ("git push --prune backup", (), (MIRROR,)),
    ("cd r && git push origin --delete old", (), (DELETE,)),
    ("git push origin :old", (), (DELETE,)),
    ("git push --prune backup", (PUSH_ALL,), (MIRROR,)),
    ("git push --force --prune backup topic", (), (MIRROR, FORCE)),
    ("git push --mirror backup && git switch -f main", (), (PUSH_ALL, SWITCH)),
])
def test_an_unattended_refusal_names_the_entries_that_allow_the_push(marker, command, saved, entries, cron, monkeypatch):
    monkeypatch.delenv("HERMES_CRON_SESSION")
    monkeypatch.setenv(marker, "1")
    gate.load_permanent(set(saved))
    advice = "add " + " and ".join(f"'{entry}'" for entry in entries) + " to command_allowlist in config.yaml"
    refused = check_all_command_guards(command, "local")
    assert refused["approved"] is False and advice in refused["message"]
    gate.load_permanent(set(entries))
    assert check_all_command_guards(command, "local")["approved"] is True


def test_a_cron_refusal_names_every_entry_a_mirror_and_prune_push_needs(cron):
    command = "git push --mirror --prune backup"
    assert f"add '{MIRROR}' and '{PUSH_ALL}' to" in check_all_command_guards(command, "local")["message"]
    gate.load_permanent({MIRROR, PUSH_ALL})
    assert check_all_command_guards(command, "local")["approved"] is True


def test_a_cron_refusal_names_every_entry_deleting_main_needs(cron):
    command, default_branch = "git push origin --delete main", "git push to main/master (default branch)"
    assert f"add '{DELETE}' and '{default_branch}' to" in check_all_command_guards(command, "local")["message"]
    gate.load_permanent({DELETE, default_branch})
    assert check_all_command_guards(command, "local")["approved"] is True


def test_a_session_answer_for_the_push_entry_does_not_cover_a_mirror(verdict):
    from approval.context import get_current_session_key
    session = get_current_session_key()
    gate.approve_session(session, PUSH_ALL)
    try:
        assert not verdict("git push --mirror backup", "HERMES_INTERACTIVE")
    finally:
        gate.clear_session(session)


def test_a_cron_refusal_names_the_entry_that_allows_only_forced_checkout(cron):
    command = "cd app && git fetch origin main && git checkout -f FETCH_HEAD"
    refused = check_all_command_guards(command, "local")
    assert refused["approved"] is False and f"add '{CHECKOUT}' to command_allowlist" in refused["message"]
    assert "command_allowlist" not in check_all_command_guards("git reset --hard", "local")["message"]
    gate.load_permanent({CHECKOUT})
    assert check_all_command_guards(command, "local")["approved"] is True
    assert check_all_command_guards("git reset --hard", "local")["approved"] is False


@pytest.mark.parametrize("command, entry", [
    ("cd repo && git checkout -f main", CHECKOUT), ("git switch --discard-changes main", SWITCH),
    ("git push origin --delete old", DELETE)])
def test_the_dry_run_agrees_with_a_job_whose_entry_is_saved(command, entry, verdict):
    assert not verdict(command, "test") and not verdict(command, "HERMES_CRON_SESSION")
    gate.load_permanent({entry})
    assert verdict(command, "test") and verdict(command, "HERMES_CRON_SESSION")
    assert not verdict(command + " && git reset --hard", "test")


_RUN = 'git checkout -f'


@pytest.mark.parametrize("substitution, runs", [
    ("$(cat <<< v1.2)", False), ("$(printf %s $((1<<2)))", False), ("$(echo 'a << b')", False),
    ("$(echo 'case x in y')", False), ("$(echo in case we log in)", False), ("$(cat <<X\nit's 1) or (2\nX\n)", False),
    ("$(case x in x) date;; y) date;; esac; RUN)", True), ("$(case x\n  in\n    x) date;; esac; RUN)", True),
    ("$(case x in x) echo esac;; y) date;; esac; RUN)", True),
    ("$( (case x in x) echo y;; esac); RUN)", True), ("$(cat <<X\nit's 1) or (2\nX\nRUN)", True),
    ("$(cat <<X\n$(RUN)\nX\n)", True), ("$(cat <<< v1.2; RUN)", True), ("$(echo $((1<<2)); RUN)", True),
    ("$(echo ${USER:-unknown}) (really)", False), ("$(echo ${x:-$(date)}) (really)", False),
    ("$(echo ${x:-$(RUN)})", True), ("$(echo ${USER}; RUN)", True),
    # Where the first substitution ends is unclear; a later one is still seen.
    ("$(case x in x) date;; esac)\nit's $(RUN)", True), ("$(case x in x) date;; esac) # $(RUN)", True),
    ("$(case x in x) date;; esac) it's $(case x in x) date;; esac) don't $(RUN)", True),
    ("$(case x in x) cat <<'X'\nit's )\nX\n;; esac; RUN)", True), ("$(echo ${x%)*}; RUN)", True),
    ("$(echo ${x#(}) it's (c $(RUN; case x in x) echo 'a)b';; esac)", True)])
def test_the_text_after_a_substitution_in_a_heredoc_is_not_code(substitution, runs):
    """What stands in the `$(...)` runs, the note around it does not. With a `case` in it the two are not told apart."""
    note = f"cat <<EOF\nBuilt {substitution.replace('RUN', _RUN)} today\n{_RUN}\n(example)\nEOF"
    assert detect_dangerous_command(note)[0] is runs


@pytest.mark.parametrize("reader, runs", [
    ("ash", True), ("fish", True), ("tcsh", True), ("sudo -i", True), ("sudo -i -u app", True), ("doas -s", True),
    ("fish -n", False), ("fish --no-execute", False), ("sudo -u app cat", False)])
def test_every_shell_runs_the_heredoc_it_reads(reader, runs):
    assert detect_dangerous_command(f"{reader} <<'EOF'\n{_RUN}\nEOF")[0] is runs
