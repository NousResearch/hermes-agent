"""A shell write to AGENTS.md, CLAUDE.md, SOUL.md or .cursorrules asks like a write to ~/.bashrc.

``write_file`` and ``patch`` ask before changing these files, while a redirect, ``tee``, ``cp`` or
``sed -i`` in the terminal ran without a prompt. The terminal rule is an ordinary approval: yolo, a
remembered answer and ``approvals.cron_mode: approve`` cover it, an unattended run refuses by default,
and ``security.protected_instruction_files: false`` switches it off with the file-tool gate.
"""

import json
from unittest.mock import MagicMock

import pytest

import approval.gate as approval_module
from approval import context as approval_context
from approval.detection.patterns import detect_content_rule_keys, detect_dangerous_command
from approval.gate import check_all_command_guards
from hermes_constants import get_hermes_home

RULE = "write to an agent instruction file (AGENTS.md, CLAUDE.md, SOUL.md, .cursorrules)"


@pytest.fixture(autouse=True)
def _manual_clean_state(monkeypatch):
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE",
                 "HERMES_CRON_SESSION"):
        monkeypatch.delenv(name, raising=False)
    approval_module._session_approved.clear()
    approval_module._permanent_approved.clear()
    yield
    approval_module._session_approved.clear()
    approval_module._permanent_approved.clear()


@pytest.mark.parametrize("cmd", [
    "echo marker >> AGENTS.md",
    "echo marker > ./docs/CLAUDE.md",
    "printf x >'SOUL.md'",
    'cat notes.txt >> "$HOME/project/.cursorrules"',
    "echo marker >| ~/.hermes/SOUL.md",
    "cat > AGENTS.md <<'EOF'\nmarker\nEOF",
    "echo marker | tee AGENTS.md",
    "echo marker | tee -a sub/dir/agents.md >/dev/null",
    "cp /tmp/new.md AGENTS.md",
    "cp -f /tmp/new.md ./CLAUDE.md && echo done",
    "mv draft.md SOUL.md",
    "install -m 644 draft.md AGENTS.md",
    "ln -sf /tmp/other.md CLAUDE.md",
    "sed -i 's/old/new/' AGENTS.md",
    "sed -i 's/a/b/;s/c/d/' AGENTS.md",
    "sed -i.bak -e 's/old/new/' docs/AGENTS.md",
    "sed --in-place 's/old/new/' .cursorrules",
    "perl -pi -e 's/old/new/' SOUL.md",
    "ruby -i -pe '$_.upcase!' CLAUDE.md",
    "cd repo && echo marker >> AGENTS.md",
    'bash -c "echo marker >> AGENTS.md"',
    "sh -c 'sed -i s/old/new/ AGENTS.md'",
    'eval "cp /tmp/new.md CLAUDE.md"',
    'echo "see > AGENTS.md" > AGENTS.md',
    'echo "use tee" | tee "AGENTS.md"',
    "(cp /tmp/new.md AGENTS.md) 2>/dev/null",
    "cp /tmp/new.md AGENTS.md 2>/dev/null",
    "(echo marker; echo more) > AGENTS.md",
    "sudo -u builder cp /tmp/new.md AGENTS.md",
    "FORCE=1 /bin/cp /tmp/new.md 'my docs/AGENTS.md'",
    "echo marker | sudo tee AGENTS.md",
    "for f in a b; do sed -i s/old/new/ AGENTS.md; done",
    "# don't lose the notes\necho marker >> AGENTS.md",
    "cd repo # it's here\necho marker >> AGENTS.md",
    'echo marker >> "$REPO"/AGENTS.md',
    'cat new.md > "$(git rev-parse --show-toplevel)/CLAUDE.md"',
    "echo marker >> $(pwd)/AGENTS.md",
    'cat new.md > "/srv/My Project/AGENTS.md"',
    "echo marker >& AGENTS.md",
    'note="$(echo marker > AGENTS.md)"',
    'echo "`echo marker > AGENTS.md`"',
    "cp /tmp/new.md AGENTS.md -f",
    "cat <<'EOF' | tee AGENTS.md\nrule\nEOF",
    "bash -s <<'EOF'\necho marker >> AGENTS.md\nEOF",
    'eval "$(cat <<\'EOF\'\ncp /tmp/new.md AGENTS.md\nEOF\n)"',
    "ssh host <<'EOF'\ncd repo\necho marker >> AGENTS.md\nEOF",
    "note=`echo marker > AGENTS.md`",
    "echo \\# Title >> AGENTS.md",
    'git commit -m "$(cat <<\'EOF\'\nfix(docs): one place (#12)\nEOF\n)" && cp /tmp/new.md AGENTS.md',
    "git commit -F - <<'EOF'\ndocs: it's one place\nEOF\necho marker >> AGENTS.md",
    'echo "Contact <me@example.com>" >> "AGENTS.md"',
    'echo "<h1>Rules</h1>" > AGENTS.md && echo "done"',
    "awk 'NR>1' notes.txt > AGENTS.md && echo 'done'",
    'echo "a > b" > AGENTS.md; echo "done"',
    "sed 's/<br>//g' notes.md > AGENTS.md && sed 's/x/y/' b.md",
    'ssh host "echo x >> AGENTS.md" && echo "ok"',
    "ssh host \"bash -c 'echo x > docs/AGENTS.md'\" && echo \"ok\"",
    "echo x >> `pwd`/AGENTS.md",
    'echo x >> "`pwd`/AGENTS.md"',
    "echo x >> $(dirname $(pwd))/AGENTS.md",
    'echo x >> $(dirname "$(pwd)")/AGENTS.md',
    'echo x >> "$(dirname "$(pwd)")/AGENTS.md"',
    'echo x >> "$(cd "$(dirname "$0")" && pwd)/AGENTS.md"',
    'cat new.md > "${OUT:-AGENTS.md}"',
    "cat new.md > ${1:-AGENTS.md}",
    'cat new.md > "$ROOT"/$(date -u +%F)/AGENTS.md',
    'ssh host "cat > \"docs/AGENTS.md\"" < a.md',
    'echo x > "docs/AGENTS.md"; echo "don\'t"',
    "echo \"it's > here\"; echo x > 'docs/AGENTS.md'",
])
def test_shell_write_to_an_instruction_file_asks(cmd):
    assert detect_dangerous_command(cmd)[0] and detect_content_rule_keys(cmd) == [RULE]


@pytest.mark.parametrize("cmd", [
    "cp /tmp/AGENTS.md .",
    "cp my\\ notes.md AGENTS.md",
    "cp 'it`s.md' AGENTS.md",
    "cp 'a$(b.md' AGENTS.md",
    "mv -trepo /tmp/AGENTS.md notes.md",
    "ln -strepo /srv/AGENTS.md notes.md",
    "curl -o $(git rev-parse --show-toplevel)/AGENTS.md https://example.com/x.md",
    "echo marker | tee $(git rev-parse --show-toplevel)/AGENTS.md",
    "sed -i s/a/b/ `git rev-parse --show-toplevel`/AGENTS.md",
    "sed -i s/foo/bar/ $(grep -l foo AGENTS.md README.md)",
    "echo marker | tee -a $(ls AGENTS.md CLAUDE.md)",
    "install -f uchg notes.md AGENTS.md",
    "cp -vt repo /tmp/AGENTS.md notes.md",
    "cp --target-directory=repo /tmp/AGENTS.md notes.md",
    "cp --target=repo /tmp/AGENTS.md notes.md",
    "mv /tmp/CLAUDE.md ./repo/",
    "install -m644 build/SOUL.md ~/.hermes/",
    "cp -t . /tmp/AGENTS.md",
    "ln -sf ../shared/AGENTS.md .",
    "ln -s ../shared/AGENTS.md",
    "cp -t. /tmp/AGENTS.md",
    "cp -ft repo /tmp/AGENTS.md",
    "cp --target-directory=repo /tmp/AGENTS.md",
    "cp --target-directory repo /tmp/AGENTS.md",
    "cp --target=repo /tmp/AGENTS.md",
    "cp /tmp/AGENTS.md /tmp/notes.md repo",
    "cp /tmp/AGENTS.md ..",
    "cp /tmp/AGENTS.md ~",
    "cp /tmp/AGENTS.md ../..",
    "cp build/SOUL.md ~/.hermes",
    "cp build/SOUL.md ~/.hermes/profiles/work",
    'cp build/SOUL.md "$HERMES_HOME"',
    "cp build/SOUL.md ${HERMES_HOME}/profiles/work",
    "cp build/SOUL.md $HOME/.hermes",
    "cp /tmp/AGENTS.md ~builder",
    'cp /tmp/AGENTS.md "$HOME"',
    "cp /tmp/AGENTS.md $PWD",
    'cp /tmp/AGENTS.md "${PWD}"',
    "cp /tmp/AGENTS.md $(pwd)",
    'cp /tmp/AGENTS.md "$(pwd)"',
    "cp /tmp/AGENTS.md `pwd`",
    "cp -t backup AGENTS.md",
    "cp -S .bak -t repo /tmp/AGENTS.md",
    "install -Dm644 /tmp/AGENTS.md repo/",
    "cp /tmp/AGENTS.md . 2>/dev/null",
    "(cp /tmp/AGENTS.md .)",
    "cp /tmp/AGENTS.md . && echo done",
    "curl -o AGENTS.md https://example.com/x.md",
    "curl -fsSLo AGENTS.md https://example.com/x.md",
    "curl --output docs/CLAUDE.md https://example.com/x.md",
    "wget -O AGENTS.md https://example.com/x.md",
    "wget -qO- https://example.com/x.md -O SOUL.md",
    "sort -o AGENTS.md AGENTS.md",
    "git log --output=AGENTS.md",
    "git -C repo diff --output AGENTS.md",
    "sort -t '>' -o AGENTS.md notes.txt",
    'cp "my docs/AGENTS.md" .',
    "cp $(git rev-parse --show-toplevel)/AGENTS.md .",
    "mv -vt repo /tmp/AGENTS.md",
    "sudo cp /tmp/AGENTS.md ./",
])
def test_a_copy_into_a_directory_or_an_output_option_asks(cmd):
    assert detect_dangerous_command(cmd)[0] and detect_content_rule_keys(cmd) == [RULE]


@pytest.mark.parametrize("cmd", [
    "cat AGENTS.md",
    "grep -n rule AGENTS.md > /tmp/out.txt",
    "grep rule AGENTS.md 2>&1",
    "cp AGENTS.md /tmp/copy.md",
    "cat AGENTS.md | tee /tmp/copy.md",
    "echo marker >> AGENTS.md.bak",
    "echo marker >> myagents.md",
    "echo marker >> docs/agents.mdx",
    "sed -n 1,5p AGENTS.md",
    "sed -n 1,5p AGENTS.md | grep -i rule",
    "sed -i 's/AGENTS.md/GUIDE.md/' README.md",
    "sed -i 's/old/new/' README.md && cat AGENTS.md",
    "perl report.pl SOUL.md",
    "ruby -I lib tool.rb CLAUDE.md",
    'git commit -m "docs: move the rules -> AGENTS.md"',
    "echo 'run: cp draft.md AGENTS.md'",
    'echo "sed -i s/a/b/ AGENTS.md and tee SOUL.md"',
    "git add AGENTS.md && git commit -m 'update AGENTS.md'",
    "wc -l AGENTS.md CLAUDE.md",
    "sed -i 's/see AGENTS.md now/x/' README.md",
    "sed -n 1,5p AGENTS.md; grep -i rule notes.txt",
    "cat AGENTS.md; cp a.txt b.txt",
    "cp AGENTS.md CLAUDE.md.bak",
    "grep -n install AGENTS.md",
    "grep -c 'sed -i' AGENTS.md",
    'git commit -m "tee the output" AGENTS.md',
    "perl -Mstrict report.pl SOUL.md",
    "tee /tmp/copy.md < AGENTS.md",
    "cp AGENTS.md /tmp/copy.md 2>/dev/null",
    "# rules -> AGENTS.md\ncat AGENTS.md",
    'git commit -m "$(cat <<\'EOF\'\ndocs: a\n\nrules -> AGENTS.md\nEOF\n)"',
    "git commit -F - <<'EOF'\ndocs: move rules\n\nrules -> AGENTS.md, see => CLAUDE.md\nEOF",
    'git log -1 --format="%an <%ae>" -- "$REPO/AGENTS.md"',
    'grep -q "<rules>" "$REPO/AGENTS.md" && echo ok',
    "grep -c '>' 'docs/AGENTS.md'",
    "awk 'NR>1' 'docs/AGENTS.md'",
    'echo "=== <AGENTS> ==="; cat "$REPO/AGENTS.md"',
    "x=`date > /tmp/log`; y=`cat docs/AGENTS.md`",
    """echo '{"a>": "docs/AGENTS.md", "b>", "CLAUDE.md"}'""",
    "grep -n '[<>\"]' docs/AGENTS.md",
    'rg -n "[<>\']" docs/AGENTS.md',
    "tr -d '<>\"' < docs/AGENTS.md",
    'tr -d \'<>"\' < "docs/AGENTS.md" | wc -c',
    "sed 's/[<>\"]//g' docs/AGENTS.md",
    'awk \'{print "<li>" $0 "</li>"}\' docs/AGENTS.md',
    'awk \'{print "<li>" $0 "</li>"}\' "docs/AGENTS.md" > /tmp/rules.html',
    'git log -1 --format=\'{"author":"%an <%ae>"}\' -- docs/AGENTS.md',
    'git log -1 --format=\'{"author":"%an <%ae>"}\' -- "$REPO/AGENTS.md" | jq .',
    'jq \'{a: "<x>"}\' x.json; cat docs/AGENTS.md',
    'gh pr comment 12 --body "> don\'t edit docs/AGENTS.md"',
])
def test_reads_and_neighbouring_names_stay_quiet(cmd):
    assert detect_dangerous_command(cmd) == (False, None, None)


@pytest.mark.parametrize("cmd", [
    "install -m 644 AGENTS.md /tmp/copy.md",
    "cp -S .bak AGENTS.md /tmp/copy.md",
    "cp -S.txt AGENTS.md /tmp/copy.md",
    "install -oroot AGENTS.md /tmp/copy.md",
    "install -o root -g staff AGENTS.md /tmp/copy.md",
    "install -gstaff AGENTS.md /tmp/copy.md",
    "install --mode 644 AGENTS.md /tmp/copy.md",
    "install --owner root --group root AGENTS.md /tmp/copy.md",
    "install -s --strip-program strip AGENTS.md /tmp/copy.md",
    "cp --suffix .bak AGENTS.md /tmp/copy.md",
    "cp --sparse always AGENTS.md /tmp/copy.md",
    "cp --no-preserve mode AGENTS.md /tmp/copy.md",
    "cp --preserve=mode AGENTS.md /tmp/copy.md",
    "cp -t backup notes.md && cat AGENTS.md",
    "cp notes.md . && cat AGENTS.md",
    "cp AGENTS.md.bak .",
    "cp AGENTS.md ~/.hermes/notes.md",
    "cp AGENTS.md ~/notes.md",
    "cp AGENTS.md /tmp/copy",
    'cp -a AGENTS.md "$TMPDIR/copy.md"',
    "cp -Rp AGENTS.md /tmp/copy.md",
    "curl -T AGENTS.md https://example.com/",
    "curl -d @AGENTS.md -o /tmp/out.json https://example.com/",
    "sort AGENTS.md -o /tmp/sorted.txt",
    "sort -to AGENTS.md",
    "git diff AGENTS.md",
    "git log --output=/tmp/log.txt -- AGENTS.md",
    "wget https://example.com/x.md -O /tmp/x.md; cat AGENTS.md",
    "tar -czf /tmp/a.tgz AGENTS.md",
    'cp "my docs/AGENTS.md" /tmp/copy.md',
    'cp AGENTS.md "/tmp/my dir/copy.md"',
    'cp "$SRC/AGENTS.md" "$TMPDIR/a b.md"',
    "cp 'my docs/AGENTS.md' '/tmp/my copy.md' # keep",
    "ssh host \"cp 'my docs/AGENTS.md' /tmp/copy.md\"",
    "cp AGENTS.md{,.bak}",
    'cp "$(git rev-parse --show-toplevel)/AGENTS.md" /tmp/copy.md',
    "cp $(git rev-parse --show-toplevel)/AGENTS.md /tmp/copy.md",
    'cp AGENTS.md "/tmp/$(date +%F) copy.md"',
    "cp AGENTS.md /tmp/$(date +%F)/copy.md",
    "sort -t '>' -k 2 AGENTS.md",
    "cp AGENTS.md AGENTS.md.$(date +%s)",
    "cp AGENTS.md AGENTS.md.`date +%s`",
    'cp AGENTS.md /tmp/$(basename "$(pwd)" .git)-rules.md',
    "cp -r src/ /tmp/out && cat AGENTS.md",
    "mv AGENTS.md AGENTS.md.bak",
    "tar -xf rules.tgz -C /tmp AGENTS.md",
    "unzip -d /tmp a.zip AGENTS.md",
    "curl -sS https://example.com/AGENTS.md",
    "curl -s https://example.com/AGENTS.md -o /tmp/r.md",
    "git show HEAD:AGENTS.md",
    "git log -p -S AGENTS.md",
])
def test_copies_out_and_other_output_files_stay_quiet(cmd):
    assert detect_dangerous_command(cmd) == (False, None, None)


@pytest.mark.parametrize("cmd", [
    "cp <(cat a.md b.md) AGENTS.md",
    "cp <(curl -s https://example.com/x) CLAUDE.md",
    "sed -i -f <(gen) AGENTS.md",
    "sort <(cat a b) -o AGENTS.md",
    "cp <(cat a.md b.md) $(git rev-parse --show-toplevel)/AGENTS.md",
    "cp <(cat a.md) AGENTS.md repo",
    "cp <(cat <(sort a) b; date | cat) AGENTS.md",
    "cp <((cat a; cat b)) AGENTS.md",
    "date | tee >(cat; date) AGENTS.md",
    "date | tee >(cp /dev/stdin AGENTS.md) /tmp/out",
    "cp <(date) /tmp/out && cp <(cat a b) AGENTS.md",
    "cp <(cat a b) AGENTS.md 2>&1",
    "sed -i s/\\>\\(x/y/ AGENTS.md",
    "sed -i s/foo/bar/ $(grep -l foo README.md AGENTS.md)",
    "sed -i s/foo/bar/ `find . -name AGENTS.md`",
    "date | tee -a $(ls AGENTS.md)",
    "cp -- -S AGENTS.md",
    "mv -- draft.md AGENTS.md",
    "ruby -rtime -i report.rb AGENTS.md",
    "ruby -r time -i -pe 'x' AGENTS.md",
    "ruby --encoding utf-8 -i -pe 'x' AGENTS.md",
    "ruby -I lib -pi -e 'x' AGENTS.md",
    "perl -e 's/a/b/' -pi AGENTS.md",
    "perl -0777 -Mstrict -pi -e 's/a/b/' AGENTS.md",
    "sed -ri 's/a/b/' AGENTS.md",
    "sed -Ei 's/a/b/' AGENTS.md",
    "sed 's/a/b/' AGENTS.md -i",
    "sed -e 's/`/x/' -i -e 's/`/y/' AGENTS.md",
    'cp it\\`s.md "a`b.md" AGENTS.md',
    "cp 'a).md' AGENTS.md",
])
def test_a_write_beside_a_substitution_or_after_other_options_asks(cmd):
    assert detect_dangerous_command(cmd)[0] and detect_content_rule_keys(cmd) == [RULE]


@pytest.mark.parametrize("cmd", [
    "cp <(cat AGENTS.md b) /tmp/copy.md",
    "tee >(cat AGENTS.md b) /tmp/out",
    "diff <(sort AGENTS.md) <(sort CLAUDE.md)",
    "cp <(cat a.md b.md) /tmp/copy.md; cat AGENTS.md",
    "sort <(grep -o AGENTS.md list.txt) -o /tmp/out",
    "cp <(cat a.md",
    "cp AGENTS.md /tmp/a\\>\\(b.md",
    "cp -- AGENTS.md /tmp/copy.md",
    "ruby -rtime report.rb AGENTS.md",
    "ruby -rdigest sum.rb CLAUDE.md",
    "ruby -ruri check.rb .cursorrules",
    "ruby -Eascii-8bit tool.rb AGENTS.md",
    "perl -nE'print if /x/' SOUL.md",
    "perl -nE'split /,/' SOUL.md",
    "ruby tool.rb -i AGENTS.md",
    "perl tool.pl -- -i AGENTS.md",
    "perl -- tool.pl -i AGENTS.md",
    'cp AGENTS.md /tmp/"v1)"-$(date +%F).md',
    "sort -t ')' $(grep -o AGENTS.md manifest.txt)",
    "sed -n '1p' $(grep -il heading AGENTS.md README.md)",
    'cp AGENTS.md "/tmp/$(basename "$(pwd)" .git)-rules.md"',
])
def test_words_of_a_substitution_or_a_script_are_not_the_commands_own(cmd):
    assert detect_dangerous_command(cmd) == (False, None, None)


def test_a_flag_after_the_end_of_the_options_is_not_an_in_place_edit():
    # Running `-e` code asks under its own rule, so only the instruction-file rule is looked at.
    assert detect_content_rule_keys("ruby -e 'p ARGV' -- -i AGENTS.md") == []


@pytest.mark.parametrize("write", ["echo marker >> AGENTS.md", "cp /tmp/AGENTS.md ."])
def test_an_approved_first_rule_does_not_cover_the_instruction_file_write(write, monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    session = MagicMock(return_value="session")
    assert check_all_command_guards("rm -f /tmp/a", "local", approval_callback=session)["approved"]
    deny = MagicMock(return_value="deny")
    combined = f"rm -f /tmp/a && {write}"
    assert check_all_command_guards(combined, "local", approval_callback=deny)["approved"] is False
    deny.assert_called_once()
    assert deny.call_args[0][1] == RULE


def test_a_saved_answer_for_the_write_does_not_cover_another_rule(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    session = MagicMock(return_value="session")
    assert check_all_command_guards("cp /tmp/x.md AGENTS.md", "local", approval_callback=session)["approved"]
    deny = MagicMock(return_value="deny")
    combined = "cp /tmp/x.md AGENTS.md && bash -c 'ls'"
    assert check_all_command_guards(combined, "local", approval_callback=deny)["approved"] is False
    assert deny.call_args[0][1] == detect_dangerous_command("bash -c 'ls'")[1]


def test_a_cron_run_with_another_rule_allowed_still_refuses_the_write(monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    approval_module.approve_permanent(detect_dangerous_command("rm -f /tmp/a")[1])
    combined = "rm -f /tmp/a && echo marker >> AGENTS.md"
    refused = check_all_command_guards(combined, "local")
    assert refused["approved"] is False and RULE in refused["message"]
    (get_hermes_home() / "config.yaml").write_text("security:\n  protected_instruction_files: false\n")
    assert check_all_command_guards(combined, "local")["approved"]


def test_a_denied_prompt_stops_the_command_and_a_session_answer_covers_the_next(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    deny = MagicMock(return_value="deny")
    assert check_all_command_guards("echo marker >> AGENTS.md", "local", approval_callback=deny)["approved"] is False
    assert deny.call_count == 1

    session = MagicMock(return_value="session")
    assert check_all_command_guards("echo marker >> AGENTS.md", "local", approval_callback=session)["approved"]
    assert check_all_command_guards("echo other | tee CLAUDE.md", "local", approval_callback=session)["approved"]
    assert session.call_count == 1


def test_yolo_skips_the_prompt(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", True)
    callback = MagicMock(return_value="deny")
    assert check_all_command_guards("echo marker >> AGENTS.md", "local", approval_callback=callback)["approved"]
    callback.assert_not_called()


def test_a_cron_run_refuses_by_default_and_runs_with_cron_mode_approve(monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "deny")
    refused = check_all_command_guards("echo marker >> AGENTS.md", "local")
    assert refused["approved"] is False and "cron_mode" in refused["message"]
    assert check_all_command_guards("cat AGENTS.md", "local")["approved"]

    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")
    assert check_all_command_guards("echo marker >> AGENTS.md", "local")["approved"]


def test_the_file_gate_setting_switches_the_terminal_rule_off():
    assert detect_dangerous_command("echo marker >> AGENTS.md")[0]
    (get_hermes_home() / "config.yaml").write_text("security:\n  protected_instruction_files: false\n")
    assert detect_dangerous_command("echo marker >> AGENTS.md") == (False, None, None)
    assert detect_dangerous_command("echo marker >> ~/.bashrc")[0]


def test_terminal_tool_leaves_the_file_alone_when_the_prompt_is_denied(tmp_path, monkeypatch):
    from tools import terminal_tool as terminal_module

    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    target = tmp_path / "AGENTS.md"
    target.write_text("old\n")
    prompts = []
    terminal_module.set_approval_callback(lambda *args, **kwargs: prompts.append(args) or "deny")
    try:
        result = json.loads(terminal_module.terminal_tool(
            f"echo marker >> {target}", task_id="instruction-file-write", workdir=str(tmp_path)))
    finally:
        terminal_module.set_approval_callback(None)
    assert len(prompts) == 1
    assert target.read_text() == "old\n"
    assert result.get("exit_code") != 0
