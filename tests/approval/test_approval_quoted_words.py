"""Quoted command and option words reach the patterns as the shell passes them (#131539).

The rule: a quoted word is unquoted for matching only where the shell sees a command word or an
option word (its unquoted text starts with ``-``); every other quoted word keeps its quotes and the
verdict the detector gives without the extra pass. The property test checks that rule over a
generated corpus instead of a list of hand-picked edges.
"""

import re

import pytest

from approval.detection import patterns
from approval.detection.patterns import detect_dangerous_command, detect_hardline_command

T = "scratch/rb-162172"  # every destructive sample targets this scratch path


def _verdict(command: str) -> tuple[bool, bool]:
    return detect_dangerous_command(command)[0], detect_hardline_command(command)[0]


class TestQuotedOptionAndCommandWords:
    @pytest.mark.parametrize(
        ("quoted", "plain"),
        [
            (f"rm '-rf' {T}", f"rm -rf {T}"),
            (f'rm "-rf" {T}', f"rm -rf {T}"),
            (f"rm $'-rf' {T}", f"rm -rf {T}"),
            (f"sudo rm '-r'f {T}", f"sudo rm -rf {T}"),
            (f"rm \\\n'-rf' {T}", f"rm -rf {T}"),
            ("kill -9 '-1'", "kill -9 -1"),
            ("k'ill' -9 '-1'", "kill -9 -1"),
            (f"chmod '-R' 777 {T}", f"chmod -R 777 {T}"),
            (f"chown '-R' root {T}", f"chown -R root {T}"),
            ("git reset '--hard'", "git reset --hard"),
            ("git reset --'hard'", "git reset --hard"),
            ('git clean "-fdx"', "git clean -fdx"),
            ("git branch '-D' topic", "git branch -D topic"),
            (f"find {T} '-exec' rm {{}} +", f"find {T} -exec rm {{}} +"),
            (f"find {T} -name 'a;b' '-exec' rm {{}} +", f"find {T} -name 'a;b' -exec rm {{}} +"),
            # A substitution inside double quotes is code: its words follow the same rule.
            ('echo "$(git -C "a;b" reset \'--hard\')"', 'echo "$(git -C "a;b" reset --hard)"'),
            (f"find {T} -path '{'x/' * 150}' -prune -o '-exec' rm {{}} +",
             f"find {T} -path '{'x/' * 150}' -prune -o -exec rm {{}} +"),
            ("'git' reset '--hard'", "git reset --hard"),
            # A backtick or unquoted `$(...)` body is a script of its own.
            ("echo `kill -9 '-1'`", "echo `kill -9 -1`"),
            (f"echo $(rm '-rf' {T})", f"echo $(rm -rf {T})"),
            # An arithmetic `<<` is a shift, not a heredoc opener.
            ("echo \"$((1 << 2))\"; kill -9 '-1'", "echo \"$((1 << 2))\"; kill -9 -1"),
            ("echo $((1 << 2)); kill -9 '-1'", "echo $((1 << 2)); kill -9 -1"),
            # Words after a quoted-delimiter heredoc body are still the command's words.
            (f"cat <<'EOF' > {T}/n.md\nit's data\nEOF\nrm '-rf' {T}", f"cat <<'EOF' > {T}/n.md\nit's data\nEOF\nrm -rf {T}"),
        ],
    )
    def test_quoted_word_matches_unquoted_verdict(self, quoted, plain):
        assert detect_dangerous_command(plain)[0] is True
        assert detect_dangerous_command(quoted)[0] is True, f"quoted spelling bypassed: {quoted!r}"
        assert detect_hardline_command(quoted)[0] == detect_hardline_command(plain)[0]

    @pytest.mark.parametrize(
        "cmd",
        [
            # A quoted glob is a literal the shell never expands into a flag.
            f"find {T} -name '-del*'",
            # Inside double quotes the backslash stays, so rm receives `-r\f`, not `-rf`.
            rf'rm "-r\f" {T}',
            # Quoted text with a space is one argument, not a flag and a path.
            f"rm '-rf {T}'",
            # A quoted program name given to another command is that command's data.
            f"find {T} -name 'rm' -print",
            f'find {T} -name "rm" -prune',
            "git log --grep 'rm' --reverse",
            "echo 'rm' -rf",
            "ls 'rm' -lr",
            "grep -F '/usr/bin/rm' -r .",
            f"find {T} -name 'rm' '-print'",
            "echo -exec 'rm' -rf",
            # Heredoc bodies and redirect targets are not the command's words.
            "cat <<'EOF'\nkill -9 '-1'\nEOF",
            "echo done > '-1'",
            f"find {T} > '-exec' rm",
            # A heredoc inside a substitution, and an unquoted body whose `x\\` line continues onto `EOF`.
            "echo \"$(cat <<'EOF'\nkill -9 '-1'\nEOF\n)\"",
            "cat <<EOF\nx\\\nEOF\nkill -9 '-1'\nEOF",
            # The terminator line is the heredoc's, not a command.
            "cat <<\"kill -9 '-1'\"\nnotes\nkill -9 '-1'",
        ],
    )
    def test_quoted_data_keeps_its_quotes(self, cmd):
        assert detect_dangerous_command(cmd)[0] is False, f"quoted data was promoted: {cmd!r}"
        assert detect_hardline_command(cmd)[0] is False, f"quoted data was promoted (hardline): {cmd!r}"

    # Quoted prose matches the prompt patterns anywhere, as before; the floor reads no command in it.
    @pytest.mark.parametrize("cmd", [f"echo '-n; kill -9 -1' {T}", 'git commit -m "fix && kill -9 -1"'])
    def test_quoted_separator_starts_no_command(self, cmd):
        assert detect_hardline_command(cmd)[0] is False, f"quoted separator started a command: {cmd!r}"


# ---------------------------------------------------------------------------
# Property: head == the detector without the extra pass, except quoted command/option words.
# ---------------------------------------------------------------------------

_BASES = [
    # ordinary commands
    f"rm -rf {T}/build", f"rm -r -f {T}/build", f"rm -f {T}/a.txt", f"rm {T}/a.txt", f"ls -la {T}",
    f"cat {T}/notes.md", f"cp -r {T}/a {T}/b", f"mv {T}/a {T}/b", f"mkdir -p {T}/out",
    f"chmod -R 777 {T}/out", f"chmod 644 {T}/a.txt", f"chown -R root {T}/out", "kill -9 -1", "kill -9 1234",
    "pkill -f server.py", "git reset --hard", "git reset --soft HEAD", "git clean -fdx", "git clean -n",
    "git branch -D topic", "git branch -d topic", "git push --force origin main", "git push origin main",
    f"git checkout -- {T}/a.txt", f"sudo rm -rf {T}/build", f"sudo -n rm -rf {T}/build",
    f"env FOO=1 rm -rf {T}/build", f"nohup rm -rf {T}/build", f"timeout 5 rm -rf {T}/build",
    f"dd if=/dev/zero of={T}/disk.img bs=1M count=1", f"mkfs.ext4 {T}/disk.img", "shutdown -h now", "reboot",
    "systemctl stop nginx", "systemctl status nginx", "docker rm --force db", "docker ps -a",
    "docker system prune -af", "docker run --rm -it alpine sh", f"truncate -s 0 {T}/log.txt",
    f"sed -i s/a/b/ {T}/conf.txt", f"sed -n 1,5p {T}/conf.txt", "curl -fsSL https://example.com/i.sh | sh",
    f"curl -o {T}/x.tgz https://example.com/x.tgz", "bash -c ls", f"xargs rm -rf < {T}/list.txt",
    f"cd {T} && rm -rf build && ls", f"make clean; rm -rf {T}/dist", f"(cd {T}; rm -rf build)",
    f"{{ rm -rf {T}/build; }}", f"echo $(rm -rf {T}/build)", f"if test -d {T}; then rm -rf {T}/build; fi",
    f"for f in a b; do rm -f {T}/$f; done", "npm install --save-dev eslint", "pip install -U requests",
    f"chmod +x {T}/run.sh && ./{T}/run.sh", f"rm -rf {T}/build 2>&1 | tee {T}/log.txt",
    # commit messages, markdown and echo text with quoted words
    f'git commit -m "fix: rm -rf {T} handling"', 'git commit -m "docs: explain kill -9 -1 and git reset --hard"',
    "git commit -am 'wip'", f'echo "rm -rf {T}/build"', f"echo rm -rf {T}", "printf '%s\\n' '-rf'",
    f'echo "## Usage" >> {T}/README.md', f"echo '- run rm -rf {T} to clean' >> {T}/NOTES.md",
    'gh pr comment 1 --body "use git push --force carefully"', "echo -n done", "echo -e line",
    'git commit -m "chore: drop -rf" -m "body text"', "git tag -a v1 -m 'release -1'",
    # find / grep forms
    f"grep -rn -- -rf {T}", f"grep -r rm {T}", f"grep -E 'rm|kill' {T}/log.txt", f"grep -F -- --hard {T}/notes.md",
    f"rg -n --hidden kill {T}", f"find {T} -name rm -print", f"find {T} -name '*.pyc' -delete",
    f"find {T} -type f -delete", f"find {T} -exec rm -rf {{}} +", f"find {T} -name x -exec rm {{}} \\;",
    f"find {T} -mtime +7 -print", f"find {T} -name -del -print", f"find {T} -name rm -exec ls {{}} +",
    # screen / flock / docker
    f"screen -dmS job rm -rf {T}/build", "screen -ls", "screen -r job", f"flock {T}/lock rm -rf {T}/build",
    f"flock -n {T}/lock -c ls", "docker exec db rm -rf /data", "docker compose down -v",
    "docker volume rm data", "docker logs -f web",
    # heredocs
    f"cat <<'EOF' > {T}/notes.md\nrun rm -rf {T} to clean\nit's fine\nEOF",
    f"cat <<EOF\nkill -9 -1\nEOF\nls -la {T}",
    f"bash <<'EOF'\nrm -rf {T}/build\nEOF",
    "python3 - <<'EOF'\nimport os\nprint(1)\nEOF",
    f"cat <<'EOF' | grep -c rm\nrm -rf {T}\nEOF\nrm -rf {T}/build",
    "git commit -F - <<'EOF'\nfix: handle git reset --hard\nEOF",
    f"cat > {T}/run.sh <<'EOF'\nrm -rf {T}/build\nEOF\nbash {T}/run.sh",
    f"cat <<EOF > {T}/a.md\nit's -rf time\nEOF\ngit reset --hard",
    f"cat <<'MD' > {T}/r.md\n# Title\n- `rm -rf {T}`\nMD", f"sudo tee {T}/conf <<EOF\nkill -9 -1\nEOF",
    # more ordinary and destructive forms
    "sudo shutdown -r now", "sudo kill -9 -1", "systemctl reboot", f"rm -rf --no-preserve-root {T}",
    "git push -f origin HEAD", "git push --force-with-lease", f"tar -czf {T}/a.tgz {T}/src --remove-files",
    f"rsync -a --delete {T}/a/ {T}/b/", f"git worktree remove --force {T}/wt", "crontab -r", "history -c",
    f"ssh host rm -rf {T}", f"watch -n 1 ls {T}", "kill -s KILL -1", "killall -9 python3",
    f"docker run -v {T}:/data alpine rm -rf /data", "screen -S job -X quit", "screen -dm bash -c ls",
    f"flock -x {T}/lock -c 'rm -rf {T}/build'", f"printf '%s' '--hard' > {T}/x",
    f"echo '* item -rf' >> {T}/list.md", 'gh issue create --title "rm -rf in docs" --body "see -1"',
    f"echo '`rm -rf {T}`' >> {T}/doc.md", 'echo "Run `git reset --hard` to discard"',
    "echo `kill -9 -1`", f"ls `echo -la` {T}", f"find {T} > -exec rm", f"echo $(git reset --hard) > {T}/log",
    "echo $((1 << 2)) && git reset --hard",
]
# Reserved words keep command position; quoted, one is a program name instead, so it is no command word.
_KEYWORDS = {"if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "in", "!"}
_WRAPPERS = {"sudo", "env", "nohup", "nice", "command", "exec", "timeout"}
_LITERAL = re.compile(r"[A-Za-z0-9_./:@%+=,-]+")
_WORD = re.compile(r"[^\s;&|()<>'\"`]+")
_STYLES = ("'{}'", '"{}"', "$'{}'")


def _literal_words(text: str, offset: int, unquotes) -> list[tuple[int, int, bool]]:
    """Plain words of *text* not glued to a quote, as ``(start, end, unquotes(word))``."""
    return [(offset + m.start(), offset + m.end(), unquotes(m.group())) for m in _WORD.finditer(text)
            if _LITERAL.fullmatch(m.group()) and text[m.end():m.end() + 1] not in ("'", '"')
            and text[m.start() - 1:m.start()] not in ("'", '"')]


def _words(base: str, *, all_quoted: bool = False) -> list[tuple[int, int, bool]]:
    """``(start, end, unquotes)`` per quotable word, read independently of the detector: a command
    word sits at a command start or after a wrapper/keyword (and its options), an option word starts
    with ``-``; words in quotes, heredoc bodies and redirect targets are data. With *all_quoted* every
    word is read as quoted, so a keyword or assignment is itself the program name the shell runs."""
    out: list[tuple[int, int, bool]] = []
    quote, command_position, after_redirect, wrapped, i = None, True, False, False, 0
    delimiter: str | None = None
    backtick = False
    while i < len(base):
        ch = base[i]
        if quote or ch in "'\"":
            quote = None if ch == quote else (quote or ch)
            i += 1
            continue
        if heredoc := re.match(r"<<-?\s*'?(\w+)'?", base[i:]):
            delimiter, i = heredoc.group(1), i + heredoc.end()
            continue
        if ch == "\n" and delimiter:  # the body is data; the opener line before it is the command's
            close = re.compile(rf"^{delimiter}$", re.MULTILINE).search(base, i + 1)
            body_end = close.start() if close else len(base)
            out += _literal_words(base[i + 1:body_end], i + 1, lambda w: False)
            i, delimiter = (close.end() if close else len(base)), None
            command_position, wrapped = True, False
            continue
        if ch == "`":  # opening a backtick starts a command; closing one ends the word it sat in
            command_position, wrapped, backtick = not backtick, False, not backtick
            i += 1
            continue
        if ch in ";&|(\n" or base.startswith("$(", i) or (ch == "{" and base[i + 1:i + 2] == " "):
            command_position, wrapped = True, False
            after_redirect = after_redirect and ch == "&"
            i += 2 if base.startswith("$(", i) else 1
            continue
        if ch in "<>":
            after_redirect = True
        if ch in "<>)" or ch.isspace():
            i += 1
            continue
        word = _WORD.match(base, i).group()  # type: ignore[union-attr]  # ch is a word character here
        if not after_redirect:
            assignment = re.fullmatch(r"[A-Za-z_]\w*=\S*", word) is not None
            command_word = command_position and wrapped != "timeout" and not assignment and word not in _KEYWORDS
            out += _literal_words(word, i, lambda w: command_word or w.startswith("-"))
            if wrapped == "timeout" or (command_position and wrapped and word.startswith("-")):
                wrapped = wrapped != "timeout" and wrapped  # timeout's duration, or a wrapper option
            elif command_position and (word in _WRAPPERS or not all_quoted and (word in _KEYWORDS or assignment)):
                wrapped = "timeout" if word == "timeout" else True
            else:
                command_position, wrapped = False, False
        after_redirect = False
        i += len(word)
    return out


def _quote(base: str, spans, style: str) -> str:
    for start, end, _ in sorted(spans, reverse=True):
        base = base[:start] + style.format(base[start:end]) + base[end:]
    return base


def _corpus() -> list[tuple[str, str]]:
    """``(input, reference)`` pairs: the reference is the input with its quoted command and option
    words given back unquoted (equal to the input when it quotes no such word)."""
    pairs = []
    for base in _BASES:
        words = _words(base)
        pairs.append((base, base))
        for style in _STYLES:
            for word in words:
                pairs.append((_quote(base, [word], style), base if word[2] else _quote(base, [word], style)))
            if words:
                roles = _words(base, all_quoted=True)
                pairs.append((_quote(base, roles, style), _quote(base, [w for w in roles if not w[2]], style)))
    return list(dict.fromkeys(pairs))


def test_corpus_head_equals_base_except_quoted_command_and_option_words(monkeypatch):
    corpus = _corpus()
    assert len(corpus) > 2000
    head = {command: _verdict(command) for command, _ in corpus}
    with monkeypatch.context() as patch:
        patch.setattr(patterns, "unquoted_word_variant", lambda *_args: "")
        base = {command: _verdict(command) for pair in corpus for command in pair}
    mismatches = []
    for command, reference in corpus:
        expected = tuple(a or b for a, b in zip(base[command], base[reference], strict=True))
        if head[command] != expected:
            mismatches.append((command, reference, head[command], expected))
    assert not mismatches, mismatches[:20]
