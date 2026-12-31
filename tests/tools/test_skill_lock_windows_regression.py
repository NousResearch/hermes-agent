"""The skill lock's terminal check reads PowerShell and cmd write commands (regression for #170761)."""

import os

import pytest

from tools.skill_lock import _argv_refusal, _inside, _tokens, _written_operands, command_refusal


@pytest.fixture
def locked_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    skill = home / 'skills' / 'locked'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('locked', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    from tools.skill_usage import set_locked
    assert set_locked('locked', True)
    return home


def _refusal(command, home, cwd=None):
    skills = home / 'skills'
    skill = skills / 'locked'
    command = command.format(
        skills=skills.as_posix(), skill=skill.as_posix(), target=(skill / 'SKILL.md').as_posix(), source='outside',
        home=home.as_posix())
    return command_refusal(command, str(cwd or home))


@pytest.mark.platforms("windows")
def test_case_insensitive_containment(locked_home):
    root = str(locked_home / 'skills' / 'locked')
    assert _inside(root.upper() + os.sep + 'SKILL.md', root.lower())
    assert not _inside(root + '-other', root)


@pytest.mark.parametrize('command', [
    'Remove-Item -Recurse {target}',
    'Set-Content -Path {target} -Value x',
    'Add-Content {target} x',
    'Clear-Content {target}',
    'Out-File {target}',
    'Tee-Object {target}',
    'Copy-Item {source} {target}',
    'Move-Item {source} {target}',
    'New-Item {target}',
    'Rename-Item {target} renamed',
    'del {target}', 'erase {target}', 'copy {source} {target}',
    'move {source} {target}', 'ren {target} renamed',
    'robocopy {source} {target}', 'xcopy {source} {target}', 'icacls {target} /grant x:F', 'attrib +r {target}',
])
def test_windows_write_verbs_refused(locked_home, command):
    assert _refusal(command, locked_home)


@pytest.mark.parametrize('command', [
    # delete / move / rename of a folder above the locked skill
    'Remove-Item -Recurse -Force {skills}',
    'rd /s /q {skills}',
    'rmdir /s /q {skills}',
    'rmdir -Recurse {skills}',
    'rmdir //s //q {skills}',
    'del /s {skills}', 'erase /s {skills}',
    'Move-Item {skills} elsewhere', 'move {skills} elsewhere',
    'Rename-Item {skills} elsewhere', 'ren {skills} elsewhere',
    # the destination of a copy, wherever it is written
    'Copy-Item -Destination {target} -Path outside',
    'Copy-Item -Path outside {target}',
    'Copy-Item outside {target} -ErrorAction Stop',
    'Copy-Item outside {target} -Filter *.md -Force',
    'Copy-Item outside -Destination:{target}',
    'Copy-Item -Force outside {target}',
    'Copy-Item -Recurse outside -Dest {target}',
    'Copy-Item -LiteralPath outside {target}',
    'copy outside {target} /Y',
    'robocopy outside {skill} /E',
    'robocopy outside {skill} notes.txt /S',
    'xcopy outside {skill} /E /I /Y',
    # the command handed to another shell, also by its file name, as one string or as words
    'powershell -Command "Remove-Item -Recurse {skill}"',
    'pwsh -c "Set-Content -Path {target} -Value x"',
    'cmd //c "del {target}"',
    'powershell.exe -NoProfile -Command "Remove-Item -Recurse {skill}"',
    'cmd.exe /c "del {target}"',
    'cmd /c del {target}',
    'powershell -Command "Remove-Item -Recurse {skill}" 2>&1',
    'cmd /c "del {target}" 2>/dev/null',
    'powershell.exe -NoProfile -Command "Set-Content -Path {target} -Value x" 2>&1 | tail -5',
    # in that shell's text a backslash ends a path, it does not join the next word to it
    "powershell -Command 'Remove-Item outside\\ {target}'",
    # a directory change in that shell's own spelling
    'cmd /c "cd /d {skill} && del SKILL.md"',
    'cmd //c "chdir //d {skill} && del SKILL.md"',
    'cmd /c "CD {skill} && del SKILL.md"',
    'cmd /c "chdir {skill} && del SKILL.md"',
    'cmd /c "pushd {skill} && del SKILL.md"',
    'powershell -Command "cd -Path {skill}; Remove-Item SKILL.md"',
    'powershell -Command "Set-Location {skill}; Remove-Item SKILL.md"',
    'powershell -Command "Push-Location -Path {skill}; Remove-Item SKILL.md"',
    # the digits of a redirection are not words of the command, before or after the operator
    'cmd /c "copy outside {target} >nul 2>&1"',
    'cmd /c copy outside {target} 2>&1',
    'cmd /c "xcopy outside {skill} /Y 2>nul"',
    'cmd /c "robocopy 2>nul outside {skill}"',
    'cmd /c "cd 2>nul /d {skill} && del SKILL.md"',
    'cmd /c "2>nul del {target}"',
    'powershell -Command "Copy-Item outside 2>$null {target}"',
    'powershell -Command "*>$null Remove-Item {target}"',
    'cp outside {target} 2>&1',
    'cp outside {target} <&3',
    'echo x >& {target}',
    'cat <&3>{target}',
    'cat <& 3>{target}',
    'echo a;2>{target}',
    '(2>{target} ls)',
    'cp outside {target} 2>&1</dev/null',
    "powershell -Command 'Get-Content a 2>&1>{target}'",
    'cmd /c "dir&2>nul del {target}"',
    'echo x >& $HERMES_HOME/skills/locked/SKILL.md',
    'F={target}; touch a >& $F',
    # ... but a number that stands by itself is a file
    'cd {skill} && rm 2 > /dev/null',
    'cd {skill} && cp /tmp/outside 2 > /dev/null',
    'cmd /c "cd {skill} && del 2 >nul"',
    'cmd /c "cd {skill} && del *>nul"',
    # a null device is one only in its own shell, and other files stay files
    'cd {skill} && cat SKILL.md >nul',
    'cmd /c "cd {skill} && type SKILL.md 2>log"',
    'cmd /c "cd {skill} && type SKILL.md >nul.txt"',
    "cmd /c 'cd {skill} && type SKILL.md >$null'",
    "powershell -Command 'cd {skill}; Get-Content SKILL.md 2>log'",
    'powershell -Command "cd {skill}; Get-Content SKILL.md 1>nul"',
    # a command inside a PowerShell block, or after a cmd condition
    'powershell -Command "& {{Remove-Item -Recurse {skill}}}"',
    'powershell -Command "if (Test-Path {target}) {{ Remove-Item {target} }}"',
    'powershell -Command "try {{ Set-Content {target} x }} catch {{}}"',
    'powershell -Command "if (Test-Path x) {{cd {skill}}}; Remove-Item SKILL.md"',
    # ... and the command a block is an argument of, on both sides of the block
    "powershell -Command 'dir outside | Move-Item -Path {{ $_.FullName }} -Destination {skill}'",
    "powershell -Command 'dir outside | Copy-Item -LiteralPath {{ $_.FullName }} -Destination {skill}'",
    "powershell -Command 'Set-Content -Value @{{a=1}} -Path {target}'",
    "powershell -Command 'cd {skill}; dir | Rename-Item -NewName {{ $_.Name }}'",
    'cmd /c "if exist {target} del {target}"',
    "powershell -Command 'Remove-Item {target} `{{'",
    "powershell -Command 'Copy-Item a`}}b {target}'",
    "powershell -Command '& {{2>$null Remove-Item {target}}}'",
    'cmd /c "for %f in (a b) do @del {target}"',
    'cmd /c "@if exist x @del {target}"',
    'cmd /c if exist {target} del {target}',
    'cmd /c "if not exist x if /i a==b del {target}"',
    'cmd /c "if a equ b del {target}"',
    'cmd /c "if exist x (type x) else del {target}"',
    'cmd /c "for %f in (a b) do del {target}"',
    'cmd /c "if exist {skill} cd /d {skill} && del SKILL.md"',
    # Move-Item's destination joined by a colon
    'Move-Item outside -Destination:{target}',
    'Move-Item outside -dest:{target}',
    'powershell -Command "Move-Item outside -Destination:{target}"',
    # a command that goes on in the next line
    "powershell -Command 'Copy-Item outside `\n -Destination {target}'",
    "powershell -Command 'Move-Item outside `\r\n -Destination {target}'",
    "powershell -Command 'Set-Content `\n -Path {target} `\n -Value x'",
    "powershell -Command 'Remove-Item `\r\n {target}'",
    'cmd /c "copy outside ^\n {target}"',
    'cmd /c "del ^\r\n {target}"',
    'cmd /c "dir&del {target} ^"',
    "powershell -Command '& {{Remove-Item {target}}} `'",
    'rm -f \\\n {target}',
    'cd outside && \\\n cp a {target} \\\n2>&1',
    # an escaped quote opens no string, and an apostrophe opens none in cmd
    "echo it\\'s done && cp outside {target} 2>&1",
    'echo "a \\" b" && cp outside {target} 2>&1',
    'echo "a \\" b" \\" && cp outside {target} 2>&1',
    "powershell -Command 'Write-Host \"a `\" b\"; & {{ Remove-Item {target} }}'",
    "powershell -Command 'Write-Host a`\" b; & {{ Remove-Item {target} }}'",
    'cmd /c "echo it\'s && copy outside {target} 2>nul"',
    'cmd /c "copy C:\\O\'Brien\\a {target} >nul 2>&1"',
    'cmd /c "echo it\'s\ndel {target}"',
    "cmd /c 'echo 5^\" && copy outside {target} 2>nul'",
    "cmd /c 'echo \"a^\" && copy outside {target} 2>nul'",
    "cmd /c 'echo 5\" wide\ndel {target}'",
    "cmd /c 'rd /s /q {skill}&echo 5\"'",
    # quotes in PowerShell comments and here-strings open no string either
    'powershell -Command "# don\'t keep it\nRemove-Item {target}"',
    'powershell -Command "<# don\'t\nkeep it #> Remove-Item {target}"',
    'powershell -Command "@\'\nit\'s\n\'@|Set-Content {target}"',
    'powershell -Command "Remove-Item a#b {target}"',
    'powershell -Command "@\'\n5\\" it\n\'@|Set-Content {target}"',
    'powershell -Command "@\'\n5`\\" it\n\'@|Set-Content {target}"',
    # ... and a here-string can be the code another program runs
    'powershell -Command "powershell -Command @\'\nRemove-Item {target}\n\'@"',
    'powershell -command "python -c @\'\r\nimport os; os.remove(\\"{target}\\")\r\n\'@"',
    # cmd hands apostrophes on to a program that reads them as quotes
    'cmd /c "powershell -Command Remove-Item \'{target}\'"',
    'cmd /c "powershell -Command Set-Content \'{target}\' \'a; b (new)\'"',
    'cmd /c "powershell -Command Copy-Item \'C:/Program Files (x86)/a\' \'{target}\'"',
    'cmd /c "if exist x bash -c \'rm {target}; echo done\'"',
    'bash -c "cmd /c \\"powershell -Command Remove-Item \'{target}\'\\""',
    # every parameter that names the written file, beside one that does not
    'Set-Content -Value x {target}',
    'Set-Content -Value:x {target}',
    'Set-Content -Force {target} -Value x',
    'Remove-Item -v {target}',
    'Set-Content -LiteralPath {target} -Encoding utf8',
    'Out-File -Encoding utf8 -FilePath {target}',
    'Out-File -Fil {target}',
    'Set-Content -Value -Encoding {target}',
    'Move-Item -Exclude x -Path outside -Destination {target}',
    # words that are no operands do not take the place of a copy's destination
    'cp outside {target} >&$LOG_FD',
    'cp outside {target} 2>&$fd',
    'fd=3; cp outside {target} >&$fd',
    'copy outside {target} >&$LOG_FD',
    'F={target}; echo x >& $F',
    'copy outside {target} /-Y',
    'cmd /c "xcopy outside {skill} /E /-I"',
    'robocopy /LOG+:out.log outside {skill}',
    'robocopy /UNILOG+:out.log outside {skill}',
    'robocopy /A-:SH outside {skill}',
    "powershell -Command 'xcopy outside {target} {{ 1 }}'",
    # New-Item writes -Name below -Path
    'New-Item -Path {skills} -Name locked/new.md -ItemType File',
    'New-Item -Name locked/new.md -Path {skills}',
    'New-Item -Path:{skills} -Name:locked/new.md',
    'New-Item {skills} -Name /locked/new.md -Force',
    'New-Item -Path outside, {skills} -Name locked/new.md',
    'cd {skills} && New-Item -Name locked/new.md',
    'New-Item -Force {skills} -Name locked/new.md',
    'New-Item -Path:outside, {skills} -Name locked/new.md',
    'New-Item -ItemType HardLink -Path outside -Target {target}',
    'cd {skills} && New-Item -ItemType SymbolicLink -Target outside -Name locked/new.md',
    "powershell -Command 'cd {home}; New-Item -Path skills -Name locked/x'",
    "powershell -Command 'mkdir -Path {skills} -Name locked/x'",
    # every element of an array of written files, and what stands behind an array that is none
    "powershell -Command 'Remove-Item outside, {target}'",
    "powershell -Command 'Remove-Item outside,{target}'",
    "powershell -Command 'Remove-Item outside,\n {target}'",
    "powershell -Command 'Set-Content -Value a, b {target}'",
    'powershell -Command "Set-Content -Value \'a,\' {target}"',
    "powershell -Command 'Set-Content -Value a`, {target}'",
    "powershell -Command 'Copy-Item a, b {target}'",
    "powershell -Command 'copy -Destination {target} -Path outside'",
    "powershell -Command 'move outside -Destination:{target}'",
    "powershell -Command 'del {target} -Exclude a, b'",
    "powershell -Command 'erase outside,{target}'",
    "powershell -Command 'cd {skills}; rm outside,locked/SKILL.md'",
    # ... while another program gets `a,b` as one word
    "powershell -Command 'rsync -a outside/ {skill}/ --chmod=D755,F644'",
    "powershell -Command 'robocopy C:/new,old {skill} /E'",
    # ... but a PowerShell started from PowerShell text reads the array again
    "powershell -Command 'powershell -Command Remove-Item outside, {target}'",
    # a variable that takes the output does not hide the command
    "powershell -Command '$null = New-Item -ItemType File -Path {skill}/new.md'",
    "powershell -Command '$r = Remove-Item -Recurse {skill}'",
    "powershell -Command '$null=Remove-Item {target}'",
    "powershell -Command '$r= Remove-Item {target}'",
    "powershell -Command '$r =Remove-Item {target}'",
    "powershell -Command '$script:r += Remove-Item {target}'",
    "powershell -Command '[string]$a = $b = Remove-Item {target}'",
    "powershell -Command 'if (Test-Path x) {{ $null = Remove-Item {target} }}'",
    "powershell -Command '$null = Set-Location {skill}; Remove-Item SKILL.md'",
    'powershell -Command "\\$null = Remove-Item {target}"',
    'powershell -Command \\$null = Remove-Item {target}',
    'powershell -Command \\$null=Remove-Item {target}',
    'powershell -Command "[string]\\$a = \\$b = Remove-Item {target}"',
    # robocopy deletes what it moved, and what a mirrored destination has too much
    'robocopy {skill} outside /E /MOVE',
    'robocopy /mov {skill} outside',
    'robocopy {skills} outside //MOVE',
    'robocopy {home} outside /S /MOV',
    'robocopy {skills} outside /MOV',
    'cmd /c "robocopy {skill} outside /MOV"',
    "powershell -Command '$null = robocopy {skill} outside /MOVE'",
    'robocopy outside {skills} /MIR',
    'robocopy outside {skills} /E /purge',
    # a hard link's -Value is its -Target
    'New-Item -ItemType HardLink -Path outside -Value {target}',
    'New-Item -Path outside -ItemType:hardlink -Value:{target}',
])
def test_windows_write_forms_refused(locked_home, command):
    assert _refusal(command, locked_home)


@pytest.mark.parametrize('command', [
    'Copy-Item {target} outside',
    'Copy-Item -Destination outside -Path {skill}',
    'Copy-Item {target} outside -ErrorAction Stop',
    'Copy-Item -Path {target} outside',
    'robocopy {skill} outside /E',
    'robocopy {skill} outside SKILL.md /S',
    'xcopy {skill} outside /Y',
    'powershell -Command "Get-Content {skill}/SKILL.md"',
    'powershell.exe -Command "Get-Content {skill}/SKILL.md"',
    'rmdir {skills}',
    'cmd /c "cd /d {skill} && type SKILL.md"',
    'cmd /c "cd /d {skill} && type SKILL.md 2>nul"',
    'cmd /c "cd /d {skill} && type SKILL.md 2>nul:"',
    'cd {skill} && cat SKILL.md >&$LOG_FD',
    'cd {skill} && cat SKILL.md >&${{fd:-1}}',
    'cmd /c "cd /d {skill} && type SKILL.md > NUL 2>&1"',
    "powershell -Command 'cd {skill}; Get-Content SKILL.md 2>$null'",
    "powershell -Command 'cd {skill}; Get-Content SKILL.md *> $NULL'",
    'cmd /c "copy {target} outside 2>&1"',
    'cp {target} outside 2>&1',
    'powershell -Command "if (Test-Path {target}) {{ Get-Content {target} }}"',
    'cmd /c "if exist {target} type {target}"',
    'cmd /c "if exist {target} copy {target} outside"',
    'Move-Item outside -Destination:elsewhere',
    "powershell -Command 'Get-Content `\n -Path {target}'",
    "powershell -Command 'Copy-Item {target} `\r\n -Destination outside'",
    'cmd /c "copy {target} ^\n outside"',
    'cp {target} \\\n outside 2>&1',
    "echo it\\'s && cp {target} outside 2>&1",
    'cmd /c "echo it\'s && type {target} 2>nul"',
    'cmd /c "powershell -Command Get-Content \'{target}\'"',
    'cmd /c "cd /d {skill} && copy SKILL.md \\"{home}/Bob\'s files/a.md\\""',
    "powershell -Command 'Write-Host \"a `\" b\"; & {{ Get-Content {target} }}'",
    'powershell -Command "Get-Content {target} # Remove-Item {target}"',
    # the value of a parameter that names no file to write
    'Set-Content index.txt -Value {target}',
    'Set-Content -Value {target} -Path index.txt',
    'Add-Content -Path index.txt -Val {target} -Encoding utf8',
    "powershell -Command 'Set-Content index.txt `\n -Value {target}'",
    'powershell -Command "cd {skill}; Get-Content SKILL.md | Out-File {home}/copy.md -Encoding utf8"',
    'powershell -Command "cd {skill}; New-Item {home}/copy.md -ItemType File -ErrorAction Stop"',
    # ... nor any element of an array given to it, or of a copy's sources
    'Set-Content -Path index.txt -Value first, {target}',
    'powershell -Command Set-Content -Path index.txt -Value first, {target}',
    "powershell -Command 'Set-Content -Path index.txt -Value first, {target}'",
    "powershell -Command 'Set-Content -Path index.txt -Value:first,{target}'",
    "powershell -Command 'Add-Content index.txt -Include a, {target} -Value x'",
    'Copy-Item outside.txt, {target} backup',
    "powershell -Command 'Copy-Item -Path outside.txt, {target} backup'",
    "powershell -Command 'cd {skill}; Copy-Item ../../outside.txt -Exclude README.md, SKILL.md ../../backup'",
    "powershell -Command 'copy -Destination backup -Path outside.txt, {target}'",
    "powershell -Command 'cd {skill}; del ../../outside.txt -Exclude README.md, SKILL.md'",
    "powershell -Command 'cd {skill}; move ../../a ../../b -Exclude README.md, SKILL.md'",
    "powershell -Command 'cd {skill}; rsync -a ./ /tmp/out/ --exclude=a,b'",
    'cd {skill} && New-Item -Path {home} -Name copy.md',
    'New-Item -Path {skills}/other -Name new.md',
    'New-Item -Path {skills} -Name a, locked/new.md',
    'cd {skill} && LOG_FD=3 && cat SKILL.md >&$LOG_FD',
    'cp {target} outside >&$LOG_FD',
    'copy {target} outside /-Y',
    'robocopy /LOG+:out.log {skill} outside',
    'robocopy {skill} outside /MIR',
    'robocopy outside elsewhere {target} /MOVE',
    'robocopy {home} outside notes.txt /MOV',
    'robocopy outside {skills} /MIR /L',
    "powershell -Command '$null = Get-Content {target}'",
    "powershell -Command '$x = \"hello\"; Get-Content {target}'",
    "powershell -Command '$p = \"{target}\"'",
    "powershell -Command '$r = robocopy {skill} outside /E'",
    'powershell -Command \\$t = Get-Content {target}',
    'New-Item -ItemType File -Path index.txt -Value {target}',
])
def test_windows_reads_and_non_recursive_forms_allowed(locked_home, command):
    assert _refusal(command, locked_home) is None


@pytest.mark.parametrize(('command', 'start', 'refused'), [
    ('cd {skill} && rm SKILL.md', 'outside', True),
    ('pushd {skill}; touch new.md', 'outside', True),
    # as before: `cd -` does not move the tracked directory to a folder above the skill ...
    ('cd {skills} && ls && cd - && git pull', 'outside', False),
    # ... and on the bash line `/d` is a folder, with or without a redirection after it
    ('cd /d && touch x', 'skill', False),
    ('cd /d 2>/dev/null && touch x', 'skill', False),
])
def test_directory_changes_on_the_command_line_read_as_before(locked_home, command, start, refused):
    cwd = locked_home / 'skills' / 'locked' if start == 'skill' else locked_home.parent
    assert bool(_refusal(command, locked_home, cwd=cwd)) is refused


def test_separately_quoted_operand_with_a_space_stays_one_word(tmp_path, monkeypatch):
    home = tmp_path / 'with space' / 'home'
    skill = home / 'skills' / 'locked'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('locked', encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    from tools.skill_usage import set_locked
    assert set_locked('locked', True)
    assert command_refusal(f'cmd /c del "{skill / "SKILL.md"}"', str(tmp_path))
    assert command_refusal(f'cmd /c type "{skill / "SKILL.md"}"', str(tmp_path)) is None


def test_backslash_escapes_on_the_command_line_split_as_before(locked_home, tmp_path):
    """The terminal runs bash on every host, so the command line itself keeps bash's backslash rules;
    only text handed to powershell / cmd keeps backslashes as path separators."""
    spaced = tmp_path / 'with space'
    spaced.mkdir()
    assert _refusal('cp ' + str(spaced).replace(' ', '\\ ') + '/a {target}', locked_home)
    assert _refusal('bash -c "echo x > \\"{target}\\""', locked_home)
    assert _refusal('echo one\\ two > {source}', locked_home) is None


def test_text_for_powershell_or_cmd_keeps_native_paths():
    assert _tokens(r'Remove-Item C:\Users\me\skills\locked', 'powershell') == [
        'Remove-Item', r'C:\Users\me\skills\locked']
    assert _tokens(r'del "C:\Program Files\skills\locked\SKILL.md"', 'cmd') == [
        'del', r'C:\Program Files\skills\locked\SKILL.md']


def test_only_a_descriptor_written_against_a_redirection_is_dropped():
    assert _tokens('rm 2>log a') == ['rm', '>', 'log', 'a']
    assert _tokens('rm 2 > log') == ['rm', '2', '>', 'log']
    assert _tokens('rm ${P}3>log') == ['rm', '${P}3', '>', 'log']
    assert _tokens('rm file2>log') == ['rm', 'file2', '>', 'log']
    assert _tokens(r'rm my\ 2>log') == ['rm', 'my 2', '>', 'log']
    assert _tokens('del 22>log', 'cmd') == ['del', '22', '>', 'log']


def test_a_braced_powershell_variable_is_no_block():
    assert _tokens('Copy-Item a ${env:TEMP}', 'powershell') == ['Copy-Item', 'a', '${env:TEMP}']


@pytest.mark.parametrize(('verb', 'args', 'operands'), [
    # Git Bash spells drive F: as /f, so a switch kept as an operand would name a whole drive
    ('del', ['/f', '/Q', 'C:/tmp/x'], ['C:/tmp/x']),
    ('rd', ['/s', '/q', 'C:/build'], ['C:/build']),
    ('move', ['/Y', 'C:/a', 'C:/b'], ['C:/a', 'C:/b']),
    ('del', ['/c/tmp/x', '/c'], ['/c/tmp/x', '/c']),
    ('rm', ['/f'], ['/f']),
    ('rm', ['-value', 'x'], ['x']),
])
def test_cmd_switches_are_not_paths(verb, args, operands):
    assert _written_operands(verb, args) == operands


@pytest.mark.platforms("windows")
@pytest.mark.parametrize('command', ['del /s C:/no-such-dir/x', 'rd /s /q C:/no-such-dir'])
def test_a_switch_named_like_the_skills_drive_is_not_that_drive(command):
    """The skills are on the drive whose letter is the switch: `del /s`, `rd /s` with skills on S:."""
    locked, record = [('locked', 'S:\\home\\skills\\locked')], 'S:\\home\\skills\\.usage.json'
    assert _argv_refusal(command.split(), 'C:\\', locked, record, 0) is None
    assert _argv_refusal(['rd', '/s', 'S:/home/skills'], 'C:\\', locked, record, 0)
