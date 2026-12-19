"""`find` with both -prune and -delete is refused before it runs: -delete forces depth-first order,
which makes -prune a no-op, so the folders meant to be skipped are emptied too."""

import json

import pytest

from tools.terminal_tool_guards import find_prune_delete_block


@pytest.mark.parametrize("command", [
    "find . -path ./keep -prune -o -name '*.log' -delete",
    "find . -depth -path ./keep -prune -o -name '*.log' -delete",
    "cd build && sudo find . \\( -name node_modules -prune \\) -o -type f -delete",
    "/usr/bin/find /data -path /data/backups -prune -o -mtime +30 -delete; echo done",
    "timeout 60 find src -name vendor -prune -o -name '*.pyc' -delete | tee log",
    "find . -depth -path ./keep -prune \\\n  -o -type f -delete",
    "find . -path ./keep -prune -o -type f -exec test -s {} \\; -delete",
    "{ nice -n 5 gfind . -path ./keep -prune -o -delete>log; }",
    "cat <(find . -depth -name keep -prune -o -delete)",
    "printf '%s\\0' . | xargs -0I {} find {} -depth -path ./keep -prune -o -type f -delete",
    "doas -n find `pwd` -depth -name `basename \"$d\"` -prune -o -type f -delete",
    "find . -path ./keep -prune -o -type f -exec grep -q -f <(printf 'old\\n') {} \\; -delete",
])
def test_prune_with_delete_is_refused(command):
    result = json.loads(find_prune_delete_block(command))
    assert result["status"] == "blocked"
    assert result["exit_code"] == 1
    assert "-prune" in result["error"]


@pytest.mark.parametrize("command", [
    "find . -path ./keep -prune -o -name '*.log' -exec rm -- {} +",
    "find . -path ./keep -prune -o -name '*.log' -print",
    "find . -name '*.log' -delete",
    "echo 'find . -path x -prune -o -delete'",
    "grep -rn -- '-prune' docs/ && find . -name '*.tmp' -delete",
    "fd -prune -delete",
    "find . -name vendor -prune -o -print # preview before -delete",
    "find . -path ./keep -prune -o -type f -exec grep -e -delete {} +",
    "find . -path ./keep -prune -o -print; find . -name '*.tmp' -delete",
    "find $(find . -name keep -prune -o -type d -print) -type f -delete",
    "sudo echo find . -prune -o -delete",
    "find . -type f -name -prune -delete",
    "files=`find . -name keep -prune -o -print`; gone=`find build -name '*.log' -delete -print`",
])
def test_other_find_commands_run(command):
    assert find_prune_delete_block(command) is None
