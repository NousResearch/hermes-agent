"""Private-fork policy: only semver-pinned linter substitutions are eligible."""

import re

LINT_WORKFLOW = ".github/workflows/docker-lint.yml"
ALLOWED_PINS = {"hadolint/hadolint-action", "ludeeus/action-shellcheck"}
PIN = re.compile(
    r"( +uses: ([\w.-]+/[\w.-]+)@)([a-f\d]{40})( +# +)(v?\d+\.\d+\.\d+)( *)",
    re.ASCII,
)


def permitted_linter_change(old: str, new: str) -> bool:
    before, after = old.splitlines(keepends=True), new.splitlines(keepends=True)
    if len(before) != len(after):
        return False
    changed = False
    for base_line, head_line in zip(before, after):
        if base_line == head_line:
            continue
        base, head = (PIN.fullmatch(line.rstrip("\n")) for line in (base_line, head_line))
        if not base or not head or base[2] not in ALLOWED_PINS:
            return False
        if (base[1], base[4], base[6]) != (head[1], head[4], head[6]):
            return False
        if base[3] == head[3] or base[5] == head[5]:
            return False
        if base_line.endswith("\n") != head_line.endswith("\n"):
            return False
        changed = True
    return changed
