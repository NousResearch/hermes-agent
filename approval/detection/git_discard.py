"""Git commands that throw work away without asking: forced checkout/switch, mirror and prune pushes.

Read from the argv git receives, so a commit message, a `# comment` or `$(cut -f1 ref)` never counts.
"""

from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE
from approval.detection.shell_commands import read_shell

MIRROR_DESCRIPTION = "git push --mirror/--prune (deletes remote branches missing locally)"
CHECKOUT_DESCRIPTION = "git checkout --force (discards uncommitted changes)"
SWITCH_DESCRIPTION = "git switch --discard-changes (discards uncommitted changes)"
# The force-push rules' keys: a push that forces and deletes branches needs consent for each.
FORCE_PUSH_DESCRIPTIONS = frozenset({
    "git force push (rewrites remote history)", "git force push short flag (rewrites remote history)"})

# Per subcommand: options owning the next word, their short letters, and the shortest unambiguous
# spelling of each long option judged here (git accepts any longer prefix).
_VALUED = {
    "push": {"--push-option", "--repo", "--receive-pack", "--exec"},
    "checkout": {"--orphan", "--conflict", "--pathspec-from-file"},
    "switch": {"--orphan", "--conflict", "--create", "--force-create"},
}
_VALUED_SHORT = {"push": "o", "checkout": "bB", "switch": "cC"}
_LONG = {
    "push": {"--mirror": "--m", "--prune": "--pru", "--dry-run": "--dr"},
    "checkout": {"--force": "--f"},
    "switch": {"--force": "--force", "--discard-changes": "--di"},
}


def _options(subcommand: str, args: list[str]) -> set[str]:
    """The judged long options and short flags in effect; a later `--no-x` cancels `--x`."""
    active: set[str] = set()
    index = 0
    while index < len(args) and args[index] != "--":
        arg = args[index]
        index += 1
        if arg.startswith("--"):
            if arg in _VALUED[subcommand]:
                index += 1
                continue
            spelled = arg.replace("--no-", "--", 1)
            for name, shortest in _LONG[subcommand].items():
                if name.startswith(spelled) and spelled.startswith(shortest):
                    (active.discard if spelled != arg else active.add)(name)
        elif arg.startswith("-"):
            for offset, letter in enumerate(arg[1:], start=2):
                if letter in _VALUED_SHORT[subcommand]:
                    index += offset == len(arg)  # `-b f` owns the next word, `-bf` the rest of this one
                    break
                active.add("--force" if letter == "f" and "--force" in _LONG[subcommand] else "-" + letter)
    return active


def _judge(argv: list[str]) -> tuple[str, bool] | None:
    """``(description, whether it is a mirror push without --prune)`` of one git command that discards work."""
    index = 1
    while index < len(argv) and argv[index].startswith("-"):
        index += 2 if argv[index] in GIT_GLOBAL_OPTIONS_WITH_VALUE else 1
    subcommand, args = "".join(argv[index:index + 1]), argv[index + 1:]
    if subcommand not in _LONG or "--help" in args:
        return None
    active = _options(subcommand, args)
    if "-h" in active:
        return None
    if subcommand == "push":
        rehearsal = active & {"-n", "--dry-run"}
        return (MIRROR_DESCRIPTION, "--prune" not in active) if active & {"--mirror", "--prune"} and not rehearsal else None
    if active & {"--force", "--discard-changes"}:
        return (CHECKOUT_DESCRIPTION if subcommand == "checkout" else SWITCH_DESCRIPTION), False
    return None


def git_discard_findings(command: str) -> dict[str, bool]:
    """Every such finding of the git commands *command* runs, here or over ssh, mapped to whether all of its
    commands are mirror pushes without --prune."""
    if "git" not in command or not any(word in command for word in ("checkout", "switch", "push")):
        return {}
    judged = [finding for _, commands in read_shell(command, remote=True) for launched in commands
              if launched.name == "git" and (finding := _judge(launched.argv))]
    # Losing remote branches is named first: those are other people's work.
    return {d: all(mirror for found, mirror in judged if found == d)
            for d in (MIRROR_DESCRIPTION, CHECKOUT_DESCRIPTION, SWITCH_DESCRIPTION) if any(found == d for found, _ in judged)}


def with_git_discard(command: str, found: str | None) -> str | None:
    """*found*, the first finding of the other rules, or this module's when there is none. A push that also
    deletes branches is named by that, so a saved force-push approval does not cover it."""
    if found is not None and found not in FORCE_PUSH_DESCRIPTIONS:
        return found
    finding = next(iter(git_discard_findings(command)), None)
    return finding if found is None or finding == MIRROR_DESCRIPTION else found
