"""Launcher option table for the pipe-to-shell sink in :mod:`approval.detection.patterns` (moved from there)."""


# Launchers that run their trailing words as a command, with the short/long options that take a
# SEPARATE value word. One shared table made a bare flag (`time -p`, `exec -a x`) swallow the shell
# name as its value; per-launcher rows let `-p` be bare for time/command and valued for sudo.
_PIPE_LAUNCHER_VALUE_FLAGS = {
    "sudo": ("ugUCDhpRrtT", ("user", "group", "other-user", "close-from", "chdir", "host", "prompt",
                             "role", "type", "command-timeout", "chroot")),
    "doas": ("uC", ()),
    # `-S STRING` is the command itself (split into words), never a swallowed value.
    "env": ("uCa", ("unset", "chdir", "argv0")),
    "exec": ("a", ()),
    "command": ("", ()),
    "nohup": ("", ()),
    "nice": ("n", ("adjustment",)),
    "time": ("fo", ("format", "output")),
    "timeout": ("sk", ("signal", "kill-after")),
    "stdbuf": ("ioe", ("input", "output", "error")),
    "busybox": ("", ()),
    "setsid": ("", ()),
    "ionice": ("cnpPu", ("class", "classdata", "pid", "pgid", "uid")),
    # Launchers that run a trailing command word as a program. They were missing here, so a
    # pipe into one of them (`curl URL | xargs sh`) reached the shell without the sink
    # recognising it: the table is the only place that says "this word starts a command".
    # `xargs` reads the pipe and runs the command it is given; `su -c` runs a command as
    # another user; the namespace/cpu launchers run a program in a new namespace or affinity.
    # `xargs` values are attached by convention (`-I{}`), so the bare-flag branch covers those.
    "xargs": ("nPsIdaEI", ("max-args", "max-procs", "replace", "delimiter", "arg-file", "eof",
                          "process-slot-var")),
    # `su -c` takes the COMMAND as the next word, so `-c` must stay a bare flag here (a valued
    # one would swallow the shell name and the sink would never see it).
    "su": ("", ()),
    "unshare": ("U", ("user",)),
    "nsenter": ("turC", ("target", "user", "root", "cwd")),
    "taskset": ("cp", ("cpu-list", "pid", "affinity")),
    "chrt": ("p", ("pid", "rr")),
}


def _pipe_launcher_re(name: str, short: str, long_opts: tuple, ws: str = r"\s") -> str:
    valued = [rf"(?-i:-[^\W{short}\d-]*+[{short}]){ws}++[^\s|;&<>]++"] if short else []
    valued += [rf"--(?:{'|'.join(long_opts)}){ws}++[^\s|;&<>]++"] if long_opts else []
    duration = r"(?:infinity|\d++(?:\.\d++)?(?:e\d++)?|\.\d++)[smhd]?(?=\s)"
    args = "|".join([*valued, r"-[^\s|;&<>]++", r"\w++=[^\s|;&<>]*+", duration])
    return rf"{name}(?:{ws}++(?>{args}))*+"


_PIPE_PATH_PREFIX_RE = r"(?>(?:[a-zA-Z]:)?(?:[.\w~-]*+[/\\])*+)"
_PIPE_WRAPPERS_RE = (
    rf"(?>{_PIPE_PATH_PREFIX_RE}(?:"
    + "|".join(_pipe_launcher_re(n, *f) for n, f in _PIPE_LAUNCHER_VALUE_FLAGS.items())
    + r")\s++)*+"
)
