"""search_files skips well-known secret names, even when the caller's file_glob names them and
even through the hidden/ignored probes. ``search_secret_globs`` in config.yaml extends or
switches off the list.
"""

import json

import pytest

from tools.file_tools import _get_file_ops, search_tool

MARKER = "zz_marker_for_secret_glob_test"
HIDDEN_ONLY = "zz_hidden_only_marker_for_secret_glob_test"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    d = tmp_path / "proj"
    d.mkdir()
    (d / "ordinary.py").write_text(f"{MARKER}\n")
    (d / "id_helper.py").write_text(f"{MARKER}\n")  # starts with id_, not a key: must stay visible
    stash = d / ".stash"  # a dot-folder holding secret-named files
    stash.mkdir()
    (stash / ".env").write_text(f"{MARKER}\n{HIDDEN_ONLY}\n")
    (stash / "k.pem").write_text(f"{MARKER}\n{HIDDEN_ONLY}\n")
    (stash / "note.txt").write_text(f"{MARKER}\n{HIDDEN_ONLY}\n")  # ordinary hidden file: stays visible
    (d / ".env").write_text(f"{MARKER}\n")  # a dot-file a file_glob can whitelist past rg's hidden skip
    (d / ".env.local").write_text(f"{MARKER}\n")
    (d / "server.key").write_text(f"{MARKER}\n")
    (d / "id_rsa").write_text(f"{MARKER}\n")
    (d / "extra.token").write_text(f"{MARKER}\n")  # not a default secret name
    (d / "vault").mkdir()
    (d / "vault" / "inside.txt").write_text(f"{MARKER}\n")  # not a default secret folder
    for folder in (".ssh", ".aws", ".gnupg"):
        (d / folder).mkdir()
        (d / folder / "anything.txt").write_text(f"{MARKER}\n")
    return d


@pytest.fixture
def ops(tree):
    o = _get_file_ops(task_id="t-secret-globs")
    if not o._has_command("rg"):
        pytest.skip("rg not installed")
    return o


def _config(monkeypatch, value):
    """Make the tool read ``search_secret_globs`` = value from config."""
    import hermes_cli.config as cfg

    real = cfg.load_config_readonly
    monkeypatch.setattr(cfg, "load_config_readonly",
                        lambda *a, **kw: {**real(*a, **kw), "search_secret_globs": value})


def _search(tree, **kw):
    return json.loads(search_tool(pattern=MARKER, path=str(tree), task_id="t-secret-globs", **kw))


def _names(result):
    """File names in a content-search result, whether it lists match dicts or the path-grouped text."""
    paths = [m["path"] for m in result.get("matches", [])]
    paths += [ln for ln in (result.get("matches_text") or "").splitlines()
              if ln and not ln[0].isspace()]
    return sorted({p.rsplit("/", 1)[-1] for p in paths})


SECRET_NAMES = (".env", ".env.local", "k.pem", "server.key", "id_rsa", "anything.txt")
VISIBLE_NAMES = ["extra.token", "id_helper.py", "inside.txt", "ordinary.py"]


def test_control_ordinary_files_still_match(tree, ops):
    assert _names(_search(tree)) == VISIBLE_NAMES


@pytest.mark.parametrize("glob", [".env", ".env.local", "k.pem", "server.key", "id_rsa", "*",
                                  ".*", "**/*", "anything.txt", "*.txt"])
def test_a_file_glob_that_names_a_secret_cannot_bring_it_back(tree, ops, glob):
    r = _search(tree, file_glob=glob)
    assert not set(_names(r)) & set(SECRET_NAMES), (glob, r)
    assert not [m for m in r.get("matches", []) if "/.ssh/" in m["path"] or "/.aws/" in m["path"]
                or "/.gnupg/" in m["path"]], (glob, r)


def test_zero_match_probe_never_names_a_secret(tree, ops):
    # HIDDEN_ONLY sits only in hidden files: the secret-named ones and one ordinary one.
    for glob in (".env", "k.pem"):
        assert ops._zero_match_probe(HIDDEN_ONLY, str(tree), glob) is None
    # control: the same probe still reports the ordinary hidden file
    hint = ops._zero_match_probe(HIDDEN_ONLY, str(tree), None)
    assert hint is not None and "note.txt" in hint and ".env" not in hint and "k.pem" not in hint


def test_hidden_counts_leave_secrets_out_and_keep_ordinary_hidden_files(tree, ops):
    for glob in (None, ".env", "k.pem", "id_rsa"):
        counts = ops.hidden_match_counts(MARKER, str(tree), glob)
        names = {p.rsplit("/", 1)[-1] for p in counts}
        assert not names & set(SECRET_NAMES), (glob, counts)
    got = {p.rsplit("/", 1)[-1] for p in ops.hidden_match_counts(MARKER, str(tree), None)}
    assert got == {"ordinary.py", "id_helper.py", "extra.token", "inside.txt", "note.txt"}


def test_file_name_search_skips_secrets(tree, ops):
    got = ops._search_files_rg("server.key", str(tree), 50, 0)
    assert not [f for f in got.files if f.endswith("server.key")], got
    ctl = ops._search_files_rg("ordinary.py", str(tree), 50, 0)
    assert "ordinary.py" in [f.rsplit("/", 1)[-1] for f in ctl.files], ctl


def test_secret_globs_come_after_the_callers_glob_on_every_rg_path(tree, ops, monkeypatch):
    """The exclusions go after the caller's glob and every other glob on all four rg paths.
    (Plain --glob lets the later glob win. Ripgrep 15 lets an --iglob exclusion win either way,
    so the behaviour tests above hold on their own and this order is an extra guard.)"""
    seen = []
    real = ops._run_rg_bounded

    def spy(words, *a, **kw):
        seen.append(" ".join(words))
        return real(words, *a, **kw)

    monkeypatch.setattr(ops, "_run_rg_bounded", spy)

    def check(cmd, caller_flag):
        assert "--iglob" in cmd, cmd  # the instrument can see the exclusions at all
        callers = cmd.rindex(caller_flag)
        assert callers < cmd.index("--iglob"), cmd
        # every other glob (the prune and protected-folder exclusions) is also before the secrets
        assert cmd.rindex("--glob ") < cmd.index("--iglob"), cmd

    _search(tree, file_glob=".env")  # content search
    check(seen.pop(0), "--glob '.env'")
    ops._zero_match_probe(HIDDEN_ONLY, str(tree), ".env")  # zero-match probe, hidden pass
    hidden_cmds = [c for c in seen if "--hidden" in c]
    assert hidden_cmds
    for cmd in hidden_cmds:
        check(cmd, "--glob '.env'")
    seen.clear()
    ops.hidden_match_counts(MARKER, str(tree), ".env")  # hidden count probe
    check(seen.pop(0), "--glob '.env'")
    ops._search_files_rg("anything", str(tree), 50, 0)  # file-name search: -g is the name glob
    cmd = seen.pop(0)
    assert "--iglob" in cmd and cmd.index(" -g ") < cmd.index("--iglob"), cmd


def test_zero_match_probe_with_no_hidden_pass_still_excludes(tree, ops, monkeypatch):
    """Every probe variant that passes --hidden carries the exclusions."""
    seen = []
    real = ops._run_rg_bounded

    def spy(words, *a, **kw):
        seen.append(" ".join(words))
        return real(words, *a, **kw)

    monkeypatch.setattr(ops, "_run_rg_bounded", spy)
    ops._zero_match_probe(HIDDEN_ONLY, str(tree), None)
    assert any("--hidden" in c and "--iglob" in c for c in seen), seen


def test_config_off_turns_the_list_off(tree, ops, monkeypatch):
    _config(monkeypatch, {"enabled": False})
    # .env is left out: the result filter in file_tools already drops it after the search runs.
    for glob in ("id_rsa", "server.key"):
        r = _search(tree, file_glob=glob)
        assert glob in _names(r), (glob, r)


def test_config_extra_adds_names_and_folders(tree, ops, monkeypatch):
    _config(monkeypatch, {"extra": ["*.token", "vault/"]})
    names = set(_names(_search(tree)))
    assert "extra.token" not in names and "inside.txt" not in names, names
    assert "ordinary.py" in names
    # the defaults still apply next to the extras
    assert not set(_names(_search(tree, file_glob="*"))) & set(SECRET_NAMES)


@pytest.mark.parametrize("bad", [None, "yes", 5, [], {"enabled": "no", "extra": "oops"},
                                 {"extra": [1, None, "", "!ordinary.py"]}])
def test_bad_config_values_keep_the_defaults(tree, ops, monkeypatch, bad):
    _config(monkeypatch, bad)
    r = _search(tree, file_glob="*")
    assert not set(_names(r)) & set(SECRET_NAMES), (bad, r)
    assert "ordinary.py" in _names(_search(tree, file_glob="*.py"))
