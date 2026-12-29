"""pm.extras: anchor availability, ensure_import, ensure_and_bind, and the
spec→extra install shim. Network-free — sync_venv is stubbed at the client
seam used by extras; the engine and worker have separate transaction tests."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import pm
from pm import client
from pm import extras
from tests.fakes.main_era_venv import main_era_venv


# ---- per-extra platform gates ([tool.hermes.extras-platforms]) ----


def test_a_gate_lookup_under_another_tree_never_ungates_this_checkout(monkeypatch, tmp_path):
    # A test (or builder) that points repo_root at a tree without the table used to
    # cache {} for the whole process, so later lookups called every gated extra supported.
    import pm.paths

    monkeypatch.setattr(extras, "_PLATFORM_GATES", None)  # no injected override
    win_arm = {"sys_platform": "win32", "platform_machine": "ARM64"}
    with monkeypatch.context() as patched:
        patched.setattr(pm.paths, "repo_root", lambda: tmp_path)
        assert extras.extra_supported("google-chat", environment=win_arm, importable=lambda _: False) is True
    assert extras.extra_supported("google-chat", environment=win_arm, importable=lambda _: False) is False


def test_a_failed_gate_read_is_retried_not_cached(monkeypatch):
    # A transient read failure must not pin {} for this checkout for the rest of the process.
    from pathlib import Path

    monkeypatch.setattr(extras, "_PLATFORM_GATES", None)
    monkeypatch.setattr(extras, "_GATES_BY_ROOT", {})
    real_open = Path.open
    with monkeypatch.context() as patched:
        def failing_open(self, *a, **kw):
            if self.name == "pyproject.toml":
                raise OSError("transient")
            return real_open(self, *a, **kw)

        patched.setattr(Path, "open", failing_open)
        assert extras._platform_gates() == {}
    assert extras._platform_gates().get("google-chat")


def test_ensure_import_raises_on_gated_off_extra(monkeypatch, synced):
    from packaging.markers import default_environment

    version = default_environment()["python_full_version"]
    monkeypatch.setattr(extras, "_PLATFORM_GATES", {
        "gated-extra": f"python_full_version < '{version}'",
    })
    monkeypatch.setattr(extras, "available", lambda e: False)
    with pytest.raises(pm.InstallError, match="not supported on this platform"):
        extras.ensure_import("gated-extra")
    assert synced == []


def test_sync_refuses_python_gated_extra_before_touching_environment(monkeypatch, tmp_path):
    import importlib
    from pathlib import Path
    from packaging.markers import default_environment

    engine = importlib.import_module("pm.install")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    version = default_environment()["python_full_version"]
    monkeypatch.setattr(extras, "_PLATFORM_GATES", {
        "unavailable-engine": f"python_full_version < '{version}'",
    })
    # Installed caller anchors cannot make a new managed graph compatible.
    monkeypatch.setitem(sys.modules, "unavailable_engine", SimpleNamespace())
    assert extras.extra_supported("unavailable-engine")
    assert not extras.extra_supported("unavailable-engine", importable=lambda _: False)

    def refuse_environment_access(*args, **kwargs):
        pytest.fail("unsupported request reached dependency environment machinery")

    monkeypatch.setattr(engine, "get_package", refuse_environment_access)
    with pytest.raises(pm.InstallError, match="not supported by this Python/platform"):
        engine.sync_venv(["unavailable-engine"], explicit=True)


# (sys_platform, platform_system, platform_machine) of every target the gates are judged on.
_TARGETS = [
    ("linux", "Linux", "x86_64"), ("linux", "Linux", "aarch64"),
    ("darwin", "Darwin", "x86_64"), ("darwin", "Darwin", "arm64"),
    ("win32", "Windows", "AMD64"), ("win32", "Windows", "ARM64"),
    ("android", "Android", "aarch64"),
]


def test_declared_extra_gates_match_dependency_selection():
    import tomllib
    from pathlib import Path
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[2]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    optional = metadata["project"]["optional-dependencies"]
    for system, platform_system, machine in _TARGETS:
        for python in ("3.12", "3.13", "3.14"):
            environment = {**default_environment(), "sys_platform": system,
                           "platform_system": platform_system, "platform_machine": machine,
                           "python_version": python, "python_full_version": python + ".0"}
            for extra in metadata["tool"]["hermes"]["extras-platforms"]:
                selected = any(req.marker is None or req.marker.evaluate(environment)
                               for req in map(Requirement, optional[extra]))
                assert extras.extra_supported(extra, environment=environment,
                                              importable=lambda _: False) == selected, (
                    extra, system, machine, python,
                )


@pytest.mark.parametrize(("system", "base", "e2ee"), [
    ("linux", True, True), ("darwin", True, False), ("win32", True, False), ("android", False, False),
])
def test_matrix_platforms_select_complete_extras(system, base, e2ee):
    """A fresh install needs both PM admission and every package in the extra."""
    import tomllib
    from pathlib import Path
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[2]
    optional = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    environment = {"sys_platform": system}
    for name, supported in (("matrix", base), ("matrix-e2ee", e2ee)):
        assert extras.extra_supported(name, environment=environment, importable=lambda _: False) is supported
        for req in map(Requirement, optional[name]):
            assert (req.marker is None or req.marker.evaluate(environment)) is supported, req


def test_faster_whisper_targets_are_gated(monkeypatch):
    """The local-STT extra's anchor is faster-whisper, which has no win_arm64 or darwin-x64 build.

    An extra whose anchor can never import there must be refused up front: without the gate,
    ensure_import rebuilt the whole dependency environment and still failed the anchor — on every
    status probe, forever. ``voice`` is deliberately NOT gated (its sounddevice/numpy are
    installable on those targets; see the selection test above), so the lazy STT path asks for
    ``stt-whisper``, the extra that carries only faster-whisper.
    """
    monkeypatch.setattr(extras, "_PLATFORM_GATES", None)
    targets = {
        "win32-arm64": {"sys_platform": "win32", "platform_system": "Windows",
                        "platform_machine": "ARM64", "os_name": "nt"},
        "darwin-x64": {"sys_platform": "darwin", "platform_system": "Darwin",
                       "platform_machine": "x86_64", "os_name": "posix"},
        "linux-x64": {"sys_platform": "linux", "platform_system": "Linux",
                      "platform_machine": "x86_64", "os_name": "posix"},
    }
    supported = {
        target: extras.extra_supported("stt-whisper", environment=environment,
                                       importable=lambda _: False)
        for target, environment in targets.items()
    }
    assert supported == {"win32-arm64": False, "darwin-x64": False, "linux-x64": True}


def test_faster_whisper_carriers_pin_av_below_pyav19():
    """faster-whisper 1.2.1 passes ``metadata_errors`` to ``av.open()``, a kwarg
    PyAV 19 removed, so the pair fails every local transcription with a TypeError
    (#135245; fixed upstream in SYSTRAN/faster-whisper#1495, unreleased as of 1.2.1).
    faster-whisper only declares ``av>=11``, so every extra carrying 1.2.1 must
    exact-pin a pre-19 ``av`` under the same platform marker, or the next lock
    refresh resolves the broken pair.
    """
    import tomllib
    from pathlib import Path
    from packaging.requirements import Requirement

    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    optional = pyproject["project"]["optional-dependencies"]
    carriers = {
        extra: [Requirement(req) for req in reqs]
        for extra, reqs in optional.items()
        if any(req.name == "faster-whisper" for req in map(Requirement, reqs))
    }
    assert carriers, "no extra carries faster-whisper: retire this pin and test"
    for extra, reqs in carriers.items():
        fw = next(r for r in reqs if r.name == "faster-whisper")
        if not fw.specifier.contains("1.2.1"):
            continue  # a newer faster-whisper may carry the upstream fix
        av_reqs = [req for req in reqs if req.name == "av"]
        assert len(av_reqs) == 1, f"{extra} must pin av alongside faster-whisper 1.2.1"
        (spec,) = av_reqs[0].specifier
        assert spec.operator == "==", f"{extra}: av must be exact-pinned"
        assert int(spec.version.split(".")[0]) < 19, f"{extra}: av must exclude PyAV 19"
        assert av_reqs[0].marker == fw.marker, f"{extra}: av must share faster-whisper's marker"


def test_plaintext_matrix_never_needs_python_olm(monkeypatch):
    """#62401: only Matrix E2EE needs python-olm, whose vendored libolm builds on Linux only, yet the
    whole ``matrix`` extra was gated to Linux, so macOS could not install plaintext Matrix at all.

    ``matrix`` must be supported on darwin. Wherever it is supported but ``matrix-e2ee`` is not, it
    must select nothing olm-bound, and a working plaintext install there (everything but olm
    imports) must not read as E2EE-capable. Its availability must never depend on olm either, or
    each adapter start would re-sync and still report Matrix missing.
    """
    import tomllib
    from pathlib import Path
    from packaging.markers import default_environment
    from packaging.requirements import Requirement

    monkeypatch.setattr(extras, "_PLATFORM_GATES", None)
    root = Path(__file__).resolve().parents[2]
    matrix = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"]["optional-dependencies"]["matrix"]

    def supported(extra, environment, importable=lambda _anchor: False):
        return extras.extra_supported(extra, environment=environment, importable=importable)

    assert "olm" not in extras._anchors("matrix")
    plaintext_only = []
    for system, platform_system, machine in _TARGETS:
        environment = {**default_environment(), "sys_platform": system,
                       "platform_system": platform_system, "platform_machine": machine}
        assert system != "darwin" or supported("matrix", environment), machine
        if not supported("matrix", environment) or supported("matrix-e2ee", environment):
            continue
        plaintext_only.append((system, machine))
        olm_bound = [str(req) for req in map(Requirement, matrix)
                     if (req.marker is None or req.marker.evaluate(environment))
                     and ("encryption" in req.extras or req.name == "python-olm")]
        assert not olm_bound, (system, machine, olm_bound)
        assert not supported("matrix-e2ee", environment, importable=lambda anchor: anchor != "olm"), (
            system, machine)
    assert plaintext_only, "no target runs Matrix without E2EE, so the olm checks never ran"


@pytest.fixture
def synced(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(client, "sync_venv", lambda x=None: calls.append(list(x or [])))
    return calls



def test_available_missing_module():
    assert extras.available("no-such-extra-anywhere") is False


def test_google_readiness_requires_its_oauth_imports(monkeypatch):
    present = {"googleapiclient", "google.auth", "google_auth_httplib2"}
    monkeypatch.setattr(extras, "_importable", lambda name: name in present)
    assert not extras.available("google")
    present.add("google_auth_oauthlib.flow")
    assert extras.available("google")


def test_available_unknown_extra_uses_underscore_guess(monkeypatch):
    monkeypatch.setitem(sys.modules, "some_new_thing", SimpleNamespace())
    assert extras.available("some-new-thing") is True


def test_ensure_import_noop_when_available(monkeypatch, synced):
    monkeypatch.setitem(sys.modules, "fal_client", SimpleNamespace())
    extras.ensure_import("fal")
    assert synced == []


def test_ensure_import_syncs_when_missing(monkeypatch, synced, tmp_path):
    from pathlib import Path

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(extras, "available", lambda e: False)
    extras.ensure_import("fal")
    assert synced == [["fal"]]


def test_ensure_import_respects_terminal_decline_without_installing(monkeypatch, synced):
    import builtins

    monkeypatch.setattr(extras, "available", lambda _: False)
    monkeypatch.setattr(extras, "missing", lambda _: ["fal_client"])
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    prompts = []
    monkeypatch.setattr(builtins, "input", lambda text: prompts.append(text) or "n")
    with pytest.raises(pm.InstallError, match="declined"):
        extras.ensure_import("fal")
    # Users know the feature, not the Python modules behind it.
    assert "'fal' feature" in prompts[0] and "fal_client" not in prompts[0]
    assert synced == []


def test_ensure_import_scoped_prompt_suppression_is_process_wide_and_restores(monkeypatch, synced):
    import builtins

    monkeypatch.setattr(extras, "available", lambda _: False)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    prompts = []
    monkeypatch.setattr(
        builtins,
        "input",
        lambda text: prompts.append(text) or "n",
    )

    with extras.suppress_interactive_install_prompts():
        assert extras.interactive_install_prompts_suppressed() is True
        extras.ensure_import("fal")

    assert synced == [["fal"]]
    assert prompts == []
    assert extras.interactive_install_prompts_suppressed() is False

    with pytest.raises(pm.InstallError, match="declined"):
        extras.ensure_import("fal")
    assert len(prompts) == 1


def test_a_second_thread_waits_for_this_process_own_install(monkeypatch):
    # A first Anthropic chat: a tool's availability probe starts the install, then the turn needs the same
    # SDK. The turn used to queue on the dependency lock its own process held, and was refused after 10 s.
    import threading
    from concurrent.futures import ThreadPoolExecutor

    installed, installing, turn_asked = threading.Event(), threading.Event(), threading.Event()
    syncs = []

    def available(_extra):
        ready = installed.is_set()
        if installing.is_set():
            turn_asked.set()
        return ready

    def sync(requested):
        syncs.append(requested)
        if len(syncs) > 1:
            raise pm.InstallError("venv", "another Hermes process is installing dependencies")
        installing.set()
        assert turn_asked.wait(30)
        installed.set()

    monkeypatch.setattr(extras, "available", available)
    monkeypatch.setattr(client, "sync_venv", sync)
    with ThreadPoolExecutor(2) as pool:
        probe = pool.submit(extras.ensure_import, "fal")
        assert installing.wait(30)
        turn = pool.submit(extras.ensure_import, "fal")
        turn.result(30)
        probe.result(30)
    assert syncs == [["fal"]]


@pytest.mark.parametrize("failure", [None, "install", "import"])
def test_ensure_and_bind_preserves_target_on_failure(monkeypatch, failure):
    monkeypatch.setattr(extras, "available", lambda _: failure != "install")
    def sync(*args):
        raise pm.InstallError("venv", "install refused")
    monkeypatch.setattr(client, "sync_venv", sync)
    def importer():
        if failure == "import":
            raise ImportError("still broken")
        return {"NAME": 42}
    target = {"existing": "kept"}
    assert extras.ensure_and_bind("fal", importer, target) is (failure is None)
    assert target == ({"existing": "kept", "NAME": 42} if failure is None else {"existing": "kept"})




def test_every_anchor_extra_exists_in_pyproject():
    """Contract: ANCHORS maps real pyproject extras (no orphaned names)."""
    import tomllib
    from pathlib import Path

    py = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    )
    declared = set(py["project"]["optional-dependencies"])
    orphans = set(extras.ANCHORS) - declared
    assert not orphans, f"ANCHORS names extras pyproject does not declare: {sorted(orphans)}"


def test_legacy_selection_carries_extras_the_main_era_venv_lazily_installed(monkeypatch, tmp_path):
    """Migrating a main-era venv must keep opt-in extras it already had (FAL
    image generation, a messaging SDK), or the first PM launch prompts to
    reinstall them. Umbrella and gated-off extras are never carried."""
    monkeypatch.setattr(extras, "_PLATFORM_GATES", {"piper": "python_version < '0'"})
    site = main_era_venv(tmp_path, "fal_client", "telegram")
    (site / "piper").mkdir()
    (site / "google").mkdir()
    (site / "google" / "auth").mkdir()
    (site / "exa_py.cpython-311-x86_64-linux-gnu.so").write_bytes(b"")
    (site / "hindsight_client").mkdir()

    selection = extras.legacy_selection(tmp_path)

    assert selection[0] == "all"
    assert {"fal", "telegram", "vertex", "exa"} <= set(selection)
    assert "messaging" not in selection
    assert "piper" not in selection
    assert "hindsight" not in selection  # Catalog plugin owns this dependency, not a core extra.
    assert extras.legacy_selection(tmp_path / "no-venv") == ["all"]


def test_runtime_marker_evaluation_answers_for_the_given_environment():
    """The delegate really evaluates the marker (in PM's runtime interpreter)."""
    import subprocess
    from pathlib import Path

    helper = Path(extras.__file__).with_name("_marker_eval.py")
    env = '{"sys_platform": "linux"}'
    out = [subprocess.run([sys.executable, str(helper), marker, env], capture_output=True,
                          text=True, timeout=60, check=True).stdout.strip()
           for marker in ("sys_platform == 'linux'", "sys_platform == 'win32'")]
    assert out == ["1", "0"]
