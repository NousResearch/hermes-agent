"""The checkout's project ``.env`` is read the same under either store.

A project ``.env`` (the checkout's, ``load_hermes_dotenv(project_env=...)``) is never a profile's file,
so a store that keeps profile secrets off disk must neither replace it nor be asked for the
checkout's view. ``resolve_project_dotenv`` (the dashboard password command's preview of that load)
must agree with the load, including that the store's view fills the profile layer.
"""

import os

import pytest

from tests.agent.test_secret_layer_precedence import profile_store as _profile_store

profile_store = _profile_store


def _checkout(tmp_path, text):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text(text, encoding="utf-8")
    return checkout / ".env"


def test_project_dotenv_keys_load_under_either_store(profile_store, tmp_path, monkeypatch):
    home, seed = profile_store
    seed({"PROFILE_KEY": "profile"})
    project_env = _checkout(tmp_path, "PROJECT_ONLY_KEY=from-project\n")
    monkeypatch.delenv("PROJECT_ONLY_KEY", raising=False)
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, project_env=project_env, load_external_secrets=False)
    assert os.environ["PROJECT_ONLY_KEY"] == "from-project"
    assert os.environ["PROFILE_KEY"] == "profile"


def test_the_project_dotenv_preview_matches_the_load_under_either_store(profile_store, tmp_path, monkeypatch):
    home, seed = profile_store
    seed({"SHARED_KEY": "profile"})
    project_env = _checkout(tmp_path, "PROJECT_ONLY_KEY=from-project\nSHARED_KEY=from-project\n")
    for name in ("PROJECT_ONLY_KEY", "SHARED_KEY"):
        monkeypatch.delenv(name, raising=False)
    from hermes_cli.env_loader import resolve_project_dotenv
    preview = resolve_project_dotenv(project_env, home)
    assert preview == {"PROJECT_ONLY_KEY": "from-project"}  # the profile layer keeps SHARED_KEY


def test_a_checkout_at_the_profile_home_publishes_no_raw_line_under_a_store(profile_store, monkeypatch):
    """With the checkout at HERMES_HOME the project .env is the profile's own file: under a store its
    layer is the store's view, so a raw line the store does not hold is never published, by the load
    or the preview."""
    home, seed = profile_store
    seed({"PROFILE_KEY": "profile"})
    import hermes_secret_routing as routing
    store = routing.routed_provider() is not None
    env_file = home / ".env"
    with env_file.open("a", encoding="utf-8") as fh:
        fh.write("STALE_FILE_ONLY_KEY=raw-line\n")
    monkeypatch.delenv("STALE_FILE_ONLY_KEY", raising=False)
    from hermes_cli.env_loader import load_hermes_dotenv, resolve_project_dotenv
    assert ("STALE_FILE_ONLY_KEY" in resolve_project_dotenv(env_file, home)) is False
    load_hermes_dotenv(hermes_home=home, project_env=env_file, load_external_secrets=False)
    assert os.environ.get("STALE_FILE_ONLY_KEY") == (None if store else "raw-line")


def test_a_hard_linked_project_dotenv_is_still_the_profile_file_after_the_sanitizer(profile_store, tmp_path, monkeypatch):
    """The sanitizer rewrites a UTF-16 .env in place, which breaks a hard link: the alias is judged first."""
    home, seed = profile_store
    seed({"PROFILE_KEY": "profile"})
    import hermes_secret_routing as routing
    store = routing.routed_provider() is not None
    env_file = home / ".env"
    existing = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    env_file.write_bytes(("\ufeff" + existing + "STALE_FILE_ONLY_KEY=raw-line\n").encode("utf-16-le"))
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    try:
        os.link(env_file, checkout / ".env")
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem cannot create hard links")
    monkeypatch.delenv("STALE_FILE_ONLY_KEY", raising=False)
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, project_env=checkout / ".env", load_external_secrets=False)
    assert os.environ.get("STALE_FILE_ONLY_KEY") == (None if store else "raw-line")


def test_a_project_dotenv_symlink_loop_is_absent_under_either_store(profile_store, tmp_path):
    """A looping link at the optional project .env is skipped, as main skips it (``exists()`` is False);
    before Python 3.13 resolving it raised RuntimeError."""
    home, seed = profile_store
    seed({"PROFILE_KEY": "profile"})
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    try:
        (checkout / ".env").symlink_to(".env")
    except (OSError, NotImplementedError):
        pytest.skip("this platform or account cannot create symlinks")
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, project_env=checkout / ".env", load_external_secrets=False)
    assert os.environ["PROFILE_KEY"] == "profile"
