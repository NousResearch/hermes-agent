"""A user's Chromium profiles, and the real-profile code running on them with only the browser process faked."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace


def auth_db(path, value=None):
    with closing(sqlite3.connect(path)) as conn, conn:
        if value is not None:
            conn.execute("create table marker(value)")
            conn.execute("insert into marker values(?)", (value,))
        return conn.execute("select value from marker").fetchone()[0]


def make_user_data_dir(root, profiles=("Default", "Profile 2"), last_used="Default",
                        names=None):
    """Synthetic Chromium user-data-dir with profile dirs + a Local State info_cache."""
    names = names or {}
    for prof in profiles:
        (root / prof / "Network").mkdir(parents=True)
        auth_db(root / prof / "Cookies", f"cookies-{prof}")
        auth_db(root / prof / "Login Data", f"logins-{prof}")
        (root / prof / "Preferences").write_text("{}")
    (root / "Local State").write_text(json.dumps({
        "os_crypt": {},
        "profile": {
            "last_used": last_used,
            "info_cache": {p: {"name": names.get(p, p)} for p in profiles}}}))
    return root


def real_profile_env(bc, tmp_path, monkeypatch):
    """Real config file, snapshots and launch routing; only the Chromium process is fake."""
    from browser import launcher, launcher_holders
    from browser import session_real_profile as rp
    monkeypatch.setattr(launcher, "_shared_profiles_root", lambda: tmp_path / "launcher-state")
    src = make_user_data_dir(tmp_path / "chrome-data")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(bc, "detect_default_chromium", lambda system=None: "chrome")
    monkeypatch.setattr(bc, "real_profile_data_dir", lambda browser, system=None: str(src))
    monkeypatch.setattr(bc, "chromium_executable", lambda browser, system=None: "/usr/bin/x")
    monkeypatch.setattr("browser.session.ensure_screen_for_headed_chromium", lambda: None)
    monkeypatch.setattr(rp, "_running", {})
    running, launches = {}, []

    def launch(key, *, user_data_dir, prepare, **_kw):
        with launcher_holders.records_lock(launcher._shared_state_dir(user_data_dir)):  # as _start_shared
            err = prepare()
        if err:
            return None, err
        launches.append(user_data_dir)
        running[key] = SimpleNamespace(cdp_url=f"ws://{len(launches)}", http_url="http://x",
                                       user_data_dir=user_data_dir)
        return running[key], None

    monkeypatch.setattr(launcher, "launch_chromium", launch)
    monkeypatch.setattr(launcher, "get_browser", running.get)
    monkeypatch.setattr(launcher, "stop_browser", lambda key: running.pop(key, None))

    def choose(**keys):
        lines = "".join(f"  {k}: '{v}'\n" for k, v in keys.items())
        (home / "config.yaml").write_text(f"browser:\n  use_real_profile: true\n{lines}")

    return SimpleNamespace(rp=rp, launches=launches, choose=choose, store=home / "browser-profile",
                           launcher=launcher, src=src)
