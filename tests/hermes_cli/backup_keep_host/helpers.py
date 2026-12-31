import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import zipfile
from argparse import Namespace
from pathlib import Path


def _db(path: Path, sessions: list[str]) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO sessions VALUES (?)", [(s,) for s in sessions])


def _ids(path: Path) -> list[str]:
    with sqlite3.connect(path) as conn:
        return sorted(r[0] for r in conn.execute("SELECT id FROM sessions"))


def _write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


DST_CONFIG = ("# Provisioned by Hermes Cloud\nmodel:\n  provider: nous  # host routing\n  default: Hermes-4\n"
              "nous:\n  guest: false\ncron:\n  preflight: true\ndashboard:\n  oauth:\n    client_id: agent:abc\n"
              "display:\n  skin: mono  # my pick\n")


def _backup(monkeypatch, home: Path, out: Path) -> Path:
    from hermes_cli.backup import run_backup
    monkeypatch.setenv("HERMES_HOME", str(home))
    run_backup(Namespace(output=str(out)))
    return out


def _run(monkeypatch, home: Path, archive: Path, **flags):
    from hermes_cli.backup import run_import
    monkeypatch.setenv("HERMES_HOME", str(home))
    return run_import(Namespace(zipfile=str(archive), force=True, **flags))


def _import(monkeypatch, home: Path, archive: Path, **flags) -> None:
    assert _run(monkeypatch, home, archive, **flags) is None


def _undo_point(dst: Path) -> Path:
    return max((dst / "backups").glob("pre-transfer-*.zip"))


def _yaml(path: Path) -> dict:
    import hermes_yaml as yaml
    return yaml.safe_load(path.read_text())


def _tree(root: Path) -> dict[str, str]:
    """Every file the agent owns, by hash (backups and the host's own logs aside)."""
    out = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        # profiles/.deleted/ holds `hermes profile delete`'s tombstones (an undo removes a profile that way).
        if (path.is_file() and rel.parts[0] not in {"backups", "logs"} and not path.name.endswith(".lock")
                and rel.parts[:2] != ("profiles", ".deleted")):
            out[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def _ordered_config_backup(monkeypatch, src, tmp, path, raw, cfg, env_first):
    home = (src / path).parent
    _write(home, "config.yaml", cfg)
    (home / ".env").write_bytes(raw)
    config = (home / "config.yaml").relative_to(src).as_posix()
    with zipfile.ZipFile(_backup(monkeypatch, src, tmp / "src.zip")) as backup:
        members = [(path, backup.read(Path(path).as_posix())), (config, backup.read(config))]
        with zipfile.ZipFile(tmp / "ordered.zip", "w") as archive:
            if home != src:
                archive.writestr("config.yaml", "{}")
            for name, data in members if env_first else reversed(members):
                archive.writestr(name, data)
    return tmp / "ordered.zip"


def _fresh_telegram(home: Path, tmp: Path) -> tuple[bool, str]:
    # Startup can rewrite .env. Call only after checking the bytes left by the import.
    script = """
import json
from hermes_cli.env_loader import load_hermes_dotenv
load_hermes_dotenv(load_external_secrets=False)
from gateway.config import Platform, load_gateway_config
bot = load_gateway_config().platforms.get(Platform.TELEGRAM)
print(json.dumps([bot.enabled, bot.token or ""] if bot else [False, ""]))
"""
    env = {**os.environ, "HOME": str(tmp), "HERMES_HOME": str(home)}
    for key in ("BOT_ENABLED", "HERMES_BOT_ENABLED", "TELEGRAM_BOT_TOKEN", "BOT_TOKEN", "OTHER"):
        env.pop(key, None)
    output = subprocess.check_output([sys.executable, "-B", "-c", script], env=env, encoding="utf-8")
    enabled, token = json.loads(output.splitlines()[-1])
    return enabled, token


def _interrupt_publication(monkeypatch, path, error=KeyboardInterrupt):
    from hermes_cli.backup_keep_host.policy import KeepHostImport

    publish = KeepHostImport.publish

    def inject(self, zf, member, parts, target, mode):
        if target == path:
            raise error("interrupted")
        return publish(self, zf, member, parts, target, mode)

    monkeypatch.setattr(KeepHostImport, "publish", inject)


def _restart_probe(m, profile, tmp):
    from gateway import control_socket
    from hermes_cli import profiles_remove, service_manager
    from hermes_cli.backup_keep_host import policy

    states = []

    class Manager:
        def _run_svc(self, *args):
            pass

        def start(self, slot):
            states.append(_fresh_telegram(profile, tmp))

    m.setattr(policy, "_s6_slot", lambda home: "gateway-default")
    m.setattr(service_manager, "S6ServiceManager", Manager)
    m.setattr(control_socket, "pause_gateway_for_update", lambda home, timeout: {"pausing": True})
    m.setattr(profiles_remove, "wait_profile_unowned", lambda home, timeout: True)
    return states
