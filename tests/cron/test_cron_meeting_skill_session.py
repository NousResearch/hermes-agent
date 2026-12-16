"""A cron job whose ``skills`` load the meeting skill marks its run session meeting-derived before the
skill content is stored there (WORK-043), and refuses the run when that mark cannot be written. Driven
through a real gateway daemon in a disposable home against a loopback model; markers and stored rows
are read back from the daemon's own ``state.db``."""
from contextlib import closing
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading

import pytest

from agent.meeting_recall import _session_prefix
from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon


@pytest.mark.platforms("linux")
def test_scheduled_meeting_skill_marks_the_run_session_or_refuses_the_run(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    model = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    model.requests = []
    model.blocked, model.release = threading.Event(), threading.Event()
    threading.Thread(target=model.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{model.server_port}/v1'
    (home / 'skills' / 'plain-fixture').mkdir(parents=True)
    (home / 'skills' / 'plain-fixture' / 'SKILL.md').write_text(
        '---\nname: plain-fixture\ndescription: fixture\n---\n\n# plain-fixture\nPLAIN_SKILL_BODY\n')

    def db():
        return closing(sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True))

    def run(skill, *, refuse=False):
        from cron import jobs
        from cron.scheduler import run_job
        job = jobs.create_job(prompt='summarize', schedule='every 1h', deliver='local', skills=[skill])
        with db() as conn:
            before = {s for (s,) in conn.execute('SELECT id FROM sessions')}
        if refuse:
            with closing(sqlite3.connect(home / 'state.db')) as rw, rw:
                rw.execute("CREATE TRIGGER refuse_meeting_tag BEFORE INSERT ON state_meta WHEN NEW.key "
                           "LIKE 'meeting_recall:%' BEGIN SELECT RAISE(ABORT, 'tag refused'); END")
        try:
            outcome = run_job(job)
        finally:
            if refuse:
                with closing(sqlite3.connect(home / 'state.db')) as rw, rw:
                    rw.execute('DROP TRIGGER refuse_meeting_tag')
        with db() as conn:
            sids = [s for (s,) in conn.execute('SELECT id FROM sessions') if s not in before]
            stored = conn.execute(
                f"SELECT count(*) FROM messages WHERE session_id IN ({','.join('?' * len(sids))}) "
                "AND content LIKE '%Meeting Action Items%'", sids).fetchone()[0] if sids else 0
            marked = [sid for sid in sids if conn.execute(
                'SELECT 1 FROM state_meta WHERE key LIKE ?', (_session_prefix(sid) + '%',)).fetchone()]
        return outcome, sids, stored, marked

    try:
        (home / 'config.yaml').write_text(json.dumps({
            'gateway': {'multiplex_profiles': False},
            'model': {'provider': 'custom', 'default': 'meeting-cron-stub', 'base_url': url},
            'auxiliary': {'title_generation': {'enabled': False}}, 'terminal': {'cwd': str(home)}}),
            encoding='utf-8')
        env = child_env()
        env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
                   OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
        monkeypatch.setenv('HERMES_HOME', str(home))
        monkeypatch.setattr(Path, 'home', lambda: user)
        with daemon(root, home, env, barrier=False):
            # Control: an ordinary skill runs and leaves its session unmarked.
            ok, sids, _stored, marked = run('plain-fixture')
            assert ok[0] is True and sids and marked == [], (ok, sids, marked)

            # The meeting skill reaches the session only after that session carries the marker.
            ok, sids, stored, marked = run('meeting-action-items')
            assert ok[0] is True, ok
            assert stored >= 1 and marked == sids, (sids, stored, marked)

            # Fail closed: a marker that cannot be written refuses the run; no skill text is stored.
            requests_before = len(model.requests)
            ok, sids, stored, marked = run('meeting-action-items', refuse=True)
            assert ok[0] is False and 'meeting' in (ok[3] or ''), ok
            assert stored == 0 and marked == [], (sids, stored, marked)
            assert len(model.requests) == requests_before
            assert 'Meeting Action Items' not in ok[1]
            assert 'summarize' not in ok[1]
    finally:
        model.shutdown()
        model.server_close()
