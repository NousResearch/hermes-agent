"""Completion producers must commit to the same FIFO as human input."""
import os
from pathlib import Path
import subprocess
import sys
from tests.fixtures.child_env import hermes_child_env


def _probe(tmp_path, mode):
    root = Path(__file__).resolve().parents[2]
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env['PYTHONPATH'] = str(root)
    result = subprocess.run([sys.executable, str(root / 'tests/gateway/fixtures/automation_peer.py'),
                             str(tmp_path), mode], env=env, cwd=root, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=200, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout)


def test_terminal_completion_commits_while_ordinary_daemon_model_is_held(tmp_path):
    _probe(tmp_path, 'terminal')


def test_heartbeat_timer_commits_while_ordinary_daemon_model_is_held(tmp_path):
    _probe(tmp_path, 'heartbeat')


def test_stopping_a_loop_drops_its_tick_queued_behind_a_held_turn(tmp_path):
    _probe(tmp_path, 'loop_stop')


def test_replacing_a_loop_drops_the_old_loops_queued_tick(tmp_path):
    _probe(tmp_path, 'loop_replace')
