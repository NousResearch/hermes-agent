"""Receipt recovery of a dead firer leaves a newer live run's fire claim alone (#152296)."""
from contextlib import asynccontextmanager
import json
import os
import subprocess
import sys

import pytest

from cron import executions, jobs, scheduler_authority


def _dead_firer_execution(job_id: str) -> str:
    """A ``running`` ledger row whose firer process has exited."""
    code = ('from cron.executions import create_execution, mark_execution_running; '
            f'row=create_execution({job_id!r},source="direct"); '
            'mark_execution_running(row["id"]); print(row["id"])')
    done = subprocess.run([sys.executable, '-c', code], env=dict(os.environ),
                          stdout=subprocess.PIPE, text=True, check=True, timeout=60)
    return done.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize('claimed_while_fetching', [False, True])
def test_recovery_waits_for_a_newer_live_claim(tmp_path, monkeypatch, claimed_while_fetching):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with jobs.use_cron_store(tmp_path / 'cron'):
        job = jobs.create_job(prompt='report', schedule='every 1h', deliver='local')
        old = _dead_firer_execution(job['id'])
        params = {'job_id': job['id'], 'request_id': old, 'extra_prompt': None}
        journal = scheduler_authority.journal_path(job['id'], old)
        journal.parent.mkdir(parents=True)
        journal.write_text(json.dumps({'params': params, 'receipt': None}), encoding='utf-8')
        newer = {}

        def claim_newer():
            claimed = jobs.claim_job_for_fire(job['id'], force=True, return_job=True)
            assert claimed
            newer['owner'] = claimed['fire_claim']['by']

        class Peer:
            async def rpc(self, method, **kwargs):
                assert method == 'cron.recover' and kwargs == params
                if claimed_while_fetching and not newer:
                    claim_newer()
                return {'status': 'terminal', 'job': job, 'result': [True, 'report', 'answer', None]}

        @asynccontextmanager
        async def connect():
            yield Peer()

        monkeypatch.setattr('hermes_cli.gateway_client.connect_gateway', connect)
        if not claimed_while_fetching:
            claim_newer()

        for _ in range(2):
            scheduler_authority.reconcile_pending()
            assert jobs.heartbeat_fire_claim(job['id'], expected_owner=newer['owner']), (
                "recovering the dead firer's receipt cleared the live run's fire claim")
            assert journal.exists()
            assert executions.get_execution(old)['status'] == 'running'
            assert jobs.get_job(job['id'])['last_run_at'] is None
            assert not list(jobs._job_output_dir(job['id']).glob('*.md'))

        # The newer run finishes through its own owner-fenced write; the old receipt settles after it.
        assert jobs.mark_job_run(job['id'], True, expected_fire_owner=newer['owner'])
        scheduler_authority.reconcile_pending()
        assert not journal.exists()
        assert executions.get_execution(old)['status'] == 'completed'
