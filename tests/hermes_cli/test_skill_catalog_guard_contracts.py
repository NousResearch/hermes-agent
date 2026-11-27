"""Previously surviving guards exercised at their admission and filesystem seams."""
import socket
from contextlib import contextmanager

import pytest

from hermes_cli.skill_catalog import admission, locks, recovery, writer
from hermes_cli.skill_catalog.validation import CatalogError
from tests.hermes_cli.test_skill_catalog_mutations import admitted, operation
from tests.hermes_cli.test_skill_catalog_projection import started


@pytest.mark.platforms('posix')
def test_redirected_claims_document_refuses_while_owner_live(tmp_path):
    with started(tmp_path) as (p, _owner):
        claims = p.directory / 'claims.json'
        saved = claims.read_bytes()
        copy = tmp_path / 'copy.json'
        copy.write_bytes(saved)
        claims.unlink()
        claims.symlink_to(copy)
        try:
            with pytest.raises(CatalogError) as caught:
                p.read()
            assert caught.value.code == 'ownership_state_unavailable'
        finally:
            claims.unlink()
            claims.write_bytes(saved)


@pytest.mark.platforms('posix')
def test_observe_refuses_special_file_without_opening_it(tmp_path, monkeypatch):
    target = tmp_path / 'tree'
    target.mkdir()
    monkeypatch.chdir(target)
    with socket.socket(socket.AF_UNIX) as endpoint:
        endpoint.bind('endpoint')
        with pytest.raises(CatalogError) as caught:
            recovery.observe(target)
        assert caught.value.code == 'review_changed'


def test_observe_refuses_over_budget_tree(tmp_path):
    target = tmp_path / 'tree'
    target.mkdir()
    for index in range(2001):
        (target / f'f{index}').write_bytes(b'x')
    with pytest.raises(CatalogError) as caught:
        recovery.observe(target)
    assert caught.value.code == 'review_changed'


@pytest.mark.parametrize('method', ['acquire', 'recovery_acquire'])
def test_second_permit_refuses_before_reentering_transaction(tmp_path, monkeypatch, method):
    with admitted(tmp_path) as (p, _owner, api, receipt, op):
        first = api.acquire(dict(admission=receipt, operation_id=op))
        original = p.transaction
        @contextmanager
        def reentered(**kwargs):
            raise RuntimeError('second permit entered projection instead of refusing busy')
            yield
        monkeypatch.setattr(p, 'transaction', reentered)
        try:
            with pytest.raises(CatalogError) as caught:
                getattr(api, method)(dict(admission=receipt, operation_id=op))
            assert caught.value.code == 'busy'
            assert api.validate(dict(permit_id=first['permit_id']))
        finally:
            monkeypatch.setattr(p, 'transaction', original)
            api.release(dict(permit_id=first['permit_id']))


def test_committed_local_result_cannot_acquire_second_effect(tmp_path):
    with admitted(tmp_path) as (p, owner, api, receipt, op):
        target = tmp_path / 'skills/new'
        with api.commit(receipt, op) as commit:
            target.mkdir(parents=True)
            (target / 'SKILL.md').write_bytes(b'once')
            commit.settle(operation(owner, op, state='pending', outcome=None))
        before = (p.directory / 'claims.json').read_bytes()
        try:
            with pytest.raises(CatalogError) as caught:
                api.acquire(dict(admission=receipt, operation_id=op))
            assert caught.value.code == 'operation_in_progress'
            assert api._permit is None
            assert (p.directory / 'claims.json').read_bytes() == before
            assert (target / 'SKILL.md').read_bytes() == b'once'
        finally:
            if api._permit is not None:
                api.release(dict(permit_id=api._permit['id']))


def test_install_rechecks_target_after_writer_hold_acquisition(tmp_path, monkeypatch):
    with admitted(tmp_path) as (p, _owner, api, receipt, op):
        real = writer.writer_hold
        target = tmp_path / 'skills/new'
        @contextmanager
        def raced(*args, **kwargs):
            with real(*args, **kwargs):
                target.mkdir(parents=True)
                (target / 'SKILL.md').write_bytes(b'other writer')
                yield
        monkeypatch.setattr(writer, 'writer_hold', raced)
        with pytest.raises(CatalogError) as caught:
            with api.commit(receipt, op):
                pytest.fail('install effect entered after target appeared inside hold')
        assert caught.value.code == 'review_changed'
        assert (target / 'SKILL.md').read_bytes() == b'other writer'
        assert api._permit is None
        assert p.read()['targets'] == {}


@pytest.mark.platforms('posix')
def test_stock_redirect_policy_preserves_symlinked_skills_root(tmp_path, monkeypatch):
    volume = tmp_path / 'volume'
    volume.mkdir()
    (tmp_path / 'skills').symlink_to(volume, target_is_directory=True)
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with admission.generic(tmp_path / 'skills/local'):
        (volume / 'local').mkdir()
        (volume / 'local/SKILL.md').write_bytes(b'stock')
    # The coordinated stock branch after a provider departs uses this exact
    # lexical-key mode too. Both must leave redirect policy to the stock writer.
    with locks.writer_hold(tmp_path, ['other'], validate_redirects=False):
        (volume / 'other').mkdir()
    with pytest.raises(CatalogError):
        with locks.writer_hold(tmp_path, ['local']):
            pytest.fail('provider accepted redirected skill root')
