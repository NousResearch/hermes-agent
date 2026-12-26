"""Regression for #174202: corrupt model metadata must not break Responses retries."""

import pytest

from gateway.platforms.api_server_response_store import ResponseStore


@pytest.mark.parametrize('corrupt', ['{bad', b'\xff'])
def test_corrupt_model_repairs_metadata_without_forgetting_identity(corrupt):
    store = ResponseStore(db_path=':memory:')
    try:
        key = 'idem:scope:request'
        assert store.bind_request_key(key, 'fingerprint', model='original')
        store.bind_request_admission(key, 'admission')
        created_at = store.request_created_at(key)
        assert store.output_index(key, 'first') == 0
        with store._conn:
            store._conn.execute('UPDATE response_keys SET model_json=? WHERE request_key=?',
                                (corrupt, key))

        assert store.request_model(key, 'fallback') == 'fallback'
        # Repair the label once, just like a migrated key, not on every retry.
        assert store.request_model(key, 'changed-route') == 'fallback'
        assert store.request_key_matches(key, 'fingerprint')
        assert not store.bind_request_key(key, 'different-fingerprint', model='other')
        assert store.request_admission(key) == 'admission'
        assert store.request_created_at(key) == created_at
        assert store.output_index(key, 'first') == 0
        assert store.output_index(key, 'second') == 1
    finally:
        store.close()


def test_request_model_preserves_stored_labels_and_legacy_fallback():
    store = ResponseStore(db_path=':memory:')
    try:
        assert store.request_model('missing', 'fallback') == 'fallback'
        assert store.bind_request_key('original', 'fp', model='original-model')
        assert store.request_model('original', 'changed-route') == 'original-model'
        assert store.bind_request_key('explicit-null', 'fp', model=None)
        assert store.request_model('explicit-null', 'fallback') is None
        assert store.bind_request_key('legacy', 'fp')
        with store._conn:
            store._conn.execute('UPDATE response_keys SET model_json=NULL WHERE request_key=?',
                                ('legacy',))
        assert store.request_model('legacy', 'fallback') == 'fallback'
        assert store.request_model('legacy', 'changed-route') == 'fallback'
    finally:
        store.close()
