"""A store that implements ``current_snapshot`` but not ``view_version`` still moves its cache token.

Caches of a profile's secrets (the global auth fallback, the model catalog fingerprint, the free-tier
stamp, the gateway's profile signature) key on ``view_version``. Its default was a constant, so with
a provider that only maintains its snapshot version those caches kept serving old data.
"""

from hermes_secret_port import SecretStoreProvider
from tests.conformance.secrets.reference_view import MemoryViewProvider


class SnapshotOnlyStore(MemoryViewProvider):
    view_version = SecretStoreProvider.view_version  # the ABC's default, not the reference store's own


def test_the_default_view_version_follows_the_installed_snapshot(tmp_path):
    store = SnapshotOnlyStore()
    store.write_view(tmp_path, env_set={"OPENAI_API_KEY": "first"})
    before = store.view_version(tmp_path)
    assert before == store.view_version(tmp_path)
    store.write_view(tmp_path, env_set={"OPENAI_API_KEY": "rotated"})
    assert store.view_version(tmp_path) != before
