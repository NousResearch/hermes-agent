"""Audio cache: LRU eviction, TTL expiry, sensitive bypass."""

from tests.waiting import wait_until

from tts_hub.cache import AudioCache


def wav_bytes(n=100):
    return b"RIFF" + b"\x00" * n


class TestCacheBasics:
    def test_put_then_get(self, hub_home):
        c = AudioCache(hub_home, max_bytes=10_000, ttl_days=7)
        src = hub_home / "a.mp3"
        src.write_bytes(wav_bytes())
        c.put("k1", src)
        hit = c.get("k1")
        assert hit is not None and hit.exists()

    def test_miss(self, hub_home):
        assert AudioCache(hub_home, 10_000, 7).get("nope") is None

    def test_sensitive_bypasses_store(self, hub_home):
        c = AudioCache(hub_home, 10_000, 7)
        src = hub_home / "s.mp3"
        src.write_bytes(wav_bytes())
        c.put("secret", src, sensitive=True)
        assert c.get("secret") is None


class TestLRU:
    def test_least_recently_used_evicted(self, hub_home):
        c = AudioCache(hub_home, max_bytes=250, ttl_days=7)
        for i in range(4):
            src = hub_home / f"src{i}.mp3"
            src.write_bytes(wav_bytes(100))
            c.put(f"k{i}", src)
        # total 400 bytes > 250 cap: oldest entries evicted, newest kept
        assert c.get("k0") is None
        assert c.get("k1") is None
        assert c.get("k3") is not None

    def test_get_refreshes_recency(self, hub_home):
        c = AudioCache(hub_home, max_bytes=350, ttl_days=7)
        for i in range(3):
            src = hub_home / f"src{i}.mp3"
            src.write_bytes(wav_bytes(100))
            c.put(f"k{i}", src)
        assert c.get("k0") is not None  # k0 refreshed
        src3 = hub_home / "src3.mp3"
        src3.write_bytes(wav_bytes(100))
        c.put("k3", src3)  # pushes total to 400 > 350
        assert c.get("k0") is not None, "refreshed entry must survive"
        assert c.get("k1") is None, "stale entry is the evicted one"


class TestTTL:
    def test_expired_entry_removed(self, hub_home):
        import time

        c = AudioCache(hub_home, max_bytes=10_000, ttl_days=0.00001)  # ~0.86s
        src = hub_home / "a.mp3"
        src.write_bytes(wav_bytes())
        c.put("old", src)
        expiry = c._entries["old"].last_used_unix + c.ttl_seconds
        wait_until(lambda: time.time() > expiry, timeout=5, what="cache entry to expire")
        assert c.get("old") is None

    def test_clear_expired_removes_files(self, hub_home):
        import time

        c = AudioCache(hub_home, max_bytes=10_000, ttl_days=0.00001)
        src = hub_home / "a.mp3"
        src.write_bytes(wav_bytes())
        c.put("old", src)
        expiry = c._entries["old"].last_used_unix + c.ttl_seconds
        wait_until(lambda: time.time() > expiry, timeout=5, what="cache entry to expire")
        c.clear_expired()
        assert c.get("old") is None
