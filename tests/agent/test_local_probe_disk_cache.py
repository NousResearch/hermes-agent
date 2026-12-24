"""Tests for the local-endpoint probe disk L2 cache in agent/model_metadata.

Contract:
- only SUCCESSFUL probes are persisted (failures never pin a verdict);
- fresh disk entries serve cross-process (in-proc caches cleared);
- entries expire after _LOCAL_PROBE_DISK_TTL_SECONDS, except positive server_type verdicts:
  they last SERVER_TYPE_DISK_TTL_SECONDS from the waterfall that found them and, once older
  than 300 s, are revalidated by one leg (a revalidation does not extend the day);
- corrupted cache files degrade to a miss;
- detect_local_server_type and query_ollama_num_ctx both use it.
"""

import json
import time
from unittest.mock import MagicMock, patch

import httpx

import agent.model_metadata as MM
from agent.model_metadata_server_type import SERVER_TYPE_DISK_TTL_SECONDS


def _clear_in_proc():
    MM._endpoint_probe_path_cache.clear()
    MM._LOCAL_CTX_PROBE_CACHE.clear()
    MM._endpoint_blackhole_cache.clear()


def _cache_file():
    return MM._local_probe_disk_cache_path()


def _age(kind_key: str, seconds: float) -> None:
    """Backdate one disk entry by *seconds*."""
    path = _cache_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    data[kind_key]["ts"] = time.time() - seconds
    path.write_text(json.dumps(data), encoding="utf-8")


# Past the 5-minute window in which a disk verdict is trusted without a request.
_OLD = MM._LOCAL_PROBE_DISK_TTL_SECONDS + 60


class TestDiskHelpers:

    def test_expired_entry_is_miss(self):
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        path = _cache_file()
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data.values():
            entry["ts"] = time.time() - MM._LOCAL_PROBE_DISK_TTL_SECONDS - 1
        path.write_text(json.dumps(data), encoding="utf-8")
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:11434") is None

    def test_corrupted_file_is_miss(self):
        path = _cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not json{{{", encoding="utf-8")
        assert MM._local_probe_disk_get("server_type", "anything") is None
        # And put() recovers by rewriting cleanly
        MM._local_probe_disk_put("server_type", "k", "vllm")
        assert MM._local_probe_disk_get("server_type", "k") == "vllm"



class TestDetectLocalServerTypeDiskL2:
    def test_recent_disk_hit_needs_no_request(self):
        """A verdict written in the last 5 minutes serves a new process with zero requests."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9998", "ollama")
        client = MagicMock()
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:9998/v1")
        assert result == "ollama"
        assert client.get.call_count == 0

    def test_disk_hit_revalidates_with_one_cheap_request(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9999", "ollama")
        _age("server_type:http://127.0.0.1:9999", _OLD)
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"models": []}
        client = MagicMock()
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        client.get.return_value = ok
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:9999/v1")
        assert result == "ollama"
        assert client.get.call_count == 1  # the certified leg only; no waterfall

    def test_successful_probe_persists_to_disk(self):
        _clear_in_proc()
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"models": []}
        notfound = MagicMock(status_code=404, text="")

        def route(url, *a, **k):
            return ok if url.endswith("/api/tags") else notfound

        client = MagicMock()
        client.get.side_effect = route
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:8888/v1")
        assert result == "ollama"
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:8888") == "ollama"

    def test_failed_probe_not_persisted(self):
        _clear_in_proc()
        client = MagicMock()
        client.get.side_effect = Exception("connection refused")
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:7777/v1")
        assert result is None
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:7777") is None

    def test_positive_verdict_survives_the_5min_probe_ttl(self):
        """A verdict older than _LOCAL_PROBE_DISK_TTL_SECONDS but within the
        server-type TTL must still skip the waterfall (>=5-min idle windows
        were re-running the serial 404 burst on every first message); only the
        single revalidation leg runs."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9001", "vllm")
        path = MM._local_probe_disk_cache_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["server_type:http://127.0.0.1:9001"]["ts"] = (
            time.time() - MM._LOCAL_PROBE_DISK_TTL_SECONDS - 60
        )
        path.write_text(json.dumps(data), encoding="utf-8")
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"version": "0.1"}
        client = MagicMock()
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        client.get.return_value = ok
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:9001/v1")
        assert result == "vllm"
        assert client.get.call_count == 1  # revalidation only, not the waterfall

    def test_positive_verdict_expires_at_the_server_type_ttl(self):
        """Beyond the day-long verdict TTL the waterfall must run again
        (a server swap under the same base_url is eventually re-detected)."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9002", "vllm")
        path = MM._local_probe_disk_cache_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["server_type:http://127.0.0.1:9002"]["ts"] = (
            time.time() - SERVER_TYPE_DISK_TTL_SECONDS - 60
        )
        path.write_text(json.dumps(data), encoding="utf-8")
        client = MagicMock()
        client.get.side_effect = Exception("connection refused")
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            result = MM.detect_local_server_type("http://127.0.0.1:9002/v1")
        assert result is None
        assert client.get.called

    def test_runtime_window_kinds_keep_the_short_ttl(self):
        """ollama_num_ctx is a restart-sensitive value: it must still expire at 300 s."""
        MM._local_probe_disk_put("ollama_num_ctx", "http://127.0.0.1:9003|m", 131072)
        path = MM._local_probe_disk_cache_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["ollama_num_ctx:http://127.0.0.1:9003|m"]["ts"] = (
            time.time() - MM._LOCAL_PROBE_DISK_TTL_SECONDS - 60
        )
        path.write_text(json.dumps(data), encoding="utf-8")
        assert MM._local_probe_disk_get("ollama_num_ctx", "http://127.0.0.1:9003|m") is None

    def test_short_ttl_write_keeps_day_long_verdicts(self):
        """Every write prunes the shared file: a 300 s-kind write must not drop a server_type
        verdict that is past 300 s but still inside its day (another host, or a model switch)."""
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9004", "vllm")
        path = MM._local_probe_disk_cache_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        data["server_type:http://127.0.0.1:9004"]["ts"] = time.time() - 600
        path.write_text(json.dumps(data), encoding="utf-8")
        MM._local_probe_disk_put("ollama_num_ctx", "http://127.0.0.1:9005|m", 8192)
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:9004", SERVER_TYPE_DISK_TTL_SECONDS) == "vllm"


class TestServerTypeRevalidation:
    """A day-long disk verdict must not outlive the server it describes.

    A disk hit is revalidated with the one waterfall leg that certified the kind: a swap
    under the same base_url self-heals on next use (1 extra request, not the 5-leg burst);
    a network blip keeps the verdict, cached in memory only briefly; a confirmed match is
    trusted for 5 minutes but does not extend the day. Entries younger than 5 minutes are
    trusted without a request, so every test backdates its entry."""

    URL = "http://127.0.0.1:9100"

    def _client(self, get_fn):
        client = MagicMock()
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        client.get.side_effect = get_fn
        return client

    def _resp(self, status, body=None):
        r = MagicMock()
        r.status_code = status
        r.json.return_value = body if isinstance(body, dict) else {}
        r.text = body if isinstance(body, str) else ""
        return r

    def test_swap_under_same_url_self_heals(self):
        """Disk says vllm, the port now answers like ollama: revalidation mismatches, the
        waterfall re-runs, and the disk entry is REWRITTEN with the new kind."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", self.URL, "vllm")
        _age(f"server_type:{self.URL}", _OLD)

        def get(url):
            if url.endswith("/api/tags"):
                return self._resp(200, {"models": []})
            return self._resp(404)

        client = self._client(get)
        with patch("httpx.Client", return_value=client):
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "ollama"
        assert MM._local_probe_disk_get("server_type", self.URL) == "ollama"
        # 1 revalidation leg (/version) + lm-studio + ollama; vllm leg never reached (break on match).
        assert client.get.call_count == 3

    def test_match_is_one_request_and_does_not_extend_the_day(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", self.URL, "vllm")
        path = MM._local_probe_disk_cache_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        stale_ts = time.time() - _OLD
        data[f"server_type:{self.URL}"]["ts"] = stale_ts
        path.write_text(json.dumps(data), encoding="utf-8")

        client = self._client(
            lambda url: self._resp(200, {"version": "0.1"}) if url.endswith("/version") else self._resp(404)
        )
        with patch("httpx.Client", return_value=client):
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "vllm"
            assert client.get.call_count == 1  # no waterfall
            # A new process within 5 minutes trusts the confirmation without a request.
            _clear_in_proc()
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "vllm"
            assert client.get.call_count == 1
        verdict_ts = json.loads(path.read_text(encoding="utf-8"))[f"server_type:{self.URL}"]["ts"]
        assert verdict_ts == stale_ts  # the day still counts from the waterfall

    def test_daily_revalidations_do_not_skip_the_waterfall(self):
        """Revalidated every few hours, a verdict still expires a day after the waterfall found it,
        so a gateway whose /version keeps answering cannot pin vllm forever."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", self.URL, "vllm")

        def get(url):
            if url.endswith("/version"):
                return self._resp(200, {"version": "0.1"})
            if url.endswith("/api/tags"):
                return self._resp(200, {"models": []})
            return self._resp(404)

        def six_hours_later():
            path = _cache_file()
            data = json.loads(path.read_text(encoding="utf-8"))
            for kind in ("server_type", "server_type_checked"):
                if f"{kind}:{self.URL}" in data:
                    data[f"{kind}:{self.URL}"]["ts"] -= SERVER_TYPE_DISK_TTL_SECONDS / 4 + 1
            path.write_text(json.dumps(data), encoding="utf-8")
            _clear_in_proc()

        client = self._client(get)
        with patch("httpx.Client", return_value=client):
            for _ in range(3):
                six_hours_later()
                assert MM.detect_local_server_type(f"{self.URL}/v1") == "vllm"
            six_hours_later()
            # Past the day: the waterfall runs (most specific first) and finds ollama.
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "ollama"
        assert MM._local_probe_disk_get("server_type", self.URL) == "ollama"

    def test_unreachable_verdict_is_cached_only_for_the_failure_ttl(self):
        """A server down during revalidation keeps its verdict, but only for the failure TTL in
        memory, so a swap behind that restart shows within minutes."""
        _clear_in_proc()
        url = "http://127.0.0.1:9105"
        MM._local_probe_disk_put("server_type", url, "vllm")
        _age(f"server_type:{url}", _OLD)

        def refused(u):
            raise httpx.ConnectError("refused")

        with patch("httpx.Client", return_value=self._client(refused)):
            assert MM.detect_local_server_type(f"{url}/v1") == "vllm"
        _, stamp = MM._endpoint_probe_path_cache[url]
        age = time.monotonic() - stamp
        assert MM._ENDPOINT_PROBE_TTL_SECONDS - MM._ENDPOINT_PROBE_FAILURE_TTL_SECONDS <= age
        assert age < MM._ENDPOINT_PROBE_TTL_SECONDS

    def test_error_status_on_the_certified_leg_keeps_the_verdict(self):
        """401, 429 or 5xx is not a different server: the verdict stays and nothing is re-probed."""
        for status in (401, 429, 503):
            _clear_in_proc()
            url = "http://127.0.0.1:9106"
            MM._local_probe_disk_put("server_type", url, "vllm")
            _age(f"server_type:{url}", _OLD)
            client = self._client(lambda u: self._resp(status))
            with patch("httpx.Client", return_value=client):
                assert MM.detect_local_server_type(f"{url}/v1") == "vllm"
            assert client.get.call_count == 1
            assert MM._local_probe_disk_get("server_type", url, SERVER_TYPE_DISK_TTL_SECONDS) == "vllm"

    def test_error_status_on_one_llamacpp_path_keeps_the_verdict(self):
        """A 503 on /v1/props and a 404 on the older /props is not another server."""
        _clear_in_proc()
        url = "http://127.0.0.1:9108"
        MM._local_probe_disk_put("server_type", url, "llamacpp")
        _age(f"server_type:{url}", _OLD)
        client = self._client(lambda u: self._resp(503 if u.endswith("/v1/props") else 404))
        with patch("httpx.Client", return_value=client):
            assert MM.detect_local_server_type(f"{url}/v1") == "llamacpp"
        assert client.get.call_count == 2
        assert MM._local_probe_disk_get("server_type", url, SERVER_TYPE_DISK_TTL_SECONDS) == "llamacpp"

    def test_json_string_containing_the_key_is_not_the_fingerprint(self):
        """A 200 with the JSON string "unsupported version" on /version is not vLLM."""
        _clear_in_proc()
        url = "http://127.0.0.1:9107"
        MM._local_probe_disk_put("server_type", url, "vllm")
        _age(f"server_type:{url}", _OLD)

        def get(u):
            r = self._resp(200 if u.endswith("/version") else 404)
            r.json.return_value = "unsupported version"
            return r

        with patch("httpx.Client", return_value=self._client(get)):
            assert MM.detect_local_server_type(f"{url}/v1") is None
        assert MM._local_probe_disk_get("server_type", url, SERVER_TYPE_DISK_TTL_SECONDS) is None

    def test_connect_timeout_keeps_the_verdict_and_blackholes_like_the_waterfall(self):
        """A down server during revalidation keeps the verdict on disk, and a connect timeout
        marks the host blackholed as the waterfall does, so other probes skip it."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", self.URL, "vllm")
        _age(f"server_type:{self.URL}", _OLD)

        def boom(url):
            raise httpx.ConnectTimeout("connect timeout")

        client = self._client(boom)
        with patch("httpx.Client", return_value=client):
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "vllm"
        assert client.get.call_count == 1  # no waterfall storm behind a blip
        assert MM._endpoint_blackholed(self.URL)
        assert MM._local_probe_disk_get("server_type", self.URL, SERVER_TYPE_DISK_TTL_SECONDS) == "vllm"

    def test_other_error_keeps_the_verdict_without_blackholing(self):
        _clear_in_proc()
        url = "http://127.0.0.1:9101"
        MM._local_probe_disk_put("server_type", url, "vllm")
        _age(f"server_type:{url}", _OLD)

        def refused(u):
            raise httpx.ConnectError("refused")

        with patch("httpx.Client", return_value=self._client(refused)):
            assert MM.detect_local_server_type(f"{url}/v1") == "vllm"
        assert not MM._endpoint_blackholed(url)

    def test_mismatch_with_nothing_detected_drops_the_entry(self):
        """The certified leg now 404s and no other leg answers: the stale verdict is removed so
        later cold starts do not pay a revalidation on top of the waterfall."""
        _clear_in_proc()
        url = "http://127.0.0.1:9102"
        MM._local_probe_disk_put("server_type", url, "vllm")
        _age(f"server_type:{url}", _OLD)
        with patch("httpx.Client", return_value=self._client(lambda u: self._resp(404))):
            assert MM.detect_local_server_type(f"{url}/v1") is None
        assert MM._local_probe_disk_get("server_type", url, SERVER_TYPE_DISK_TTL_SECONDS) is None

    def test_json_scalar_200_on_the_certified_leg_is_a_mismatch(self):
        """A 200 whose body is valid JSON but not an object (``null``) makes the check raise
        TypeError: that is another server, not an error escaping detect_local_server_type."""
        _clear_in_proc()
        url = "http://127.0.0.1:9103"
        MM._local_probe_disk_put("server_type", url, "ollama")
        _age(f"server_type:{url}", _OLD)

        def get(u):
            if not u.endswith("/api/tags"):
                return self._resp(404)
            r = self._resp(200)
            r.json.return_value = None
            return r

        with patch("httpx.Client", return_value=self._client(get)):
            assert MM.detect_local_server_type(f"{url}/v1") is None
        assert MM._local_probe_disk_get("server_type", url, SERVER_TYPE_DISK_TTL_SECONDS) is None

    def test_revalidation_sends_the_endpoint_configured_auth(self):
        """The revalidation leg builds its headers for the base_url, so keys and headers configured
        for that endpoint are sent (otherwise an auth-only endpoint 401s into a mismatch)."""
        _clear_in_proc()
        url = "http://127.0.0.1:9104"
        MM._local_probe_disk_put("server_type", url, "vllm")
        _age(f"server_type:{url}", _OLD)
        seen = []

        def fake_headers(api_key="", base_url=""):
            seen.append((api_key, base_url))
            return {"Authorization": "Bearer configured"}

        client = self._client(lambda u: self._resp(200, {"version": "0.1"}))
        with patch.object(MM, "_auth_headers", fake_headers), patch("httpx.Client", return_value=client) as ctor:
            assert MM.detect_local_server_type(f"{url}/v1") == "vllm"
        assert seen == [("", f"{url}/v1")]
        assert ctor.call_args.kwargs["headers"] == {"Authorization": "Bearer configured"}

    def test_non_json_200_on_the_certified_leg_is_a_swap_not_a_blip(self):
        """Another server answering /version with an HTML 200 must re-run the waterfall, not
        keep the stale verdict as if the host were merely unreachable."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", self.URL, "vllm")
        _age(f"server_type:{self.URL}", _OLD)

        def get(url):
            if url.endswith("/version"):
                r = self._resp(200, "<html>not vllm</html>")
                r.json.side_effect = ValueError("not json")
                return r
            if url.endswith("/api/tags"):
                return self._resp(200, {"models": []})
            return self._resp(404)

        client = self._client(get)
        with patch("httpx.Client", return_value=client):
            assert MM.detect_local_server_type(f"{self.URL}/v1") == "ollama"
        assert MM._local_probe_disk_get("server_type", self.URL) == "ollama"


class TestOllamaNumCtxDiskL2:
    def test_disk_hit_skips_api_show(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        MM._local_probe_disk_put(
            "ollama_num_ctx", "http://127.0.0.1:11434|llama3", 131072
        )
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"models": []}
        client = MagicMock()
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        client.get.return_value = ok
        with patch("httpx.Client", return_value=client):
            ctx = MM.query_ollama_num_ctx("llama3", "http://127.0.0.1:11434/v1")
        assert ctx == 131072
        client.post.assert_not_called()  # num_ctx disk hit still skips /api/show
        assert client.get.call_count == 0  # both entries are recent: no request at all

    def test_successful_show_persists(self):
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:11434", "ollama")
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "parameters": "",
            "model_info": {"llama.context_length": 8192},
        }
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"models": []}
        client = MagicMock()
        client.post.return_value = resp
        client.get.return_value = ok
        client.__enter__ = lambda s: client
        client.__exit__ = lambda s, *a: False
        with patch("httpx.Client", return_value=client):
            ctx = MM.query_ollama_num_ctx("llama3", "http://127.0.0.1:11434/v1")
        assert ctx == 8192
        assert (
            MM._local_probe_disk_get("ollama_num_ctx", "http://127.0.0.1:11434|llama3")
            == 8192
        )
