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
import pytest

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

    def test_runtime_window_kinds_keep_the_short_ttl(self):
        """ollama_num_ctx is a restart-sensitive value: it must still expire at 300 s."""
        MM._local_probe_disk_put("ollama_num_ctx", "http://127.0.0.1:9003|m", 131072)
        _age("ollama_num_ctx:http://127.0.0.1:9003|m", _OLD)
        assert MM._local_probe_disk_get("ollama_num_ctx", "http://127.0.0.1:9003|m") is None

    def test_short_ttl_write_keeps_day_long_verdicts(self):
        """Every write prunes the shared file: a 300 s-kind write must not drop a server_type
        verdict that is past 300 s but still inside its day (another host, or a model switch)."""
        MM._local_probe_disk_put("server_type", "http://127.0.0.1:9004", "vllm")
        _age("server_type:http://127.0.0.1:9004", 600)
        MM._local_probe_disk_put("ollama_num_ctx", "http://127.0.0.1:9005|m", 8192)
        assert MM._local_probe_disk_get("server_type", "http://127.0.0.1:9004", SERVER_TYPE_DISK_TTL_SECONDS) == "vllm"


URL = "http://127.0.0.1:9100"


def _resp(status, body=None, text=""):
    """A response whose json() returns *body*, or raises it if it is an exception."""
    r = MagicMock(status_code=status, text=text)
    if isinstance(body, Exception):
        r.json.side_effect = body
    else:
        r.json.return_value = body
    return r


def _raise(exc):
    def get(url):
        raise exc
    return get


def _stale_verdict(kind):
    """A disk verdict past the 5-minute window, so the next lookup revalidates it."""
    _clear_in_proc()
    MM._local_probe_disk_put("server_type", URL, kind)
    _age(f"server_type:{URL}", _OLD)


def _client(get):
    client = MagicMock()
    client.__enter__ = lambda s: client
    client.__exit__ = lambda s, *a: False
    client.get.side_effect = get
    return client


def _detect(client):
    with patch("httpx.Client", return_value=client):
        return MM.detect_local_server_type(f"{URL}/v1")


def _verdict_on_disk():
    return MM._local_probe_disk_get("server_type", URL, SERVER_TYPE_DISK_TTL_SECONDS)


class TestServerTypeRevalidation:
    """A disk verdict older than 5 minutes is revalidated with the one leg that certified it."""

    @pytest.mark.parametrize(
        "version",
        [lambda: _resp(404), lambda: _resp(200, ValueError("not json"), "<html>not vllm</html>")],
        ids=["404", "html-200"],
    )
    def test_swap_under_same_url_self_heals(self, version):
        """Disk says vllm, the port now answers like ollama: the waterfall re-runs and the entry
        is rewritten with the new kind."""
        _stale_verdict("vllm")

        def get(url):
            if url.endswith("/version"):
                return version()
            return _resp(200, {"models": []}) if url.endswith("/api/tags") else _resp(404)

        client = _client(get)
        assert _detect(client) == "ollama"
        assert client.get.call_count == 3  # /version, then the waterfall's lm-studio and ollama legs
        assert _verdict_on_disk() == "ollama"

    def test_match_is_one_request_and_does_not_extend_the_day(self):
        _stale_verdict("vllm")
        stale_ts = json.loads(_cache_file().read_text(encoding="utf-8"))[f"server_type:{URL}"]["ts"]
        client = _client(lambda url: _resp(200, {"version": "0.1"}) if url.endswith("/version") else _resp(404))
        assert _detect(client) == "vllm"
        assert client.get.call_count == 1  # no waterfall
        # A new process within 5 minutes trusts the confirmation without a request.
        _clear_in_proc()
        assert _detect(client) == "vllm"
        assert client.get.call_count == 1
        verdict_ts = json.loads(_cache_file().read_text(encoding="utf-8"))[f"server_type:{URL}"]["ts"]
        assert verdict_ts == stale_ts  # the day still counts from the waterfall

    def test_daily_revalidations_do_not_skip_the_waterfall(self):
        """Revalidated every six hours, a verdict still expires a day after the waterfall found it,
        so a gateway whose /version keeps answering cannot pin vllm forever."""
        _clear_in_proc()
        MM._local_probe_disk_put("server_type", URL, "vllm")
        client = _client(
            lambda url: _resp(200, {"version": "0.1"}) if url.endswith("/version")
            else _resp(200, {"models": []}) if url.endswith("/api/tags") else _resp(404)
        )
        for day_quarter in range(4):
            path = _cache_file()
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in (f"server_type:{URL}", f"server_type_checked:{URL}"):
                if key in data:
                    data[key]["ts"] -= SERVER_TYPE_DISK_TTL_SECONDS / 4 + 1
            path.write_text(json.dumps(data), encoding="utf-8")
            _clear_in_proc()
            # Past the day the waterfall runs (most specific first) and finds ollama.
            assert _detect(client) == ("vllm" if day_quarter < 3 else "ollama")
        assert MM._local_probe_disk_get("server_type", URL) == "ollama"

    @pytest.mark.parametrize(
        ("kind", "get", "requests", "blackholed"),
        [
            ("vllm", lambda u: _resp(401), 1, False),
            ("vllm", lambda u: _resp(429), 1, False),
            ("vllm", lambda u: _resp(503), 1, False),
            ("llamacpp", lambda u: _resp(503 if u.endswith("/v1/props") else 404), 2, False),
            ("vllm", _raise(httpx.ConnectError("refused")), 1, False),
            ("vllm", _raise(httpx.ConnectTimeout("connect timeout")), 1, True),
        ],
        ids=["401", "429", "503", "llamacpp-503-then-404", "refused", "connect-timeout"],
    )
    def test_unreachable_keeps_the_verdict_briefly(self, kind, get, requests, blackholed):
        """Any status but 404, or an error, is not another server: the verdict stays and nothing
        is re-probed, but it is cached in memory only for the failure TTL, so a swap behind a
        restart shows within minutes. A connect timeout blackholes the host, as the waterfall does."""
        _stale_verdict(kind)
        client = _client(get)
        assert _detect(client) == kind
        assert client.get.call_count == requests
        assert _verdict_on_disk() == kind
        assert MM._endpoint_blackholed(URL) is blackholed
        age = time.monotonic() - MM._endpoint_probe_path_cache[URL][1]
        assert MM._ENDPOINT_PROBE_TTL_SECONDS - MM._ENDPOINT_PROBE_FAILURE_TTL_SECONDS <= age < MM._ENDPOINT_PROBE_TTL_SECONDS

    @pytest.mark.parametrize(
        ("kind", "leg", "answer"),
        [
            ("vllm", "/version", lambda: _resp(404)),
            ("ollama", "/api/tags", lambda: _resp(200, None)),
            ("vllm", "/version", lambda: _resp(200, "unsupported version")),
        ],
        ids=["404", "json-null", "json-string-with-the-key"],
    )
    def test_mismatch_with_nothing_detected_drops_the_entry(self, kind, leg, answer):
        """The certified leg answers 404 or a body without the fingerprint, and no other leg
        answers: the stale verdict is removed so later cold starts do not pay a revalidation on
        top of the waterfall."""
        _stale_verdict(kind)
        assert _detect(_client(lambda u: answer() if u.endswith(leg) else _resp(404))) is None
        assert _verdict_on_disk() is None

    def test_revalidation_sends_the_endpoint_configured_auth(self):
        """The revalidation leg builds its headers for the base_url, so keys and headers configured
        for that endpoint are sent (otherwise an auth-only endpoint 401s)."""
        _stale_verdict("vllm")
        seen = []

        def fake_headers(api_key="", base_url=""):
            seen.append((api_key, base_url))
            return {"Authorization": "Bearer configured"}

        client = _client(lambda u: _resp(200, {"version": "0.1"}))
        with patch.object(MM, "_auth_headers", fake_headers), patch("httpx.Client", return_value=client) as ctor:
            assert MM.detect_local_server_type(f"{URL}/v1") == "vllm"
        assert seen == [("", f"{URL}/v1")]
        assert ctor.call_args.kwargs["headers"] == {"Authorization": "Bearer configured"}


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
