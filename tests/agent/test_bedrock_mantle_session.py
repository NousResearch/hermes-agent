"""The Bedrock Mantle SigV4 signer reuses one boto3 Session per profile home (#129720)."""

import threading
import time

import pytest


def _credential_process_profile(tmp_path, monkeypatch, *names):
    """Real ``~/.aws/config`` profiles whose ``credential_process`` logs each call (the stand-in for
    ``sso:GetRoleCredentials``) and returns 1 h role credentials with access key ``AKIA<NAME>``;
    the process fails once ``<log>.fail`` exists (portal session ended), and while ``<log>.hold``
    exists it waits for ``<log>.go`` (a portal round trip held open)."""
    import shlex
    import sys
    from datetime import UTC, datetime, timedelta
    boto3 = pytest.importorskip("boto3")
    from agent import bedrock_adapter
    log = tmp_path / "credential_process.log"
    expiry = (datetime.now(UTC) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    script = tmp_path / "credential_process.py"
    script.write_text(
        "import json, pathlib, sys, time\n"
        f"log = pathlib.Path({str(log)!r})\n"
        "with log.open('a') as fh: fh.write(sys.argv[1] + '\\n')\n"
        "while log.with_suffix('.hold').exists() and not log.with_suffix('.go').exists(): time.sleep(0.01)\n"
        "if log.with_suffix('.fail').exists(): sys.exit('UnauthorizedSSOTokenError')\n"
        "print(json.dumps({'Version': 1, 'AccessKeyId': 'AKIA' + sys.argv[1].upper(), "
        f"'SecretAccessKey': 's', 'SessionToken': 't', 'Expiration': {expiry!r}}}))\n",
        encoding="utf-8",
    )
    config = tmp_path / "aws_config"
    config.write_text("".join(f"[profile {n}]\ncredential_process = {shlex.join([sys.executable, str(script), n])}\n"
                              for n in names), encoding="utf-8")
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_DEFAULT_PROFILE",
                "AWS_BEARER_TOKEN_BEDROCK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws_credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: boto3)
    bedrock_adapter.reset_client_cache()
    return log


def _signing_client(monkeypatch, region="us-east-1"):
    """The production Mantle httpx client, its wire replaced by a recorder of signed access keys."""
    import httpx
    from agent.bedrock_adapter import build_bedrock_openai_http_client
    signed = []

    def record(_transport, request):
        signed.append(request.headers["authorization"].split("Credential=")[1].split("/")[0])
        return httpx.Response(200, json={})
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record)
    client = build_bedrock_openai_http_client(region)
    return lambda: client.post(f"https://bedrock-mantle.{region}.api.aws/openai/v1/responses", content=b"{}"), signed


@pytest.mark.platforms("linux", "macos")
class TestMantleSigV4SessionReuse:
    """The Mantle SigV4 signer keeps one boto3 Session like the cached Converse client (#129720)."""

    def test_one_credential_fetch_and_refresh_grace_across_requests(self, tmp_path, monkeypatch):
        """Two overlapping first requests and a third cost one credential_process call (main: three), requests keep
        signing with the unexpired role credentials after the process starts failing (main: every
        request raised), and a changed ambient AWS_PROFILE still gets its own Session."""
        from agent import bedrock_adapter
        log = _credential_process_profile(tmp_path, monkeypatch, "alpha", "beta")
        monkeypatch.setenv("AWS_PROFILE", "alpha")
        post, signed = _signing_client(monkeypatch)
        # Overlapping first requests (the turn and its title call): hold the first fetch open until
        # the second request has entered the signer, then let it finish.
        log.with_suffix(".hold").write_text("", encoding="utf-8")
        second_entered = threading.Event()
        scoped = bedrock_adapter.scoped_aws_session_kwargs

        def scoped_and_signal():
            if threading.current_thread().name == "second":
                second_entered.set()
            return scoped()
        monkeypatch.setattr(bedrock_adapter, "scoped_aws_session_kwargs", scoped_and_signal)
        threads = [threading.Thread(target=post, name=name, daemon=True) for name in ("first", "second")]
        try:
            threads[0].start()
            deadline = time.monotonic() + 30
            while not log.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            threads[1].start()
            assert second_entered.wait(30)
        finally:  # a failed wait must not leave the held fetch and its threads hanging
            log.with_suffix(".go").write_text("", encoding="utf-8")
            for thread in threads:
                if thread.is_alive():
                    thread.join(timeout=30)
        post()
        assert log.read_text(encoding="utf-8-sig").split() == ["alpha"]
        log.with_suffix(".fail").write_text("", encoding="utf-8")
        for _ in range(2):
            post()
        assert signed == ["AKIAALPHA"] * 5
        log.with_suffix(".fail").unlink()
        monkeypatch.setenv("AWS_PROFILE", "beta")
        post()
        assert signed[-1] == "AKIABETA" and log.read_text(encoding="utf-8-sig").split() == ["alpha", "beta"]

    def test_multiplexed_profiles_each_reuse_their_own_session(self, tmp_path, monkeypatch):
        """A -> B -> A -> B over two routed homes through one signer: each home signs with its own
        AWS_PROFILE's credentials and resolves them once (main: once per request)."""
        from agent import secret_scope
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        log = _credential_process_profile(tmp_path, monkeypatch, "alpha", "beta")
        monkeypatch.setenv("AWS_PROFILE", "alpha")  # the launch profile's ambient identity
        monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
        homes = {}
        for name in ("alpha", "beta"):
            homes[name] = tmp_path / f"home-{name}"
            homes[name].mkdir()
            (homes[name] / ".env").write_text(f"AWS_PROFILE={name}\n", encoding="utf-8")
        post, signed = _signing_client(monkeypatch)
        for name in ("alpha", "beta", "alpha", "beta"):
            h_tok = set_hermes_home_override(str(homes[name]))
            s_tok = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(homes[name]))
            try:
                post()
            finally:
                secret_scope.reset_secret_scope(s_tok)
                reset_hermes_home_override(h_tok)
        assert signed == ["AKIAALPHA", "AKIABETA", "AKIAALPHA", "AKIABETA"]
        assert sorted(log.read_text(encoding="utf-8-sig").split()) == ["alpha", "beta"]


    def test_static_keys_rotated_in_place_sign_the_next_request(self, tmp_path, monkeypatch):
        """Static keys in the shared credentials file never refresh, so the reused Session must
        notice the file was rewritten (main: a fresh Session per request reread it)."""
        import os
        boto3 = pytest.importorskip("boto3")
        from agent import bedrock_adapter
        for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                    "AWS_DEFAULT_PROFILE", "AWS_BEARER_TOKEN_BEDROCK"):
            monkeypatch.delenv(var, raising=False)
        creds = tmp_path / "aws_credentials"
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds))
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws_config"))
        monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
        monkeypatch.setattr(bedrock_adapter, "_require_boto3", lambda: boto3)
        bedrock_adapter.reset_client_cache()
        creds.write_text("[default]\naws_access_key_id = AKIAOLD\naws_secret_access_key = s\n", encoding="utf-8")
        post, signed = _signing_client(monkeypatch)
        post()
        post()
        before = creds.stat().st_mtime_ns
        creds.write_text("[default]\naws_access_key_id = AKIANEW\naws_secret_access_key = s\n", encoding="utf-8")
        os.utime(creds, ns=(before + 10**9, before + 10**9))
        post()
        assert signed == ["AKIAOLD", "AKIAOLD", "AKIANEW"]
