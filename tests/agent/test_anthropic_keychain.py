"""Tests for Bug #12905 fixes in agent/anthropic_adapter.py — macOS Keychain support."""

import json
import platform
import subprocess
import threading
import time
from unittest.mock import patch, MagicMock

import pytest

from agent.anthropic_credentials import (
    CredentialPersistError,
    _read_claude_code_credentials_from_keychain,
    _read_claude_code_keychain_payload,
    read_claude_code_credentials,
    _refresh_oauth_token,
    _find_claude_code_keychain_item,
    _keychain_mirror_command,
    _merge_keychain_credential_payload,
    _mirror_claude_code_credentials_to_keychain,
)


# This module exercises the reader itself with explicit platform and subprocess
# mocks, so it opts out of the suite-wide guard without touching a real Keychain.
pytestmark = pytest.mark.allow_macos_keychain


@pytest.mark.platforms("macos")
class TestReadClaudeCodeCredentialsFromKeychain:
    """Bug 4: macOS Keychain support for Claude Code >=2.1.114.

    ``platforms("macos")``: the reader is gated on ``platform.system() == "Darwin"``
    and shells out to the ``security`` CLI. Faking Darwin on Linux selected
    the branch but proved nothing about the host it exists for; on the real
    macOS runner only ``subprocess.run`` is mocked (via the
    ``allow_macos_keychain`` opt-out of the suite-wide guard), so no real
    Keychain is ever touched.
    """



    def test_returns_none_when_security_command_not_found(self):
        """OSError from missing security binary must be handled gracefully."""
        with patch("agent.anthropic_adapter.subprocess.run",
                   side_effect=OSError("security not found")):
            assert _read_claude_code_credentials_from_keychain() is None

    def test_returns_none_on_nonzero_exit_code(self):
        """security returns non-zero when the Keychain entry doesn't exist."""
        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="")
            assert _read_claude_code_credentials_from_keychain() is None

    def test_reads_payload_security_printed_as_hex(self):
        """``-w`` prints a secret holding any non-printable byte (here non-ASCII) as bare hex."""
        payload = {"claudeAiOauth": {"accessToken": "a", "refreshToken": "r"}, "organizationName": "Caf\u00e9"}
        hex_out = json.dumps(payload, ensure_ascii=False).encode("utf-8").hex() + "\n"
        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout=hex_out, stderr="")
            assert _read_claude_code_keychain_payload() == payload







@pytest.mark.platforms("macos")
class TestReadClaudeCodeCredentialsPriority:
    """Bug 4: Keychain must be checked before the JSON file."""

    def test_keychain_takes_priority_over_json_file(self, tmp_path, monkeypatch):
        """When both Keychain and JSON file have credentials, Keychain wins."""
        # Set up JSON file with "older" token
        json_cred_file = tmp_path / ".claude" / ".credentials.json"
        json_cred_file.parent.mkdir(parents=True)
        json_cred_file.write_text(json.dumps({
            "claudeAiOauth": {
                "accessToken": "json-token",
                "refreshToken": "json-refresh",
                "expiresAt": 9999999999999,
            }
        }))
        monkeypatch.setattr("agent.anthropic_credentials.Path.home", lambda: tmp_path)

        # Mock Keychain to return a "newer" token
        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps({
                    "claudeAiOauth": {
                        "accessToken": "keychain-token",
                        "refreshToken": "keychain-refresh",
                        "expiresAt": 9999999999999,
                    }
                }),
                stderr="",
            )
            creds = read_claude_code_credentials()

        # Keychain token should be returned, not JSON file token
        assert creds is not None
        assert creds["accessToken"] == "keychain-token"
        assert creds["source"] == "macos_keychain"

    def test_falls_back_to_json_when_keychain_returns_none(self, tmp_path, monkeypatch):
        """When Keychain has no entry, JSON file is used as fallback."""
        json_cred_file = tmp_path / ".claude" / ".credentials.json"
        json_cred_file.parent.mkdir(parents=True)
        json_cred_file.write_text(json.dumps({
            "claudeAiOauth": {
                "accessToken": "json-fallback-token",
                "refreshToken": "json-refresh",
                "expiresAt": 9999999999999,
            }
        }))
        monkeypatch.setattr("agent.anthropic_credentials.Path.home", lambda: tmp_path)

        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            # Simulate Keychain entry not found
            mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="")
            creds = read_claude_code_credentials()

        assert creds is not None
        assert creds["accessToken"] == "json-fallback-token"
        assert creds["source"] == "claude_code_credentials_file"

    def test_returns_none_when_neither_keychain_nor_json_has_creds(self, tmp_path, monkeypatch):
        """No credentials anywhere — must return None cleanly."""
        monkeypatch.setattr("agent.anthropic_credentials.Path.home", lambda: tmp_path)

        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="")
            creds = read_claude_code_credentials()

        assert creds is None


@pytest.mark.platforms("macos")
class TestReadClaudeCodeCredentialsDesync:
    """Reconciliation when Keychain and JSON file disagree.

    Observed in the wild on Claude Code 2.1.x: a refresh updates one source
    (commonly the JSON file) but leaves the other holding an expired token.
    The reader must not blindly return whichever source it consulted first;
    it must prefer the non-expired credential.
    """

    # Far-future ms-epoch — comfortably valid under is_claude_code_token_valid.
    _FRESH = 9_999_999_999_999
    # Past ms-epoch — comfortably expired (with the 60s buffer).
    _EXPIRED = 1

    def _setup(self, tmp_path, monkeypatch, *, file_expires_at, file_token="json-token"):
        json_cred_file = tmp_path / ".claude" / ".credentials.json"
        json_cred_file.parent.mkdir(parents=True)
        json_cred_file.write_text(json.dumps({
            "claudeAiOauth": {
                "accessToken": file_token,
                "refreshToken": "json-refresh",
                "expiresAt": file_expires_at,
            }
        }))
        monkeypatch.setattr("agent.anthropic_credentials.Path.home", lambda: tmp_path)

    def _keychain_payload(self, *, access_token, expires_at, refresh_token="kc-refresh"):
        return MagicMock(
            returncode=0,
            stdout=json.dumps({
                "claudeAiOauth": {
                    "accessToken": access_token,
                    "refreshToken": refresh_token,
                    "expiresAt": expires_at,
                }
            }),
            stderr="",
        )

    def test_keychain_expired_file_fresh_returns_file(self, tmp_path, monkeypatch):
        """Regression: when the Keychain holds an expired token but the JSON
        file has a valid one, callers must receive the valid file token rather
        than None. (Pre-fix behavior returned the expired Keychain token, and
        downstream validity checks then yielded None — surfacing the misleading
        ``No Anthropic credentials found`` error.)
        """
        self._setup(tmp_path, monkeypatch, file_expires_at=self._FRESH, file_token="fresh-file-token")
        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = self._keychain_payload(
                access_token="stale-keychain-token", expires_at=self._EXPIRED,
            )
            creds = read_claude_code_credentials()

        assert creds is not None
        assert creds["accessToken"] == "fresh-file-token"
        assert creds["source"] == "claude_code_credentials_file"



    def test_both_expired_prefers_later_expiry(self, tmp_path, monkeypatch):
        """When both are expired, return the one with the later ``expiresAt``;
        its ``refresh_token`` is the most recently issued and most likely to
        succeed at the OAuth refresh endpoint.
        """
        self._setup(tmp_path, monkeypatch, file_expires_at=self._EXPIRED + 5, file_token="newer-expired-file")
        with patch("agent.anthropic_adapter.subprocess.run") as mock_run:
            mock_run.return_value = self._keychain_payload(
                access_token="older-expired-keychain", expires_at=self._EXPIRED,
            )
            creds = read_claude_code_credentials()

        assert creds is not None
        assert creds["accessToken"] == "newer-expired-file"


class TestRefreshOAuthTokenAdoptsFreshCredential:
    """``_refresh_oauth_token`` should adopt a credential Claude Code has
    already refreshed rather than POSTing a (possibly already-rotated)
    single-use refresh token and racing Claude Code into ``invalid_grant``.
    """

    _FRESH = 9_999_999_999_999

    def test_adopts_already_refreshed_token_without_posting(self, tmp_path, monkeypatch):
        """When a live source already holds a valid token, return it and skip
        the network refresh entirely.
        """
        monkeypatch.setattr(
            "agent.anthropic_credentials.claude_code_credentials_path",
            lambda: tmp_path / ".claude" / ".credentials.json",
        )
        fresh = {
            "accessToken": "already-refreshed-token",
            "refreshToken": "live-refresh",
            "expiresAt": self._FRESH,
        }
        monkeypatch.setattr(
            "agent.anthropic_credentials.read_claude_code_credentials",
            lambda: fresh,
        )

        def _should_not_be_called(*args, **kwargs):  # pragma: no cover - guard
            raise AssertionError("refresh_anthropic_oauth_pure must not be called")

        monkeypatch.setattr(
            "agent.anthropic_credentials.refresh_anthropic_oauth_pure",
            _should_not_be_called,
        )

        # Stale creds passed in by the caller — should be ignored in favor
        # of the live, already-refreshed token.
        result = _refresh_oauth_token({"refreshToken": "stale", "expiresAt": 1})
        assert result == "already-refreshed-token"

    def test_falls_back_to_network_refresh_when_no_fresh_credential(self, tmp_path, monkeypatch):
        """When no live source has a valid token, fall back to refreshing
        ourselves using the freshest available refresh token.
        """
        monkeypatch.setattr(
            "agent.anthropic_credentials.claude_code_credentials_path",
            lambda: tmp_path / ".claude" / ".credentials.json",
        )
        # Live read returns an expired credential carrying a refresh token.
        monkeypatch.setattr(
            "agent.anthropic_credentials.read_claude_code_credentials",
            lambda: {"accessToken": "expired", "refreshToken": "live-refresh", "expiresAt": 1},
        )
        captured = {}

        def _fake_refresh(refresh_token, **kwargs):
            captured["refresh_token"] = refresh_token
            return {
                "access_token": "newly-minted",
                "refresh_token": "rotated",
                "expires_at_ms": self._FRESH,
            }

        monkeypatch.setattr(
            "agent.anthropic_credentials.refresh_anthropic_oauth_pure", _fake_refresh
        )
        monkeypatch.setattr(
            "agent.anthropic_credentials._write_claude_code_credentials",
            lambda *a, **k: None,
        )

        result = _refresh_oauth_token({"refreshToken": "caller-refresh", "expiresAt": 1})
        assert result == "newly-minted"
        # Prefers the live source's refresh token over the caller's stale copy.
        assert captured["refresh_token"] == "live-refresh"

    def test_concurrent_refreshes_use_one_shared_credentials_lock(self, tmp_path, monkeypatch):
        """Direct resolver refreshes must not spend one Claude token twice."""
        shared_credentials_path = tmp_path / ".claude" / ".credentials.json"
        monkeypatch.setattr(
            "agent.anthropic_credentials.claude_code_credentials_path",
            lambda: shared_credentials_path,
        )

        state = {
            "accessToken": "stale-access",
            "refreshToken": "stale-refresh",
            "expiresAt": 1,
        }
        state_lock = threading.Lock()
        calls = []

        def read_credentials():
            with state_lock:
                return dict(state)

        def write_credentials(access_token, refresh_token, expires_at_ms, **_kwargs):
            with state_lock:
                state.update(
                    accessToken=access_token,
                    refreshToken=refresh_token,
                    expiresAt=expires_at_ms,
                )

        def refresh(refresh_token, **_kwargs):
            calls.append(refresh_token)
            # Without the production shared lock, both callers read the stale
            # pair before either fake network request commits its rotation.
            time.sleep(0.05)
            with state_lock:
                if state["refreshToken"] != refresh_token:
                    raise ValueError("invalid_grant: refresh token already used")
                return {
                    "access_token": "fresh-access",
                    "refresh_token": "fresh-refresh",
                    "expires_at_ms": self._FRESH,
                }

        monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", read_credentials)
        monkeypatch.setattr("agent.anthropic_credentials._write_claude_code_credentials", write_credentials)
        monkeypatch.setattr("agent.anthropic_credentials.refresh_anthropic_oauth_pure", refresh)

        results = {}
        errors = {}
        start = threading.Barrier(2)

        def run(name):
            try:
                start.wait(timeout=5)
                results[name] = _refresh_oauth_token(
                    {
                        "accessToken": "stale-access",
                        "refreshToken": "stale-refresh",
                        "expiresAt": 1,
                    }
                )
            except BaseException as exc:  # pragma: no cover - failure diagnostics
                errors[name] = exc

        threads = [threading.Thread(target=run, args=(name,)) for name in ("a", "b")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        assert not [thread for thread in threads if thread.is_alive()]
        assert not errors, errors
        assert results == {"a": "fresh-access", "b": "fresh-access"}
        assert calls == ["stale-refresh"], calls


class TestMergeKeychainCredentialPayload:
    """``_merge_keychain_credential_payload`` — the pure merge a Keychain refresh write
    performs over the existing entry (#98334): rotate the token triple, keep everything
    Claude Code stores beside it."""

    def test_rotates_triple_and_keeps_every_sibling(self):
        existing = {
            "claudeAiOauth": {
                "accessToken": "old-access", "refreshToken": "old-refresh", "expiresAt": 1,
                "scopes": ["user:inference", "user:profile"], "subscriptionType": "max",
            },
            "rateLimitTier": "tier-1",
            # Claude Code keeps its MCP server OAuth tokens in the same item; a refresh that
            # dropped them would log the user out of every MCP server at once.
            "mcpOAuth": {f"srv{i}": {"accessToken": f"t{i}"} for i in range(24)},
        }
        merged = _merge_keychain_credential_payload(existing, "new-access", "new-refresh", 42)
        oauth = merged["claudeAiOauth"]
        assert (oauth["accessToken"], oauth["refreshToken"], oauth["expiresAt"]) == ("new-access", "new-refresh", 42)
        # Everything except the rotated triple is byte-identical to the input.
        assert {k: v for k, v in oauth.items() if k not in ("accessToken", "refreshToken", "expiresAt")} == {
            "scopes": ["user:inference", "user:profile"], "subscriptionType": "max"}
        assert {k: v for k, v in merged.items() if k != "claudeAiOauth"} == {
            k: v for k, v in existing.items() if k != "claudeAiOauth"}
        assert existing["claudeAiOauth"]["refreshToken"] == "old-refresh"  # input not mutated

    def test_drops_the_spent_refresh_tokens_expiry(self):
        """``refreshTokenExpiresAt`` describes the refresh token the rotation just spent (#83338)."""
        existing = {"claudeAiOauth": {
            "accessToken": "a", "refreshToken": "r", "expiresAt": 1, "refreshTokenExpiresAt": 2,
            "subscriptionType": "pro",
        }}
        oauth = _merge_keychain_credential_payload(existing, "new-access", "new-refresh", 42)["claudeAiOauth"]
        assert "refreshTokenExpiresAt" not in oauth
        assert oauth["subscriptionType"] == "pro"
        assert existing["claudeAiOauth"]["refreshTokenExpiresAt"] == 2  # input not mutated


class TestKeychainMirrorCommand:
    """``_keychain_mirror_command`` — host-agnostic: it builds the ``security`` invocation
    without running it."""

    def test_secret_travels_hex_encoded_on_stdin_under_the_items_own_account(self):
        payload = {"claudeAiOauth": {"accessToken": "sk-ant-oat01-new", "refreshToken": 'r"q\\x'}, "mcpOAuth": {"a": 1}}
        argv, line = _keychain_mirror_command("alice smith", payload)

        # ``security -i`` reads the command from stdin: nothing secret on argv.
        assert argv == ["security", "-i"]
        assert "sk-ant-oat01-new" not in line and "-w" not in line.split()
        # -U updates the item Claude Code reads (matched on account + service), never a second one.
        assert line.startswith('add-generic-password -U -a "alice smith" -s "Claude Code-credentials" -X ')
        hex_blob = line.split(" -X ", 1)[1].strip()
        assert json.loads(bytes.fromhex(hex_blob)) == payload


class TestFindClaudeCodeKeychainItem:
    """``_find_claude_code_keychain_item`` parses one ``find-generic-password -g`` call. ``security``
    prints plain-ASCII attributes quoted but UNescaped, anything else as ``0x<HEX>  "<echo>"``."""

    @pytest.mark.platforms("macos")
    @pytest.mark.parametrize(
        "acct_line, expected_account",
        [
            ('    "acct"<blob>="bob"', "bob"),
            ('    "acct"<blob>="my "user" name"', 'my "user" name'),  # embedded quote, printed raw
            ('    "acct"<blob>=0x616C2269636520C3BC  "al\\"ice \\303\\274"', 'al"ice \u00fc'),  # non-ASCII → hex form
        ],
    )
    def test_reads_account_and_payload_in_both_output_encodings(self, monkeypatch, acct_line, expected_account):
        payload = {"claudeAiOauth": {"refreshToken": "r"}, "mcpOAuth": {"a": 1}}
        fake = MagicMock(returncode=0, stdout=f'keychain: "/Users/x/Library/Keychains/login.keychain-db"\n{acct_line}\n',
                         stderr=f"password: 0x{json.dumps(payload).encode().hex()}  \"...\"\n")
        monkeypatch.setattr(subprocess, "run", lambda argv, **k: fake)

        assert _find_claude_code_keychain_item() == (expected_account, payload)

    @pytest.mark.platforms("macos")
    @pytest.mark.parametrize("returncode, stderr", [(51, ""), (36, ""), (0, "password: \"not json\"\n")])
    def test_an_item_that_cannot_be_read_is_not_reported_as_absent(self, monkeypatch, returncode, stderr):
        """Only errSecItemNotFound (exit 44) means "no item"; a locked or denied item, or a payload that does
        not parse, must not let a refresh proceed as though Claude Code kept no Keychain login."""
        from agent.anthropic_credentials import KeychainUnreadableError
        fake = MagicMock(returncode=returncode, stdout='    "acct"<blob>="bob"\n', stderr=stderr)
        monkeypatch.setattr(subprocess, "run", lambda argv, **k: fake)
        with pytest.raises(KeychainUnreadableError):
            _find_claude_code_keychain_item()

        fake.returncode, fake.stdout, fake.stderr = 44, "", "The specified item could not be found in the keychain.\n"
        assert _find_claude_code_keychain_item() is None


class TestMirrorClaudeCodeCredentialsToKeychain:
    """The #98334 write mirror shells out to ``security``; ``subprocess.run`` is mocked so no
    real Keychain is touched."""

    @pytest.mark.platforms("macos")
    def test_no_write_when_no_entry_exists(self, monkeypatch):
        """Never create a Keychain item the user has not."""
        monkeypatch.setattr("agent.anthropic_credentials._find_claude_code_keychain_item", lambda: None)
        run = MagicMock(return_value=MagicMock(returncode=0))
        monkeypatch.setattr(subprocess, "run", run)

        _mirror_claude_code_credentials_to_keychain("a", "b", 1, spent_refresh_token="old")

        run.assert_not_called()

    @pytest.mark.platforms("macos")
    def test_only_the_item_holding_the_spent_pair_is_updated(self, monkeypatch):
        """A different pair in the Keychain is another login or a rotation Claude Code already made;
        overwriting it would be the bug in the other direction."""
        item = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"}})
        monkeypatch.setattr("agent.anthropic_credentials._find_claude_code_keychain_item", lambda: item)
        run = MagicMock(return_value=MagicMock(returncode=0))
        monkeypatch.setattr(subprocess, "run", run)

        _mirror_claude_code_credentials_to_keychain("A1", "R1", 1, spent_refresh_token="not-R0")
        run.assert_not_called()

        _mirror_claude_code_credentials_to_keychain("A1", "R1", 1, spent_refresh_token="R0")
        (argv,), kwargs = run.call_args
        assert argv == ["security", "-i"]
        assert json.loads(bytes.fromhex(kwargs["input"].split(" -X ", 1)[1].strip()))["claudeAiOauth"] == {
            "accessToken": "A1", "refreshToken": "R1", "expiresAt": 1}

    @pytest.mark.platforms("macos")
    def test_no_write_when_the_command_line_exceeds_the_security_i_line_limit(self, monkeypatch):
        """``security -i`` reads stdin in lines of at most 4095 bytes: a longer line runs its first
        4095 bytes as the command (a truncated ``-X`` value) and the tail as a bogus second one,
        so ``add-generic-password -U`` clobbers the item with a truncated payload. An oversized
        line is never handed to the tool, and the rotation it could not take is a failed commit."""
        item = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"},
                        "mcpOAuth": {f"srv-{i}": {"t": "x" * 40} for i in range(60)}})
        monkeypatch.setattr(
            "agent.anthropic_credentials._find_claude_code_keychain_item", lambda: item
        )
        run = MagicMock(return_value=MagicMock(returncode=0))
        monkeypatch.setattr(subprocess, "run", run)

        with pytest.raises(CredentialPersistError, match="security -i command line is .* 4095-byte"):
            _mirror_claude_code_credentials_to_keychain("A1", "R1", 1, spent_refresh_token="R0")

        run.assert_not_called()

    @pytest.mark.platforms("macos")
    def test_a_fitting_payload_still_writes_unchanged(self, monkeypatch):
        """The guard only rejects lines past the limit: a payload that fits (the shape before
        ``mcpOAuth`` entries grew the item) keeps the exact command line the mirror always built."""
        item = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"}})
        monkeypatch.setattr("agent.anthropic_credentials._find_claude_code_keychain_item", lambda: item)
        run = MagicMock(return_value=MagicMock(returncode=0))
        monkeypatch.setattr(subprocess, "run", run)

        _mirror_claude_code_credentials_to_keychain("A1", "R1", 1, spent_refresh_token="R0")

        (argv,), kwargs = run.call_args
        line = kwargs["input"]
        assert argv == ["security", "-i"]
        assert len(line.rstrip("\n")) <= 4095
        assert json.loads(bytes.fromhex(line.split(" -X ", 1)[1].strip()))["claudeAiOauth"] == {
            "accessToken": "A1", "refreshToken": "R1", "expiresAt": 1}


class TestKeychainLookupPrefersClaudeCodesAccount:
    """Several items can share the ``Claude Code-credentials`` service (other accounts, a migrated Mac).
    Claude Code reads only the one under ``-a $USER``; an unscoped lookup returns whichever comes first.
    Each read stays one ``security`` process: the resolver reads the Keychain on every turn."""

    @staticmethod
    def _security(items: dict[str, dict], first_unscoped: str):
        """Fake ``security``: ``items`` maps account -> payload; an unscoped lookup returns ``first_unscoped``."""
        calls = []

        def run(argv, **_kwargs):
            calls.append(argv)
            account = argv[argv.index("-a") + 1] if "-a" in argv else first_unscoped
            if account not in items:
                return MagicMock(returncode=44, stdout="", stderr="security: SecKeychainSearchCopyNext: not found")
            blob = json.dumps(items[account])
            if "-w" in argv:
                return MagicMock(returncode=0, stdout=blob + "\n", stderr="")
            return MagicMock(returncode=0, stdout=f'    "acct"<blob>="{account}"\n',
                             stderr=f"password: 0x{blob.encode().hex()}  \"...\"\n")

        return run, calls

    @pytest.mark.platforms("macos")
    def test_the_users_item_wins_over_a_stale_item_listed_first(self, monkeypatch):
        live = {"claudeAiOauth": {"accessToken": "sk-ant-oat01-live", "refreshToken": "R-live", "expiresAt": 2}}
        stale = {"claudeAiOauth": {"accessToken": "sk-ant-oat01-stale", "refreshToken": "R-stale", "expiresAt": 1}}
        run, calls = self._security({"alice": live, "old-mac": stale}, first_unscoped="old-mac")
        monkeypatch.setenv("USER", "alice")
        monkeypatch.setattr(subprocess, "run", run)

        assert _find_claude_code_keychain_item() == ("alice", live)
        assert _read_claude_code_credentials_from_keychain()["accessToken"] == "sk-ant-oat01-live"
        assert len(calls) == 2 and all(argv[2:4] == ["-a", "alice"] for argv in calls)

    @pytest.mark.platforms("macos")
    def test_an_item_under_another_account_is_not_adopted(self, monkeypatch):
        """Claude Code does not read it either: with no item under its account it is logged out."""
        other = {"claudeAiOauth": {"accessToken": "sk-ant-oat01-other", "refreshToken": "R", "expiresAt": 1}}
        run, calls = self._security({"someone-else": other}, first_unscoped="someone-else")
        monkeypatch.setenv("USER", "alice")
        monkeypatch.setattr(subprocess, "run", run)

        assert _find_claude_code_keychain_item() is None
        assert _read_claude_code_credentials_from_keychain() is None
        assert len(calls) == 2 and all(argv[2:4] == ["-a", "alice"] for argv in calls)

    @pytest.mark.platforms("macos")
    def test_no_item_at_all_is_none(self, monkeypatch):
        run, calls = self._security({}, first_unscoped="nobody")
        monkeypatch.setenv("USER", "alice")
        monkeypatch.setattr(subprocess, "run", run)

        assert _find_claude_code_keychain_item() is None
        assert _read_claude_code_credentials_from_keychain() is None
        assert len(calls) == 2  # one process per read, as before the account scoping

    @pytest.mark.platforms("macos")
    def test_a_real_failure_on_the_users_item_does_not_fall_through(self, monkeypatch):
        """Locked keychain / access denied (not exit 44) must not land on another account's stale item."""
        from agent.anthropic_credentials import KeychainUnreadableError

        calls = []

        def run(argv, **_kwargs):
            calls.append(argv)
            if "-a" in argv:
                return MagicMock(returncode=51, stdout="", stderr="User interaction is not allowed.")
            stale = json.dumps({"claudeAiOauth": {"accessToken": "sk-ant-oat01-stale", "refreshToken": "R"}})
            return MagicMock(returncode=0, stdout=stale + "\n", stderr="")

        monkeypatch.setenv("USER", "alice")
        monkeypatch.setattr(subprocess, "run", run)

        assert _read_claude_code_credentials_from_keychain() is None
        with pytest.raises(KeychainUnreadableError):
            _find_claude_code_keychain_item()
        assert len(calls) == 2 and all(argv[2:4] == ["-a", "alice"] for argv in calls)

    def test_account_falls_back_to_the_os_user_name_without_user(self, monkeypatch):
        import pwd

        from agent import anthropic_credentials

        monkeypatch.delenv("USER", raising=False)
        monkeypatch.setenv("LOGNAME", "old-account")  # getpass would pick this; Claude Code does not
        monkeypatch.setattr(pwd, "getpwuid", lambda _uid: MagicMock(pw_name="bob"))
        assert anthropic_credentials._claude_code_keychain_account() == "bob"

        def no_user(_uid):
            raise KeyError("no passwd entry")

        monkeypatch.setattr(pwd, "getpwuid", no_user)
        assert anthropic_credentials._claude_code_keychain_account() == ""
