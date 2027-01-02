"""The microsoft-teams-apps file sign-in the Teams adapter relies on, checked against the real SDK."""

import asyncio
import importlib.util
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from gateway.config import PlatformConfig


def _sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("microsoft_teams.apps") is not None
    except (ImportError, ValueError):
        return False


def _certificate_file(path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "bot")])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + timedelta(days=1)).sign(key, hashes.SHA256()))
    path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        + cert.public_bytes(serialization.Encoding.PEM))
    return str(path)


@pytest.mark.skipif(not _sdk_installed(), reason="needs the teams extra (microsoft-teams-apps)")
def test_the_real_sdk_signs_in_with_our_certificate_in_the_files_tenant(tmp_path, monkeypatch):
    from plugins.platforms.teams.adapter import TeamsAdapter, _AiohttpBridgeAdapter, _suppress_third_party_dotenv
    with _suppress_third_party_dotenv():  # the SDK loads a cwd .env at import (#62935)
        from microsoft_teams.apps import App, token_manager
    asked = {}

    class Microsoft:  # MSAL's client, minus its network
        def __init__(self, client_id, *, client_credential, authority):
            asked.update(client_id=client_id, authority=authority, thumbprint=client_credential["thumbprint"])

        def acquire_token_for_client(self, scopes):
            asked["scopes"] = scopes
            return {"access_token": jwt.encode({"appidacr": "2", "exp": 4102444800}, "k" * 32)}
    monkeypatch.setattr(token_manager, "ConfidentialClientApplication", Microsoft)
    adapter = TeamsAdapter(PlatformConfig(enabled=True, extra={
        "client_id": "bot", "client_secret": "s", "tenant_id": "home",
        "client_certificate_path": _certificate_file(tmp_path / "bot.pem")}))
    adapter._app = App(client_id="bot", client_secret="s", tenant_id="home",
                       http_server_adapter=_AiohttpBridgeAdapter(web.Application()), **adapter._file_credential)
    assert asyncio.run(adapter._sharepoint_token("contoso.sharepoint.com", "file-tenant"))
    assert asked["client_id"] == "bot" and asked["authority"].endswith("/file-tenant") and asked["thumbprint"]
    assert asked["scopes"] == ["https://contoso.sharepoint.com/.default"]
