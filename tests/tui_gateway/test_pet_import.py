"""Importing pet files follows the requested profile and never overwrites a pet."""

import base64
import io
import json
import struct

import hermes_yaml as yaml
import pytest
from PIL import Image

from tui_gateway import server


def _vrm() -> bytes:
	payload = json.dumps({"asset": {"version": "2.0"}, "extensions": {"VRMC_vrm": {}}}).encode()
	payload += b" " * (-len(payload) % 4)
	return struct.pack("<4sIIII", b"glTF", 2, 20 + len(payload), len(payload), 0x4E4F534A) + payload


def _webp(size=(1536, 1872)) -> bytes:
	output = io.BytesIO()
	Image.new("RGBA", size, (0, 0, 0, 0)).save(output, format="WEBP")
	return output.getvalue()


def _import(name, data, profile="code"):
	return server.handle_request({"id": "import", "method": "pet.import", "params": {
		"profile": profile, "filename": name, "dataBase64": base64.b64encode(data).decode("ascii")
	}})


@pytest.fixture
def homes(tmp_path, monkeypatch):
	launch, worker = tmp_path / "launch", tmp_path / "worker"
	for home in (launch, worker):
		home.mkdir()
		(home / "config.yaml").write_text("{}", encoding="utf-8")
	monkeypatch.setenv("HERMES_HOME", str(launch))
	monkeypatch.setattr(server, "_hermes_home", launch)
	monkeypatch.setattr(server, "_profile_home", lambda name: worker if name == "code" else None)
	return launch, worker


@pytest.mark.parametrize("filename,data,asset", [
	("Avatar.vrm", _vrm(), "model.vrm"),
	("Avatar.webp", _webp(), "spritesheet.webp"),
])
def test_import_copies_selects_and_never_overwrites(homes, filename, data, asset):
	launch, worker = homes
	first = _import(filename, data)["result"]
	second = _import(filename, data)["result"]
	assert first["slug"] != second["slug"]
	for result in (first, second):
		assert (worker / "pets" / result["slug"] / asset).read_bytes() == data
	config = yaml.safe_load((worker / "config.yaml").read_text(encoding="utf-8-sig"))
	assert config["display"]["pet"]["slug"] == second["slug"]
	assert config["display"]["pet"]["enabled"] is True
	assert not (launch / "pets").exists()
	gallery = server.handle_request({"id": "gallery", "method": "pet.gallery", "params": {"profile": "code", "localOnly": True}})["result"]
	assert any(p["slug"] == second["slug"] and p["imported"] for p in gallery["pets"])
	assert gallery["catalogComplete"] is False


def test_gallery_reports_manifest_failure_and_recovery(homes, monkeypatch):
	from agent.pet import manifest

	def unavailable():
		raise manifest.ManifestError("offline")

	monkeypatch.setattr(manifest, "fetch_manifest", unavailable)
	request = {"id": "gallery", "method": "pet.gallery", "params": {"profile": "code"}}
	assert server.handle_request(request)["result"]["catalogComplete"] is False
	monkeypatch.setattr(manifest, "fetch_manifest", lambda: [])
	assert server.handle_request(request)["result"]["catalogComplete"] is True


def test_rejects_invalid_assets_without_writing(homes):
	_, worker = homes
	for name, data in [("broken.vrm", b"not a vrm"), ("photo.webp", _webp((100, 100))), ("file.txt", b"text")]:
		assert "error" in _import(name, data)
	assert not (worker / "pets").exists()
