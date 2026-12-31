"""prompt.submit attachments and ACP image staging stay inside the profile image cache (PR #106742 security lane)."""
import base64
import os
from pathlib import Path

import pytest

from persistence.core.errors import AuthorityRefusal

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def test_hardlink_in_staging_to_outside_file_is_refused(tmp_path, monkeypatch):
    from gateway.platforms import base
    from gateway.session_ingress_media import admit_attachments
    staging = tmp_path / "home" / "cache" / "images"
    staging.mkdir(parents=True)
    monkeypatch.setattr(base, "get_image_cache_dir", lambda: staging)
    monkeypatch.setattr(base, "get_document_cache_dir", lambda: tmp_path / "home" / "cache" / "documents")
    secret = tmp_path / "id_rsa"
    secret.write_bytes(PNG + b"PRIVATE")
    (staging / "own.png").write_bytes(PNG)
    assert admit_attachments([{"path": str(staging / "own.png"), "mime": "image/png"}])  # control
    os.link(secret, staging / "planted.png")
    with pytest.raises(AuthorityRefusal):
        admit_attachments([{"path": str(staging / "planted.png"), "mime": "image/png"}])


@pytest.mark.parametrize("mime", ["image/png/../../../../escape", "image/svg+xml", "text/html", "image/gif"])
def test_acp_image_mime_never_chooses_the_staged_extension(tmp_path, monkeypatch, mime):
    """The extension and admitted type come from the sniffed bytes (png/jpeg/gif/webp), never the
    client's declared text: PNG bytes declared as anything stage as ``.png`` / ``image/png``."""
    from acp.schema import ImageContentBlock
    from acp_adapter.content import _content_blocks_to_openai_user_content
    import asyncio
    from acp_adapter.gateway_media import stage_user_content
    from gateway.platforms import base
    staging = tmp_path / "home" / "cache" / "images"
    staging.mkdir(parents=True)
    monkeypatch.setattr(base, "get_image_cache_dir", lambda: staging)
    block = ImageContentBlock(type="image", data=base64.b64encode(PNG).decode(), mime_type=mime)
    _, (attachment,) = asyncio.run(stage_user_content(_content_blocks_to_openai_user_content([block])))
    assert attachment["mime"] == "image/png"
    assert [p.suffix for p in staging.iterdir()] == [".png"]
    assert Path(attachment["path"]).parent == staging


def _image_parts(count):
    url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    return [{"type": "image_url", "image_url": {"url": url}}] * count


def test_more_images_than_the_limit_names_the_limit(tmp_path, monkeypatch):
    """11 images used to fail as -32603 Internal error (bare acp_content_invalid); the refusal must
    name the 10-image limit so the user knows to split the message (#180265)."""
    import acp
    import asyncio
    from acp_adapter.gateway_media import stage_user_content
    from gateway.platforms import base
    staging = tmp_path / "home" / "cache" / "images"
    staging.mkdir(parents=True)
    monkeypatch.setattr(base, "get_image_cache_dir", lambda: staging)
    _, attachments = asyncio.run(stage_user_content(_image_parts(10)))
    assert len(attachments) == 10
    with pytest.raises(acp.RequestError) as refused:
        asyncio.run(stage_user_content(_image_parts(11)))
    assert refused.value.code == -32602
    assert "up to 10 images" in str(refused.value)


def test_invalid_base64_image_names_the_problem(tmp_path, monkeypatch):
    import acp
    import asyncio
    from acp_adapter.gateway_media import stage_user_content
    from gateway.platforms import base
    staging = tmp_path / "home" / "cache" / "images"
    staging.mkdir(parents=True)
    monkeypatch.setattr(base, "get_image_cache_dir", lambda: staging)
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,not!base64!"}}]
    with pytest.raises(acp.RequestError) as refused:
        asyncio.run(stage_user_content(parts))
    assert refused.value.code == -32602
    assert "base64" in str(refused.value)


def test_refused_prompt_leaves_no_staged_files(tmp_path, monkeypatch):
    """A prompt refused after some images staged (over limit, or a later undecodable image)
    must clean up the files it staged, not orphan them in the profile image cache."""
    import acp
    import asyncio
    from acp_adapter.gateway_media import stage_user_content
    from gateway.platforms import base
    staging = tmp_path / "home" / "cache" / "images"
    staging.mkdir(parents=True)
    monkeypatch.setattr(base, "get_image_cache_dir", lambda: staging)
    with pytest.raises(acp.RequestError):
        asyncio.run(stage_user_content(_image_parts(11)))
    assert list(staging.iterdir()) == []
    bad = {"type": "image_url", "image_url": {"url": "data:image/png;base64,not!base64!"}}
    with pytest.raises(acp.RequestError):
        asyncio.run(stage_user_content(_image_parts(2) + [bad]))
    assert list(staging.iterdir()) == []
