"""A server-owned prompt admits staged audio files and videos as attachments (Desktop/Webapp clips)."""

from gateway import session_ingress_media as ingress
from gateway.platforms.base import MessageType


def test_clip_mimes_are_admissible_beside_images():
    assert ingress._admissible_mime("image/png")
    assert ingress._admissible_mime("audio/wav") and ingress._admissible_mime("video/mp4")
    assert not ingress._admissible_mime("application/pdf")


def test_an_audio_clip_restores_as_an_audio_file_never_a_voice_note(monkeypatch):
    monkeypatch.setattr(ingress, "restore_native_media", lambda media: [m["path"] for m in media])
    payload = {"attachments_v1": {"media": [{"path": "/s/beeps.wav"}, {"path": "/s/clip.mp4"}],
                                  "media_types": ["audio/wav", "video/mp4"]}}

    restored = ingress.restore_attachments(payload)

    assert restored["media_urls"] == ["/s/beeps.wav", "/s/clip.mp4"]
    assert restored["message_type"] == MessageType.AUDIO


def test_image_only_admission_keeps_its_message_type(monkeypatch):
    monkeypatch.setattr(ingress, "restore_native_media", lambda media: [m["path"] for m in media])
    payload = {"attachments_v1": {"media": [{"path": "/s/a.png"}], "media_types": ["image/png"]}}

    assert "message_type" not in ingress.restore_attachments(payload)
