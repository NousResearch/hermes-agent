"""Approval-mode polling leaves a profile nobody is watching alone.

The first pass seeds a profile's mode (it is read once); after that the mode is only read again when a
client has a chat open on the profile, because a repaint has nobody to reach otherwise.
"""

import types


def test_an_unwatched_profile_approval_mode_is_left_alone_until_a_client_binds(tmp_path, monkeypatch):
    from gateway import session_approval_mode as approval

    config = tmp_path / "config.yaml"
    config.write_text("display: {}\n")
    published, mode = [], ["manual"]
    loop = types.SimpleNamespace(is_closed=lambda: False, call_soon_threadsafe=lambda fn, arg: published.append(arg))
    live = types.SimpleNamespace(subscribers={})
    authority = types.SimpleNamespace(profile_id=str(tmp_path), sessions={"s": live}, retiring=False, _loop=loop)
    runner = types.SimpleNamespace(session_authorities=types.SimpleNamespace(serving=lambda: [authority]))
    reads = []
    monkeypatch.setattr(approval, "_seen", {})
    monkeypatch.setattr(approval, "profile_approval_mode", lambda _: reads.append(1) or mode[0])

    approval.poll_approval_modes(runner)  # first sight seeds
    mode[0] = "off"
    config.write_text("display: {skin: mono}\n")
    approval.poll_approval_modes(runner)
    assert (len(reads), published) == (1, [])

    live.subscribers["window"] = object()
    approval.poll_approval_modes(runner)
    assert published == [authority]
