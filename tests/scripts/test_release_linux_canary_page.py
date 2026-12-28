"""Tests for appending verified Linux AppImage rows to the Canary downloads page."""
from __future__ import annotations

import pytest

from scripts.releases import channel_page, linux, r2
from tests.scripts.test_release_linux import (
    COMMIT,
    _good_evidence,
    _inputs,
    _seed_artifacts,
    _stage_both_arches_via_handoff,
)
from tests.scripts.test_release_r2 import r2_server


def _render_canary_page(tag: str, base_url: str, *, include_linux: bool = False) -> str:
    from hermes_cli.update_channel import artifact_version, release_version

    prefix = f"releases/tag/{tag}/HermesBundled-{artifact_version(release_version(tag))}"
    page = channel_page.render_channel_page(
        tag, [f"{prefix}-mac-arm64.dmg", f"{prefix}-win-x64.msixbundle", f"{prefix}-win-arm64.msixbundle"], base_url)
    if not include_linux:
        return page
    _feeds, appimages = _inputs(tag)
    updated = channel_page.with_linux(page, tag=tag, sizes={key: len(data) for key, data in appimages.items()})
    assert updated is not None and all(key in updated for key in appimages)
    return updated


def _meta_build_tags(page_html: str) -> list[str | None]:
    from hermes_cli.source_releases import _BuildMetadata

    parser = _BuildMetadata()
    parser.feed(page_html)
    return parser.tags


def test_publish_admitted_canary_appends_linux_rows_strictly_after_feeds_and_is_idempotent(
    request,
    monkeypatch,
):
    server = request.getfixturevalue("r2_server")
    tag = "canary.20261208T064730Z-v1.0.0"
    base_url = "https://cdn.example"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", base_url)
    feeds, bytes_by_key = _inputs(tag)
    _seed_artifacts(server, bytes_by_key)
    page_key = "releases/canary/index.html"
    initial_page = _render_canary_page(tag, base_url)
    server.store[page_key] = (initial_page.encode("utf-8"), '"page-v1"')
    authority = linux.ChannelAuthority(
        channel="canary",
        claim_tag=tag,
        commit=COMMIT,
        publish_canary_succeeded=True,
    )

    result = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert result["published"] is True
    assert result["written"] == [
        "releases/linux/canary/canary-linux.yml",
        "releases/linux/canary/canary-linux-arm64.yml",
    ]

    updated_page = server.store[page_key][0].decode("utf-8")
    assert updated_page == _render_canary_page(tag, base_url, include_linux=True)
    assert _meta_build_tags(updated_page) == [tag]
    assert result["canary_page"] == "updated"

    put_requests = [(path, headers) for method, path, headers in server.requests if method == "PUT"]
    assert len(put_requests) == 3
    assert put_requests[0][0].endswith("releases/linux/canary/canary-linux.yml")
    assert put_requests[1][0].endswith("releases/linux/canary/canary-linux-arm64.yml")
    assert put_requests[2][0].endswith(page_key)
    page_put_headers = {k.lower(): v for k, v in put_requests[2][1].items()}
    assert page_put_headers["if-match"] == '"page-v1"'
    assert page_put_headers["cache-control"] == "no-store"
    assert page_put_headers["content-type"] == "text/html; charset=utf-8"

    page_get_idx = next(i for i, (m, p, _) in enumerate(server.requests) if m == "GET" and p.endswith(page_key))
    arm64_readback_idx = max(
        i for i, (m, p, _) in enumerate(server.requests)
        if m == "GET" and p.endswith("releases/linux/canary/canary-linux-arm64.yml")
    )
    assert page_get_idx > arm64_readback_idx

    server.requests.clear()
    retry = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert retry["published"] is True
    assert retry["written"] == []
    assert retry["canary_page"] == "unchanged"
    assert [m for m, _, _ in server.requests if m == "PUT"] == []
    assert server.store[page_key][0].decode("utf-8") == updated_page


def test_publish_admitted_canary_fails_closed_when_page_missing_or_mismatched(
    request,
    monkeypatch,
    capsys,
):
    server = request.getfixturevalue("r2_server")
    tag = "canary.20261208T064730Z-v1.0.0"
    newer_tag = "canary.20261209T064730Z-v1.0.0"
    base_url = "https://cdn.example"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", base_url)
    feeds, bytes_by_key = _inputs(tag)
    _seed_artifacts(server, bytes_by_key)
    authority = linux.ChannelAuthority(
        channel="canary",
        claim_tag=tag,
        commit=COMMIT,
        publish_canary_succeeded=True,
    )

    page_key = "releases/canary/index.html"
    missing_res = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert missing_res["published"] is True
    assert missing_res["canary_page"] == "skipped:missing"
    assert page_key not in server.store
    assert not any(m == "PUT" and p.endswith(page_key) for m, p, _ in server.requests)
    assert capsys.readouterr().err

    newer_bytes = _render_canary_page(newer_tag, base_url).encode("utf-8")
    server.store[page_key] = (newer_bytes, '"newer-v1"')
    server.requests.clear()

    mismatch_res = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert mismatch_res["published"] is True
    assert mismatch_res["canary_page"] == "skipped:mismatched_build"
    assert server.store[page_key][0] == newer_bytes
    assert not any(m == "PUT" and p.endswith(page_key) for m, p, _ in server.requests)
    assert capsys.readouterr().err


@pytest.mark.parametrize("race_outcome", ["newer-tag", "same-tag-already-updated", "same-tag-rerendered"])
def test_publish_admitted_canary_handles_412_conflict_by_rereading_once(
    request,
    monkeypatch,
    race_outcome,
):
    server = request.getfixturevalue("r2_server")
    tag = "canary.20261208T064730Z-v1.0.0"
    newer_tag = "canary.20261209T064730Z-v1.0.0"
    base_url = "https://cdn.example"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", base_url)
    feeds, bytes_by_key = _inputs(tag)
    _seed_artifacts(server, bytes_by_key)
    page_key = "releases/canary/index.html"
    initial_page = _render_canary_page(tag, base_url)
    server.store[page_key] = (initial_page.encode("utf-8"), '"etag-v1"')

    if race_outcome == "newer-tag":
        concurrent_html = _render_canary_page(newer_tag, base_url)
    elif race_outcome == "same-tag-already-updated":
        concurrent_html = _render_canary_page(tag, base_url, include_linux=True)
    else:
        concurrent_html = _render_canary_page(tag, base_url)

    real_signed_request = r2.signed_request
    injected = {"done": False}

    def inject_race_before_first_page_put(method, url, *args, **kwargs):
        if method == "PUT" and url.endswith(page_key) and not injected["done"]:
            injected["done"] = True
            server.store[page_key] = (concurrent_html.encode("utf-8"), '"etag-v2"')
        return real_signed_request(method, url, *args, **kwargs)

    monkeypatch.setattr(r2, "signed_request", inject_race_before_first_page_put)
    authority = linux.ChannelAuthority(
        channel="canary",
        claim_tag=tag,
        commit=COMMIT,
        publish_canary_succeeded=True,
    )

    result = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert result["published"] is True
    assert result["written"] == [
        "releases/linux/canary/canary-linux.yml",
        "releases/linux/canary/canary-linux-arm64.yml",
    ]
    page_puts = [(p, h) for m, p, h in server.requests if m == "PUT" and p.endswith(page_key)]
    page_gets = [p for m, p, _ in server.requests if m == "GET" and p.endswith(page_key)]
    assert len(page_gets) == 2

    if race_outcome == "newer-tag":
        assert result["canary_page"] == "skipped:mismatched_build"
        assert len(page_puts) == 1
        assert server.store[page_key][0].decode("utf-8") == concurrent_html
        assert _meta_build_tags(server.store[page_key][0].decode("utf-8")) == [newer_tag]
    elif race_outcome == "same-tag-already-updated":
        assert result["canary_page"] == "unchanged"
        assert len(page_puts) == 1
        assert server.store[page_key][0].decode("utf-8") == concurrent_html
    else:
        assert result["canary_page"] == "updated"
        assert len(page_puts) == 2
        assert page_puts[0][1]["If-Match"] == '"etag-v1"'
        assert page_puts[1][1]["If-Match"] == '"etag-v2"'
        final_html = server.store[page_key][0].decode("utf-8")
        assert final_html == _render_canary_page(tag, base_url, include_linux=True)
        assert _meta_build_tags(final_html) == [tag]


def test_publish_admitted_canary_page_failure_or_repeated_412_never_fails_published_feeds(
    request,
    monkeypatch,
    capsys,
):
    server = request.getfixturevalue("r2_server")
    tag = "canary.20261208T064730Z-v1.0.0"
    base_url = "https://cdn.example"
    monkeypatch.setenv("CLOUDFLARE_R2_PUBLIC_URL", base_url)
    feeds, bytes_by_key = _inputs(tag)
    _seed_artifacts(server, bytes_by_key)
    page_key = "releases/canary/index.html"
    initial_bytes = _render_canary_page(tag, base_url).encode("utf-8")
    server.store[page_key] = (initial_bytes, '"etag-v1"')
    server.fail_put = page_key
    authority = linux.ChannelAuthority(
        channel="canary",
        claim_tag=tag,
        commit=COMMIT,
        publish_canary_succeeded=True,
    )

    failed = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert failed["published"] is True
    assert failed["written"] == [
        "releases/linux/canary/canary-linux.yml",
        "releases/linux/canary/canary-linux-arm64.yml",
    ]
    assert failed["canary_page"] == "failed"
    for key in failed["written"]:
        assert key in server.store
    assert server.store[page_key][0] == initial_bytes
    assert capsys.readouterr().err

    server.fail_put = None
    real_signed_request = r2.signed_request
    race_version = {"n": 1}

    def bump_etag_before_every_page_put(method, url, *args, **kwargs):
        if method == "PUT" and url.endswith(page_key):
            race_version["n"] += 1
            server.store[page_key] = (initial_bytes, f'"etag-v{race_version["n"]}"')
        return real_signed_request(method, url, *args, **kwargs)

    monkeypatch.setattr(r2, "signed_request", bump_etag_before_every_page_put)
    server.requests.clear()
    conflicted = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert conflicted["published"] is True
    assert conflicted["skipped"] == [
        "releases/linux/canary/canary-linux.yml",
        "releases/linux/canary/canary-linux-arm64.yml",
    ]
    assert conflicted["canary_page"] == "skipped:conflict"
    assert len([p for m, p, _ in server.requests if m == "PUT" and p.endswith(page_key)]) == 2
    assert server.store[page_key][0] == initial_bytes
    assert capsys.readouterr().err

    monkeypatch.setattr(r2, "signed_request", real_signed_request)
    server.requests.clear()
    repaired = linux.publish_admitted(
        tag=tag,
        commit=COMMIT,
        feeds_by_arch=feeds,
        arch_evidence=_good_evidence(tag),
        authority=authority,
    )
    assert repaired["published"] is True
    assert repaired["canary_page"] == "updated"
    assert server.store[page_key][0].decode("utf-8") == _render_canary_page(tag, base_url, include_linux=True)


def test_publish_from_env_keeps_the_canary_pages_own_origin_and_stable_never_touches_pages(
    tmp_path,
    request,
):
    server = request.getfixturevalue("r2_server")
    tag = "canary.20261208T064730Z-v1.0.0"
    custom_base = "https://canary-cdn.example"
    _stage_both_arches_via_handoff(tmp_path, tag)
    page_key = "releases/canary/index.html"
    server.store[page_key] = (_render_canary_page(tag, custom_base).encode("utf-8"), '"env-v1"')
    server.requests.clear()

    res = linux.publish_from_env({
        "RELEASE_TAG": tag,
        "RELEASE_ARCHIVE_TAG": tag,
        "RELEASE_COMMIT": COMMIT,
        "LINUX_X64_STAGED": "true",
        "LINUX_X64_SMOKE_PASSED": "true",
        "LINUX_ARM64_STAGED": "true",
        "LINUX_ARM64_SMOKE_PASSED": "true",
        "PUBLISH_CANARY_RESULT": "success",
        "CLOUDFLARE_R2_PUBLIC_URL": "https://another-origin.example/",
    })
    assert res["published"] is True
    rendered = server.store[page_key][0].decode("utf-8")
    assert rendered == _render_canary_page(tag, custom_base, include_linux=True)
    assert res["canary_page"] == "updated"

    stable_tag = "v1.0.0"
    stable_archive = "rc.1-v1.0.0"
    stable_feeds, stable_bytes = _inputs(stable_tag, archive=stable_archive)
    _seed_artifacts(server, stable_bytes)
    stable_page = _render_canary_page(stable_tag, custom_base).encode("utf-8")
    server.store["releases/stable/index.html"] = (stable_page, '"stable-v1"')
    server.requests.clear()

    stable_res = linux.publish_admitted(
        tag=stable_tag,
        commit=COMMIT,
        archive=stable_archive,
        feeds_by_arch=stable_feeds,
        arch_evidence=_good_evidence(stable_archive),
        authority=linux.ChannelAuthority("stable", stable_archive, COMMIT, sequencer_promoted=True),
    )
    assert stable_res["published"] is True
    assert stable_res["canary_page"] is None
    assert not any(p.endswith("index.html") for _, p, _ in server.requests)
    assert server.store["releases/stable/index.html"][0] == stable_page
