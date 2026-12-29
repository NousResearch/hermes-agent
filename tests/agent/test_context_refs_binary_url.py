"""An ``@url:`` link to a binary download never holds the turn on a page fetch (#173175)."""
import asyncio

import pytest

from agent.context_references import preprocess_context_references_async


def _expand(tmp_path, *urls):
    fetched = []

    async def fetcher(url):
        fetched.append(url)
        return f"PAGE[{url}]"

    message = "compare " + " ".join(f"@url:{url}" for url in urls)
    result = asyncio.run(preprocess_context_references_async(
        message, cwd=tmp_path, context_length=100_000, url_fetcher=fetcher))
    return fetched, result


def test_binary_downloads_are_named_not_fetched_and_pages_beside_them_still_are(tmp_path):
    page = "https://hub.example/org/model"
    binaries = ["https://hub.example/org/model/resolve/main/model-00001-of-00005.safetensors",
                "https://dl.example/build.tar.gz?token=x", "https://dl.example/Tool%20Setup.EXE"]
    fetched, result = _expand(tmp_path, page, *binaries)
    assert fetched == [page]
    assert f"PAGE[{page}]" in result.message and not result.warnings and not result.blocked
    assert all(f"📎 @url:{url}" in result.message for url in binaries)


@pytest.mark.parametrize("url", [
    "https://github.com/org/repo/blob/main/weights.bin", "https://en.wikipedia.org/wiki/Setup.exe",
    "https://example.zip", "https://example.com/paper.pdf", "https://example.com/v1.0", "https://example.com/?file=a.zip",
    "https://man.archlinux.org/man/ld.so",
])
def test_pages_and_readable_documents_are_still_fetched(tmp_path, url):
    assert _expand(tmp_path, url)[0] == [url]
