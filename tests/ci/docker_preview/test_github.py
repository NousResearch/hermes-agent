"""GitHub list endpoints are read to their last page."""
from scripts.ci.docker_preview import github
from tests.ci.docker_preview.fakes import Canned


def test_pages_reads_until_a_short_page():
    pages = {1: [{"n": n} for n in range(100)], 2: [{"n": n} for n in range(100, 200)], 3: [{"n": 200}]}

    def answer(method, path, body):
        page = int(path.rsplit("page=", 1)[1])
        return 200, {"total_count": 201, "artifacts": pages.get(page, [])}

    fetch = Canned({("GET", f"/repos/o/r/actions/runs/1/artifacts?per_page=100&page={page}"): answer for page in (1, 2, 3)})

    items = github.pages(fetch, "/repos/o/r/actions/runs/1/artifacts", "artifacts")

    assert [item["n"] for item in items] == list(range(201))
    assert [path for _, path, _ in fetch.calls] == [
        f"/repos/o/r/actions/runs/1/artifacts?per_page=100&page={page}" for page in (1, 2, 3)]


def test_pages_reads_a_bare_list():
    fetch = Canned({("GET", "/repos/o/r/issues/1/events?per_page=100&page=1"): (200, [{"event": "closed"}])})

    assert github.pages(fetch, "/repos/o/r/issues/1/events") == [{"event": "closed"}]
