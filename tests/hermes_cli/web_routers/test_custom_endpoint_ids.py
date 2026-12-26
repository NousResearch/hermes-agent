"""A new custom endpoint never takes the id of one saved under another name."""

import pytest

from hermes_cli.config import get_config_path, get_env_value, load_config

URL = "/api/providers/custom-endpoints"


@pytest.fixture
def client():
    starlette = pytest.importorskip("starlette.testclient")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = starlette.TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return client


def _save(client, name, port, model="m"):
    resp = client.post(URL, json={"name": name, "base_url": f"http://127.0.0.1:{port}/v1",
                                  "model": model, "api_key": f"sk-{port}"})
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.parametrize(
    "first, second, slug",
    [("会社サーバー", "自宅サーバー", "custom"), ("東京 1", "大阪 1", "1")],
)
def test_names_sharing_a_slug_stay_separate_endpoints(client, first, second, slug):
    """The id made from a name keeps only ASCII, so different names can share one."""
    assert _save(client, first, 9391)["id"] == slug
    assert _save(client, second, 9392)["id"] == f"{slug}-2"
    # Saving the same name again, still without an id, updates that endpoint.
    assert _save(client, second, 9392, model="m2")["id"] == f"{slug}-2"

    providers = load_config()["providers"]
    assert set(providers) == {slug, f"{slug}-2"}
    assert providers[slug]["name"] == first
    assert providers[slug]["base_url"] == "http://127.0.0.1:9391/v1"
    assert get_env_value(providers[slug]["key_env"]) == "sk-9391"
    assert providers[f"{slug}-2"]["name"] == second
    assert providers[f"{slug}-2"]["model"] == "m2"
    assert get_env_value(providers[f"{slug}-2"]["key_env"]) == "sk-9392"

    # Freeing the plain slug does not give the second name a twin there.
    assert client.delete(f"{URL}/{slug}").status_code == 200
    assert _save(client, second, 9392)["id"] == f"{slug}-2"
    assert set(load_config()["providers"]) == {f"{slug}-2"}


def test_new_endpoint_leaves_a_legacy_row_with_the_same_slug(client):
    """A ``custom_providers`` row holds its slug as much as a ``providers`` entry does."""
    get_config_path().write_text(
        "custom_providers:\n"
        "  - name: 会社サーバー\n"
        "    base_url: http://127.0.0.1:9391/v1\n"
        "    model: m\n",
        encoding="utf-8",
    )

    saved = _save(client, "自宅サーバー", 9392)

    assert saved["id"] == "custom-2"
    listed = {e["name"]: e["base_url"] for e in saved["endpoints"]}
    assert listed["会社サーバー"] == "http://127.0.0.1:9391/v1"
    assert listed["自宅サーバー"] == "http://127.0.0.1:9392/v1"


@pytest.mark.parametrize("first, second", [("My Server", "my-server"), ("会社サーバー", "Custom")])
def test_deleting_a_suffixed_endpoint_keeps_the_default_of_the_one_it_is_named_after(client, first, second):
    """The second name spells the first endpoint's id, which the default model stores."""
    default = _save(client, first, 9391)["id"]
    assert client.post(f"{URL}/{default}/activate").status_code == 200
    added = _save(client, second, 9392)

    assert [e["id"] for e in added["endpoints"] if e["is_current"]] == [default]
    assert client.delete(f"{URL}/{added['id']}").status_code == 200

    model = load_config()["model"]
    assert model["provider"] == default
    assert model["base_url"] == "http://127.0.0.1:9391/v1"
