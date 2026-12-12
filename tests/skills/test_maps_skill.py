import json
import urllib.error

import pytest

from skills.productivity.maps.scripts import maps_client


@pytest.mark.parametrize("get", [maps_client.http_get, maps_client.http_get_text])
@pytest.mark.parametrize("silent", [True, False])
def test_http_error_reports_provider_without_location(get, silent, monkeypatch, capsys):
    def reject(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(maps_client.urllib.request, "urlopen", reject)
    with pytest.raises(RuntimeError if silent else SystemExit) as error:
        get("https://maps.example/route/12.34,56.78", params={"q": "Sample Street"}, silent=silent)

    if silent:
        message = str(error.value)
    else:
        assert error.value.code == 1
        message = json.loads(capsys.readouterr().out)["error"]

    assert "400" in message and "maps.example" in message
    assert "12.34" not in message and "Sample" not in message
