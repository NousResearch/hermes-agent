import logging

from tools.website_policy import check_website_access


def test_blocklist_logs_host_without_private_url_components(tmp_path, caplog):
    config = tmp_path / "config.yaml"
    config.write_text(
        "security:\n  website_blocklist:\n    enabled: true\n    domains: [example.test]\n",
        encoding="utf-8",
    )
    url = "https://sample-user@files.example.test/private-document?key=sample-token#note-fragment"

    with caplog.at_level(logging.INFO, logger="tools.website_policy"):
        blocked = check_website_access(url, config_path=config)

    assert blocked is not None and blocked["url"] == url
    assert "files.example.test" in caplog.text
    for private_part in ("sample-user", "private-document", "sample-token", "note-fragment"):
        assert private_part not in caplog.text
