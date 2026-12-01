# SPDX-License-Identifier: AGPL-3.0-or-later
"""Torch onion engine adapter using SearXNG's XPath utilities."""

from urllib.parse import urlencode

from searx.network import raise_for_httperror
from searx.result_types import EngineResults
from searx.utils import eval_xpath, eval_xpath_list, extract_text, extract_url

engine_type = "online"
search_url = (
    "http://xmh57jrknzkhv6y3ls3ubitzfqnkrwxhopf5aygthi7d6rplyvk3noyd.onion"
    "/cgi-bin/omega/omega?P={query}&DEFAULTOP=and"
)
results_xpath = "//table//tr"
url_xpath = "./td[2]/a"
title_xpath = "./td[2]/b"
content_xpath = "./td[2]/small"
categories = ["onions"]
impersonate = "none"


def request(query, params):
    """Build a Torch request with an unimpersonated client for onion compatibility."""
    params["url"] = search_url.format(query=urlencode({"q": query})[2:])
    params["method"] = "GET"
    params["impersonate"] = impersonate
    params["raise_for_httperror"] = False
    return params


def response(resp):
    """Parse Torch results with SearXNG's maintained XPath utilities."""
    results = EngineResults()
    raise_for_httperror(resp)
    if not resp.text:
        return results

    for row in eval_xpath_list(resp.html(), results_xpath):
        results.append(
            {
                "url": extract_url(eval_xpath(row, url_xpath), search_url),
                "title": extract_text(eval_xpath_list(row, title_xpath, min_len=1)),
                "content": extract_text(eval_xpath_list(row, content_xpath)),
                "is_onion": True,
            }
        )
    return results
