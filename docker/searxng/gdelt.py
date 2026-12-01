# SPDX-License-Identifier: AGPL-3.0-or-later
"""GDELT DOC 2.0 article search engine for the SearXNG news category."""

from email.utils import parsedate_to_datetime
from urllib.parse import urlencode
from xml.etree import ElementTree

from searx.network import raise_for_httperror

engine_type = "online"
categories = ["news"]
paging = False
time_range_support = True
time_map = {"day": "1day", "week": "1week", "month": "1month"}
base_url = "https://api.gdeltproject.org/api/v2/doc/doc"


def request(query, params):
    """Build a bounded GDELT ArticleList request using its documented RSS output."""
    query_params = {
        "query": query,
        "mode": "artlist",
        "format": "rss",
        "maxrecords": 50,
        "sort": "datedesc",
    }
    query_params["timespan"] = time_map.get(params.get("time_range"), "1day")
    params["url"] = f"{base_url}?{urlencode(query_params)}"
    params["method"] = "GET"
    return params


def response(resp):
    """Convert standard RSS article fields into SearXNG results."""
    raise_for_httperror(resp)
    results = []
    try:
        root = ElementTree.fromstring(resp.text)
    except ElementTree.ParseError:
        return results

    for item in root.findall("./channel/item"):
        title = item.findtext("title", default="").strip()
        url = item.findtext("link", default="").strip()
        if not title or not url:
            continue
        result = {
            "title": title,
            "url": url,
            "content": item.findtext("description", default="").strip(),
        }
        published = item.findtext("pubDate")
        if published:
            try:
                published_date = parsedate_to_datetime(published)
            except (TypeError, ValueError, OverflowError):
                published_date = None
            if published_date is not None:
                result["publishedDate"] = published_date
        source = item.findtext("source")
        if source:
            result["metadata"] = source.strip()
        results.append(result)
    return results
