"""SearXNG search via a user-hosted instance (``/search?format=json``).

Search-only — SearXNG aggregates upstream engines but does not fetch URLs.
Env: ``SEARXNG_URL=http://localhost:8080``.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any, Dict

from plugins.web._common import BaseWebSearchProvider, http_get_json, provider_env, search_fail, search_ok, setup_schema, titled_rows

logger = logging.getLogger(__name__)

_NEWS_QUERY_TERMS = (
    "noticia", "noticias", "news", "manchete", "manchetes", "breaking",
    "latest", "latest developments", "recent news", "recent developments",
    "current events", "current news", "ultima hora", "hoje", "agora",
    "atualidade", "atualidades", "ultimas noticias", "noticias recentes",
    "politica hoje", "mercado hoje", "science news", "technology news",
    "ai news", "space news",
)

# CVEs and security advisories: adds the "it" category (NVD, GitHub, StackOverflow); official sources
# (nvd.nist.gov, cve.org, cisa.gov, cert.br, vendor advisories) are boosted by hostnames in settings.yml.
_SECURITY_QUERY_TERMS = (
    "cve", "cves", "cwe", "vulnerabilidade", "vulnerabilidades", "vulnerability", "vulnerabilities",
    "exploit", "exploits", "zero day", "0day", "patch de seguranca", "security advisory", "advisory",
    "boletim de seguranca", "aviso de seguranca", "ransomware", "malware", "cisa kev", "kev", "cvss",
    "ciberseguranca", "cybersecurity", "rce", "falha de seguranca",
)

_SCIENCE_QUERY_TERMS = (
    "artigo cientifico", "artigos cientificos", "paper", "papers", "preprint", "arxiv", "pubmed", "scielo",
    "doi", "revisao sistematica", "meta analise", "metanalise", "systematic review", "peer reviewed",
    "revisado por pares", "literatura cientifica", "ensaio clinico", "clinical trial", "estudo cientifico",
)

_CVE_ID = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)

_TIME_RANGE_TERMS = {
    "day": ("today", "hoje", "last 24 hours", "ultimas 24 horas", "ultima hora", "breaking", "latest"),
    "week": ("this week", "esta semana", "last week", "semana passada"),
    "month": ("this month", "este mes", "last month", "mes passado", "recent", "recentes"),
    "year": ("this year", "este ano", "last year", "ano passado"),
}


def _normalize_query(query: str) -> str:
    folded = unicodedata.normalize("NFKD", query.casefold())
    without_marks = "".join(char for char in folded if not unicodedata.combining(char))
    return re.sub(r"[^\w]+", " ", without_marks).strip()


def _query_requests_news(query: str) -> bool:
    """Use SearXNG's news category only when the request clearly asks for current reporting."""
    normalized = _normalize_query(query)
    return any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in _NEWS_QUERY_TERMS)


def _has_term(query: str, terms: tuple[str, ...]) -> bool:
    normalized = _normalize_query(query)
    return any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in terms)


def _query_categories(query: str) -> str | None:
    """SearXNG categories for the query's intent; None keeps the instance default (general)."""
    categories = []
    if _query_requests_news(query):
        categories.append("news")
    if _CVE_ID.search(query) or _has_term(query, _SECURITY_QUERY_TERMS):
        categories.append("it")
    if _has_term(query, _SCIENCE_QUERY_TERMS):
        categories.append("science")
    return ",".join(["general", *categories]) if categories else None


def _query_time_range(query: str) -> str | None:
    """Apply only explicit date-window language; stable factual research stays unfiltered."""
    normalized = _normalize_query(query)
    for period, terms in _TIME_RANGE_TERMS.items():
        if any(re.search(rf"\b{re.escape(term)}\b", normalized) for term in terms):
            return period
    return None


class SearXNGWebSearchProvider(BaseWebSearchProvider):
    """Search via a user-hosted SearXNG instance."""

    NAME = "searxng"
    DISPLAY_NAME = "SearXNG"
    KEY_ENV = "SEARXNG_URL"

    def search(self, query: str, limit: int = 5) -> dict[str, Any]:
        base_url = provider_env("SEARXNG_URL").rstrip("/")
        if not base_url:
            return search_fail("SEARXNG_URL is not set")
        params = {"q": query, "format": "json", "pageno": 1}
        if categories := _query_categories(query):
            params["categories"] = categories
        if time_range := _query_time_range(query):
            params["time_range"] = time_range
        data, failure = http_get_json(
            "SearXNG", f"{base_url}/search", params=params,
            # Tor-backed upstreams can take longer while SearXNG gathers results.
            headers={"Accept": "application/json"}, timeout=45, logger=logger, reach_target=f"SearXNG at {base_url}",
        )
        if failure is not None:
            return failure
        if not isinstance(data, dict):
            return search_fail("SearXNG returned an invalid response")
        raw_results = data.get("results", [])
        if not isinstance(raw_results, list):
            return search_fail("SearXNG returned an invalid results field")
        rows = [row for row in raw_results if isinstance(row, dict)]

        def score(row: dict[str, Any]) -> float:
            try:
                return float(row.get("score") or 0)
            except (TypeError, ValueError):
                return 0.0

        # Third-party engines may omit scores or return malformed result items.
        sorted_results = sorted(rows, key=score, reverse=True)[:limit]
        web_results = titled_rows(sorted_results, "content")
        logger.info("SearXNG search completed: %d results (from %d raw, limit %d)", len(web_results), len(rows), limit)
        return search_ok(web_results)

    def get_setup_schema(self) -> dict[str, Any]:
        return setup_schema(
            "SearXNG", "free · self-hosted", "Free, privacy-respecting metasearch. Point SEARXNG_URL at your instance.",
            "SEARXNG_URL", "SearXNG instance URL (e.g. http://localhost:8080)", "https://searx.space/",
        )
