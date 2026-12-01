"""Trafilatura local extract plugin — bundled, auto-loaded."""
from __future__ import annotations
from plugins.web.trafilatura.provider import TrafilaturaWebExtractProvider


def register(ctx) -> None:
    ctx.register_web_search_provider(TrafilaturaWebExtractProvider())
