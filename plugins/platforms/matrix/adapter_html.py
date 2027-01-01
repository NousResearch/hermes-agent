"""Matrix outbound HTML: allowlist sanitizer and TeX (``$...$``) -> ``data-mx-maths`` expansion.

Shared by the live adapter and the standalone sender so both emit the same ``formatted_body``.
"""

from __future__ import annotations

import re
from html import escape as _html_escape
from html.parser import HTMLParser


# --- LaTeX math ($...$, $$...$$) -> Element data-mx-maths markup ---
# Element (feature_latex_maths) typesets <div|span data-mx-maths="TEX"> at display time.
# Our sanitizer allowlists tags/attrs, so data-mx-maths cannot pass through HTML
# sanitization directly. Instead, math is swapped for opaque sentinel tokens before
# Markdown conversion (protecting TeX from escaping) and expanded back to math
# markup by the sanitizer, in text nodes only: a token in an attribute value
# (a link URL) reverts to its $source$, since markup there would break out of
# the quoted value. Tokens are plain printable text with no special
# HTML/Markdown meaning, so the Markdown converter passes them through verbatim.
_TEX_TOKEN_RE = re.compile(r"HERMESTEX(?:DISPLAY|INLINE)(\d+)HERMESTEXEND")
_TEX_DISPLAY_TOKEN = "HERMESTEXDISPLAY%dHERMESTEXEND"
_TEX_INLINE_TOKEN = "HERMESTEXINLINE%dHERMESTEXEND"


def _latex_to_tokens(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace ``$$...$$``/``$...$`` with sentinel tokens.

    Returns the tokenized text plus an ordered ``(tag, tex)`` store, where tag
    is ``div`` for display math and ``span`` for inline math. Dollars that do
    not form a pair (prices, literals) are left untouched.
    """
    if not text or "$" not in text:
        return text, []
    store: list[tuple[str, str]] = []

    def _sub_display(match: re.Match[str]) -> str:
        store.append(("div", match.group(1).strip()))
        return _TEX_DISPLAY_TOKEN % (len(store) - 1)

    def _sub_inline(match: re.Match[str]) -> str:
        store.append(("span", match.group(1).strip()))
        return _TEX_INLINE_TOKEN % (len(store) - 1)

    text = re.sub(r"\$\$([^\n$]+?)\$\$", _sub_display, text)
    text = re.sub(r"(?<![\\$\w])\$([^\n$]+?)\$(?!\w)", _sub_inline, text)
    return text, store


def _tokens_to_mx_maths(html: str, store: list[tuple[str, str]]) -> str:
    """Expand sentinel tokens into ``data-mx-maths`` markup (TeX HTML-escaped)."""

    def _expand(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(store):
            # Not one of our tokens (user-typed text that collides with the
            # sentinel format) — leave it verbatim.
            return match.group(0)
        tag, tex = store[idx]
        escaped = _html_escape(tex, quote=True)
        return f'<{tag} data-mx-maths="{escaped}">{escaped}</{tag}>'

    return _TEX_TOKEN_RE.sub(_expand, html)


def _tokens_to_tex_source(text: str, store: list[tuple[str, str]]) -> str:
    """Turn sentinel tokens back into their ``$tex$``/``$$tex$$`` source text."""

    def _restore(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx >= len(store):
            return match.group(0)
        tag, tex = store[idx]
        return f"$${tex}$$" if tag == "div" else f"${tex}$"

    return _TEX_TOKEN_RE.sub(_restore, text)


def _sanitize_matrix_html(html: str, tex_store: list[tuple[str, str]] | None = None) -> str:
    """Allowlist-sanitize ``html``; TeX tokens expand to ``data-mx-maths`` only in text nodes."""
    sanitizer = _MatrixHtmlSanitizer(tex_store)
    try:
        sanitizer.feed(html or "")
        sanitizer.close()
        return sanitizer.get_html()
    except Exception:
        return _html_escape(html or "")


class _MatrixHtmlSanitizer(HTMLParser):
    """Allowlist sanitizer for Matrix-compatible formatted HTML."""

    _ALLOWED_TAGS = {
        "a", "b", "blockquote", "br", "caption", "code", "del", "details", "div", "em", "h1", "h2", "h3",
        "h4", "h5", "h6", "hr", "i", "img", "li", "ol", "p", "pre", "s", "span", "strike", "strong",
        "sub", "summary", "sup", "table", "tbody", "td", "th", "thead", "tr", "u", "ul"}
    _VOID_TAGS = {"br", "hr", "img"}
    _MAX_IMG_DIMENSION = 512

    def __init__(self, tex_store: list[tuple[str, str]] | None = None) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._tex_store = tex_store or []

    @staticmethod
    def _safe_url(value: str) -> str:
        stripped = re.sub(r"[\x00-\x1f\x7f]+", "", value or "").strip()
        match = re.match(r"^([A-Za-z][A-Za-z0-9+.-]*):", stripped)
        scheme = match.group(1).lower() if match else ""
        if scheme and scheme not in {"http", "https", "matrix", "mailto"}:
            return ""
        return stripped

    def _safe_attrs(self, tag: str, attrs: list[tuple[str, str | None]]) -> tuple[str, bool]:
        """Serialized safe attributes plus whether an ``img`` safe ``src`` was emitted."""
        safe: list[str] = []
        has_safe_src = False
        for key, value in attrs:
            attr = str(key or "").lower()
            raw_value = _tokens_to_tex_source("" if value is None else str(value), self._tex_store)
            if tag == "a" and attr == "href":
                href = self._safe_url(raw_value)
                if href:
                    safe.append(f' href="{_html_escape(href, quote=True)}"')
            elif tag == "code" and attr == "class" and re.fullmatch(r"language-[A-Za-z0-9_+.-]{1,64}", raw_value):
                safe.append(f' class="{_html_escape(raw_value, quote=True)}"')
            elif tag == "span" and attr == "data-mx-spoiler":
                safe.append(f' data-mx-spoiler="{_html_escape(raw_value, quote=True)}"')
            elif tag == "img":
                if attr == "src" and raw_value.startswith("mxc://"):
                    safe.append(f' src="{_html_escape(raw_value, quote=True)}"')
                    has_safe_src = True
                elif attr in {"alt", "title"}:
                    safe.append(f' {attr}="{_html_escape(raw_value, quote=True)}"')
                elif attr in {"width", "height"}:
                    if re.fullmatch(r"[1-9][0-9]{0,3}", raw_value) and int(raw_value) <= self._MAX_IMG_DIMENSION:
                        safe.append(f' {attr}="{raw_value}"')
                elif attr == "data-mx-emoticon":
                    safe.append(" data-mx-emoticon")
        return "".join(safe), has_safe_src

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in {"script", "style"}:
            self._skip_depth += 1
        elif not self._skip_depth and tag in self._ALLOWED_TAGS:
            attrs_html, has_safe_src = self._safe_attrs(tag, attrs)
            # The spec requires img src to be an mxc:// URI; an img without a safe src is useless
            # (and could only leak via a remote fetch) so the element is dropped rather than kept bare.
            if tag == "img" and not has_safe_src:
                return
            self._parts.append(f"<{tag}{attrs_html}>")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth or tag not in self._ALLOWED_TAGS or tag in self._VOID_TAGS:
            return
        self._parts.append(f"</{tag}>")

    def _emit(self, text: str) -> None:
        if not self._skip_depth:
            self._parts.append(text)

    def handle_data(self, data: str) -> None:
        self._emit(_tokens_to_mx_maths(_html_escape(data), self._tex_store))

    def handle_entityref(self, name: str) -> None:
        self._emit(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._emit(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._parts)


def _pre_sanitize_matrix_markdown(text: str) -> str:
    """Remove unsafe raw HTML before Markdown conversion can escape it."""
    result = re.sub(r"(?is)<\s*(script|style)\b[^>]*>.*?<\s*/\s*\1\s*>", "", text or "")
    result = re.sub(r"""(?is)\s+on[a-z0-9_-]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""", "", result)
    return re.sub(
        r"""(?is)\s+(href|src)\s*=\s*("[^"]*(?:javascript|data|vbscript):[^"]*"|'[^']*(?:javascript|data|vbscript):[^']*'|[^\s>]*(?:javascript|data|vbscript):[^\s>]*)""",
        "", result)
