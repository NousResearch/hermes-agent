"""HTML email rendering, allowlist sanitization, and MIME builders for the email plugin."""

from __future__ import annotations

import html
import re
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html.parser import HTMLParser

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_URL_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*):")
_CODE_LANG_CLASS_RE = re.compile(r"language-[A-Za-z0-9_+.-]{1,64}")

_EMAIL_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{safe_title}</title>
<style>
  body {{ margin: 0; padding: 0; background-color: #f4f5f7; color: #1f2937; }}
  h1, h2, h3, h4 {{ color: #111827; margin: 1.2em 0 0.5em; line-height: 1.3; }}
  h1 {{ font-size: 20px; border-bottom: 1px solid #e5e7eb; padding-bottom: 6px; }}
  h2 {{ font-size: 17px; }}
  h3 {{ font-size: 15px; }}
  p {{ margin: 0 0 0.9em; line-height: 1.6; }}
  ul, ol {{ margin: 0 0 0.9em; padding-left: 1.4em; line-height: 1.6; }}
  li {{ margin: 0.25em 0; }}
  a {{ color: #2563eb; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; background: #f3f4f6; padding: 1px 5px; border-radius: 4px; color: #111827; }}
  pre {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 13px; background: #f8fafc; border: 1px solid #e5e7eb; border-radius: 6px; padding: 12px 14px; overflow-x: auto; line-height: 1.5; margin: 0 0 1em; }}
  pre code {{ background: transparent; padding: 0; border-radius: 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0 0 1em; font-size: 14px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f9fafb; font-weight: 600; color: #111827; }}
  blockquote {{ margin: 0 0 1em; padding: 8px 14px; border-left: 3px solid #cbd5e1; background: #f8fafc; color: #475569; }}
  hr {{ border: 0; border-top: 1px solid #e5e7eb; margin: 1.2em 0; }}
</style>
</head>
<body style="margin:0;padding:24px 12px;background-color:#f4f5f7;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;font-size:15px;line-height:1.6;color:#1f2937;">
  <div style="max-width:720px;margin:0 auto;background-color:#ffffff;border:1px solid #e5e7eb;border-radius:10px;overflow:hidden;box-shadow:0 1px 3px rgba(0,0,0,0.05);">
    <div style="padding:16px 24px;background-color:#111827;color:#f9fafb;font-size:16px;font-weight:600;">{safe_title}</div>
    <div style="padding:24px;">{body_html}</div>
  </div>
</body>
</html>"""


def clean_email_subject(subject: str | None, default: str = "Hermes Agent") -> str:
    """Collapse CR/LF and runs of whitespace so Subject headers are always single-line."""
    return " ".join(str(subject or "").split()) or default


class _EmailHtmlSanitizer(HTMLParser):
    """Allowlist HTML sanitizer for outbound email bodies."""

    _ALLOWED_TAGS = {
        "a", "b", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "h6",
        "hr", "i", "li", "ol", "p", "pre", "s", "strike", "strong", "table", "tbody", "td", "th",
        "thead", "tr", "ul",
    }
    _VOID_TAGS = {"br", "hr"}
    _SKIP_TAGS = {"script", "style"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._parts: list[str] = []
        self._skip_depth = 0

    @staticmethod
    def _safe_url(value: str) -> str:
        decoded = html.unescape(value or "")
        stripped = _CONTROL_CHARS_RE.sub("", decoded).strip()
        match = _URL_SCHEME_RE.match(stripped)
        scheme = match.group(1).lower() if match else ""
        if scheme not in {"http", "https", "mailto"}:
            return ""
        return stripped

    def _safe_attrs(self, tag: str, attrs: list[tuple[str, str | None]]) -> str:
        safe: list[str] = []
        for key, value in attrs:
            attr = str(key or "").lower()
            raw_value = "" if value is None else str(value)
            if tag == "a" and attr == "href":
                href = self._safe_url(raw_value)
                if href:
                    safe.append(f' href="{html.escape(href, quote=True)}"')
            elif tag == "code" and attr == "class" and _CODE_LANG_CLASS_RE.fullmatch(raw_value):
                safe.append(f' class="{html.escape(raw_value, quote=True)}"')
        return "".join(safe)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif not self._skip_depth and tag in self._ALLOWED_TAGS:
            self._parts.append(f"<{tag}>" if tag in self._VOID_TAGS else f"<{tag}{self._safe_attrs(tag, attrs)}>")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth or tag not in self._ALLOWED_TAGS or tag in self._VOID_TAGS:
            return
        self._parts.append(f"</{tag}>")

    def _emit(self, text: str) -> None:
        if not self._skip_depth:
            self._parts.append(text)

    def handle_data(self, data: str) -> None:
        self._emit(html.escape(data))

    def handle_entityref(self, name: str) -> None:
        self._emit(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self._emit(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._parts)


def _sanitize_email_html(raw_html: str) -> str:
    """Allowlist-sanitize converted HTML for email bodies."""
    sanitizer = _EmailHtmlSanitizer()
    try:
        sanitizer.feed(raw_html or "")
        sanitizer.close()
        return sanitizer.get_html()
    except Exception:
        return html.escape(raw_html or "")


def render_html_email(body: str, title: str = "Hermes Agent") -> str:
    """Render markdown or plain text into a self-contained ~720px HTML email document."""
    safe_title = html.escape(clean_email_subject(title))
    raw_text = body or ""
    try:
        import markdown as _markdown
        md = _markdown.Markdown(extensions=["tables", "fenced_code", "nl2br", "sane_lists"])
        if "html_block" in md.preprocessors:
            md.preprocessors.deregister("html_block")
        body_html = _sanitize_email_html(md.convert(raw_text))
    except ImportError:
        body_html = (
            '<pre style="white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,'
            f'Menlo,Consolas,monospace;margin:0;">{html.escape(raw_text)}</pre>'
        )
    return _EMAIL_HTML_TEMPLATE.format(safe_title=safe_title, body_html=body_html)


def build_alternative_part(body: str, title: str) -> MIMEMultipart:
    """Build a multipart/alternative MIME part with plain text and HTML representations."""
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(body, "plain", "utf-8"))
    alt.attach(MIMEText(render_html_email(body, title=title), "html", "utf-8"))
    return alt


def build_email_mime(body: str, subject: str, from_addr: str, to_addr: str) -> MIMEMultipart:
    """Build a multipart/alternative MIME email with plain text and HTML parts."""
    safe_subject = clean_email_subject(subject)
    msg = build_alternative_part(body, safe_subject)
    msg["From"] = from_addr
    msg["To"] = to_addr
    msg["Subject"] = safe_subject
    return msg
