#!/usr/bin/env python3
"""Distill a HAR file into an API summary an agent can turn into a client.

Usage:
  python3 har_to_client.py <input.har> [--include-static] [--host SUBSTRING] [--max-body 600]
                           [--show-secrets]

Filters to XHR/fetch/JSON traffic by default, groups by (method, host, path
template), and prints per-endpoint: query params, interesting request headers,
request body sample, response content-type/status, and a response body sample.
Numeric/UUID-ish path segments are collapsed to {id} so repeated calls group.
Also prints "### Replay hints": the browser User-Agent plus the login headers
(cookie, authorization, token) the site was sent -- without them the derived
client may get a 403/401.

Credential values print as [hidden]. The login headers go, per endpoint, to
<input>.login.json next to the HAR, readable only by you, and the client loads
them from there when it runs. --show-secrets prints the values instead.
"""
import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict
from urllib.parse import quote_plus, unquote, unquote_plus, urlsplit

BORING_HEADERS = {
    "accept-encoding", "accept-language", "connection", "content-length",
    "host", "origin", "referer", "sec-ch-ua", "sec-ch-ua-mobile",
    "sec-ch-ua-platform", "sec-fetch-dest", "sec-fetch-mode", "sec-fetch-site",
    "user-agent", "pragma", "cache-control", "priority", "te",
    "upgrade-insecure-requests", "cookie",
}
ID_SEG = re.compile(r"^(\d+|[0-9a-f]{8}-[0-9a-f-]{27,}|[0-9a-f]{16,})$", re.IGNORECASE)
STATIC_EXT = re.compile(r"\.(js|css|png|jpe?g|gif|svg|webp|ico|woff2?|ttf|mp4|map)$", re.IGNORECASE)

HIDDEN = "[hidden]"
_SECRET = (r"token|secret|passw(?:or)?d|passphrase|passcode|pwd|credential|authorization|cookie|csrf|xsrf|jwt"
           r"|signature|session(?:[_-]?(?:id|key))?|hmac|verifier|client_assertion"
           r"|(?:api|app(?:lication)?|access|private|auth|token|client|consumer|subscription|signing|encryption)[_-]?key")
# A query/JSON/form field that holds a credential. Anchored at the end: token_count is not one.
SECRET_FIELD = re.compile(
    rf"(?:{_SECRET}|auth|otp|mfa|(?:one[_-]?time|verification|(?:two|2)[_-]?factor|2fa)[_-]?code|sid|sig|pin|(?:^|[^a-z])pass|(?:passw|secret)[\w-]*)"
    r"s?(?:[_-]?(?:value|string|id|hash|code|pem)|[\[_-]?v?\d+)?\]*(?:\[\])?$", re.IGNORECASE)
# Broader on purpose: a header matched here is hidden AND saved, so the client loses nothing.
LOGIN_HEADER = re.compile(rf"{_SECRET}|auth|otp|mfa|session|key|sign|sid$", re.IGNORECASE)
# Credentials inside a longer string: a URL query, a GraphQL document, a scheme prefix.
SECRET_TEXT = re.compile(
    rf"((?:{_SECRET})[\w-]{{0,12}}[\"']?\s{{0,3}}[:=]\s{{0,3}}|\b(?:key|sig|sid|code|auth|pass)="
    r"|\bbearer\s+|\bbasic\s+(?=[\w+/]*[\d=]))"
    r"""("(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?|[^\s&,;<>}"']+)""", re.IGNORECASE)


def path_template(path: str) -> str:
    segs = path.split("/")
    return "/".join("{id}" if ID_SEG.match(s) else s for s in segs)


def is_api_entry(entry: dict) -> bool:
    req = entry["request"]
    resp = entry.get("response", {})
    rtype = (entry.get("_resourceType") or "").lower()
    mime = (resp.get("content", {}).get("mimeType") or "").lower()
    if rtype in ("xhr", "fetch"):
        return True
    if "json" in mime:
        return True
    if req["method"] not in ("GET", "HEAD") and not STATIC_EXT.search(urlsplit(req["url"]).path):
        return True
    return False


def trunc(text, n: int) -> str:
    text = text if isinstance(text, str) else str(text)
    return text if len(text) <= n else text[:n] + f"... [{len(text)} chars total]"


class Redactor:
    """Hides credential values: by field name, by shape, and wherever a value sent in a login
    header shows up again (the response that issued a token, a cookie echoed in a path)."""

    def __init__(self, entries: list):
        known = set()
        for entry in entries:
            for h in entry["request"].get("headers", []):
                if LOGIN_HEADER.search(h["name"]):
                    known.update([h["value"], *re.split(r"[;\s]+", h["value"])])
                    known.update(c.partition("=")[2].strip() for c in h["value"].split(";"))
        # Short or word-like values (lang=en-US, theme=default) would blank out ordinary text.
        known = {v for k in known for v in (k, unquote(k)) if len(v) >= 8 and (len(v) >= 20 or re.search(r"\d", v))}
        self._known = re.compile("|".join(
            [r"(?<![\w-])eyJ[\w-]{8,}\.[\w.-]+", *map(re.escape, sorted(known, key=len, reverse=True))]))  # JWTs too

    def text(self, text: str) -> str:
        return SECRET_TEXT.sub(lambda m: m[1] + HIDDEN, self._known.sub(HIDDEN, text))

    def field(self, name: str, value: str) -> str:
        return HIDDEN if SECRET_FIELD.search(name) or name.lower() in ("key", "code") else self.data(value)

    def form_field(self, pair: str) -> str:
        name, equals, raw = pair.partition("=")
        shown = self.field(unquote_plus(name), unquote_plus(raw))
        return self.text(name) + equals + (raw if shown == unquote_plus(raw) else quote_plus(shown, safe="[]"))

    def data(self, value, secret: bool = False):
        """Decoded JSON with its shape kept; everything below a credential field is hidden."""
        if isinstance(value, dict):
            return {self.text(k): self.data(v, secret or bool(SECRET_FIELD.search(k))) for k, v in value.items()}
        if isinstance(value, list):
            return [self.data(v, secret) for v in value]
        if secret and value not in (None, "", True, False):
            return HIDDEN
        if isinstance(value, str):
            return (self.json(value) if value.lstrip()[:1] in ("{", "[") else None) or self.text(value)
        return value

    def json(self, text: str):
        """``text`` redacted when it is JSON, else None (also for a lone string: it has no name)."""
        with contextlib.suppress(ValueError, RecursionError):
            decoded = json.loads(text)
            if not isinstance(decoded, str):
                hidden = self.data(decoded)
                if hidden == decoded and self.text(text) == text:  # the text too: it may repeat a key
                    return text
                shown = json.dumps(hidden, ensure_ascii=text.isascii())  # half an emoji cannot print:
                return shown.encode("utf-8", "backslashreplace").decode("utf-8")
        return None

    def body(self, mime: str, text: str) -> str:
        """Only bodies with named fields can be redacted by name; any other kind is not shown."""
        shown = self.json(text)
        if shown is None and "x-www-form-urlencoded" in (mime or "").lower():
            shown = "&".join(map(self.form_field, text.split("&")))
        return shown or f"[{len(text)} chars, neither JSON nor form data: not shown, it may hold credentials]"

    def entry(self, entry: dict, path: str) -> tuple[str, dict]:
        """Hide the credentials of one HAR entry in place. Returns its path for the summary and its
        login headers: every header hidden here is in there, so the client can still send it."""
        login, req, content = {}, entry["request"], entry.get("response", {}).get("content", {})
        for h in req.get("headers", []):
            name, value = h["name"].lower(), h["value"]
            if name.startswith(":") or name in BORING_HEADERS - {"cookie"}:
                continue
            if LOGIN_HEADER.search(name) or self.text(value) != value:
                login[name] = f"{login[name]}; {value}" if name == "cookie" and name in login else value
                h["value"] = HIDDEN
        for q in req.get("queryString", []):
            q["name"], q["value"] = self.text(q["name"]), self.field(q["name"], q["value"])
        for holder in (req.get("postData", {}), content):
            if holder.get("text"):
                holder["text"] = self.body(holder.get("mimeType"), holder["text"])
        return self._known.sub(HIDDEN, path), login


def save_logins(har: str, sent: list) -> None:
    """Write the login headers to a new file only its owner can read and move it into place: an
    existing file or link at that path is replaced, never written through."""
    logins = {endpoint: {} for endpoint, _, login in sent if login}
    # What an accepted request sent wins, then a redirected one: it may be the way to a login page.
    rank = {"2": 2, "304": 2, "3": 1}
    for endpoint, _, login in sorted(sent, key=lambda s: rank.get(str(s[1]), rank.get(str(s[1])[:1], 0))):
        if login:
            logins[endpoint].update(login)
    if not logins:
        return
    path = os.path.abspath(os.path.splitext(har)[0] + ".login.json")
    names = sorted({name for login in logins.values() for name in login})
    print(f"  Login headers sent (values hidden): {', '.join(names)}")
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".login-")  # created 0600
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(logins, f, indent=1)
        os.replace(tmp, path)
    except OSError as e:
        if tmp:
            os.unlink(tmp)
        print(f"  NOT saved for the client: {e}")
        return
    print(f"  Saved for the client: headers.update(json.load(open({path!r}))[{next(iter(logins))!r}])")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("har")
    ap.add_argument("--include-static", action="store_true")
    ap.add_argument("--host", default=None, help="only endpoints whose host contains this")
    ap.add_argument("--max-body", type=int, default=600)
    ap.add_argument("--show-secrets", action="store_true", help="print credential values, write no login file")
    args = ap.parse_args()

    with open(args.har, encoding="utf-8") as f:
        har = json.load(f)

    redact = None if args.show_secrets else Redactor(har["log"]["entries"])
    sent = []
    groups = OrderedDict()
    for entry in har["log"]["entries"]:
        req = entry["request"]
        url = urlsplit(req["url"])
        if url.scheme not in ("http", "https"):
            continue
        if args.host and args.host not in url.netloc:
            continue
        if not args.include_static:
            if STATIC_EXT.search(url.path) or not is_api_entry(entry):
                continue
        path = path_template(url.path)
        path, login = redact.entry(entry, path) if redact else (path, {})
        key = f"{req['method']} {url.scheme}://{url.netloc}{path}"
        sent.append((key, entry.get("response", {}).get("status"), login))
        g = groups.setdefault(key, {"count": 0, "queries": set(), "headers": {},
                                    "req_body": None, "resp": None})
        g["count"] += 1
        for q in req.get("queryString", []):
            g["queries"].add((q["name"], trunc(q["value"], 80)))
        for h in req.get("headers", []):
            name = h["name"].lower().lstrip(":")
            if name in BORING_HEADERS or name in ("method", "path", "scheme", "authority"):
                continue
            g["headers"][name] = trunc(h["value"], 120)
        post = req.get("postData", {})
        if post.get("text") and g["req_body"] is None:
            g["req_body"] = (post.get("mimeType", ""), trunc(post["text"], args.max_body))
        resp = entry.get("response", {})
        if g["resp"] is None and resp:
            content = resp.get("content", {})
            g["resp"] = (resp.get("status"), content.get("mimeType", ""),
                         trunc(content.get("text") or "", args.max_body))

    if not groups:
        print("No API-looking entries found. Re-run with --include-static to see everything.")
        return 1

    # Surface the browser identity so the replay client can match it (many
    # sites 403 a default library User-Agent).
    ua = None
    saw_cookie = saw_auth = False
    for entry in har["log"]["entries"]:
        for h in entry["request"].get("headers", []):
            n = h["name"].lower()
            if n == "user-agent" and ua is None:
                ua = h["value"]
            if n == "cookie":
                saw_cookie = True
            if n in ("authorization", "x-api-key") or "token" in n:
                saw_auth = True
    print("### Replay hints")
    if ua:
        print(f"  User-Agent (send this): {ua}")
    save_logins(args.har, sent)
    if saw_cookie and args.show_secrets:
        print("  Cookies present -> session may be auth-gated; capture & resend the Cookie header.")
    if saw_auth and args.show_secrets:
        print("  Authorization/token header present -> extract and resend it.")

    for endpoint, g in groups.items():
        print(f"\n=== {endpoint}  (x{g['count']})")
        if g["queries"]:
            print("  query params:")
            for name, val in sorted(g["queries"]):
                print(f"    {name} = {val}")
        if g["headers"]:
            print("  request headers (non-boring):")
            for name, val in sorted(g["headers"].items()):
                print(f"    {name}: {val}")
        if g["req_body"]:
            print(f"  request body ({g['req_body'][0]}):")
            print(f"    {g['req_body'][1]}")
        if g["resp"]:
            status, mime, body = g["resp"]
            print(f"  response: {status} {mime}")
            if body:
                print(f"    {body}")
    print(f"\n{len(groups)} distinct endpoints.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
