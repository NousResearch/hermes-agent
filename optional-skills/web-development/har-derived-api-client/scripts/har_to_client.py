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
import copy
import functools
import json
import os
import re
import sys
import tempfile
from collections import OrderedDict
from urllib.parse import parse_qsl, quote, quote_plus, unquote, unquote_plus, urlsplit

BORING_HEADERS = {
    "accept-encoding", "accept-language", "connection", "content-length",
    "host", "origin", "referer", "sec-ch-ua", "sec-ch-ua-mobile",
    "sec-ch-ua-platform", "sec-fetch-dest", "sec-fetch-mode", "sec-fetch-site",
    "user-agent", "pragma", "cache-control", "priority", "te",
    "upgrade-insecure-requests", "cookie",
}
PSEUDO_HEADERS = {":method", ":path", ":scheme", ":authority"}
ID_SEG = re.compile(r"^(\d+|[0-9a-f]{8}-[0-9a-f-]{27,}|[0-9a-f]{16,})$", re.IGNORECASE)
STATIC_EXT = re.compile(r"\.(js|css|png|jpe?g|gif|svg|webp|ico|woff2?|ttf|mp4|map)$", re.IGNORECASE)

HIDDEN = "[hidden]"
_SECRET = (r"token|secret|passw(?:or)?d|passphrase|passcode|pwd|credential|authorization|cookie|csrf|xsrf|jwt"
           r"|signature|session(?:[_-]?(?:id|key))?|hmac|verifier|client_assertion"
           r"|(?:api|app(?:lication)?|access|private|auth|token|client|consumer|subscription|signing|encryption)[_-]?key")
# A field that holds a credential. Anchored at the end: token_count is not one, and neither is spin.
_FIELD = (
    rf"(?:{_SECRET}|auth|otp|mfa|(?:one[_-]?time|verification|(?:two|2)[_-]?factor|2fa)[_-]?code|sid|sig"
    r"|(?:(?:^|[^a-z]|new|old|user|login|card)pin|(?-i:Pin))|(?:^|[^a-z])pass|(?:passw|secret)[\w-]*)"
    r"s?(?:[_-]?(?:value|string|id|hash|code|pem)|[\[_-]?v?\d+)?\]*(?:\[\])?$")
SECRET_FIELD = re.compile(_FIELD, re.IGNORECASE)
PAGE_CURSOR = re.compile(r"(?:^|[^a-z]|next|prev|previous)(?:page|next|continuation)[_-]?token$", re.IGNORECASE)
KEY_OR_CODE = re.compile(r"(?:^|[^\w-])(?:key|code)\]*$", re.IGNORECASE)
# Broader on purpose: a header matched here is hidden AND saved, so the client loses nothing. Not
# :authority or an author's name, and not Idempotency-Key: a client must not send that one twice.
LOGIN_HEADER = re.compile(
    rf"{_FIELD}|{_SECRET}|auth(?!or(?!i[sz]))|otp|mfa|session|(?<!idempotency[_-])key|(?<!as|de)sign(?!al)", re.IGNORECASE)
# Credentials inside a longer string (a URL query, a GraphQL document): a name, then its value.
NAME_IN_TEXT = re.compile(r"""(?<![\w%\[\]-])([\w%\[\]-]+)["']?\s{0,3}([:=])\s{0,3}""")
_VALUE = r"""(?:"(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?|[^\s&,;<>}"']+)"""
VALUE_IN_TEXT = re.compile(_VALUE)
SCHEME_IN_TEXT = re.compile(rf"(\bbearer\s+|\bbasic\s+(?=[\w+/]*[\d=])){_VALUE}", re.IGNORECASE)
USERINFO_IN_TEXT = re.compile(r"""(?<=://)([^/\s:@"'<>?#]*)(?::([^/\s"'<>?#]*))?@""")
# Not "token:list": a colon in a path starts the name of an action.
IN_PATH = re.compile(r"((?<![\w-])[\w-]+=|\bbearer%20)([^/;]+)", re.IGNORECASE)

# "name=value" pairs that are no credential even in a cookie or below a field such as "session": ids with
# the name of what they identify, preferences, dates, and what a Digest or OAuth header repeats of its
# request. Longer or signed values are not taken for one.
_THING = (r"(?:(?:user|account|customer|member|profile|project|org(?:ani[sz]ation)?|team|tenant|workspace"
          r"|group|store|shop|site|client|owner|repo)s?|(?:compan|repositor)(?:y|ies))")
PLAIN_PAIR = re.compile(
    rf"(?:^|[^a-z]|(?-i:(?<=[a-z])(?=[A-Z])))(?:(?:{_THING}[_.\[-]*(?:uu)?ids?|uids?)\]?=[\w|-]{{1,36}}"
    rf"|(?:{_THING}[_.-]?slugs?|(?:sub)?domains?|host(?:name)?s?)=[\w.:-]{{1,100}}"
    rf"|{_THING}[_.-]?key=(?-i:[A-Z][A-Z0-9]{{1,9}}-\d{{1,9}})|(?:partition|cache|shard|routing)[_-]?key=\S{{1,100}}"
    rf"|(?:(?<!remember)(?<!remember[_-]){_THING}(?:[_.-]?name)?|username|role|plan|theme|lang(?:uage)?|locale|time[_-]?zone|tz|currency"
    r"|country|region)=[\w ./+-]{1,19}|e?mail=[^\s@]+@[^\s@]+"
    r"|(?:at|exp|iat|nbf|expires(?:[_-]?in)?|expiry|expiration|created|updated|date|time|timestamp|ts)=\d{1,13}"
    r"|(?:ur[il]|path|href|next|return(?:[_-]?to)?|redirect(?:[_-]?(?:to|ur[il]))?)=/[^\s=]*"
    r"|[\w-]+=(?:\d{4}-\d\d-\d\d(?:[T ][\d:.+Z-]*)?|[A-Z][a-z]{2}, \d\d[ -][A-Z][a-z]{2}[ -][\w: ]+))$"
    r"|^(?:(?:realm|qop|alg(?:orithm)?|method|version)=[\w ./:@+-]{1,60}|nc=[0-9a-f]{8})$", re.IGNORECASE)
# A base URL, not a private link: nothing after the host looks random (8 letters and digits in a row). In
# a field that can only hold a credential, unlike "session" or "auth", letters with a capital do too.
PLAIN_URL = re.compile(
    r"(?:https?|wss?)://(?![^/\s]*@|\S*[\w-]{20}|[^/?#\s]*[/?#](?:\S*[^a-z0-9])?(?=[a-z]*\d)(?=\d*[a-z])[a-z0-9]{8})\S+",
    re.IGNORECASE)
CODE_IN_URL = re.compile(r"//[^/?#\s]*[/?#](?:\S*[^A-Za-z0-9])?(?=[a-z0-9]*[A-Z])[A-Za-z0-9]{8}")
LINK_FIELD = re.compile(r"(?:token|secret|credential|passw(?:or)?d)s?(?:\.|$)", re.IGNORECASE)


def is_secret_name(name: str) -> bool:
    return bool(SECRET_FIELD.search(name)) and not PAGE_CURSOR.search(name)


def is_secret(name: str, value, in_url: bool = False) -> bool:
    """The one rule for query, form, JSON and GraphQL fields and for URLs inside a string."""
    value = str(value)
    if KEY_OR_CODE.search(name):  # outside a URL also {"key": "theme"}, {"code": 404}, {"code": -32601}
        return in_url or not re.fullmatch(r"\d{1,3}|-[\d.]+|\D{0,19}", value)
    if name.lower().endswith("tokens") and re.fullmatch(r"\d{1,9}", value):  # max_tokens, total_tokens
        return False
    return is_secret_name(name)


def is_plain(name: str, value: str) -> bool:
    """For a single value. A long one is not searched: that would take the square of its length."""
    if len(name) + len(value) > 200:
        return False
    return bool((PLAIN_URL.fullmatch(value) and not (LINK_FIELD.search(name) and CODE_IN_URL.search(value)))
                or ("=" not in value and not is_secret_name(name) and PLAIN_PAIR.search(f"{name}={value}")))


def pairs(items) -> list:
    """The names and values of a HAR list, which some recorders write as null or with null in it."""
    return [(str(i.get("name") or ""), str(i.get("value") or "")) for i in items or []]


@functools.cache
def spelled_char(c: str) -> str:
    code = quote(c, safe="", errors="replace")
    if code == c:
        return re.escape(c)
    # A space may be the + of a query that was decoded as a form.
    return r"(?:[ +]|%(?:25)*2[0Bb])" if c == " " else f"(?:{re.escape(c)}|(?i:{code.replace('%', '%(?:25)*')}))"


def spelled(word: str) -> str:
    """A pattern for ``word`` with any of its characters percent-encoded, also more than once."""
    return "".join(map(spelled_char, word))


def any_of(words: list, depth: int = 5) -> str:
    """A pattern for any of ``words``, given longest first. Grouped by how they start: a recording in
    which every request is signed anew has thousands, and a flat list is tried word by word."""
    if len(words) < 4 or not depth:
        return "|".join(map(spelled, words))
    start = os.path.commonprefix(words)
    groups = {}
    for word in words:
        groups.setdefault(word[len(start):][:1], []).append(word[len(start):])
    return f"{spelled(start)}(?:{'|'.join(any_of(groups[c], depth - 1) for c in sorted(groups, reverse=True))})"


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
    header or a credential field shows up again (under another name, in a path)."""

    def __init__(self, entries: list):
        self._labels, self._hosts = [], {}
        self._found, self._seen, self._known = set(), set(), re.compile(r"(?!)")  # nothing is known yet: read values as recorded
        for entry in copy.deepcopy(entries):  # a dry run: hiding a field adds its value
            self.sent_and_set(entry["request"], entry.get("response", {}))
            self.entry(entry, urlsplit(entry["request"]["url"]).path)
        # Short or word-like values (lang=en-US, theme=default) would blank out ordinary text.
        known = {v for k in self._found for v in (k, unquote(k))
                 if len(unquote(k)) >= 8 and (len(unquote(k)) >= 20 or re.search(r"\d", unquote(k)))}
        words = any_of(sorted(known, key=len, reverse=True))
        self._known = re.compile(r"(?<![\w-])eyJ[\w-]{8,}\.[\w.-]+" + (words and f"|{words}"))  # JWTs too
        self._labels = sorted({unquote(k).lower() for k in known}, key=len, reverse=True)  # host names have no case
        self._found, self._hosts = None, {}

    def sent_and_set(self, req: dict, resp: dict) -> None:
        """Learn the values of login headers and cookies. The summary shows neither, only their echoes."""
        cookies = pairs(req.get("cookies")) + pairs(resp.get("cookies"))
        for name, value in pairs(req.get("headers")):
            if name.lower() == "cookie":
                cookies += [pair.partition("=")[::2] for pair in value.split(";")]
            elif name.lower() == "user-agent":
                self.text(value)
            elif LOGIN_HEADER.search(name) and not is_plain(name, unquote(value)):
                self.learn(name, value)
                value = re.sub(r"\bSignedHeaders=[^,\s]*", "", value)  # AWS: names of headers, no values
                cookies += [("", part) for part in re.split(r"[;\s]+", value) if "=" not in part]
                for part in re.split(r"[;,&\s]+", value):
                    name, equals, single = part.partition("=")
                    if equals and not is_plain(name, unquote(single)):
                        cookies += [(name, single), ("", part)]
        for name, value in pairs(resp.get("headers")):
            if name.lower() == "set-cookie":  # several can be joined into one; attributes follow the first ;
                each = re.split(r"\n|,\s+(?=[^;,=\s]+=)", value)
                cookies += [c.partition(";")[0].partition("=")[::2] for c in each]
            else:
                self.field(name, value)
        for name, value in cookies:
            self.learn(name.strip(), value.strip().strip('"'))

    def learn(self, name: str, value: str, below: bool = False) -> None:
        """Look for ``value`` in the whole recording, unless it is plainly an ordinary one: hiding a user
        id or a base URL everywhere would hide the endpoints. ``below``: it sits below a credential field."""
        if self._found is None or not value or (name, value, below) in self._seen:  # each request repeats the login
            return
        self._seen.add((name, value, below))
        decoded = unquote(value)
        self.text(decoded)  # a credential inside it
        if decoded.lstrip()[:1] in ("{", "["):
            with contextlib.suppress(ValueError, RecursionError):
                self.data(json.loads(decoded), name, below or is_secret_name(name))
        if not is_plain(name, decoded):
            self._found.update((value, re.sub(r"^[a-z][\w-]{1,15}\s+(?=\S+$)", "", value, flags=re.IGNORECASE)))

    def learn_in_text(self, value: str, name: str = "") -> None:
        """Learn a value cut out of a longer string, without what surrounds it there."""
        if self._found is None:
            return
        if value[0] in "\"'":
            inner = value[1:].removesuffix(value[0])
            found = [inner]
            with contextlib.suppress(ValueError):
                found.append(json.loads(f'"{inner}"'))
        else:
            found = [re.split("[#)]", value)[0], value.partition("#")[0].rstrip(".:!?)]*`\\")]
        self._found.update(v for v in found if not is_plain(name, unquote(v)))

    def _scheme(self, m: re.Match) -> str:
        self.learn_in_text(m[0][len(m[1]):])
        return m[1] + HIDDEN

    def userinfo(self, user: str, password: str) -> str:
        self.learn("password", password)
        if not password or len(user) >= 20:  # https://<token>@host, https://<token>:x-oauth-basic@host
            self.learn("email", user)  # so an address stays ordinary
        return f"{HIDDEN}@"

    def _in_path(self, m: re.Match) -> str:
        name = m[1].rstrip("=")
        if name != m[1] and not is_secret_name(name):
            return m[0]
        self.learn(name, m[2])
        return m[1] + HIDDEN

    def text(self, text: str) -> str:
        text = USERINFO_IN_TEXT.sub(lambda m: self.userinfo(m[1], m[2] or ""), self._known.sub(HIDDEN, text))
        text = SCHEME_IN_TEXT.sub(self._scheme, text)
        shown, end = [], 0
        for name in NAME_IN_TEXT.finditer(text):
            field = unquote(name[1])
            if name.start() < end or not (is_secret_name(field) or KEY_OR_CODE.search(field)):
                continue
            value = VALUE_IN_TEXT.match(text, name.end())
            # Judge f(key:THEME){name} by THEME; a value that is hidden is hidden up to the next separator.
            if value and is_secret(field, value[0].strip("\"'") if value[0][0] in "\"'" else value[0].partition(")")[0],
                                   in_url=name[2] == "="):
                # Not f($login: LoginCredentialsInput): an unquoted word after a colon is a type or a constant.
                if not KEY_OR_CODE.search(field) and (name[2] == "=" or value[0][0] in "\"'" or re.search(r"\d", value[0])):
                    self.learn_in_text(value[0], field)
                shown += text[end:name.end()], HIDDEN
                end = value.end()
        return "".join(shown) + text[end:]

    def field(self, name: str, value: str) -> str:
        if not is_secret(name, value, in_url=True):
            return self.data(value)
        if not KEY_OR_CODE.search(name):  # ?key=PROJ-12345 is often an ordinary id used in paths
            self.learn(name, value)
        return HIDDEN

    def form_field(self, pair: str) -> str:
        name, equals, raw = pair.partition("=")
        shown = self.field(unquote_plus(name), unquote_plus(raw))
        return self.text(name) + equals + (raw if shown == unquote_plus(raw) else quote_plus(shown, safe="[]"))

    def data(self, value, name: str = "", secret: bool = False):
        """Decoded JSON with its shape kept; everything below a credential field is hidden."""
        if isinstance(value, (dict, list)):
            secret = secret or is_secret_name(name)
            if isinstance(value, dict):
                return {self.text(k): self.data(v, f"{name.rpartition('.')[2]}.{k}", secret) for k, v in value.items()}
            return [self.data(v, name, secret) for v in value]
        if value not in (None, "", True, False) and (secret or is_secret(name, value)):
            if secret or not KEY_OR_CODE.search(name):  # {"key": "PROJ-12345"}: as in field()
                self.learn(name, str(value), below=secret)
            return HIDDEN
        if isinstance(value, str):
            return (self.json(value) if value.lstrip()[:1] in ("{", "[") else None) or self.text(value)
        return value if self.text(str(value)) == str(value) else HIDDEN  # a session number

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

    def host(self, netloc: str) -> str:
        if netloc not in self._hosts:  # a recording has few hosts and may have thousands of values
            host = netloc.rpartition("@")[2]
            lower = host.lower()
            for label in self._labels:
                # Not the name of the site itself, which a session may repeat.
                if label in lower and not ("." in label and f".{lower.partition(':')[0]}".endswith(f".{label}")):
                    host = re.sub(re.escape(label), HIDDEN, host, flags=re.IGNORECASE)
            self._hosts[netloc] = host
        return self._hosts[netloc]

    def entry(self, entry: dict, path: str) -> tuple[str, dict]:
        """Hide the credentials of one HAR entry in place. Returns its address for the summary and its
        login headers: every header hidden here is in there, so the client can still send it."""
        login, req, content = {}, entry["request"], entry.get("response", {}).get("content", {})
        for h in req.get("headers", []):
            name, value = h["name"].lower(), h["value"]
            if name in PSEUDO_HEADERS or name in BORING_HEADERS - {"cookie"}:
                continue
            name = name.lstrip(":")
            if LOGIN_HEADER.search(name) or self.text(value) != value:
                login[name] = f"{login[name]}; {value}" if name == "cookie" and name in login else value
                h["value"] = HIDDEN
        for q in req.get("queryString", []):
            q["name"], q["value"] = self.text(q["name"]), self.field(q["name"], q["value"])
        url = urlsplit(req["url"])
        self.userinfo(url.username or "", url.password or "")  # only to learn it, as in the next two loops
        for name, value in parse_qsl(f"{url.query}&{url.fragment}", keep_blank_values=True):
            self.field(name, value)  # har_capture_cdp.py leaves queryString empty
        for name, value in pairs(req.get("postData", {}).get("params")):
            self.field(name, value)
        for holder in (req.get("postData", {}), content):
            if holder.get("mimeType"):
                holder["mimeType"] = self.text(holder["mimeType"])
            if holder.get("text"):
                holder["text"] = self.body(holder.get("mimeType"), holder["text"])
        return f"{url.scheme}://{self.host(url.netloc)}{IN_PATH.sub(self._in_path, self._known.sub(HIDDEN, path))}", login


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
        address, login = redact.entry(entry, path) if redact else (f"{url.scheme}://{url.netloc}{path}", {})
        key = f"{req['method']} {address}"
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
        print(f"  User-Agent (send this): {redact.text(ua) if redact else ua}")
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
