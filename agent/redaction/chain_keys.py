"""Keys of blockchain tools that carry no prefix of their own.

A keyed RPC endpoint is a credential by itself: the provider reads the API key from the URL path
(``https://eth-mainnet.g.alchemy.com/v2/<key>``) or from a query parameter (``?dkey=<key>``). Like the
incoming-webhook URLs, and unlike a sign-in link, nobody opens such a URL in a browser, so the key is
masked although other web URLs keep their opaque parts. Only the hosts below are looked at: elsewhere a
long path segment is a commit or a document id.
"""

import re
from collections.abc import Callable

RPC_HOST_LITERALS = (
    "1rpc.io", "alchemy.com", "alchemyapi.io", "allthatnode.com", "ankr.com", "blastapi.io", "blockpi.network",
    "chainnodes.org", "chainstack.com", "drpc.org", "getblock.io", "helius-rpc.com", "infura.io", "lavanet.xyz",
    "moralis-nodes.com", "nodereal.io", "nodies.app", "nownodes.io", "onfinality.io", "p2pify.com", "quiknode.pro",
    "rpcfast.com", "tenderly.co",
)
# The path ends in front of the next link of a list or of Markdown. A ``,`` or ``;`` inside it (``/eth,bsc/<key>``)
# has a plain word and one more separator after it.
_PATH = r"/(?:[^\s?#'\"<>|\\`*,;()\[\]│┃║]|[,;](?=[\w=-]*[/?,;]))*+"
# The query goes on over any delimiter up to the next link, also one without a scheme (``,//host/``).
# The ``#`` of an escaped ``&`` starts no fragment.
_QUERY = r"\?(?:(?!(?:https?|wss?)://|(?<=[,;(])//)(?:&#(?:0*38|x0*26);|[^\s#'\"<>|`\[\]│┃║]))*+"
_RPC_URL_RE = re.compile(
    r"((?:https?|wss?)://(?!(?:www|docs|dashboard|app|blog|support|status|console)\.)(?:[a-z0-9-]{1,63}\.){0,6}"
    rf"(?:{'|'.join(map(re.escape, RPC_HOST_LITERALS))})(?::\d+)?)"
    rf"((?:{_PATH})?)((?:{_QUERY})?)",
    re.IGNORECASE,
)
_SLUG_WORD = r"(?:[A-Z]?[a-z]+[0-9]{0,4}|[A-Z]+[0-9]{0,2}|[0-9]{1,4})"
_MIXED_WORD = r"(?:[A-Za-z]+[0-9]{0,4}|[0-9]{1,4})"
# A UUID, a hex run, one long run of letters and digits, or mixed case with digits. The page slugs
# (``Web3-App-Guide-2026``) and lower-case names of these sites are none of them; from four words on, a word may
# mix its case (``Web3-SDKs-for-2026``).
_KEY_SEGMENT_RE = re.compile(
    r"(?!0x)((?i:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})|[0-9A-Fa-f]{32,}"
    r"|(?=[a-z]*[0-9])(?=[0-9]*[a-z])[a-z0-9]{24,}|(?=[A-Z]*[0-9])(?=[0-9]*[A-Z])[A-Z0-9]{24,}"
    rf"|(?!(?:{_SLUG_WORD}(?:[-_]{_SLUG_WORD})+|{_MIXED_WORD}(?:[-_]{_MIXED_WORD}){{3,}})(?![A-Za-z0-9_-]))"
    r"(?=[A-Za-z_-]*[0-9])(?=[a-z0-9_-]*[A-Z])(?=[A-Z0-9_-]*[a-z])[A-Za-z0-9_-]{16,})(?![A-Za-z0-9_-])")
_PUBLIC_ID_AFTER = frozenset({"tx", "address", "block"})
_PUBLIC_BELOW = frozenset({"ipfs", "ipns"})  # a content id, then the names of public files
# ``;`` also ends an escaped ``&`` (``&amp;``, ``&#38;``); JSON encoders write it as ``\u0026``.
_KEY_PARAM_RE = re.compile(
    r"((?:[?&;]|\\u0026)(?:d?key|api[-_]?key|(?:access[-_]?)?token|secret)=)([A-Za-z0-9_-]{16,})", re.IGNORECASE)

# ``DEPLOYER_PK=0x<64 hex>``: a wallet's private key. ``PK`` alone is too short a word to be a credential name.
# In JSON inside a JSON string the quotes are escaped, and an escaped line break puts its letter in front of ``PK``.
_WALLET_KEY_RE = re.compile(
    r"((?:(?<![A-Za-z0-9])|(?<=\\[nrt]))PK(?:\\*[\"'])?\s{0,8}[=:]\s{0,8}(?:\\*[\"'])?)(0x[0-9A-Fa-f]{64})(?![0-9A-Za-z])")
# The sort key of a database record (``{"PK": "0x…", "SK": "receipt"}``). A long value may be the other half of a key pair.
_SORT_KEY_RE = re.compile(r"[\"']SK\\*[\"']\s*:\s*+(?:\\*[\"'])?+[^\"'\\,}]{1,31}[\"'\\,}]")
_RECORD_SPAN = 2000  # how far from ``PK`` the braces of its record are looked for


def mask_rpc_url_keys(text: str, mask: Callable[[str], str]) -> str:
    """Mask the API key in the path or query of each keyed RPC URL; host and method path stay readable."""
    def _url(m: re.Match[str]) -> str:
        segments = m[2].split("/")
        for i, segment in enumerate(segments):
            if segment.lower() in _PUBLIC_BELOW:
                break
            if (key := _KEY_SEGMENT_RE.match(segment)) and segments[i - 1].lower() not in _PUBLIC_ID_AFTER:
                segments[i] = mask(key[1]) + segment[key.end():]
        return m[1] + "/".join(segments) + _KEY_PARAM_RE.sub(lambda p: p[1] + mask(p[2]), m[3])
    return _RPC_URL_RE.sub(_url, text)


def _is_record_key(m: re.Match[str]) -> bool:
    """Whether a quoted ``PK`` is a database record's partition key: the same flat object has a sort key too."""
    text = m.string
    if text[m.start() - 1:m.start()] not in ('"', "'"):
        return False
    start = text.rfind("{", max(0, m.start() - _RECORD_SPAN), m.start())
    end = text.find("}", m.end(), m.end() + _RECORD_SPAN)
    if start < 0 or end < 0 or "}" in text[start:m.start()] or "{" in text[m.end():end]:
        return False
    return _SORT_KEY_RE.search(text, start, end + 1) is not None


def mask_wallet_keys(text: str, mask: Callable[[str], str], *, secret_file: bool = False) -> str:
    """Mask the private key under each ``PK`` or ``*_PK`` name; outside a ``secret_file`` a record's ``PK`` stays."""
    if "PK" not in text or "0x" not in text:
        return text
    return _WALLET_KEY_RE.sub(
        lambda m: m[0] if not secret_file and _is_record_key(m) else m[1] + mask(m[2]), text)
