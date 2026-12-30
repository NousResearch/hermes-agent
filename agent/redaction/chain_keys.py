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
_URL_REST = r"[^\s?#'\"<>|\\`*,;()\[\]│┃║]"  # ends in front of the next link of a list or of Markdown
_RPC_URL_RE = re.compile(
    r"((?:https?|wss?)://(?!(?:www|docs|dashboard|app|blog|support|status|console)\.)(?:[a-z0-9-]{1,63}\.){0,6}"
    rf"(?:{'|'.join(map(re.escape, RPC_HOST_LITERALS))})(?::\d+)?)"
    rf"((?:/{_URL_REST}*)?)((?:\?{_URL_REST}*)?)",
    re.IGNORECASE,
)
# A UUID, a hex run, or mixed case with digits; the page slugs and lower-case names of these sites are none of them.
_KEY_SEGMENT_RE = re.compile(
    r"(?!0x)([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9A-Fa-f]{32,}"
    r"|(?=[A-Za-z_-]*[0-9])(?=[a-z0-9_-]*[A-Z])(?=[A-Z0-9_-]*[a-z])[A-Za-z0-9_-]{24,})(?![A-Za-z0-9_-])")
_PUBLIC_ID_AFTER = frozenset({"ipfs", "ipns", "tx", "address", "block"})
_KEY_PARAM_RE = re.compile(r"([?&](?:d?key|api[-_]?key|(?:access[-_]?)?token|secret)=)([A-Za-z0-9_-]{16,})", re.IGNORECASE)

# ``DEPLOYER_PK=0x<64 hex>``: a wallet's private key. ``PK`` alone is too short a word to be a credential name.
_WALLET_KEY_RE = re.compile(r"((?<![A-Za-z0-9])PK[\"']?\s{0,8}[=:]\s{0,8}[\"']?)(0x[0-9A-Fa-f]{64})(?![0-9A-Za-z])")


def mask_rpc_url_keys(text: str, mask: Callable[[str], str]) -> str:
    """Mask the API key in the path or query of each keyed RPC URL; host and method path stay readable."""
    def _url(m: re.Match[str]) -> str:
        segments = m[2].split("/")
        for i, segment in enumerate(segments):
            if (key := _KEY_SEGMENT_RE.match(segment)) and segments[i - 1].lower() not in _PUBLIC_ID_AFTER:
                segments[i] = mask(key[1]) + segment[key.end():]
        return m[1] + "/".join(segments) + _KEY_PARAM_RE.sub(lambda p: p[1] + mask(p[2]), m[3])
    return _RPC_URL_RE.sub(_url, text)


def mask_wallet_keys(text: str, mask: Callable[[str], str]) -> str:
    return _WALLET_KEY_RE.sub(lambda m: m[1] + mask(m[2]), text) if "PK" in text and "0x" in text else text
