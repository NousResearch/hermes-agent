"""The NVIDIA NIM API key pattern: ``nvapi-`` and 64 random base64url characters.

``nvapi-`` also starts ordinary names: packages, folders, forum links about the driver library of that
name. A length alone does not tell them apart, because a link title can be long and a listing is matched
with its line breaks removed. So the body must also mix cases and digits the way words do not.
"""

# A capital right after a lowercase letter or next to a digit. A capital that opens a capitalized word
# (``DriverSettings``, ``docs`` + ``Images``) does not count.
_MIX = r"(?:[a-z0-9][A-Z](?![a-z]{3})|[A-Z][0-9])"

# Four of them, each at most 40 characters after the one before. A few random keys in a million have fewer; a
# file such as ``README`` in a listing adds only one. The gap is bounded and possessive so that a long run of
# ``nvapi-nvapi-…`` is scanned in linear time.
NVIDIA_KEY_PATTERN = rf"nvapi-(?=(?:(?:(?!{_MIX})[A-Za-z0-9_-]){{0,40}}+{_MIX}){{4}})[A-Za-z0-9_-]{{60,}}"
