"""LaTeX macros in prose become the Unicode symbols they name.

Models such as gemma-4 write ``A \\rightarrow B`` or ``$x \\leq y$`` in ordinary chat replies.
MarkdownV2 has no math, so Telegram showed the raw backslash macro. Macros outside code are mapped
to their symbol, and an inline ``$...$`` span that held one loses its now-pointless dollar signs
once no macro is left in it. Rich messages typeset math themselves, so there only macros outside
every math span are mapped. Unknown macros, code, paths (``C:\\in``, ``a/\\to``, ``.\\to\\x``,
``%APPDATA%\\top``) and URLs (link targets, bare ``https://`` links) stay as written.
"""

import re

_MACROS = {
    # arrows
    "to": "→", "rightarrow": "→", "leftarrow": "←", "gets": "←", "leftrightarrow": "↔",
    "Rightarrow": "⇒", "Leftarrow": "⇐", "Leftrightarrow": "⇔", "longrightarrow": "⟶",
    "longleftarrow": "⟵", "Longrightarrow": "⟹", "Longleftarrow": "⟸", "implies": "⟹",
    "iff": "⟺", "mapsto": "↦", "uparrow": "↑", "downarrow": "↓", "nearrow": "↗", "searrow": "↘",
    # relations
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
    "equiv": "≡", "sim": "∼", "simeq": "≃", "cong": "≅", "propto": "∝", "ll": "≪", "gg": "≫",
    "perp": "⊥", "parallel": "∥",
    # operators
    "times": "×", "div": "÷", "pm": "±", "mp": "∓", "cdot": "·", "circ": "∘", "bullet": "•",
    "star": "⋆", "oplus": "⊕", "otimes": "⊗",
    # sets and logic
    "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "supset": "⊃", "subseteq": "⊆",
    "supseteq": "⊇", "cup": "∪", "cap": "∩", "forall": "∀", "exists": "∃", "nexists": "∄",
    "emptyset": "∅", "varnothing": "∅", "setminus": "∖", "land": "∧", "wedge": "∧", "lor": "∨",
    "vee": "∨", "neg": "¬", "lnot": "¬", "top": "⊤", "bot": "⊥",
    # calculus
    "infty": "∞", "partial": "∂", "nabla": "∇", "sum": "∑", "prod": "∏", "int": "∫",
    "oint": "∮", "sqrt": "√",
    # greek
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ",
    "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π",
    "Sigma": "Σ", "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    # misc
    "ldots": "…", "cdots": "⋯", "dots": "…", "langle": "⟨", "rangle": "⟩", "lceil": "⌈",
    "rceil": "⌉", "lfloor": "⌊", "rfloor": "⌋", "angle": "∠", "hbar": "ℏ", "ell": "ℓ",
    "aleph": "ℵ", "dagger": "†", "checkmark": "✓", "degree": "°",
}
# A macro is a backslash word that no letter or hyphen extends, never an escaped backslash or a path
# segment: not after a word, drive, ``/``, ``.``/``..``, ``~`` or ``%VAR%``, nor before a ``\\dir`` that is
# no macro. A run of adjacent macros (``\\alpha\\beta``) is one match: the guard checks the run's start, so a
# later macro's preceding letter (the ``a`` of ``\\alpha``) never blocks it. The run is possessive: a path
# the guard refuses (``\\alpha\\beta\\data``) is left whole, never shortened to its leading macros.
_MACRO_NAMES = "|".join(sorted(_MACROS, key=len, reverse=True))
_MACRO_RE = re.compile(
    r"(?<![\w:/\\.~%])((?:\\(?:" + _MACRO_NAMES + r")(?![A-Za-z]))++)"
    r"(?![A-Za-z-]|\\(?!(?:" + _MACRO_NAMES + r")(?![A-Za-z]))\w)")
_RUN_MACRO_RE = re.compile(r"\\([A-Za-z]+)")
# Inside a confirmed ``$...$`` span a macro may follow a letter (``$x\leq y$``): no path guard there.
_MATH_MACRO_RE = re.compile(r"(?<!\\)\\(" + _MACRO_NAMES + r")(?![A-Za-z])")
_INLINE_MATH_RE = re.compile(r"(?<![\\$\w])\$([^$\n]{1,120}?)\$(?![\w$])")
# Two amounts on one line (``$5 \to $ 10``) are currency, not math: an amount after each ``$``.
_AMOUNT_AFTER_RE = re.compile(r"[ \t]?\d")
# Link targets and bare URLs are addresses, never prose: ``?q=\to`` must reach the server verbatim. A
# target may hold one level of parentheses (``f(x)?q=\alpha``), as ``telegram_markdown._MD_LINK_RE`` allows.
_URL_RE = re.compile(
    r"\]\([^()\n]*(?:\([^()\n]*\)[^()\n]*)*\)|\]\([^)\n]*\)|(?:https?|ftp)://[^\s<>]+|www\.[^\s<>]+",
    re.IGNORECASE)
_DISPLAY_DELIMITERS_RE = re.compile(r"(?<!\\)\\\[([\s\S]+?)(?<!\\)\\\]")
_INLINE_DELIMITERS_RE = re.compile(r"(?<!\\)\\\(([^\n]+?)(?<!\\)\\\)")
_MATH_ENVIRONMENTS = (
    "math", "displaymath", "equation", "equation*", "align", "align*", "aligned", "alignedat",
    "gather", "gather*", "gathered", "multline", "multline*", "split", "cases", "array",
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix",
    "subarray",
)
_ENVIRONMENT_NAMES = "|".join(re.escape(name) for name in _MATH_ENVIRONMENTS)
_MATH_ENVIRONMENT_RE = re.compile(
    r"(?<!\\)\\begin\{(" + _ENVIRONMENT_NAMES + r")\}([\s\S]+?)(?<!\\)\\end\{\1\}"
)


def _outside_urls(text: str, transform) -> str:
    out, pos = [], 0
    for m in _URL_RE.finditer(text):
        out.append(transform(text[pos:m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(transform(text[pos:]))
    return "".join(out)


def _map_prose_macros(text: str) -> str:
    return _MACRO_RE.sub(lambda m: _RUN_MACRO_RE.sub(lambda mm: _MACROS[mm.group(1)], m.group(1)), text)


def _replace_macros(text: str) -> str:
    return _outside_urls(text, _map_prose_macros) if "\\" in text else text


def normalize_math_delimiters(text: str) -> str:
    r"""Convert common LaTeX delimiters and equation environments to Telegram Rich Markdown.

    Rich Messages accept ``$...$`` inline and ``$$...$$`` display math. Models also commonly emit
    ``\(...\)``, ``\[...\]`` or unwrapped equation environments; convert those before rendering.
    Callers must keep code regions outside this transform.
    """
    if "\\" not in text:
        return text

    def convert(part: str) -> str:
        part = _MATH_ENVIRONMENT_RE.sub(lambda m: f"$${m.group(0)}$$", part)
        part = _DISPLAY_DELIMITERS_RE.sub(lambda m: f"$${m.group(1)}$$", part)
        return _INLINE_DELIMITERS_RE.sub(lambda m: f"${m.group(1)}$", part)

    return _outside_urls(text, convert)


def _inline_math(m: re.Match) -> str:
    body = m.group(1)
    if body[:1].isdigit() and _AMOUNT_AFTER_RE.match(m.string, m.end()):
        return m.group(0)
    if not _MATH_MACRO_RE.search(body):
        return m.group(0)  # no known macro: an amount pair or real math we can't render; leave it
    converted = _MATH_MACRO_RE.sub(lambda mm: _MACROS[mm.group(1)], body)
    return converted.strip() if "\\" not in converted and "{" not in converted else f"${converted}$"


def normalize_latex_macros(prose: str) -> str:
    """Map known LaTeX macros in *prose* (code already excluded by the caller) to Unicode."""
    if "\\" not in prose:
        return prose
    return _outside_urls(prose, lambda part: _map_prose_macros(_INLINE_MATH_RE.sub(_inline_math, part)))


def replace_macros_outside(prose: str, kept_spans) -> str:
    """Rich-message variant: map known macros in *prose* outside *kept_spans* (the math spans the
    rich client typesets itself, sorted ``(start, end)``; code is already excluded by the caller)."""
    out, pos = [], 0
    for start, end in kept_spans:
        if start < pos:
            continue
        out.append(_replace_macros(prose[pos:start]))
        out.append(prose[start:end])
        pos = end
    out.append(_replace_macros(prose[pos:]))
    return "".join(out)
