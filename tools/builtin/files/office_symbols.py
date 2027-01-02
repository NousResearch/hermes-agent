"""What Word and Excel show for characters whose meaning sits in the formatting, not the text:
Symbol/Wingdings characters, and superscript or subscript runs. ``read_file`` returns plain text, so
without this "25 μg" set in the Symbol font reads as "25 mg" and a raised 10⁶ reads as "106".

Both entry points rewrite the parsed XML in place, so the extractors keep walking ordinary text."""

from itertools import groupby
from typing import Iterator, Optional
from xml.etree import ElementTree as ET

# Adobe Symbol encoding, 0x20-0x7E then 0xA0-0xFF, from unicode.org ADOBE/symbol.txt (Copyright (c)
# 1991-2011 Unicode, Inc.). Where that file offers two code points the ordinary Greek letter is used (mu
# is U+03BC), and the serif/sans registered, copyright and trade mark signs are the plain ones. U+FFFD
# holds the place of codes with no character of their own: unused ones and bracket/rule extenders.
_SYMBOL_LOW = (
    " !∀#∃%&∋()∗+,−./0123456789:;<=>?"
    "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"
    "�αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}∼")
_SYMBOL_HIGH = (
    "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…��↵"
    "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
    "◊⟨®©™∑�����������⟩∫⌠�⌡����������")
_SYMBOL = {code: char for start, chars in ((0x20, _SYMBOL_LOW), (0xA0, _SYMBOL_HIGH))
           for code, char in enumerate(chars, start) if char != "\ufffd"}
# Only the Wingdings that carry meaning in a form or a sentence, per unicode.org WG2 N4384, as the widely
# supported look-alike: check boxes, check and cross marks, arrows, faces and bullets.
_WINGDINGS = {
    0xFE: "☑", 0xFD: "☒", 0xA8: "☐", 0x6F: "☐", 0xFC: "✓", 0xFB: "✗",
    0xE0: "→", 0xE8: "→", 0xDF: "←", 0x4A: "☺", 0x4B: "😐", 0x4C: "☹", 0xA7: "▪", 0x9F: "•"}
_FONTS = {"symbol": _SYMBOL, "wingdings": _WINGDINGS}

_DIGITS_AND_SIGNS = "0123456789+-\u2212"
_LEVELS = {
    "superscript": str.maketrans(_DIGITS_AND_SIGNS + "=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ"),
    "subscript": str.maketrans(_DIGITS_AND_SIGNS, "₀₁₂₃₄₅₆₇₈₉₊₋₋")}

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# One run: its level ("superscript", "subscript" or anything else for the baseline) and its text elements.
_Run = tuple[str, list[ET.Element]]


def _font_char(font: str, code: int) -> Optional[str]:
    """The character ``font`` draws for a byte value or its private-use twin (F020-F0FF), if known."""
    return _FONTS.get(font.strip().lower(), {}).get(code - 0xF000 if 0xF020 <= code <= 0xF0FF else code)


def _in_fonts(text: str, ascii_font: str, other_font: str) -> str:
    """``text`` as its fonts draw it; characters they have no own glyph for stay as they are."""
    if ascii_font.strip().lower() not in _FONTS and other_font.strip().lower() not in _FONTS:
        return text
    return "".join(_font_char(ascii_font if char < "\x80" else other_font, ord(char)) or char for char in text)


def _sym_text(sym: ET.Element) -> str:
    """The character of a ``w:sym``. One we cannot name becomes ``[symbol FONT CODE]``: a reader can look
    that up, where a dropped or replacement character would pass for nothing or for a damaged file."""
    font, char = sym.get(f"{_W}font", ""), sym.get(f"{_W}char", "")
    try:
        code = int(char, 16)
    except ValueError:
        code = 0
    if known := _font_char(font, code):
        return known
    # Above the byte range and outside surrogates and private use, the code is the Unicode character itself.
    if 0xFF < code < 0xD800 or 0xF8FF < code < 0xFFFE:
        return chr(code)
    return f"[symbol {font} {char}]"


def _set_levels(runs: Iterator[_Run]) -> None:
    """Write raised and lowered text with Unicode's own characters, all of a stretch or none of it: "-" and
    "6" in two runs are one exponent, while an ordinal's "st" has no such form and stays plain."""
    for level, stretch in groupby(runs, key=lambda run: run[0]):
        table = _LEVELS.get(level)
        if table is None:
            continue
        texts = [node for _level, nodes in stretch for node in nodes]
        whole = "".join(node.text or "" for node in texts).strip()
        if (all(char.isspace() or ord(char) in table for char in whole)
                and (whole in {"n", "i"} or any(char in _DIGITS_AND_SIGNS for char in whole))):
            for node in texts:
                node.text = (node.text or "").translate(table)


def _docx_run(run: ET.Element, deleted: set[ET.Element]) -> _Run:
    fonts, align = run.find(f"{_W}rPr/{_W}rFonts"), run.find(f"{_W}rPr/{_W}vertAlign")
    ascii_font, other_font = ("", "") if fonts is None else (fonts.get(f"{_W}ascii", ""), fonts.get(f"{_W}hAnsi", ""))
    level = "" if align is None else align.get(f"{_W}val", "")
    texts = []
    for node in run:
        if node.tag == f"{_W}t":
            node.text = _in_fonts(node.text or "", ascii_font, other_font)
        elif node in deleted:
            continue  # a tracked deletion: its text is w:delText, which is not read either
        elif node.tag == f"{_W}sym":
            node.tag, node.text = f"{_W}t", _sym_text(node)
        elif node.tag == f"{_W}noBreakHyphen" and level in _LEVELS:
            node.tag, node.text = f"{_W}t", "-"  # the minus of an exponent that must not wrap
        else:
            continue
        texts.append(node)
    return level, texts


def show_docx_symbols(root: ET.Element) -> None:
    """Rewrite the runs of a ``word/document.xml`` tree to the characters Word shows."""
    deleted = {node for change in root.iter(f"{_W}del") for node in change.iter()}
    _set_levels(
        _docx_run(node, deleted) if node.tag == f"{_W}r" else ("", [])  # a new paragraph ends the stretch
        for node in root.iter() if node.tag in {f"{_W}r", f"{_W}p"})


def _xlsx_run(run: ET.Element, s: str) -> _Run:
    font, align = run.find(f"{s}rPr/{s}rFont"), run.find(f"{s}rPr/{s}vertAlign")
    text = run.find(f"{s}t")
    if text is None:
        return "", []
    if font is not None:
        text.text = _in_fonts(text.text or "", font.get("val", ""), font.get("val", ""))
    return "" if align is None else align.get("val", ""), [text]


def show_xlsx_symbols(item: ET.Element, s: str) -> None:
    """Rewrite the rich text runs of one shared or inline string to the characters Excel shows."""
    _set_levels(_xlsx_run(run, s) for run in item.iter(f"{s}r"))
