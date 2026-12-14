"""Deck review for pptx_render.py: per-slide status, text-overflow flags, contact sheet.

The overflow check is an estimate from the deck's own text model (box size,
insets, font size, an average glyph width), not a measurement of pixels; a
flag means "likely", and a clean result still needs a visual look. Slides
that were not rendered stay "unchecked" whatever the estimate says.
"""
from __future__ import annotations

import math

from pptx import Presentation
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

_GLYPH_EM = 0.5          # average glyph width, in ems, for common sans fonts
_LINE_EM = 1.2           # single line spacing
_SLACK = 1.1             # flag only when the estimate exceeds the box by 10%
_TITLE_TYPES = {PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE}


def _default_size(shape):
    if not shape.is_placeholder:
        return Pt(18)
    return Pt(44) if shape.placeholder_format.type in _TITLE_TYPES else Pt(28)


def _autofits(tf):
    body = tf._txBody.find(qn("a:bodyPr"))
    return body is not None and (body.find(qn("a:normAutofit")) is not None
                                 or body.find(qn("a:spAutoFit")) is not None)


def _lines(text, size, width, wrap):
    glyph = size * _GLYPH_EM
    if not wrap or width <= 0:
        return 1, len(text) * glyph
    lines, used = 1, 0.0
    for word in text.split(" "):
        need = len(word) * glyph + (glyph if used else 0)
        if used and used + need > width:
            lines, used = lines + 1, len(word) * glyph
        else:
            used += need
        while used > width:          # a single word longer than the line
            lines, used = lines + 1, used - width
    return lines, 0.0


def estimate_overflow(shape):
    """Return a flag dict when the shape's text likely does not fit its box."""
    if not shape.has_text_frame or not shape.text_frame.text.strip():
        return None
    if shape.width is None or shape.height is None:
        return None
    tf = shape.text_frame
    if _autofits(tf):
        return None
    width = shape.width - (tf.margin_left + tf.margin_right)
    height = shape.height - (tf.margin_top + tf.margin_bottom)
    wrap = tf.word_wrap is not False
    total_h, widest = 0.0, 0.0
    for para in tf.paragraphs:
        sizes = [r.font.size for r in para.runs if r.font.size] or [_default_size(shape)]
        size = max(sizes)
        lines, line_w = _lines(para.text, size, width, wrap)
        total_h += lines * size * _LINE_EM
        widest = max(widest, line_w)
    too_tall = total_h > height * _SLACK
    too_wide = width <= 0 or (not wrap and widest > width * _SLACK)
    if not (too_tall or too_wide):
        return None
    return {"kind": "likely_text_overflow", "shape": shape.name, "shape_id": shape.shape_id,
            "text": tf.text,
            "estimate": {"text_height_in": round(Emu(int(total_h)).inches, 2),
                         "box_height_in": round(Emu(height).inches, 2),
                         "lines": math.ceil(total_h / (max(sizes) * _LINE_EM))}}


def review(pptx_path, pngs):
    """Per-slide review rows, linked back to the editable slide by index and id."""
    prs = Presentation(pptx_path)
    slides = []
    for index, slide in enumerate(prs.slides):
        title = slide.shapes.title
        flags = []
        for shape in slide.shapes:
            flag = estimate_overflow(shape)
            if flag:
                flags.append({**flag, "slide_index": index})
        png = pngs[index] if index < len(pngs) else None
        slides.append({"number": index + 1, "slide_index": index, "slide_id": slide.slide_id,
                       "title": title.text_frame.text if title is not None else None,
                       "png": png, "status": "rendered" if png else "unchecked",
                       "flags": flags})
    if not pngs:
        status = "unchecked"
    elif any(s["flags"] for s in slides):
        status = "needs_attention"
    else:
        status = "rendered_needs_visual_review"
    return {"status": status, "slides": slides,
            "note": "overflow flags are estimates from the text model, not pixel checks"}


def contact_sheet(rows, out_path, columns=3, tile_w=420):
    """Grid of slide tiles: number, status and flags under each; unrendered tiles grey."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:  # Pillow < 10.1 has only the fixed bitmap font
        font = ImageFont.load_default()
    tile_h = int(tile_w * 9 / 16)
    pad, caption = 16, 58
    count = max(1, len(rows))
    cols = min(columns, count)
    grid_rows = math.ceil(count / cols)
    sheet = Image.new("RGB", (pad + cols * (tile_w + pad),
                              pad + grid_rows * (tile_h + caption + pad)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x = pad + (i % cols) * (tile_w + pad)
        y = pad + (i // cols) * (tile_h + caption + pad)
        if row["png"]:
            with Image.open(row["png"]) as img:
                thumb = img.convert("RGB")
                thumb.thumbnail((tile_w, tile_h))
                sheet.paste(thumb, (x + (tile_w - thumb.width) // 2, y))
        else:
            draw.rectangle([x, y, x + tile_w, y + tile_h], fill="#d9d9d9")
            draw.text((x + 12, y + tile_h // 2 - 10), "not rendered: unchecked",
                      fill="#555555", font=font)
        color = "#c62828" if row["flags"] else ("#9e9e9e" if not row["png"] else "#1565c0")
        draw.rectangle([x - 3, y - 3, x + tile_w + 3, y + tile_h + 3], outline=color, width=3)
        status = "unchecked" if not row["png"] else (
            "check: likely text overflow" if row["flags"] else "rendered: needs a look")
        draw.text((x, y + tile_h + 8), f"Slide {row['number']}  {status}", fill=color, font=font)
        if row["flags"]:
            shapes = ", ".join(f["shape"] for f in row["flags"])
            draw.text((x, y + tile_h + 30), f"shape: {shapes}", fill=color, font=font)
    sheet.save(out_path)
    return str(out_path)
