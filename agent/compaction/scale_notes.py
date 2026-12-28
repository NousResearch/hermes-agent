"""Original-size disclosure for images that a provider limit made Hermes shrink.

The sizes travel with the one occurrence they describe: its data URL is a ``ScaledUrl``, a string that
serializes and compares like any other. ``tools.vision_tools`` creates it where it resizes or crops, the request
shrinkers (``agent.compaction.media``) compose onto it, and each wire converter adds the note beside an image it
really sends. Code that rebuilds the string loses the sizes, so an image gets no note rather than a wrong one.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

_Dims = tuple[int, int]


class ImageScale(NamedTuple):
    original: Optional[_Dims]  # before any resize, after ``crop``; None when it cannot be known
    size: Optional[_Dims]
    crop: Optional[dict[str, int]] = None  # offset of ``original`` in the full image
    from_tool: bool = True  # a tool result's own text may already map an earlier size
    shrunk: bool = False  # for a request, which is what needs a note


_UNKNOWN = ImageScale(None, None)


class ScaledUrl(str):
    """Data URL (or base64 payload) of one image occurrence whose pixels were resized or cropped."""

    scale: ImageScale

    def __deepcopy__(self, _memo: Any) -> ScaledUrl:
        return self  # as for any str: requests are deep-copied with megabytes of image data


def with_scale(url: str, scale: ImageScale = _UNKNOWN) -> str:
    scaled = ScaledUrl(url)
    scaled.scale = scale
    return scaled


def scale_of(url: Any) -> Optional[ImageScale]:
    return url.scale if isinstance(url, ScaledUrl) else None


def carry_scale(url: str, source: Any) -> str:
    """``url``, the same pixels as ``source``, with its sizes."""
    return with_scale(url, scale) if (scale := scale_of(source)) else url


def shrunk_from(url: str, source: str) -> str:
    """``url``, a request-time re-encode of ``source``, mapped to the original of that occurrence."""
    step = scale_of(url)
    if step is None:  # same pixel size
        return carry_scale(url, source)
    earlier = scale_of(source) or ImageScale(step.original, step.original, from_tool=False)
    return with_scale(url, earlier._replace(size=step.size, shrunk=earlier.shrunk or step.size != earlier.size))


def shrink_step(url: str, source: str) -> str:
    """``url`` with only the step from ``source``'s own pixels: what holds for every occurrence of those bytes."""
    scale, earlier = scale_of(url), scale_of(source)
    return with_scale(url, ImageScale(earlier.size, scale.size)) if scale and earlier else url


def _note(scale: Optional[ImageScale]) -> Optional[str]:
    if scale is None or not (scale.shrunk and scale.original and scale.size):
        return None
    from tools.vision_tools import _build_scale_note

    (ow, oh), (nw, nh) = scale.original, scale.size
    note = _build_scale_note({"orig_width": ow, "orig_height": oh, "new_width": nw, "new_height": nh}, scale.crop)
    return f"This replaces any earlier size or crop note for the image above: {note}" if scale.from_tool else note


def with_scale_notes(nodes: Any) -> Any:
    """``nodes`` (messages or content parts) with a note after each image shrunk for the request; the same object
    when there is none. A noted image becomes a plain string, so converting a request again adds nothing."""
    if not isinstance(nodes, list):
        return nodes
    out: list[Any] = []
    for node in nodes:
        out.append(node)
        if not isinstance(node, dict):
            continue
        if (inner := with_scale_notes(node.get("content"))) is not node.get("content"):
            out[-1] = {**node, "content": inner}
        field, key = ("source", "data") if node.get("type") == "image" else ("image_url", "url")
        holder = node.get(field)
        url = holder.get(key) if isinstance(holder, dict) else holder
        if (note := _note(scale_of(url))) is None:
            continue
        image = {**node, field: {**holder, key: str(url)} if isinstance(holder, dict) else str(url)}
        # A cache breakpoint that closed on the image now closes after its note.
        marker = {"cache_control": image.pop("cache_control")} if "cache_control" in image else {}
        out[-1:] = [image, {"type": "text", "text": note, **marker}]
    return nodes if len(out) == len(nodes) and all(a is b for a, b in zip(out, nodes)) else out
