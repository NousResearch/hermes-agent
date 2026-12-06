"""Exact Finder folder identities and in-window controls, without menu activation."""
import ctypes
import os
from functools import lru_cache
from pathlib import Path


class FinderUnavailable(ValueError):
    pass


def name(element):
    return element.get("value") or element.get("label") or ""


def breadcrumbs(elements):
    roots = [e for e in elements if e.get("role") == "AXWindow"]
    bars = [e for e in elements if e.get("role") == "AXList" and e.get("label") == "path"]
    if len(roots) != 1 or len(bars) != 1:
        raise FinderUnavailable("Show Finder's path bar to use background folder navigation.")
    crumbs = [e for e in elements if e.get("parent_index") == bars[0]["element_index"]]
    positions = [i for i, e in enumerate(crumbs) if name(e) == name(roots[0])]
    if len(positions) != 1:
        raise FinderUnavailable("Finder's current folder is ambiguous; no input was sent.")
    return roots[0], crumbs, positions[0]


def location(elements):
    _, crumbs, position = breadcrumbs(elements)
    parts = [name(e) for e in crumbs[:position + 1]]
    if not parts or any(not p or p in (".", "..") or "/" in p or "\0" in p for p in parts):
        raise FinderUnavailable("Finder's folder path is unavailable.")
    volume = Path("/Volumes") / parts[0]
    path = volume.joinpath(*parts[1:])
    if not volume.is_dir() or not path.is_dir():
        raise FinderUnavailable("Finder's path cannot be verified on a mounted volume.")
    return path.resolve()


@lru_cache(maxsize=1)
def _core_foundation():
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ptr = ctypes.c_void_p
    cf.CFURLCreateFromFileSystemRepresentation.argtypes = [ptr, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
    cf.CFURLCreateFromFileSystemRepresentation.restype = ptr
    cf.CFURLCopyResourcePropertyForKey.argtypes = [ptr, ptr, ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
    cf.CFURLCopyResourcePropertyForKey.restype = ctypes.c_bool
    cf.CFBooleanGetValue.argtypes = [ptr]; cf.CFBooleanGetValue.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ptr]
    return cf


def _resource_bool(cf, url, key):
    ptr = ctypes.c_void_p
    value, error = ptr(), ptr()
    try:
        ok = cf.CFURLCopyResourcePropertyForKey(url, ptr.in_dll(cf, key), ctypes.byref(value), ctypes.byref(error))
        return bool(cf.CFBooleanGetValue(value)) if ok and value.value else None
    finally:
        if value.value:
            cf.CFRelease(value)
        if error.value:
            cf.CFRelease(error)


def plain_folder(path):
    # Opening an application/document package could launch another foreground app. Check the
    # OS's package classification, not just filename suffixes or Spotlight indexing.
    if path.is_symlink() or not path.is_dir():
        return False
    cf, raw = _core_foundation(), os.fsencode(path)
    url = cf.CFURLCreateFromFileSystemRepresentation(None, raw, len(raw), True)
    if not url:
        return False
    try:
        return (_resource_bool(cf, url, "kCFURLIsDirectoryKey") is True
                and _resource_bool(cf, url, "kCFURLIsPackageKey") is False)
    finally:
        cf.CFRelease(url)


def descendants(elements, index):
    included = {index}
    result = []
    for element in elements:
        if element.get("parent_index") in included:
            included.add(element["element_index"])
            result.append(element)
    return result


def entries(elements):
    views = [e for e in elements if e.get("role") in ("AXList", "AXOutline", "AXBrowser")
             and e.get("label") in ("icon view", "list view", "column view", "gallery view")]
    if len(views) != 1:
        raise FinderUnavailable("Finder's file view cannot be identified exactly.")
    contents = descendants(elements, views[0]["element_index"])
    # Icon view exposes named AXImages; list/column views expose filename text fields.
    return [e for e in contents if e.get("role") in ("AXImage", "AXTextField") and name(e)]


def selected_entry(elements):
    by_id = {e["element_index"]: e for e in elements}
    def selected(e):
        while e:
            if e.get("selected") is True:
                return True
            e = by_id.get(e.get("parent_index"))
        return False
    matches = [e for e in entries(elements) if selected(e)]
    if len(matches) != 1:
        raise FinderUnavailable("Select exactly one folder before opening it in the background.")
    return matches[0]


def pointed_entry(elements, args, size, previous):
    candidates = entries(elements)
    if "element_index" in args:
        old = next((e for e in previous or [] if e.get("element_index") == args["element_index"]), None)
        if old is None or location(previous) != location(elements):
            raise FinderUnavailable("The captured Finder item is stale; capture again.")
        matches = [e for e in candidates if all(e.get(k) == old.get(k) for k in ("role", "label", "value", "frame"))]
    else:
        root, _, _ = breadcrumbs(elements)
        box = root.get("frame", {})
        if not size[0] or not size[1] or "x" not in args or "y" not in args:
            raise FinderUnavailable("Finder pointer geometry is unavailable.")
        gx = box["x"] + args["x"] * box["w"] / size[0]
        gy = box["y"] + args["y"] * box["h"] / size[1]
        matches = [e for e in candidates if _contains(e.get("frame", {}), gx, gy)]
    if len(matches) != 1:
        raise FinderUnavailable("Point at exactly one visible Finder folder.")
    return matches[0]


def _contains(box, x, y):
    return bool(box.get("w") and box.get("h") and box["x"] <= x < box["x"] + box["w"]
                and box["y"] <= y < box["y"] + box["h"])
