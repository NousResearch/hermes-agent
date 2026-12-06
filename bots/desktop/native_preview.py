"""Cheap viewer frames; full accessibility grounding is reserved for input."""
import base64
import hashlib
import io

from tools.computer_use.backend import CaptureResult
from tools.computer_use.cua_backend_parse import _image_from_tool_result, _parse_elements_from_structured


def capture_preview(backend, selected):
    args = {"pid": selected["pid"], "window_id": selected["window_id"], "max_elements": 1}
    # Probe the live schema, not a guessed driver version. Older drivers still bound the AX walk.
    if backend._session.supports_input_property("get_window_state", "display_only"):
        args.update(display_only=True, include_accessibility_tree=False)
    from tools.computer_use.cua_snapshot import snapshot_guard
    with snapshot_guard():
        out = backend.call_tool("get_window_state", args)
    if out.get("isError"):
        raise RuntimeError(str(out.get("data", "Native capture failed"))[:500])
    png, mime = _image_from_tool_result(out)
    if not png:
        raise RuntimeError("Native capture returned no image")
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(png))) as bitmap:
        width, height = bitmap.size
    return CaptureResult(mode="vision", png_b64=png, image_mime_type=mime,
                         width=width, height=height,
                         elements=_parse_elements_from_structured((out.get("structuredContent") or {}).get("elements", [])))


def display_image(cap, previous, identity):
    """No repeated bitmap on idle screens; each response still carries a fresh input nonce."""
    digest = (identity, hashlib.sha256(cap.png_b64.encode()).hexdigest())
    if digest == previous:
        return digest, {"unchanged": True}
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(cap.png_b64))) as bitmap:
        data = io.BytesIO()
        bitmap.convert("RGB").save(data, format="JPEG", quality=85)
    return digest, {"data_url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()}


def thumbnail(max_size, quality):
    """Use the same native capture and human-privacy fence as the live viewer."""
    from PIL import Image
    from bots.desktop import lease, native
    before = lease.get()
    if before.holder == lease.HUMAN:
        return None
    viewer = native.NativeViewer('thumbnail')
    try:
        result = viewer.frame()
        if result.get('type') != 'frame' or lease.get().epoch != before.epoch:
            return None
        with Image.open(io.BytesIO(base64.b64decode(result['data_url'].split(',', 1)[1]))) as image:
            image.thumbnail(max_size)
            output = io.BytesIO()
            image.convert('RGB').save(output, 'JPEG', quality=quality)
        if lease.get().epoch != before.epoch:
            return None
        return 'data:image/jpeg;base64,' + base64.b64encode(output.getvalue()).decode()
    finally:
        viewer.close()
