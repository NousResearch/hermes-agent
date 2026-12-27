#!/usr/bin/env python3
"""Generate 3D meshes (GLB) from a text prompt or a single image through fal.ai's queue API.

Usage:
    python fal_3d.py --list
    python fal_3d.py --model hunyuan-3.1-rapid --prompt "low-poly wooden treasure chest" -o chest.glb
    python fal_3d.py --model tripo-p2 --image ./mug.png --quad --faces 20000 -o mug.glb
    python fal_3d.py --model meshy-7.5 --prompt "cartoon fox character" --pbr -o fox.glb
    python fal_3d.py --model trellis-2 --image https://example.com/chair.jpg -o chair.glb
    python fal_3d.py --model tripo-p2 --prompt "ceramic owl" --no-texture --dry-run   # payload only, no call

Requires ``FAL_3D_KEY`` (https://fal.ai/dashboard/keys) and the ``fal-client`` package; run it with
``"$(hermes pm environment fal-3d --extra fal)"`` as the interpreter. Hermes never passes its own ``FAL_KEY``
to the terminal, so that name works only in a shell outside Hermes. A local ``--image`` path is uploaded to fal's CDN
first; a URL is forwarded as-is. Each model's payload builder only emits keys its fal
OpenAPI schema declares; unsupported knobs are dropped with a stderr note, never forwarded.
"""

from __future__ import annotations

import argparse
import glob
import http.client
import json
import os
import posixpath
import shutil
import sys
import urllib.parse
import urllib.request
from typing import Any, Dict, Optional

# ── Model catalog ────────────────────────────────────────────────────────────
# ``build(args, image_url)`` maps the generic CLI knobs onto the endpoint's declared input
# schema. ``text`` / ``image`` are the endpoints per modality (None when unsupported).
# ``faces`` is the (min, max) face/polygon range the endpoint accepts, or None.


def _tripo_p2(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"image_url": image_url} if image_url else {"prompt": a.prompt}
    if a.no_texture:
        payload["texture"] = False
        payload["pbr"] = False
    else:
        payload["texture"] = True
        payload["pbr"] = bool(a.pbr)
        if a.texture_quality:
            payload["texture_quality"] = a.texture_quality
    if a.quad:
        payload["quad"] = True
    if a.faces is not None:
        payload["face_limit"] = a.faces
    if a.seed is not None:
        payload["model_seed"] = a.seed
    if a.negative_prompt and not image_url:
        payload["negative_prompt"] = a.negative_prompt
    return payload


def _tripo_h35(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    # H3.5 declares the P2 knobs minus quad topology, and its texture tiers start at "standard".
    payload = _tripo_p2(a, image_url)
    payload.pop("quad", None)
    if payload.get("texture_quality") == "fast":
        del payload["texture_quality"]
    return payload


def _meshy_75(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    # 7.5 defaults should_remesh=false (keeps the full high-poly mesh); topology and target_polycount only apply
    # in the remesh phase, so --quad / --faces turn it on. No seed key on either endpoint.
    payload: dict[str, Any] = {"image_url": image_url} if image_url else {"prompt": a.prompt}
    if image_url:
        payload["should_texture"] = not a.no_texture
    else:
        payload["mode"] = "preview" if a.no_texture else "full"
    if a.pbr and not a.no_texture:
        payload["enable_pbr"] = True
    if a.quad:
        payload["topology"] = "quad"
    if a.faces is not None:
        payload["target_polycount"] = a.faces
    if a.quad or a.faces is not None:
        payload["should_remesh"] = True
    return payload


def _meshy_t25(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    # Like 7.5 minus topology/remesh, plus a seed on text: T2.5 "Smart Topology" output is triangle-only.
    payload: dict[str, Any] = {"image_url": image_url} if image_url else {"prompt": a.prompt}
    if image_url:
        payload["should_texture"] = not a.no_texture
    else:
        payload["mode"] = "preview" if a.no_texture else "full"
    if a.pbr and not a.no_texture:
        payload["enable_pbr"] = True
    if a.faces is not None:
        payload["target_polycount"] = a.faces
    if a.seed is not None and not image_url:
        payload["seed"] = a.seed
    return payload


def _meshy_t3(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    # T3 Preview defaults to quad topology; send the topology explicitly so --quad means the same as on other
    # models (triangles unless asked). Quads cap at 15k faces, triangles at 30k. No seed key.
    payload: dict[str, Any] = {"image_url": image_url} if image_url else {"prompt": a.prompt}
    payload["should_texture"] = not a.no_texture
    if a.pbr and not a.no_texture:
        payload["enable_pbr"] = True
    payload["topology"] = "quad" if a.quad else "triangle"
    if a.faces is not None:
        payload["target_polycount"] = min(a.faces, 15_000) if a.quad else a.faces
    return payload


def _seed3d_v3(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    # Image-to-3D only. Textures are PBR whenever on; the face_count range depends on the geometry tier, so the
    # script leaves the tier default (medium, ~500k faces) alone. No seed key.
    return {"image_url": image_url, "texture": not a.no_texture, "output_format": "glb"}


def _hunyuan_pro(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"input_image_url": image_url} if image_url else {"prompt": a.prompt}
    payload["generate_type"] = "Geometry" if a.no_texture else "Normal"
    if a.pbr and not a.no_texture:
        payload["enable_pbr"] = True
    if a.faces is not None:
        payload["face_count"] = a.faces
    return payload


def _hunyuan_rapid(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"input_image_url": image_url} if image_url else {"prompt": a.prompt}
    if a.no_texture:
        payload["enable_geometry"] = True
    elif a.pbr:
        payload["enable_pbr"] = True
    return payload


def _trellis_2(a: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"image_url": image_url}
    if a.faces is not None:
        payload["decimation_target"] = a.faces
    if a.seed is not None:
        payload["seed"] = a.seed
    return payload


MODELS: dict[str, dict[str, Any]] = {
    "hunyuan-3.1-rapid": {
        "text": "fal-ai/hunyuan-3d/v3.1/rapid/text-to-3d", "image": "fal-ai/hunyuan-3d/v3.1/rapid/image-to-3d",
        "build": _hunyuan_rapid, "faces": None, "seed": False,
        "kind": "fast, cheapest textured mesh",
        "notes": "Tencent Hunyuan 3D 3.1 Rapid. $0.225 per model (+$0.15 with --pbr). Prompt max 200 chars. Returns OBJ+MTL; GLB when available.",
    },
    "hunyuan-3.1-pro": {
        "text": "fal-ai/hunyuan-3d/v3.1/pro/text-to-3d", "image": "fal-ai/hunyuan-3d/v3.1/pro/image-to-3d",
        "build": _hunyuan_pro, "faces": (40_000, 1_500_000), "seed": False,
        "kind": "high-poly textured mesh",
        "notes": "Tencent Hunyuan 3D 3.1 Pro. $0.375 per model. --faces 40k-1.5M (default 500k); --no-texture gives a white geometry-only model.",
    },
    "tripo-p2": {
        "text": "tripo3d/p2/text-to-3d", "image": "tripo3d/p2/image-to-3d",
        "build": _tripo_p2, "faces": (1, 25_000), "seed": True,
        "kind": "production PBR assets, quad topology",
        "notes": "Tripo P2 (Sep 2026). $1.00 untextured, $1.10 standard/fast, $1.20 detailed, $1.30 extreme textures. --quad, --faces (quad meshes up to 25k), --negative-prompt (text only).",
    },
    "tripo-h3.5": {
        "text": "tripo3d/h3.5/text-to-3d", "image": "tripo3d/h3.5/image-to-3d",
        "build": _tripo_h35, "faces": (1_000, 2_000_000), "seed": True,
        "kind": "high-detail geometry, crisp edges",
        "notes": "Tripo H3.5 (Dec 2026). $0.30 untextured, $0.40 standard, $0.50 detailed, $0.60 extreme textures. --faces 1k-2M; no --quad. Prompt max 1024 chars, --negative-prompt max 255 (text only).",
    },
    "meshy-7.5": {
        "text": "meshy/v7.5/text-to-3d", "image": "meshy/v7.5/image-to-3d",
        "build": _meshy_75, "faces": (100, 300_000), "seed": False,
        "kind": "game-ready assets, optional rigging upstream",
        "notes": "Meshy 7.5 (Dec 2026). $0.80 untextured (--no-texture), $1.20 textured; --pbr adds metallic/roughness/normal maps. Full high-poly mesh unless --quad/--faces (remesh). No seed. Prompt max 600 chars. Also returns FBX/USDZ/OBJ URLs.",
    },
    "meshy-t2.5": {
        "text": "meshy/t2.5/text-to-3d", "image": "meshy/t2.5/image-to-3d",
        "build": _meshy_t25, "faces": (100, 30_000), "seed": True,
        "kind": "cheapest textured game asset, triangles only",
        "notes": "Meshy T2.5 (Nov 2026). $0.20 untextured, $0.60 textured, PBR included. --faces 100-30k (default 15k); no --quad. Prompt max 600 chars.",
    },
    "meshy-t3-preview": {
        "text": "meshy/t3-preview/text-to-3d", "image": "meshy/t3-preview/image-to-3d",
        "build": _meshy_t3, "faces": (100, 30_000), "seed": False,
        "kind": "clean low-poly game asset, quads or triangles",
        "notes": "Meshy T3 Preview (Dec 2026). $0.40 untextured, $0.80 textured (2K/4K). --faces 100-30k triangles, up to 15k with --quad. No seed. Prompt max 800 chars. Preview model: may change upstream.",
    },
    "seed3d-3.0": {
        "text": None, "image": "bytedance/seed3d/v3",
        "build": _seed3d_v3, "faces": None, "seed": False,
        "kind": "image-to-3D only, dense textured mesh",
        "notes": "ByteDance Seed3D 3.0 (Dec 2026). Token-billed: ~$0.50 per default model (medium ~500k-face geometry + 4K PBR textures), ~$0.22 with --no-texture. Image-to-3D only; no --faces/--seed.",
    },
    "trellis-2": {
        "text": None, "image": "fal-ai/trellis-2",
        "build": _trellis_2, "faces": (5_000, 2_000_000), "seed": True,
        "kind": "image-to-3D only, open model",
        "notes": "Microsoft TRELLIS.2 (open weights, GPU-time billing). --faces is the vertex decimation target (default 500k); no text-to-3D endpoint.",
    },
}

DEFAULT_MODEL = "hunyuan-3.1-rapid"
MESH_FORMATS = ("glb", "gltf", "obj", "fbx", "usdz", "stl")
FACE_KEYS = ("face_limit", "target_polycount", "face_count", "decimation_target")
SEED_KEYS = ("seed", "model_seed")
TEXTURE_OFF_MARKERS = (("texture", False), ("mode", "preview"), ("should_texture", False),
                       ("generate_type", "Geometry"), ("enable_geometry", True))


def clamp_faces(model: str, faces: Optional[int]) -> Optional[int]:
    """Clamp into the model's declared face range; None when the model has no face knob."""
    rng = MODELS[model]["faces"]
    if faces is None or rng is None:
        return None
    lo, hi = rng
    return max(lo, min(hi, faces))


def endpoint_for(model: str, image_url: Optional[str]) -> str:
    meta = MODELS[model]
    ep = meta["image"] if image_url else meta["text"]
    if not ep:
        raise SystemExit(f"{model} has no {'image' if image_url else 'text'}-to-3D endpoint"
                         + ("" if image_url else "; pass --image"))
    return ep


def build_payload(model: str, args: argparse.Namespace, image_url: Optional[str]) -> dict[str, Any]:
    meta = MODELS[model]
    requested_faces = args.faces
    args.faces = clamp_faces(model, args.faces)
    payload = meta["build"](args, image_url)
    # Knobs the endpoint never declared are dropped, not forwarded; say so once so a user notices.
    ignored = [flag for flag, present in (
        ("faces", requested_faces is not None and not any(k in payload for k in FACE_KEYS)),
        ("seed", args.seed is not None and not any(k in payload for k in SEED_KEYS)),
        ("prompt", bool(args.prompt) and bool(image_url) and "prompt" not in payload),
        ("negative-prompt", bool(args.negative_prompt) and "negative_prompt" not in payload),
        ("quad", args.quad and "quad" not in payload and payload.get("topology") != "quad"),
        ("pbr", args.pbr and not args.no_texture and "enable_pbr" not in payload and "pbr" not in payload),
        ("texture-quality", bool(args.texture_quality) and not args.no_texture and "texture_quality" not in payload),
        ("no-texture", args.no_texture and not any(payload.get(k) == v for k, v in TEXTURE_OFF_MARKERS)),
    ) if present]
    if ignored:
        print(f"note: {model} has no knob for --{', --'.join(ignored)}; ignored", file=sys.stderr)
    return payload


def _file_url(value: Any) -> Optional[str]:
    if isinstance(value, dict) and value.get("url"):
        return value["url"]
    if isinstance(value, str) and value.startswith("http"):
        return value
    return None


def pick_mesh(result: dict[str, Any]) -> tuple[str, str]:
    """Return (url, extension) of the primary mesh: GLB first, then whatever the endpoint shipped."""
    for key in ("model_glb", "model_mesh"):
        url = _file_url(result.get(key))
        if url:
            ext = posixpath.splitext(urllib.parse.urlparse(url).path)[1].lstrip(".").lower()
            return url, "glb" if key == "model_glb" or not ext else ext
    urls = result.get("model_urls") or {}
    if isinstance(urls, dict):
        for fmt in ("glb", "fbx", "obj", "usdz"):
            url = _file_url(urls.get(fmt))
            if url:
                return url, fmt
    url = _file_url(result.get("model_obj"))
    if url:
        return url, "obj"
    raise SystemExit(f"No mesh URL in result: {json.dumps(result)[:400]}")


def resolve_image(image: Optional[str], client: Any) -> Optional[str]:
    """Forward URLs untouched; upload a local file to fal's CDN (*client* is None under --dry-run: no upload)."""
    if not image:
        return None
    if image.startswith(("http://", "https://", "data:")):
        return image
    path = os.path.abspath(image)
    if not os.path.isfile(path):
        raise SystemExit(f"--image not found: {path}")
    if client is None:
        return f"<upload:{path}>"
    return client.upload_file(path)


def fal_client_for(output: Optional[str]) -> Any:
    """The client every upload and generation goes through. Refuses a missing key or an unusable *output*
    first, so nothing is uploaded or billed for a run that cannot finish."""
    try:
        import fal_client
    except ImportError:
        raise SystemExit("fal-client not installed: run this with \"$(hermes pm environment fal-3d --extra fal)\"")
    key = os.environ.get("FAL_3D_KEY") or os.environ.get("FAL_KEY")
    if not key:
        raise SystemExit("FAL_3D_KEY is not set (https://fal.ai/dashboard/keys)")
    if output:
        if os.path.isdir(output):
            raise SystemExit(f"output path is a directory: {output}")
        try:
            os.makedirs(os.path.dirname(output), exist_ok=True)
        except OSError as exc:
            raise SystemExit(f"cannot create the output directory: {exc}") from exc
    return fal_client.SyncClient(key=key)


def _download(url: str, output: str) -> None:
    """Save *url* to *output* only once it arrived whole, so a dropped connection never leaves half a mesh."""
    partial = f"{output}.part"
    try:
        with urllib.request.urlopen(url, timeout=300) as resp, open(partial, "wb") as fh:
            shutil.copyfileobj(resp, fh)
            expected = resp.headers.get("Content-Length")
            if expected and fh.tell() < int(expected):
                raise OSError(f"connection dropped after {fh.tell()} of {expected} bytes")
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _reserve(base: str, ext: str) -> str:
    """Create and return ``base.ext``, or the first ``-2``, ``-3``… variant nobody uses: created at once, so
    runs in parallel get different names, and skipped while ``stem-…`` files (an earlier mesh's textures) exist."""
    n = 1
    while True:
        stem = base if n == 1 else f"{base}-{n}"
        if not glob.glob(f"{glob.escape(stem)}-*"):
            try:
                open(f"{stem}.{ext}", "x").close()
                return f"{stem}.{ext}"
            except FileExistsError:
                pass
        n += 1


def _named_for(output: str, ext: str) -> str:
    """*output* with the extension of the format fal returned: OBJ data in a ``.glb`` file opens nowhere."""
    stem, given = os.path.splitext(output)
    if given.lower() == f".{ext}":
        return output
    if given.lower().lstrip(".") not in MESH_FORMATS:
        return f"{output}.{ext}"
    _progress(f"note: fal returned {ext.upper()}, saving as {stem}.{ext}")
    return f"{stem}.{ext}"


def _progress(message: str) -> None:
    """To stderr at once: a killed run must still say where the paid job is."""
    print(message, file=sys.stderr, flush=True)


def generate(client: Any, model: str, endpoint: str, payload: dict[str, Any], output: Optional[str]) -> dict[str, Any]:
    try:
        result = client.subscribe(endpoint, arguments=payload, with_logs=False,
                                  on_enqueue=lambda request_id: _progress(f"queued: request_id={request_id}"))
    except Exception as exc:  # fal_client raises its own HTTP error types; surface the message, not a traceback
        raise SystemExit(f"fal request failed ({endpoint}): {exc}") from exc
    url, ext = pick_mesh(result)
    if output is None:  # model ids contain dots (hunyuan-3.1-rapid), so build the default name here
        output = _reserve(os.path.abspath(f"fal-3d-{model}"), ext)
    else:
        output = _named_for(output, ext)
    raw_urls = result.get("model_urls")
    urls: dict[str, Any] = raw_urls if isinstance(raw_urls, dict) else {}
    companions, renamed = obj_companions(result, urls, output) if ext == "obj" else ([], {})
    files = [(url, output), *companions]
    for src, _ in files:
        _progress(f"generated: {src}")
    for src, dest in files:
        try:  # the generation is already billed: a failed download must still say where the file lives
            _download(src, dest)
            if renamed and dest.endswith((".obj", ".mtl")):
                _rename_references(dest, renamed)
        except (OSError, http.client.HTTPException) as exc:
            if os.path.exists(output) and not os.path.getsize(output):
                os.unlink(output)  # the reserved name of a mesh that never arrived
            raise SystemExit(f"generated, but saving {src} to {dest} failed: {exc}") from exc
    return {
        "output": output, "url": url, "format": ext, "model": model, "endpoint": endpoint,
        "preview_url": _file_url(result.get("thumbnail") or result.get("rendered_image")), "seed": result.get("seed"),
        "companions": [dest for _, dest in companions],
        "other_formats": {k: _file_url(v) for k, v in urls.items() if _file_url(v)},
    }


def obj_companions(result: dict[str, Any], urls: dict[str, Any], output: str) -> tuple[list, dict[str, str]]:
    """An OBJ carries no appearance, so its MTL and texture are saved beside it. fal names them
    ``material.mtl`` / ``material.png`` every time, so each gets the mesh's own name in front (or a
    second mesh in the folder would replace the first one's textures).
    Returns ``[(url, path)]`` and ``{fal's name: saved name}``."""
    # No spaces: viewers split the reference lines on them.
    stem = "_".join(os.path.splitext(os.path.basename(output))[0].split())
    files: list = []
    renamed: dict[str, str] = {}
    for value in (result.get("material_mtl") or urls.get("mtl"), result.get("texture") or urls.get("texture")):
        src = _file_url(value)
        if not src:
            continue
        name = value.get("file_name") if isinstance(value, dict) else None
        name = os.path.basename(name or posixpath.basename(urllib.parse.urlparse(src).path))
        renamed[name] = f"{stem}-{name}"
        files.append((src, os.path.join(os.path.dirname(output), renamed[name])))
    return files, renamed


def _rename_references(path: str, renamed: dict[str, str]) -> None:
    """Point the OBJ's ``mtllib`` and the MTL's ``map_*`` lines at the names the files were saved under."""
    with open(path, "rb") as fh:
        data = fh.read()
    for old, new in renamed.items():
        data = data.replace(old.encode(), new.encode())
    with open(path, "wb") as fh:
        fh.write(data)


def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list models and exit")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS), help=f"model id (default {DEFAULT_MODEL})")
    p.add_argument("--prompt", help="what the object is (text-to-3D); ignored, with a note, when --image is given")
    p.add_argument("--image", help="reference image: local path (uploaded to fal) or URL (image-to-3D)")
    p.add_argument("--no-texture", action="store_true", help="geometry only, no textures (cheaper on tripo/meshy)")
    p.add_argument("--pbr", action="store_true", help="request PBR material maps (metallic/roughness/normal)")
    p.add_argument("--quad", action="store_true", help="quad topology instead of triangles (tripo-p2, meshy-7.5, meshy-t3-preview; not tripo-h3.5 or meshy-t2.5)")
    p.add_argument("--faces", type=int, help="target face / polygon count (clamped to the model's range)")
    p.add_argument("--texture-quality", choices=["fast", "standard", "detailed", "extreme"], help="tripo texture tier (tripo-h3.5 starts at standard)")
    p.add_argument("--seed", type=int, help="seed (models that declare one)")
    p.add_argument("--negative-prompt", help="features to avoid (tripo text-to-3D only)")
    p.add_argument("--dry-run", action="store_true", help="print the endpoint + payload and exit without calling fal")
    p.add_argument("-o", "--output", help="output file path (default ./fal-3d-<model>.<format>, numbered when it exists; -o overwrites)")
    a = p.parse_args(argv)

    if a.list:
        for mid, m in MODELS.items():
            rng = m["faces"]
            span = f"{rng[0]}-{rng[1]}" if rng else "model-decided"
            modes = "+".join(k for k in ("text", "image") if m[k])
            print(f"{mid:18} {modes:10} faces={span:18} seed={'y' if m['seed'] else 'n'}  {m['kind']}")
            print(f"{'':18} text:  {m['text'] or '-'}")
            print(f"{'':18} image: {m['image'] or '-'}")
            print(f"{'':18} {m['notes']}")
        return 0
    if not a.prompt and not a.image:
        p.error("--prompt or --image is required")

    # Absolute, so the printed path can go straight into a MEDIA: reply.
    output = os.path.abspath(a.output) if a.output else None
    client = None if a.dry_run else fal_client_for(output)
    image_url = resolve_image(a.image, client)
    endpoint = endpoint_for(a.model, image_url)
    payload = build_payload(a.model, a, image_url)
    if a.dry_run:
        print(json.dumps({"endpoint": endpoint, "payload": payload}, indent=2))
        return 0
    print(json.dumps(generate(client, a.model, endpoint, payload, output), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
