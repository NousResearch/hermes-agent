"""The API turn payload rules: the bytes an inline ``data:`` image URL carries, and what a settled API admission's stored payload keeps, which the store applies inside its compaction write.

Standard library only.
"""

from __future__ import annotations

import base64
import hashlib


MIME_EXT = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/gif': '.gif', 'image/webp': '.webp'}
# A settled admission's inline ``data:`` image is replaced by this reference to its committed bytes.
RETAINED = 'hermes-retained:'


def data_url_bytes(url):
    """``(mime, bytes)`` for a committable ``data:image/...;base64,`` URL, else ``None``."""
    header, _, encoded = url.partition(',')
    mime = header[len('data:'):].split(';', 1)[0].strip().lower()
    if not url.lower().startswith('data:') or mime not in MIME_EXT or ';base64' not in header.lower():
        return None
    try:
        return mime, base64.b64decode(encoded, validate=True)
    except ValueError:
        return None


def _compacted(content, media):
    """``content`` with every committed inline image reduced to its digest, or ``None`` when
    nothing changes. Only bytes this admission committed are compacted (same order as capture)."""
    if not isinstance(content, list) or not media:
        return None
    digests, parts, changed = iter(reference['sha256'] for reference in media), [], False
    for part in content:
        url = (part.get('image_url') or {}).get('url', '') if isinstance(part, dict) and part.get('type') == 'image_url' else ''
        decoded = data_url_bytes(url) if url else None
        digest = next(digests, None) if decoded is not None else None
        if decoded is not None and digest is not None and hashlib.sha256(decoded[1]).hexdigest() == digest:
            part = {**part, 'image_url': {**part['image_url'], 'url': RETAINED + digest}}
            changed = True
        parts.append(part)
    return parts if changed else None


# A settled admission keeps no inline audio: nothing replays it, and a clip can be tens of MiB.
AUDIO_OMITTED = {'type': 'text', 'text': '[audio omitted: not kept after the request settled]'}
IMAGE_OMITTED = {'type': 'text', 'text': '[image omitted: not kept after the request settled]'}


def _without_audio(content):
    """``content`` with every ``input_audio`` part replaced by :data:`AUDIO_OMITTED`, or ``None`` when it has none."""
    if not isinstance(content, list) or not any(isinstance(p, dict) and p.get('type') == 'input_audio' for p in content):
        return None
    return [dict(AUDIO_OMITTED) if isinstance(p, dict) and p.get('type') == 'input_audio' else p for p in content]


def carries_audio(payload):
    """Whether an API admission payload's ``text`` or kept ``history`` still holds an inline ``input_audio`` part."""
    data = payload.get('api_turn_v1') if isinstance(payload, dict) else None
    history = data.get('history') if isinstance(data, dict) else None
    return _without_audio(payload.get('text')) is not None or (
        isinstance(history, list) and any(isinstance(m, dict) and any(
            _without_audio(m.get(k)) is not None for k in ('content', 'api_content')) for m in history))


def _without_inline_media(content):
    if not isinstance(content, list):
        return None
    parts = _without_audio(content)
    for i, part in enumerate(content):
        if not isinstance(part, dict) or part.get('type') != 'image_url':
            continue
        image = part.get('image_url')
        url = image.get('url') if isinstance(image, dict) else image
        if isinstance(url, str) and url[:5].lower() == 'data:':
            decoded = data_url_bytes(url)
            if parts is None:
                parts = list(content)
            if decoded is None:
                parts[i] = dict(IMAGE_OMITTED)
            else:
                retained = RETAINED + hashlib.sha256(decoded[1]).hexdigest()
                parts[i] = ({**part, 'image_url': {**image, 'url': retained}} if isinstance(image, dict)
                            else {**part, 'image_url': {'url': retained}})
    return parts


def history_without_audio(history):
    """Replace inline audio and images in settled history and Responses snapshots, including sidecars."""
    if not isinstance(history, list):
        return history
    out = []
    for m in history:
        if isinstance(m, dict):
            changes = {k: s for k in ('content', 'api_content') if (s := _without_inline_media(m.get(k))) is not None}
            m = {**m, **changes} if changes else m
        out.append(m)
    return out


def compacted_api_payload(payload, request_id):
    """A TERMINAL API admission's stored payload without what it no longer needs, or ``None`` when
    nothing changes:

    - The redundant base64 copy of committed images in ``text``: the bytes stay in content-addressed
      ``native-inputs`` (held by ``api_turn_v1.media`` as history context).
    - Inline ``input_audio`` clips in ``text`` and a kept ``history`` (:func:`_without_audio`).
    - The caller-supplied ``api_turn_v1.history`` (every turn carries the whole conversation, inline
      images included, so a session's ledger grew quadratically). Execution read it; a terminal row
      is read only by exact-retry projections. Responses rows keep it: their terminal replay rebuilds
      the ``previous_response_id`` snapshot from it."""
    data = payload['api_turn_v1']
    text = _compacted(payload.get('text'), data.get('media'))
    text = _without_audio(payload.get('text') if text is None else text) or text
    history = data.get('history')
    drop = isinstance(history, list) and not request_id.startswith('responses:')
    kept = None if drop or not isinstance(history, list) else history_without_audio(history)
    if kept == history:
        kept = None
    if text is None and not drop and kept is None:
        return None
    return {**payload, 'text': payload.get('text') if text is None else text,
            'api_turn_v1': {**data, 'history': None} if drop else {**data, 'history': kept} if kept is not None else data}
