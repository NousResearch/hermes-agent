"""Image, audio and video uploads staged on the authenticated session authority for the next prompt.submit."""
import asyncio
import re
from pathlib import Path

from gateway.session_contract import SUBSCRIPTION_REQUIRED
from persistence.core.errors import AuthorityRefusal


async def attach_bytes(connection, ref, params, *, media=False):
    """``image.attach_bytes``; ``media.attach_bytes`` (*media*) stages an audio file or video the same way."""
    if (not isinstance(ref.session_id, str) or not ref.session_id
            or set(params) - {'session_id', 'profile', 'content_base64', 'data', 'filename', 'ext'}
            or any(not isinstance(value, str) for value in params.values())):
        raise AuthorityRefusal('invalid_params')
    if ref.session_id not in connection.subscriptions:
        raise AuthorityRefusal('permission_denied', **SUBSCRIPTION_REQUIRED)
    # The declared ``profile`` selector names this owner's own home or is refused (dokterdok N73).
    from gateway.session_busy_controls import authorize
    authorize(connection, ref, params, 'session:submit')
    queue_for_plain_submit = not connection.explicit_attachments_client()
    from gateway.session_ingress_media import _ATTACHMENT_LIMIT
    if queue_for_plain_submit and len(connection.staged_images.get(ref.session_id, ())) >= _ATTACHMENT_LIMIT:
        raise AuthorityRefusal('invalid_params')
    # The owner, never the caller or ambient process profile, selects staging; the same
    # legacy-aware resolver as admission's get_image_cache_dir(), so the two always agree.
    from hermes_constants import get_hermes_dir
    directory = get_hermes_dir('cache/images', 'image_cache', home=Path(connection.authority.profile_id))
    result = await asyncio.to_thread(_stage_media if media else _stage, directory, params)
    if ref.session_id not in connection.subscriptions:
        await asyncio.to_thread(_discard, result['path'])
        raise AuthorityRefusal('permission_denied')
    if queue_for_plain_submit:
        staged = connection.staged_images.setdefault(ref.session_id, [])
        if len(staged) >= _ATTACHMENT_LIMIT:
            await asyncio.to_thread(_discard, result['path'])
            raise AuthorityRefusal('invalid_params')
        staged.append({'path': result['path'], 'mime': result['mime']})
        result['count'] = len(staged)
    return result


def _discard(path):
    Path(path).unlink(missing_ok=True)


def _stage(directory, params):
    from tui_gateway.prompt_attachments import (
        _ATTACH_BYTES_MAX_BYTES, _decode_attach_base64, _sniff_image_ext, stage_image_bytes,
    )
    try:
        data = _decode_attach_base64(params.get('content_base64') or params.get('data') or '',
                                     mime_prefix='image/', max_bytes=_ATTACH_BYTES_MAX_BYTES)
    except OverflowError as exc:
        raise AuthorityRefusal('invalid_params') from exc
    if not data:
        raise AuthorityRefusal('invalid_params')
    # The name alone must not make a file an image: the provider refuses the turn that carries it.
    from agent.image_routing import _sniff_mime_from_bytes, _transcode_to_png
    png = None
    if _sniff_mime_from_bytes(data) is None and (png := _transcode_to_png(data)) is None:
        raise AuthorityRefusal('invalid_params')
    hint = params.get('ext', '').strip().lower().lstrip('.')
    ext = _sniff_image_ext(data, params.get('filename') or (f'x.{hint}' if hint else ''))
    if ext == '.bmp' and data.startswith(b'BM'):
        # Clients offer BMP, but admission takes only the types every provider accepts.
        data, ext = _transcode_to_png(data), '.png'
        if data is None:
            raise AuthorityRefusal('invalid_params')
    mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
            '.gif': 'image/gif', '.webp': 'image/webp'}.get(ext)
    if mime is None:
        raise AuthorityRefusal('invalid_params')
    if png is not None:  # only Pillow knows the format: under an image name the original would be sent mislabelled
        data, ext, mime = png, '.png', 'image/png'
    try:
        path = stage_image_bytes(directory, data, ext, prefix='upload')
    except OSError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    return {'attached': True, 'path': str(path), 'mime': mime, 'name': path.name,
            'count': 1, 'remainder': '', 'text': f'[User attached image: {path.name}]', 'bytes': len(data)}



# Mimes admission and the native-media route read the clip kind from; the extension is kept.
_MEDIA_MIMES = {'.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.m4a': 'audio/mp4', '.aac': 'audio/aac',
                '.ogg': 'audio/ogg', '.oga': 'audio/ogg', '.opus': 'audio/opus', '.flac': 'audio/flac',
                '.weba': 'audio/webm', '.aiff': 'audio/aiff', '.aif': 'audio/aiff', '.amr': 'audio/amr',
                '.mp4': 'video/mp4', '.m4v': 'video/mp4', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska',
                '.avi': 'video/x-msvideo', '.mpeg': 'video/mpeg', '.mpg': 'video/mpeg', '.3gp': 'video/3gpp',
                '.wmv': 'video/x-ms-wmv', '.flv': 'video/x-flv', '.webm': 'video/webm'}


def _stage_media(directory, params):
    """An audio file or video named by ``filename`` / ``ext``; ambiguous containers by their streams."""
    from agent.media_input import media_kind
    from tui_gateway.prompt_attachments import _MEDIA_ATTACH_BYTES_MAX_BYTES, _b64_payload, stage_image_bytes
    hint = params.get('ext', '').strip().lower().lstrip('.')
    ext = f'.{hint}' if hint else Path(params.get('filename', '')).suffix.lower()
    if ext not in _MEDIA_MIMES:
        raise AuthorityRefusal('invalid_params')
    try:
        data = _b64_payload(params.get('content_base64') or params.get('data') or '', r'^data:[^;,]*;base64,(.*)$', re.DOTALL,
                            max_bytes=_MEDIA_ATTACH_BYTES_MAX_BYTES, label='media')
    except (OverflowError, ValueError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    if not data:
        raise AuthorityRefusal('invalid_params')
    try:
        path = stage_image_bytes(directory, data, ext, prefix='clip')
    except OSError as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    kind = media_kind(path)
    if kind is None:
        _discard(path)
        raise AuthorityRefusal('invalid_params')
    mime = _MEDIA_MIMES[ext] if _MEDIA_MIMES[ext].startswith(kind) else f'{kind}/{ext.lstrip(".")}'
    return {'attached': True, 'kind': kind, 'path': str(path), 'mime': mime, 'name': path.name, 'count': 1,
            'remainder': '', 'text': f'[User attached {kind}: {path.name}]', 'bytes': len(data)}
