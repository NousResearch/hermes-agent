"""Image, audio and video uploads staged on the authenticated session authority for the next prompt.submit."""
import asyncio
import re
from pathlib import Path

from gateway.session_contract import SUBSCRIPTION_REQUIRED
from persistence.core.errors import AuthorityRefusal


async def attach_bytes(connection, ref, params, *, media=False, by_path=False):
    """``image.attach_bytes``; ``media.attach_bytes`` (*media*) stages an audio file or video the same way;
    ``media.stage`` (*by_path*) copies one from a host ``path`` this gateway can read, with no byte cap."""
    fields = {'path'} if by_path else {'content_base64', 'data', 'filename', 'ext'}
    if (not isinstance(ref.session_id, str) or not ref.session_id
            or set(params) - {'session_id', 'profile'} - fields
            or any(not isinstance(value, str) for value in params.values())
            or (by_path and not params.get('path', '').strip())):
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
    stage = _stage_media_path if by_path else _stage_media if media else _stage
    result = await asyncio.to_thread(stage, directory, params)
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
    hint = params.get('ext', '').strip().lower().lstrip('.')
    ext = _sniff_image_ext(data, params.get('filename') or (f'x.{hint}' if hint else ''))
    mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
            '.gif': 'image/gif', '.webp': 'image/webp'}.get(ext)
    if mime is None:
        raise AuthorityRefusal('invalid_params')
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
    return _media_result(path, ext, len(data))


def _media_result(path, ext, size):
    """The staged clip's reply; its streams settle audio vs video (an audio-only ``.mp4`` is audio)."""
    from agent.media_input import media_kind
    kind = media_kind(path)
    if kind is None:
        _discard(path)
        raise AuthorityRefusal('invalid_params')
    mime = _MEDIA_MIMES[ext] if _MEDIA_MIMES[ext].startswith(kind) else f'{kind}/{ext.lstrip(".")}'
    return {'attached': True, 'kind': kind, 'path': str(path), 'mime': mime, 'name': path.name, 'count': 1,
            'remainder': '', 'text': f'[User attached {kind}: {path.name}]', 'bytes': size}


def _stage_media_path(directory, params):
    """Copy a host audio file or video into staging in chunks. The 64 MiB inline cap bounds base64 held in
    memory, so it never applies here; the model side bounds clips itself (``agent/media_input.py``). A
    source this process may not read (macOS TCC on ~/Desktop) is ``permission_denied`` on ``path``,
    which the Desktop answers by uploading the bytes instead."""
    import os
    import shutil
    import stat
    import tempfile
    source = Path(params['path'].strip()).expanduser()
    ext = source.suffix.lower()
    if not source.is_absolute() or ext not in _MEDIA_MIMES:
        raise AuthorityRefusal('invalid_params')
    try:
        # O_NONBLOCK: a FIFO named like a clip must not hang the worker; a regular file ignores it.
        fd = os.open(source, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
    except PermissionError as exc:
        raise AuthorityRefusal('permission_denied', field='path',
                               detail='gateway cannot read the attached file (permission denied)') from exc
    except OSError as exc:
        raise AuthorityRefusal('invalid_params', field='path') from exc
    with os.fdopen(fd, 'rb') as src:
        info = os.fstat(src.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise AuthorityRefusal('invalid_params', field='path')
        # Admission (capture_native_media) still bounds a turn by gateway.max_inbound_media_bytes:
        # refuse here, by name, rather than copy a clip that prompt.submit would refuse opaquely.
        from gateway.platforms.base import get_inbound_media_max_bytes
        limit = max(0, get_inbound_media_max_bytes())
        if limit and info.st_size > limit:
            mib = 1024 * 1024
            raise AuthorityRefusal('invalid_params', field='path',
                                   detail=f'clip is {-(-info.st_size // mib)} MiB; gateway.max_inbound_media_bytes '
                                          f'allows {limit // mib} MiB')
        try:
            directory = Path(directory)
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            out_fd, name = tempfile.mkstemp(dir=directory, prefix='clip_', suffix=ext)
        except OSError as exc:
            raise AuthorityRefusal('storage_unavailable') from exc
        path = Path(name)
        try:
            with os.fdopen(out_fd, 'wb') as output:
                shutil.copyfileobj(src, output, 1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
                size = output.tell()
        except OSError as exc:
            path.unlink(missing_ok=True)
            raise AuthorityRefusal('storage_unavailable') from exc
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    if not size:
        _discard(path)
        raise AuthorityRefusal('invalid_params')
    return _media_result(path, ext, size)
