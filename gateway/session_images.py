"""Image uploads staged on the authenticated session authority for the next prompt.submit."""
import asyncio
from pathlib import Path

from gateway.session_contract import SUBSCRIPTION_REQUIRED
from persistence.core.errors import AuthorityRefusal


async def attach_bytes(connection, ref, params):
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
    result = await asyncio.to_thread(_stage, directory, params)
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
