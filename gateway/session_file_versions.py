"""``rollback.file_history`` / ``rollback.file_restore``: one file's checkpoint versions for a viewer
(Desktop's file preview), under the same session authority and checkpoint policy as ``rollback.*``."""
import asyncio
import base64
from functools import partial

from gateway.session_tui_ops import _SESSION_DIFF_BYTES, _live_ref, _wire_bytes, checkpoint_access
from persistence.core.errors import AuthorityRefusal

# Raw bytes: base64 adds a third, so an image still fits the 8 MiB frame every client accepts.
_PREVIEW_BYTES = 4 * 1024 * 1024
_TOO_LARGE = 'This version is too large to preview.'


def handlers(connection):
    return {'rollback.file_history': partial(file_history, connection),
            'rollback.file_restore': partial(file_restore, connection)}


def _refuse_bad_strings(params, required, optional=()):
    for key in (*required, *optional):
        value = params.get(key)
        if (value is None and key in optional) or (isinstance(value, str) and value.strip()):
            continue
        raise AuthorityRefusal('invalid_params', field=key)


async def file_history(connection, ref, params):
    """The file's retained versions, the digest of what is on disk and, with ``hash``, that version."""
    _refuse_bad_strings(params, ('path',), ('hash',))
    live, ref = _live_ref(connection, ref, params, {'session_id', 'profile', 'path', 'hash'}, 'session:read')
    access = checkpoint_access(connection.authority, live, ref)

    def read():
        from agent.checkpoints.file_versions import CheckpointedFile, FileVersionError
        mgr, cwd, refusal = access()
        if not mgr.enabled:
            return {'enabled': False, 'versions': [], 'current_hash': ''}
        if refusal:
            raise AuthorityRefusal('unsupported_terminal_backend')
        try:
            file = CheckpointedFile(mgr, cwd, params['path'])
            versions, digest = file.versions(), file.digest()
            result = {'enabled': True, 'current_hash': digest, 'versions': [
                {'hash': v.hash, 'timestamp': v.timestamp, 'reason': v.reason} for v in versions]}
            if match := file.matching(versions, digest):
                result['matches'] = match.hash
        except FileVersionError as exc:
            raise AuthorityRefusal('invalid_params', field='path', detail=str(exc)) from exc
        except OSError as exc:
            raise AuthorityRefusal('storage_unavailable', detail=str(exc)) from exc
        if (selected := params.get('hash')) is None:
            return result
        try:
            result['preview'] = _preview(file, file.select(versions, selected))
        except FileVersionError as exc:
            raise AuthorityRefusal('invalid_checkpoint', field='hash', detail=str(exc)) from exc
        except OSError as exc:
            raise AuthorityRefusal('storage_unavailable', detail=str(exc)) from exc
        return result
    return await asyncio.to_thread(read)


def _text(data):
    """``data`` as text, or None for a binary file."""
    try:
        return None if b'\0' in data else data.decode('utf-8')
    except UnicodeDecodeError:
        return None


def _preview(file, version):
    """The version as text or a raster image, whole or not at all. ``unavailable`` beside ``text``
    explains a missing ``diff``."""
    if file.stored_size(version) > _PREVIEW_BYTES or len(data := file.content(version.blob)) > _PREVIEW_BYTES:
        return {'unavailable': _TOO_LARGE}
    from gateway.session_ingress_media import sniff_image_mime
    if mime := sniff_image_mime(data):
        return {'image': f'data:{mime};base64,{base64.b64encode(data).decode("ascii")}'}
    if (text := _text(data)) is None:
        return {'unavailable': 'This file type has no preview.'}
    room = _SESSION_DIFF_BYTES - _wire_bytes(text)
    if room < 0:
        return {'unavailable': _TOO_LARGE}
    if file.size() > _PREVIEW_BYTES:
        return {'text': text, 'unavailable': 'The current file is too large to compare.'}
    current = file.path.read_bytes()
    if _text(current) is None:
        return {'text': text, 'unavailable': 'The current file is not text, so it cannot be compared.'}
    diff = file.diff(current, data)
    if _wire_bytes(diff) > room:
        return {'text': text, 'unavailable': 'The comparison is too large to show.'}
    return {'text': text, 'diff': diff}


async def file_restore(connection, ref, params):
    """Put one version of one file back. Every refusal after the parameters are read is ``ok: false``
    with the reason and an untouched file. Like ``rollback.restore`` with a file it runs mid-turn: it
    only touches disk, and ``current_hash`` catches a write the turn made."""
    _refuse_bad_strings(params, ('path', 'hash', 'current_hash'))
    live, ref = _live_ref(connection, ref, params,
                          {'session_id', 'profile', 'path', 'hash', 'current_hash'}, 'session:control')
    access = checkpoint_access(connection.authority, live, ref)

    def write():
        from agent.checkpoints.file_versions import CheckpointedFile, FileVersionError
        from tools.context import host_feature_refusal
        mgr, cwd, refusal = access()
        if not mgr.enabled:
            refusal = 'Checkpoints are off for this session.'
        if refusal := refusal or host_feature_refusal('checkpoints', 'Checkpoint restore'):
            return {'ok': False, 'error': refusal}
        try:
            CheckpointedFile(mgr, cwd, params['path']).restore(mgr, params['hash'], params['current_hash'])
        except (FileVersionError, OSError) as exc:
            return {'ok': False, 'error': str(exc)}
        return {'ok': True}
    return await asyncio.to_thread(write)
