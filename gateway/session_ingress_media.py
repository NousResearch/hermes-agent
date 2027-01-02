"""Immutable local-media references for owner-only native admission.

The existing managed document cache supplies profile routing, delivery eligibility
and upload limits. Its flat age-based cleanup skips this retained subdirectory:
native bytes are released by ``release_admission_media`` once their row is
terminal and no live native input or retained API image context still holds them.
"""
from collections import Counter
from contextlib import contextmanager, suppress
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import threading
from hermes_dir_acl import make_user_dir
from pm.filesystem import long_root

from persistence.authority.vocabulary import ADMITTED_REQUEST_CONFLICT
from persistence.core.errors import AuthorityRefusal
from session_rules.api_payloads import carries_audio
from utils import fsync_directory

logger = logging.getLogger(__name__)

_API_IMAGE_NAME = re.compile(r'api_[0-9a-f]{32}\.(png|jpg|gif|webp)')
_TOOL_IMAGE_NAME = re.compile(r'tool_[0-9a-f]{32}\.(png|jpg|gif|webp)')
_SHA256_NAME = re.compile(r'[0-9a-f]{64}')


# Retained paths a capture published or reused whose admission has not committed or been refused
# yet: no committed row holds them, so ``release_unheld_media`` must treat them as held. The lock
# orders a capture's lease-then-publish against a release's lease-check-then-unlink, per path.
_leases = Counter()
_lease_lock = threading.Lock()
_lease_scope = ContextVar('native_media_lease_scope', default=None)
# One set per running release: the paths a capture published, reused or ended a lease on since that
# release began. Its held set is read in a write that ends before its unlinks, so an admission
# committed in between is only seen through its lease.
_releases = {}
# Unadmitted captures (``/steer``, side agents, ``/review``/``/refine`` files): no admission row holds
# them, and their consumer can outlive the request (a background reviewer), so each path is held
# against every release until main's media age passes (path -> expiry). ``sweep_settled_media``'s
# orphan pass collects them once that age passes and nothing names them.
_holds = {}


def _fs(path):
    """*path* spelled for this module's own file calls. A retained input sits at
    ``<profile>/cache/documents/native-inputs/<sha256>/<name>``, which passes Windows' 260-character
    MAX_PATH for an ordinary upload name when LongPathsEnabled is 0 (the default), and plain
    spellings then fail as if the file were missing. References, prompts and identity checks keep
    the plain spelling. Off Windows this returns *path* unchanged."""
    return long_root(Path(path))


def _touch(path):
    for touched in _releases.values():
        touched.add(path)


class _CaptureScope(list):
    def __init__(self, authority):
        super().__init__()
        self.authority = authority
        self.all_paths = []
        self.abandoned = False
        self.write_started = False

    def append(self, path):
        super().append(path)
        self.all_paths.append(path)


@contextmanager
def capture_lease(authority=None):
    """Hold every path captured inside this block (capture through admission commit or refusal)
    against a concurrent release: an older turn's settlement or cancellation that names the same
    content-addressed bytes would otherwise unlink them before the new admission holds them."""
    scope = _CaptureScope(authority)
    token = _lease_scope.set(scope)
    try:
        yield scope
    finally:
        drop_capture_lease()
        _lease_scope.reset(token)


def drop_capture_lease(paths=None, *, scope=None):
    """End this scope's lease on *paths* (default: all) early, e.g. before a refused admission
    releases its own fresh capture, which its lease would otherwise keep from collection."""
    held = scope if scope is not None else _lease_scope.get()
    if not held:
        return
    with _lease_lock:
        for path in [path for path in held if paths is None or path in paths]:
            held.remove(path)
            _touch(path)
            _leases[path] -= 1
            if _leases[path] <= 0:
                del _leases[path]


def hold_unadmitted_media(paths, *, now=None):
    """Hold *paths* (captured inside the caller's ``capture_lease``, which must still be open) against
    every release for ``MEDIA_CACHE_MAX_AGE_HOURS``: no admission will ever hold them, but an agent
    reads them after the capture lease ends. Taken under the lease lock before that lease drops, so a
    concurrent release never sees them unheld."""
    import time
    from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
    now = time.time() if now is None else now
    expiry = now + MEDIA_CACHE_MAX_AGE_HOURS * 3600
    with _lease_lock:
        for path in [path for path, until in _holds.items() if until <= now]:
            del _holds[path]
        for path in paths:
            _holds[str(path)] = max(_holds.get(str(path), 0), expiry)
            _touch(str(path))


def _held_unadmitted(path):
    import time
    return _holds.get(path, 0) > time.time()


async def abandon_capture(scope):
    """Mark *scope*'s capture abandoned and release it, once: no row can own these bytes. A no-op for no
    scope, a scope without an authority, or one already abandoned (its release ran or is arranged)."""
    if scope is None or scope.authority is None or scope.abandoned:
        return
    scope.abandoned = True
    await release_abandoned_capture(scope)


async def release_abandoned_capture(scope):
    """Collect every path published by an abandoned worker, including after its caller left."""
    if scope.authority is None:
        return
    drop_capture_lease(scope=scope)
    references = [{'path': path, 'sha256': Path(path).parent.name} for path in set(scope.all_paths)]
    if references:
        import asyncio
        from gateway.session_persistence import authority_persistence
        await asyncio.to_thread(release_unheld_media, authority_persistence(scope.authority), references)


def release_refused_capture(authority, request, payload):
    """Retire refused captures without deleting shared bytes or masking the original refusal.
    Failed collection is retried by delete/prune."""
    media = payload.get('attachments_v1', {}).get('media', [])
    if not media:
        return
    drop_capture_lease()  # its own lease must not keep the refused bytes from collection
    from gateway.session_persistence import authority_persistence
    from session_retention import collect_retired_media
    from session_rules.media import admission_media_references
    try:
        store = authority_persistence(authority)
        store.admissions.record_retired_media(admission_media_references({'attachments_v1': {'media': media}}))
        collect_retired_media(store, store.scope.profile_dir)
    except Exception:
        logger.exception(
            'Releasing refused attachments of request %s failed', request.request_id)

def native_inputs_store():
    """The store's path as the profile names it, unresolved. The one value ``make_user_dir`` gets:
    ``resolve()`` erases a link planted below the Hermes home (``cache/documents`` -> elsewhere),
    and an elevated grant on the resolved path would land outside the home with no home fence."""
    from gateway.platforms.base import get_document_cache_dir
    return get_document_cache_dir() / 'native-inputs'


def native_inputs_root():
    """This profile's content-addressed store of retained native inputs (``<root>/<sha256>/<name>``),
    resolved: what the identity checks compare against."""
    return native_inputs_store().resolve()


_media_root = native_inputs_root


# Public ``prompt.submit`` attachments: a local client stages image bytes in the
# profile image cache (where messaging adapters stage downloads), the authority
# commits them as immutable bytes at admission so no later mutation or cache
# cleanup of the staging file can change what executes.
_ATTACHMENT_MIMES = frozenset({'image/png', 'image/jpeg', 'image/gif', 'image/webp'})
_ATTACHMENT_LIMIT = 10
_IMAGE_EXT = {'image/png': '.png', 'image/jpeg': '.jpg', 'image/gif': '.gif', 'image/webp': '.webp'}


def sniff_image_mime(data):
    """The admission image type the bytes really are (png/jpeg/gif/webp), else ``None``."""
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if data.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if data[:6] in (b'GIF87a', b'GIF89a'):
        return 'image/gif'
    if data[:4] == b'RIFF' and data[8:12] == b'WEBP':
        return 'image/webp'
    return None


def _admissible_mime(mime):
    """An admission image type, or an audio file / video a client staged for native input."""
    return mime in _ATTACHMENT_MIMES or (isinstance(mime, str) and mime.startswith(('audio/', 'video/')))


def admit_attachments(attachments, *, admitted=None):
    """Wire ``attachments: [{path, mime}]`` -> committed payload fields (``{}`` when absent).

    ``admitted()`` returns the durable admission already holding this request's identity (or
    ``None``): a lost-ACK retry whose disposable staging file is gone reconciles against it."""
    if attachments is None:
        return {}
    if isinstance(attachments, list) and len(attachments) > _ATTACHMENT_LIMIT:
        raise AuthorityRefusal('invalid_params', field='attachments', detail=f'limit is {_ATTACHMENT_LIMIT} images per message')
    if (not isinstance(attachments, list) or not attachments
            or any(not isinstance(item, dict) or set(item) != {'path', 'mime'}
                   or not isinstance(item['path'], str) or not _admissible_mime(item['mime'])
                   for item in attachments)):
        raise AuthorityRefusal('invalid_params')
    from gateway.platforms.base import get_image_cache_dir
    staging = get_image_cache_dir().resolve()
    paths = [Path(item['path']) for item in attachments]
    if any(not path.is_absolute() or path.resolve().parent != staging for path in paths):
        raise AuthorityRefusal('invalid_params')
    mimes = [item['mime'] for item in attachments]
    row = admitted() if admitted is not None else None
    committed = row['payload'].get('attachments_v1') if row is not None else None
    if row is None or committed is None:  # no digests to compare: the capture hashes the bytes as it copies them
        try:
            for path in paths:
                _check_staged(path)
        except OSError as exc:
            raise AuthorityRefusal('invalid_params') from exc
        return {'attachments_v1': {'media': capture_native_media(paths), 'media_types': mimes}}
    try:
        hashes = _attachment_hashes(paths)
    except (OSError, ValueError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    if None in hashes:
        if ([Path(r['path']).name for r in committed['media']] != [p.name for p in paths]
                or committed['media_types'] != mimes):
            raise AuthorityRefusal('invalid_params')
        if any(digest is not None and digest != reference['sha256']
               for digest, reference in zip(hashes, committed['media'])):
            raise AuthorityRefusal('admission_conflict', **ADMITTED_REQUEST_CONFLICT)
        retry = True
    else:
        # Retry identity is the committed bytes, not the disposable staging name.
        retry = (committed['media_types'] == mimes
                 and [r['sha256'] for r in committed['media']] == hashes)
    if retry:
        # A live row still executes these bytes, so they must verify; a terminal row is
        # exact-retry evidence by digest only. ``admissions.admit`` still checks the digest.
        if row['status'] != 'terminal':
            restore_native_media(committed['media'])
        return {'attachments_v1': committed}
    return {'attachments_v1': {'media': capture_native_media(paths), 'media_types': mimes}}


def ingress_fingerprint(payload, raw=None, *, legacy_batch=False):
    """SHA-256 of a delivery as received: its prepared payload and the provider payload the hook also
    sees (``raw_message``: a webhook's parsed, route-script-transformed body; None on relay, whose
    wire fields are all in the payload). Transport headers (delivery id, signature, attempt counters,
    timestamps) never reach the hook and are not hashed. Media count by bytes: a redelivery
    re-captures them under a fresh staging name (``reconcile_native_retry``)."""
    envelope = {**payload['native_text_v1']}
    envelope.pop('ingress_sha256', None)
    if envelope.get('input_members') and not legacy_batch:
        # Batch arrival times belong in transcript provenance, never in retry identity.
        envelope.pop('timestamp', None)
        envelope['input_members'] = [
            {k: v for k, v in member.items() if k != 'timestamp'} for member in envelope['input_members']
        ]
    if 'media' in envelope:
        envelope['media'] = [[media['sha256'], media['size']] for media in envelope['media']]
    received = {**payload, 'native_text_v1': envelope}
    if raw is not None:
        received = {'payload': received, 'raw_message': raw}
    canonical = json.dumps(received, sort_keys=True, separators=(',', ':'), default=repr)
    return hashlib.sha256(canonical.encode()).hexdigest()


# Native event fields an adapter fills in on arrival, not from the provider: the history a thread's
# first reply re-fetches in a fresh process, and a download that failed this time. A redelivery of the same
# message may differ in these alone.
_ARRIVAL_EVENT_FIELDS = ('channel_context', 'attachment_note')
# The same for the source of a "dm", where they are not part of the session key: Matrix looks the
# member count up on arrival, and the lookup can fail or change between two deliveries. Not for Matrix
# alone: an upgrade that makes an adapter set the flag can restart into a replay of a stored message.
_ARRIVAL_DM_SOURCE_FIELDS = ('shared_session', 'shared_session_assumed')


def _committed_arrival_context(payload, retained):
    """Keep committed arrival context, a "dm"'s shared flag and native Slack's re-fetched sender name."""
    envelope = payload['native_text_v1']
    event = {key: value for key, value in envelope.get('event', {}).items()
             if key not in _ARRIVAL_EVENT_FIELDS}
    committed = retained['native_text_v1'].get('event', {})
    event.update({key: committed[key] for key in _ARRIVAL_EVENT_FIELDS if key in committed})
    # Order and every other member field still participate in the comparison.
    members = envelope.get('input_members')
    prior_members = retained['native_text_v1'].get('input_members', [])
    if members and len(members) == len(prior_members):
        envelope = {**envelope, 'input_members': [
            {**member, 'timestamp': prior['timestamp']} if 'timestamp' in member and 'timestamp' in prior else member
            for member, prior in zip(members, prior_members)
        ]}
    envelope = {**envelope, 'event': event}
    # A pre-spool admission has no transfer id. Preserve its shape on redelivery,
    # but never overwrite an id the admission actually bound.
    if 'durable_inbound_id' not in retained['native_text_v1']:
        envelope.pop('durable_inbound_id', None)
    source = envelope.get('source', {})
    prior = retained['native_text_v1'].get('source', {})
    if (source.get('chat_type') == prior.get('chat_type') == 'dm'
            and 'relay' not in envelope.get('provenance', {})):
        source = {key: value for key, value in source.items() if key not in _ARRIVAL_DM_SOURCE_FIELDS}
        source.update({key: prior[key] for key in _ARRIVAL_DM_SOURCE_FIELDS if key in prior})
        envelope['source'] = source
    # Slack resolves this label from users.info on each fresh process. It is not sender
    # identity. Never replace IDs or other source fields, nor a relay's sealed source.
    if (source.get('platform') == prior.get('platform') == 'slack'
            and source.get('user_id') and source['user_id'] == prior.get('user_id')
            and 'relay' not in envelope.get('provenance', {})):
        source = {key: value for key, value in source.items() if key != 'user_name'}
        if 'user_name' in prior:
            source['user_name'] = prior['user_name']
        envelope['source'] = source
    return {**payload, 'native_text_v1': envelope}


def reconcile_native_retry(store, *, principal_id, session_id, request_id, payload, raw=None):
    """A redelivered native message (lost provider ACK, Relay buffer replay) re-downloads its media
    under a fresh disposable staging name, so its captured path differs from the committed one.
    Retry identity is the committed bytes, not that name: when this exact identity already holds
    the same digests and sizes in the same order, the committed references stand in for the fresh
    capture (whose now-unowned copy is collected) and the admission digest decides the rest, so
    changed bytes or any other changed field still conflict. A delivery committed in
    ``pre_gateway_dispatch``-rewritten form resolves to its committed payload when the resend matches
    the fingerprint recorded at ingress (``ingress_fingerprint``); a changed resend, or a row
    committed before fingerprints, is compared exactly as above. *store* is a storage interface handle.

    Arrival time is not retry identity either: an adapter with no provider time (email) stamps each
    fetch with local time, so the committed row's ``timestamp`` stands in before any comparison. The
    same holds for the thread history an adapter re-fetches for the first reply of a thread in a fresh
    process (Slack's ``channel_context``, after a restart): the committed row's stands in (or its
    absence does), so a provider's redelivery of the message is the admission it already is.
    Native Slack also re-fetches the sender's display name: with the same user id, the committed
    source's ``user_name`` stands in. So does the committed ``shared_session`` of a "dm" (with its
    marker for a guess), which Matrix derives from a member lookup. Sender IDs and relay-sealed
    sources are never substituted."""
    fresh = payload.get('native_text_v1', {}).get('media') or []
    row = store.admissions.find(principal_id=principal_id, session_id=session_id, request_id=request_id)
    retained = row.payload if row is not None else {}
    if 'timestamp' in retained.get('native_text_v1', {}) and 'native_text_v1' in payload:
        payload = {**payload, 'native_text_v1': {**payload['native_text_v1'],
                                                 'timestamp': retained['native_text_v1']['timestamp']}}
    if row is not None and 'native_text_v1' in retained and 'native_text_v1' in payload:
        payload = _committed_arrival_context(payload, retained)
    recorded = retained.get('native_text_v1', {}).get('ingress_sha256')
    # Older batch fingerprints included the arrival times just restored from the row.
    if recorded is not None and (recorded == ingress_fingerprint(payload, raw) or (
            payload['native_text_v1'].get('input_members')
            and recorded == ingress_fingerprint(payload, raw, legacy_batch=True))):
        resolved = retained
    else:
        committed = retained.get('native_text_v1', {}).get('media')
        if not fresh or not committed or [(r['sha256'], r['size']) for r in committed] != [
                (r['sha256'], r['size']) for r in fresh]:
            return payload
        resolved = {**payload, 'native_text_v1': {**payload['native_text_v1'], 'media': committed}}
    committed = resolved['native_text_v1'].get('media', [])
    if committed and row.status != 'terminal':
        # A live row still executes these bytes, so they must verify (a terminal one is digest evidence).
        restore_native_media(committed)
    kept = {reference['path'] for reference in committed}
    unowned = [reference for reference in fresh if reference['path'] not in kept]
    if unowned:
        drop_capture_lease({reference['path'] for reference in unowned})
        release_unheld_media(store, unowned, retain_history=False)
    return resolved

def _check_staged(path):
    """Staging must not provide a second name for a file outside it."""
    if _fs(path).lstat().st_nlink != 1:
        raise AuthorityRefusal('invalid_params')


def _attachment_hashes(paths):
    hashes = []
    for path in paths:
        try:
            _check_staged(path)
            hashes.append(_sha256(path))
        except FileNotFoundError:
            # One pruned file cannot skip validation of the remaining batch.
            hashes.append(None)
    return hashes


def _sha256(path):
    with _open_regular(path) as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def restore_attachments(payload):
    """Committed attachment fields -> ``MessageEvent`` media kwargs (``{}`` for text-only rows)."""
    data = payload.get('attachments_v1')
    if not data:
        return {}
    types = list(data['media_types'])
    restored = {'media_urls': restore_native_media(data['media']), 'media_types': types}
    if any(t.startswith('audio/') for t in types):
        # An attached audio FILE (never a voice note: those keep STT); the inbound
        # classifier reads AUDIO as a file attachment, per-item MIME still sorts images/videos.
        from gateway.platforms.base import MessageType
        restored['message_type'] = MessageType.AUDIO
    return restored


def _open_regular(path):
    if not path.is_absolute() or _fs(path).is_symlink():
        raise ValueError('native media must be a local regular file')
    fd = os.open(_fs(path), os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | getattr(os, 'O_NOFOLLOW', 0))
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError('native media must be a regular file')
    return os.fdopen(fd, 'rb')


# Stable order: one common word per byte. A collision extends the name, never replaces a file.
_FILE_WORDS = """
air art ash back ball band bank bar base bat bay beach bean bear bell bike bird black blue board boat book
boot box cake camp car card cat chain change check chip city class clear cloud club coal coat code cold color
cook cool corn cup dark day deep desk dog door drive drop duck dust earth east edge egg end eye face fall fan
farm fast field fine fire fish flag flat floor flower fly food forest fox free frog front game garden gate
gift gold gray green ground group hand harbor head heart heat high hill home hope house ice iron jump key
kind king kite lake lamp land leaf light lime line link lion long look love low mail map mark market match
metal middle mind mint moon name new nice night note number ocean oil old open orange page pair paper park
part path pear pen photo picture piece pine pinecone pink place plane play point pond pool port post power
price print radio rain red rest rich ride right ring river road rock roll roof room root rope rose round run
safe salt scale school sea seat shell shop short side sign silver sky small snow soft solid song space speed
square stage star start state step stone store storm story sun sunbeam sunset table tea team time tool top
touch town track tree trip type view wall watch water wave way week west wheel white wide wind window wing
wise wood word work world yard year yellow zero zone
""".split()


def _short_names(path):
    # Include the basename: the same bytes retained under different names have independent owners.
    identity = hashlib.sha256(path.parent.name.encode('ascii') + os.fsencode(path.name)).digest()
    suffix = path.suffix if re.fullmatch(r'\.[a-zA-Z0-9]{1,16}', path.suffix) else ''
    words = [_FILE_WORDS[b] for b in identity[:8]]
    for count in range(3, len(words) + 1):
        yield '-'.join(words[:count]) + suffix, identity


def _reserved(slot, identity):
    # Never recycle a short name for different bytes: old tool calls can outlive the attachment.
    # The small reservation contains no user filename or file contents.
    try:
        with slot.open('xb') as target:
            target.write(identity)
            target.flush()
            os.fsync(target.fileno())
    except FileExistsError:
        if slot.is_symlink() or not slot.is_file():
            return False
        with _open_regular(slot) as source:
            if source.read(len(identity) + 1) != identity:
                return False
            if os.name != 'nt':  # a concurrent publisher may not have synced the reservation yet
                os.fsync(source.fileno())
    fsync_directory(slot.parent)
    fsync_directory(slot.parent.parent)
    return True


def _short_path(path, *, publish=False):
    """Find a real second name for this retained file. Only a validated capture may create one.

    Mounted caches and strict delivery already understand the document root. Keep the original
    path in admission, history and replay; never open a file or create a link from prompt text.
    """
    from agent.file_safety import is_project_env_basename
    if is_project_env_basename(path.name) or not _SHA256_NAME.fullmatch(path.parent.name):
        return None
    root = path.parent.parent
    files = root.parent / 'files'
    if files.resolve() != files or path.resolve() != path:
        return None
    if publish and not hasattr(os, 'link'):
        return None
    if publish and _fs(path).stat().st_nlink > 1 and (existing := _short_path(path)):
        return existing  # a shorter, formerly occupied name may have become free
    if publish:
        from hermes_constants import get_hermes_home
        store = native_inputs_store()
        slots = get_hermes_home() / 'cache' / 'attachment-names'
        if root != store.resolve() or slots.resolve() != get_hermes_home().resolve() / 'cache' / 'attachment-names':
            return None
        make_user_dir(store.parent / 'files', mode=0o700, exist_ok=True)
        make_user_dir(slots, mode=0o700, parents=True, exist_ok=True)
    source_id = _file_identity(path)
    for name, identity in _short_names(path):
        alias = files / name
        if publish and _reserved(slots / name, identity):
            try:
                os.link(_fs(path), _fs(alias), follow_symlinks=False)
            except FileExistsError:
                pass
        try:
            if _file_identity(alias) == source_id:
                return alias
        except (FileNotFoundError, ValueError):
            continue
    return None


def short_media_path(path, *, publish=False):
    """Best effort: a filesystem without hard links keeps the full, working path."""
    try:
        return _short_path(path, publish=publish)
    except (OSError, ValueError, RuntimeError, NotImplementedError):
        return None


def capture_native_media(paths):
    from gateway.platforms.base import get_inbound_media_max_bytes, validate_inbound_media_size
    references = []
    limit = max(0, get_inbound_media_max_bytes())
    # ``gateway.max_inbound_media_bytes`` bounds the whole admission, not each file: with
    # per-file caps alone ten attachments could commit ~1.25 GiB of retained bytes per turn.
    total = 0
    # Only private snapshots belong exclusively to this batch. Published aliases
    # can be reused by another capture before either admission is committed.
    staged = []
    try:
        for value in paths:
            _capture_file(Path(value), limit, total, references, staged)
            total = sum(reference['size'] for reference in references)
        for temporary, reference in zip(staged, references):
            target = Path(reference['path'])
            if target.parent.resolve() != target.parent:
                raise AuthorityRefusal('invalid_params')
            make_user_dir(native_inputs_store() / target.parent.name, mode=0o700, exist_ok=True)
            with _lease_lock:
                scope = _lease_scope.get()
                if scope is not None:
                    scope.append(str(target))
                    _leases[str(target)] += 1
                _touch(str(target))
                if _fs(target).exists() or _fs(target).is_symlink():
                    restore_native_media([reference])
                    os.utime(_fs(target))  # a fresh capture restarts the retention age (sweep_settled_media)
                else:
                    os.replace(_fs(temporary), _fs(target))
                short_media_path(target, publish=True)
            fsync_directory(target.parent)
        # The store and its parents hold every file's directory: one sync covers the batch.
        for root in dict.fromkeys(Path(reference['path']).parent.parent for reference in references):
            for directory in (root, root.parent, root.parent.parent, root.parent.parent.parent):
                fsync_directory(directory)
    finally:
        for temporary in staged:
            _fs(temporary).unlink(missing_ok=True)
    return references


def retain_files(files):
    """``[(path, mime)]`` of any kind -> ``[{"path", "mime"}]`` of retained copies, for a consumer that is not
    an admission (a ``/loop``, whose stored state then holds them). Already retained paths stay as they are.
    The caller stores them within ``MEDIA_CACHE_MAX_AGE_HOURS``."""
    root = native_inputs_root()
    fresh = [path for path, _mime in files if Path(path).parent.parent != root]
    with capture_lease():
        copies = iter([reference['path'] for reference in capture_native_media(fresh)] if fresh else ())
        kept = [{'path': str(path) if Path(path).parent.parent == root else next(copies), 'mime': str(mime or '')}
                for path, mime in files]
        hold_unadmitted_media(item['path'] for item in kept)
    return kept


def _capture_file(path, limit, total, references, staged):
    from gateway.platforms.base import validate_inbound_media_size
    try:
        source = _open_regular(path)
    except (OSError, ValueError) as exc:
        raise AuthorityRefusal('invalid_params') from exc
    with source:
        root = _media_root()
        if root.resolve() != root:
            raise AuthorityRefusal('invalid_params')
        make_user_dir(native_inputs_store(), mode=0o700, parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.capture-', dir=root)
        temporary = Path(name)
        staged.append(temporary)
        with os.fdopen(fd, 'wb') as output:
            digest, size = hashlib.sha256(), 0
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                try:
                    validate_inbound_media_size(total + size, max_bytes=limit)
                except ValueError as exc:
                    raise AuthorityRefusal('invalid_params') from exc
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        target = root / digest.hexdigest() / path.name
        if target.parent.resolve() != target.parent:
            raise AuthorityRefusal('invalid_params')
        reference = {'path': str(target), 'sha256': digest.hexdigest(), 'size': size}
        with _lease_lock:
            _drop_misplaced_encode(target.parent)
        if _fs(target).exists() or _fs(target).is_symlink():
            restore_native_media([reference])
        references.append(reference)


def validate_media_batch_size(sizes):
    """Preflight validated manifest sizes before materializing any batch member."""
    from gateway.platforms.base import get_inbound_media_max_bytes, validate_inbound_media_size
    try:
        validate_inbound_media_size(sum(sizes), max_bytes=max(0, get_inbound_media_max_bytes()))
    except ValueError as exc:
        raise AuthorityRefusal('invalid_params') from exc


# A hosted room's non-image document is retained under ``native-inputs/<sha256>/<name>`` like any
# other input, but rides in the committed prompt as a path line (``session_hosted_attachments``),
# not as a structured reference. Same literal the hosted payload builders append.
HOSTED_DOCUMENT_LINE = '\n[Shared attachment] file: '
_HOSTED_DOCUMENT_RE = re.compile(re.escape(HOSTED_DOCUMENT_LINE) + r'([^\n]+)\n')


def hosted_document_references(request_id, payload):
    """Retained document references a hosted admission's prompt names (``[]`` for other rows).

    Only content-addressed names under this profile's retained root count, and never an API
    image name: those are held by ``api_turn_v1`` in every status, so a member's prompt text
    can name one without gaining deletion authority over it."""
    if not str(request_id).startswith('hosted:') or not isinstance(payload.get('text'), str):
        return []
    root = _media_root()
    references = []
    for value in _HOSTED_DOCUMENT_RE.findall(payload['text']):
        path = Path(value)
        if (path.is_absolute() and path.parent.parent == root and _SHA256_NAME.fullmatch(path.parent.name)
                and not _API_IMAGE_NAME.fullmatch(path.name)):
            references.append({'path': value, 'sha256': path.parent.name})
    return references


def admission_media_references(payload):
    """Native references eligible as deletion candidates after terminal settlement."""
    return list(payload.get('attachments_v1', {}).get('media', ())) + list(
        payload.get('native_text_v1', {}).get('media', ()))


def _file_identity(path):
    saved = _fs(path).stat(follow_symlinks=False)
    if not stat.S_ISREG(saved.st_mode) or not saved.st_ino:
        raise ValueError('uncertain native file identity')
    return saved.st_dev, saved.st_ino


def _held_file_identities(paths, root):
    identities = set()
    try:
        for value in paths:
            path = Path(value)
            if path.parent.parent != root or path.parent.resolve() != path.parent:
                return None
            identities.add(_file_identity(path))
    except (OSError, ValueError):
        return None
    return identities


def release_admission_media(store, admission_id):
    """Delete eligible terminal native bytes unless another retained input holds them.

    Terminal rows are exact-retry evidence by digest only; their bytes are not
    replayed. Rows that are not terminal (queued, started, unknown) may still
    execute, so any path they reference stays on disk; API image references stay
    on disk in every status because they remain history context after settlement,
    and are holders only (see ``collect_unheld_api_images``). Different regular
    files can collect independently; physical aliases and uncertain stat results
    retain conservatively. A shared hardlink can consequently retain an extra old alias.
    *store* is a storage interface handle.
    """
    row = store.admissions.get(admission_id=admission_id)
    if row is None or row.status != 'terminal':
        return 0
    api_turn = row.payload.get('api_turn_v1', {})
    if api_turn and (api_turn.get('media') or isinstance(api_turn.get('history'), list) or carries_audio(row.payload)):
        # Settled: inline base64 of committed images/audio and the client history are redundant row weight.
        from gateway.session_api_media import compact_settled_api_payloads
        compact_settled_api_payloads(store, admission_id)
    # Native and hosted inputs are named in the prompt the transcript keeps ("It is saved at: <path>"),
    # so they are history context like an API image: they go once no live row and no transcript row
    # names them, never while a follow-up turn can still be told to read them. Session deletion
    # collects them through ``retire_media``; ``sweep_settled_media`` bounds the rest at main's 24 h.
    released = release_unheld_media(store, admission_media_references(row.payload))
    released += release_unheld_media(store, hosted_document_references(row.request_id, row.payload))
    return released + sweep_settled_media(store)


_SWEEP_INTERVAL_S = 3600
_last_sweep = {}


def sweep_settled_media(store, *, now=None):
    """At most hourly per store: collect settled native/attachment inputs older than
    ``MEDIA_CACHE_MAX_AGE_HOURS`` whatever the transcript says, as main's age-based document cache
    cleanup did for the staging copy the note used to name. A live admission or an in-flight capture
    still holds its bytes; API images and hosted documents keep their own owners."""
    import time
    from agent.provider_media import MEDIA_CACHE_MAX_AGE_HOURS
    now = time.time() if now is None else now
    key = store.scope.hermes_home_key
    if now - _last_sweep.get(key, 0) < _SWEEP_INTERVAL_S:
        return 0
    _last_sweep[key] = now
    cutoff = now - MEDIA_CACHE_MAX_AGE_HOURS * 3600
    stale = _aged_tool_images(store, cutoff)
    for media in store.admissions.settled_media():
        for reference in media:
            try:
                if _fs(reference['path']).stat(follow_symlinks=False).st_mtime < cutoff:
                    stale[reference['path']] = reference
            except OSError:
                continue
    released = release_unheld_media(store, list(stale.values()), retain_history=False) if stale else 0
    return released + _sweep_unadmitted_media(store, cutoff, settled=stale)


def _aged_tool_images(store, cutoff):
    """Images a tool showed the model (``agent.image_replay.retain_tool_image``) have no admission
    to hold them, and their own tool row always names them: the media-cache age bounds them like
    settled chat media. Enumerated only when *store* is the active profile's, as
    ``collect_unheld_api_images`` does."""
    from hermes_constants import get_hermes_home
    if store.scope.profile_dir != get_hermes_home().resolve():
        return {}
    aged = {}
    for path in _media_root().glob('*/tool_*'):
        with suppress(OSError):
            if _TOOL_IMAGE_NAME.fullmatch(path.name) and _fs(path).stat(follow_symlinks=False).st_mtime < cutoff:
                aged[str(path)] = {'path': str(path), 'sha256': path.parent.name}
    return aged


def _sweep_unadmitted_media(store, cutoff, *, settled):
    """Aged retained files no settled admission lists (an unadmitted ``/steer``/side/command capture,
    or a capture whose admission never committed): released only when no live admission, transcript
    row, lease or hold names them, so hosted documents and anything a transcript still tells an agent
    to open stay. API images keep their own collector. Enumerates the ACTIVE home's media root, so a
    store of another profile collects nothing (``collect_unheld_api_images``). An encode finished after
    its video was released goes too: nothing else would find it."""
    from hermes_constants import get_hermes_home
    if store.scope.profile_dir != get_hermes_home().resolve():
        return 0
    root = native_inputs_store()
    orphans = []
    try:
        # Compare before enumeration: resolving first would silently adopt another profile's tree.
        if root.resolve() != root:
            return 0
        for path in (root.glob('*/*') if root.is_dir() else ()):
            if (str(path) in settled or not _SHA256_NAME.fullmatch(path.parent.name)
                    or _API_IMAGE_NAME.fullmatch(path.name)):
                continue
            try:
                if _fs(path).stat(follow_symlinks=False).st_mtime < cutoff:
                    orphans.append({'path': str(path), 'sha256': path.parent.name})
            except OSError:
                continue
        for encode in root.glob('*' + _KEPT_ENCODE_SUFFIX):
            with suppress(OSError), _lease_lock:
                if not encode.with_name(encode.name.removesuffix(_KEPT_ENCODE_SUFFIX)).exists():
                    encode.unlink()
    except OSError:
        return 0
    return release_unheld_media(store, orphans) if orphans else 0


def collect_unheld_api_images(store):
    """Collect retained API images no admission holds any more: deleting a chat retires its
    admissions and erases their references, so those bytes have no owner left. Only the exact
    name ``commit_api_images`` gives (``api_<sha256[:32]><ext>`` under its own digest) is a
    candidate; retained hosted documents are held by prompt text, never by a media reference.

    Candidates are enumerated from the ACTIVE home's media root while ownership is decided by
    *store*, a storage interface handle: a sweep whose store belongs to another profile would see
    every image here as unowned, so it collects nothing."""
    from hermes_constants import get_hermes_home
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import store_location
    if store.scope.profile_dir != get_hermes_home().resolve():
        logger.warning(
            'Skipped retained API image collection: %s is not the active profile store', store_location(store.scope))
        return 0
    root = _media_root()
    try:
        return release_unheld_media(store, [
            {'path': str(path), 'sha256': path.parent.name} for path in (root.glob('*/api_*') if root.is_dir() else ())
            if _API_IMAGE_NAME.fullmatch(path.name) and path.name[4:36] == path.parent.name[:32]])
    except (sqlite3.DatabaseError, *STORE_FAILURES):
        # Callers run after a committed delete or during startup recovery: neither may fail on it.
        # ``DatabaseError`` also covers a corrupt store, not only ``OperationalError`` (locked, limits).
        logger.exception('API image collection failed; files stay for the next sweep')
        return 0


def _collectable(references, root):
    return [reference for reference in references if Path(reference['path']).parent.parent == root
            and Path(reference['path']).parent.name == reference['sha256'] and _fs(reference['path']).exists()]


_KEPT_ENCODE_SUFFIX = '.sent.mp4'


def _encode_beside(folder):
    return folder.with_name(folder.name + _KEPT_ENCODE_SUFFIX)


def _drop_misplaced_encode(folder):
    """v1.1.1 kept the encode inside the digest folder, under a name an attachment can have. Bytes that are not
    the folder's are that encode. The caller holds ``_lease_lock``, so no capture publishes in between."""
    encode = folder / _KEPT_ENCODE_SUFFIX
    with suppress(OSError, ValueError):
        if encode.is_file() and _sha256(encode) != folder.name:
            encode.unlink()


def kept_encode_path(path):
    """Where the re-encoded copy sent for a retained video is kept: beside the digest folder, because inside it
    any name can be an attachment's. Every retained name of these bytes shares it, and ``_unlink_unheld`` removes
    it with the last one. *path* may be the short name; ``None`` for a file this store does not hold."""
    folder = native_inputs_root() / _sha256(path.resolve())
    return _encode_beside(folder) if folder.is_dir() else None


def _unlink_unheld(references, held, identities, touched):
    """Unlink each reference outside *held* that no capture lease, *touched* path or held file
    identity keeps; the count."""
    released = 0
    for reference in references:
        path = Path(reference['path'])
        if reference['path'] in held:
            continue
        try:
            with _lease_lock:
                if (reference['path'] in _leases or reference['path'] in touched
                        or _held_unadmitted(reference['path'])
                        or path.parent.resolve() != path.parent
                        or _file_identity(path) in identities):
                    continue
                if alias := short_media_path(path):
                    alias.unlink(missing_ok=True)
                _fs(path).unlink()
                released += 1
                _drop_misplaced_encode(path.parent)
                path.parent.rmdir()
                _encode_beside(path.parent).unlink(missing_ok=True)
        except (OSError, ValueError):
            continue
    return released


def release_unheld_media(store, references, *, retain_history=True):
    """Delete unowned references, preserving accepted admission and retained transcript owners.

    The history owner check is one read-snapshot pass over messages, outside the write lock; under
    the lock only rows inserted after that snapshot (an indexed id range) are re-checked. A new
    transcript mention of a retained image comes from an admission holding it (re-checked under the
    lock) or from a copied row (branch/compress insert, caught by the range). *store* is a storage
    interface handle: the held set is computed under its writer and the unlinks follow its commit,
    skipping every path a capture published, reused or ended a lease on since the release began: an
    admission that committed after the held set was read held such a lease until its commit."""
    root = _media_root()
    references = _collectable(references or (), root)
    if not references:
        return 0
    touched = set()
    with _lease_lock:
        _releases[id(touched)] = touched
    try:
        last_id = 0
        if retain_history:
            last_id, seen = store.admissions.history_mentions(references)
            references = [reference for reference in references if reference['path'] not in seen]
            if not references:
                return 0
        found = store.admissions.unheld_media(references, after_id=last_id, retain_history=retain_history,
                                              media_root=str(root))
        identities = _held_file_identities(found.held, root)
        return 0 if identities is None else _unlink_unheld(found.candidates, found.held, identities, touched)
    finally:
        with _lease_lock:
            del _releases[id(touched)]


def _streamed_digest(source, limit):
    """SHA-256 and byte count of *source*, reading at most *limit* bytes.

    The byte count describes the bytes that were hashed, never what a stat reports about the
    inode: a FUSE attr cache can serve a stale ``st_size`` (gocryptfs reports its backing
    ciphertext file's size for about a second after a hardlink publish) while ``read()``
    returns the real bytes. ``limit`` bounds a file grown after commit instead of hashing it
    to EOF."""
    digest, read_bytes = hashlib.sha256(), 0
    while read_bytes < limit and (chunk := source.read(min(1024 * 1024, limit - read_bytes))):
        read_bytes += len(chunk)
        digest.update(chunk)
    return digest.hexdigest(), read_bytes


def restore_native_media(references):
    if not references:
        return []
    root = _media_root()
    paths = []
    try:
        for reference in references:
            if set(reference) != {'path', 'sha256', 'size'}:
                raise ValueError('invalid media reference')
            path = Path(reference['path'])
            if (path.parent.parent != root or path.resolve() != path
                    or path.parent.name != reference['sha256']):
                raise ValueError('foreign media reference')
            with _open_regular(path) as source:
                # Only the bytes actually read are evidence. A stat size would refuse honest
                # turns on FUSE (above) and never proved anything the digest does not: the read
                # stops one byte past the committed size, so a file grown after commit is
                # caught as a length mismatch rather than hashed to EOF.
                digest, read_bytes = _streamed_digest(source, reference['size'] + 1)
            if read_bytes != reference['size']:
                raise ValueError('changed media size')
            if digest != reference['sha256']:
                raise ValueError('changed media bytes')
            paths.append(str(path))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise AuthorityRefusal('storage_unavailable') from exc
    return paths
