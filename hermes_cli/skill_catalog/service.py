"""Request-owned catalog dispatch. No workers, projections or mutation authority."""
import hashlib
import threading
import time
import uuid
from pathlib import Path

from agent.runtime_scope import bind_profile_scope
from hermes_cli.skill_catalog.registry import snapshot
from hermes_cli.skill_catalog.validation import CatalogError, _reference, validate_request, validate_result

# Cooperative seconds per call. A plugin that ignores the deadline can hold its request
# thread indefinitely. Limit actual calls across profiles, not cancellable HTTP waiters,
# and leave room in Starlette's pool for other routes. Never queue behind a stuck call.
_calls = threading.BoundedSemaphore(4)
_BUDGETS = dict(availability=10, installed=10, search=15, inspect=20, check=20, review=60, confirm=60)


def call(entry, method, payload, *, deadline=None):
    end = min(deadline or float('inf'), time.monotonic() + _BUDGETS[method])
    request = validate_request(method, payload)
    def authorized():
        return entry in snapshot(scope=entry.scope) and entry.authorized()
    with bind_profile_scope(Path(entry.scope)):
        if not authorized():
            raise CatalogError('consent_required', 'Catalog consent is required.')
        if time.monotonic() >= end:
            raise CatalogError('timeout', 'Catalog request timed out.')
        request['context'] = dict(profile_key=hashlib.sha256(entry.scope.encode()).hexdigest(),
            plugin_key=entry.plugin_key, request_id=uuid.uuid4().hex,
            deadline_ms=int((time.time() + end - time.monotonic()) * 1000))
        if not _calls.acquire(blocking=False):
            raise CatalogError('busy', 'Catalog providers are busy. Try again later.')
        try:
            result = getattr(entry.provider, method)(request)
        except TimeoutError:
            raise CatalogError('outcome_unknown' if method == 'confirm' else 'timeout',
                               'Catalog response timed out.') from None
        except Exception:  # health: allow BLE001 -- plugin errors can contain credentials
            code = 'outcome_unknown' if method == 'confirm' else 'provider_error'
            raise CatalogError(code, 'Catalog operation outcome is unknown.' if method == 'confirm'
                               else 'Catalog provider failed.') from None
        finally:
            _calls.release()
        if time.monotonic() >= end or not authorized():
            if method == 'confirm':
                raise CatalogError('outcome_unknown', 'Catalog operation outcome is unknown. Review again to resume.')
            if not authorized():
                raise CatalogError('consent_required', 'Catalog consent is required.')
            raise CatalogError('timeout', 'Catalog response timed out.')
        try:
            return validate_result(method, result, entry)
        except CatalogError as exc:
            if method == 'confirm' and exc.code == 'invalid_response':
                raise CatalogError('outcome_unknown', 'Catalog operation response is invalid. Review again to resume.') from None
            raise


def pages(entry, method, payload=None):
    cursor, seen, rows = None, set(), []
    end = time.monotonic() + _BUDGETS[method]
    for _ in range(100):
        page = call(entry, method, dict(payload or {}, cursor=cursor), deadline=end)
        rows.extend(page['items'])
        cursor = page['next_cursor']
        if cursor is None:
            return rows
        if cursor in seen:
            break
        seen.add(cursor)
    raise CatalogError('invalid_response', 'Catalog pagination is incomplete.')


class Service:
    def __init__(self, home):
        self.home = Path(home)

    def entries(self):
        return tuple(entry for entry in snapshot(scope=self.home) if entry.authorized())

    def resolve(self, identifier):
        try:
            _reference(identifier)
        except (ValueError, TypeError):
            raise CatalogError('invalid_identifier', 'Invalid catalog identifier.') from None
        source, item = identifier.split(':')
        entry = next((e for e in self.entries() if e.source_id == source), None)
        if entry is None:
            raise CatalogError('not_found', 'Catalog source is not registered or consented.')
        return entry, item

    def sources(self):
        rows = []
        for entry in self.entries():
            try:
                state = call(entry, 'availability', {})
            except CatalogError as exc:
                state = dict(state='unavailable', message=exc.message)
            if state['state'] != 'hidden':
                rows.append(dict(id=entry.source_id, label=entry.descriptor.label, searchable=True,
                    provider=dict(id=entry.descriptor.name, plugin_id=entry.plugin_key), **state))
        return rows

    def read(self, method, identifier, payload=None):
        entry, item = self.resolve(identifier)
        result = call(entry, method, dict(payload or {}, id=item))
        identity = result.get('identifier', result.get('entry', {}).get('identifier'))
        if identity != identifier:
            raise CatalogError('outcome_unknown' if method == 'confirm' else 'invalid_response',
                               'Catalog response identity changed.')
        return result

    def review(self, identifier, action, version=None):
        result = self.read('review', identifier, dict(action=action, version=version))
        if result['action'] != action:
            raise CatalogError('invalid_response', 'Catalog review action changed.')
        return result

    def confirm(self, identifier, action, review_token, acknowledgements):
        result = self.read('confirm', identifier, dict(action=action, review_token=review_token,
                                                     acknowledgements=acknowledgements))
        if result['action'] != action:
            raise CatalogError('outcome_unknown', 'Catalog operation outcome is unknown.')
        return result
