"""Request-bound provider routing around unchanged stock Skills handlers."""
import asyncio
import json
import re
import threading
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from agent.runtime_scope import bind_profile_scope
from hermes_cli.skill_catalog.registry import snapshot
from hermes_cli.skill_catalog.service import Service, call, pages
from hermes_cli.skill_catalog.validation import CatalogError
from hermes_cli.web_routers._common import destructive_profile


_load_lock = threading.Lock()


class CatalogRoute(APIRoute):
    def get_route_handler(self):
        stock = super().get_route_handler()
        async def handle(request):
            try:
                return await delegate(request, stock)
            except CatalogError as exc:
                return JSONResponse(exc.payload, status_code=exc.status)
        return handle


def _lookup(profile):
    from hermes_cli.web_server_profiles import _config_profile_scope
    from hermes_cli.plugins import get_plugin_manager
    from hermes_cli.config import load_config_readonly
    from hermes_cli.plugin_capabilities import plugin_capability_granted
    from hermes_cli.plugins_discovery import alias_scope, gate_manifest
    from hermes_cli.skill_catalog.provenance import installed_plugins
    with _config_profile_scope(profile):
        from hermes_constants import get_hermes_home
        home = get_hermes_home()
        config = load_config_readonly()
        manifests = installed_plugins()
        section = config.get('plugins') or {}
        enabled, disabled = section.get('enabled'), section.get('disabled') or []
        aliases = alias_scope(manifests.values(), disabled, enabled)
        if any('skills.catalog' in manifest.capabilities
               and gate_manifest(manifest, set(disabled), set(enabled) if enabled is not None else None,
                                 aliases=aliases.of(key)).action in ('load', 'load_now')
               and plugin_capability_granted(key, 'skills.catalog', config=config)
               for key, manifest in manifests.items()):
            with _load_lock:
                manager = get_plugin_manager()
                manager.discover_and_load(force=manager.tree_changed())
        return Service(home)


def _invoke(service, function, *args):
    with bind_profile_scope(Path(service.home)):
        return function(*args)


async def _run(service, function, *args):
    return await run_in_threadpool(_invoke, service, function, *args)


def _fields(body, required, optional=()):
    if type(body) is not dict or not set(required) <= body.keys() or body.keys() - set(required) - set(optional):
        raise CatalogError('invalid_request', 'Invalid catalog request fields.')


def _installed_map(service):
    result = {}
    for entry in service.entries():
        try:
            for row in pages(entry, 'installed', dict(limit=100)):
                result[row['identifier']] = dict(name=row['name'], trust_level='community', scan_verdict='unknown')
        except CatalogError:
            continue
    return result


def _updates(service):
    rows, errors = [], []
    for entry in service.entries():
        try:
            rows.extend(r for r in pages(entry, 'check', dict(ids=[])) if r['state'] == 'update_available')
        except CatalogError as exc:
            errors.append(dict(source=entry.source_id, code=exc.code, message=exc.message))
    return rows, errors


def _search(service, params):
    source = params.get('source', 'all')
    try:
        limit = int(params.get('limit', '20'))
    except ValueError:
        raise CatalogError('invalid_request', 'Invalid search limit.') from None
    entries = service.entries()
    if source.startswith('plugin.'):
        entry, _ = service.resolve(source + ':lookup')
        entries = (entry,)
    results, counts, errors, timed_out, cursor = [], {}, [], [], None
    for entry in entries:
        try:
            state = call(entry, 'availability', {})['state']
            if state != 'ready':
                if source == 'all':
                    continue
                if state == 'hidden':
                    raise CatalogError('not_found', 'Catalog source is not available.')
                if state == 'sign_in_required':
                    raise CatalogError('sign_in_required', 'Sign in to search this catalog.')
                raise CatalogError('provider_unavailable', 'Catalog source is unavailable.')
            page = call(entry, 'search', dict(query=params.get('q', ''), limit=limit,
                        cursor=params.get('cursor') if source != 'all' else None))
            results.extend(page['items'])
            counts[entry.source_id] = len(page['items'])
            if source != 'all':
                cursor = page['next_cursor']
        except CatalogError as exc:
            errors.append(dict(source=entry.source_id, code=exc.code, message=exc.message))
            if exc.code == 'timeout':
                timed_out.append(entry.source_id)
    return dict(results=results, source_counts=counts, timed_out=timed_out,
                provider_errors=errors, next_cursor=cursor, installed=_installed_map(service))


def _search_source(source):
    return source == 'all' or source.startswith('plugin.')


def _provider_reference(value):
    # Dotted names and repo paths are stock. Reserve the item separator or a
    # source digest even on malformed references. Trim only for classification:
    # stock require() strips whitespace, reviewed identities must stay exact.
    if type(value) is not str:
        return False
    text = value.lstrip()
    return text.startswith('plugin.') and (':' in text or re.match(r'plugin\.[0-9a-fA-F]{64}', text) is not None)


async def delegate(request, stock):
    if not request.url.path.startswith('/api/skills/hub/'):
        return await stock(request)
    route = request.url.path.rsplit('/', 1)[-1]
    query = request.query_params
    # Stock bodies retain stock parsing. Only provider-prefixed or extension actions
    # are validated here; no cross-profile scan or detached discovery.
    raw = await request.body() if request.method == 'POST' else b''
    try:
        body = json.loads(raw) if raw else dict(query)
    except (ValueError, UnicodeError):
        return await stock(request)
    identifier = body.get('identifier') if type(body) is dict else None
    if route == 'uninstall' and type(body) is dict and _provider_reference(body.get('name')):
        identifier = body['identifier'] = body['name']
    provider = _provider_reference(identifier)
    extension = route in ('review', 'confirm')
    selected = body.get('profile') if type(body) is dict else None
    if provider or extension:
        _admit(raw, selected, query)
        if provider and isinstance(identifier, str) and identifier != identifier.strip():
            raise CatalogError('invalid_identifier', 'Invalid catalog identifier.')
    elif selected is not None and type(selected) is not str:
        return await stock(request)  # let the request model report the invalid profile
    service = await asyncio.to_thread(_lookup, selected or query.get('profile'))
    if provider or extension:
        return await _action(request, stock, service, body, identifier, route, selected)
    if query.get('source', '').startswith('plugin.'):
        await _run(service, service.resolve, query['source'] + ':lookup')
    if not await _run(service, service.entries):
        return await stock(request)
    if route == 'search' and _search_source(query.get('source', 'all')):
        if query.get('source', '').startswith('plugin.'):
            return JSONResponse(await _run(service, _search, service, query))
        public, extra = await asyncio.gather(stock(request), _run(service, _search, service, query))
        if public.status_code != 200:
            return public
        data = json.loads(public.body)
        data['installed'].update(extra['installed'])
        data['results'].extend(extra['results'])
        data['source_counts'].update(extra['source_counts'])
        data['timed_out'].extend(extra['timed_out'])
        if extra['provider_errors']:
            data['provider_errors'] = extra['provider_errors']
        return JSONResponse(data)
    response = await stock(request)
    if response.status_code != 200 or route not in ('official', 'sources', 'updates', 'update'):
        return response
    data = json.loads(response.body)
    if route in ('official', 'sources'):
        sources = await _run(service, service.sources)
        if route == 'official':
            if sources:
                data['provider_sources'] = sources
        else:
            data['sources'].extend(sources)
            data['installed'].update(await _run(service, _installed_map, service))
    else:
        updates, errors = await _run(service, _updates, service)
        if route == 'updates':
            data['updates'].extend(updates)
        else:
            data['provider_review_candidates'] = updates
        if errors:
            data['provider_errors'] = errors
    headers = {k: v for k, v in response.headers.items() if k.lower() != 'content-length'}
    return JSONResponse(data, status_code=response.status_code, headers=headers)


async def missing_extension(request: Request):
    if request.method == 'POST':
        raise HTTPException(status_code=405, detail='Method Not Allowed', headers={'Allow': 'GET'})
    return JSONResponse({'detail': f'No such API endpoint: {request.url.path}'}, status_code=404)


async def _action(request, stock, service, body, identifier, route, selected):
    if not await _run(service, service.entries):
        if route in ('review', 'confirm') and not (type(identifier) is str and identifier.startswith('plugin.')):
            return await stock(request)
        await _run(service, service.resolve, identifier)
    if request.method == 'POST':
        destructive_profile(selected or request.query_params.get('profile'), 'Skill catalog action')
    if route == 'preview':
        _fields(body, ('identifier',), ('profile', 'version'))
        return JSONResponse(await _run(service, service.read, 'inspect', identifier, dict(version=body.get('version'))))
    if route == 'review':
        _fields(body, ('identifier', 'action'), ('profile', 'version'))
        return JSONResponse(await _run(service, service.review, identifier, body['action'], body.get('version')))
    if route in ('confirm', 'install', 'update', 'uninstall'):
        action = body.get('action') if route == 'confirm' else route
        _fields(body, ('identifier',), ('profile', 'action', 'review_token', 'acknowledgements', 'name'))
        await _run(service, service.resolve, identifier)
        if 'review_token' not in body:
            raise CatalogError('review_required', 'Review this action before confirming.')
        return JSONResponse(await _run(service, service.confirm, identifier, action,
                                       body['review_token'], body.get('acknowledgements', [])))
    raise CatalogError('unsupported', 'Catalog action is unsupported.')


def _admit(raw, selected, query):
        if len(raw) > 256 * 1024:
            raise CatalogError('request_too_large', 'Catalog request exceeds 256 KiB.')
        if (selected is not None and type(selected) is not str) or (
                selected is not None and query.get('profile') not in (None, selected)):
            raise CatalogError('invalid_request', 'Conflicting catalog profiles.')
        if len(query.getlist('profile')) > 1:
            raise CatalogError('invalid_request', 'Ambiguous catalog profiles.')
