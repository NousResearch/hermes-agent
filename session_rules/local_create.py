"""The create-retry rules the store applies when a local session's creation is retried: the request as the client sent it, the frozen-request comparison and the client-environment match under the rules frozen with the session.

Standard library only.
"""

from __future__ import annotations

import hashlib
import json


# "PASS" is intentionally absent: it false-positives on BYPASS_CACHE /
# COMPASS_DIR / PASSENGER_HOST while PASSWORD/PASSWD already cover credentials.
_SECRET_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "PASSWD", "AUTH", "DSN",
                      "WEBHOOK", "CREDS", "BEARER", "APIKEY", "COOKIE")


def is_secret_env_name(name: str) -> bool:
    """The credential-name policy, shared with a local session's client environment (``agent.session_client_env``)."""
    return any(s in name.upper() for s in _SECRET_SUBSTRINGS)


_MAX_NAMES = 256
_MAX_BYTES = 256 * 1024


def _travels(name: str, secret=None) -> bool:
    """A toolchain name may travel unless it is a credential by execute_code's secret policy (even when
    listed: ``NODE_AUTH_TOKEN`` matches ``NODE_``; secrets reach tools through ``terminal.env_passthrough``)
    or a Hermes control name (a delegated child's markers, Kanban pins). ``secret``: a session's frozen
    copy of that policy's substrings."""
    hidden = is_secret_env_name(name) if secret is None else any(s in name.upper() for s in secret)
    return not hidden and not name.startswith('HERMES_')


def _kept(name: str, rules: dict) -> bool:
    if name in rules['behaviour']:
        return True
    if name.startswith('HERMES_'):
        return False
    if name in rules.get('passthrough', ()):
        return True
    return _travels(name, rules['secret']) and (
        name in rules['names'] or name.startswith(tuple(rules['prefixes'])))


def _secret_env_fingerprint(env: dict[str, str]) -> str:
    canonical = json.dumps(env, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()[:16]


def normalise_client_env(value, rules) -> dict[str, str]:
    """The validated map filtered by ``rules`` (``None``: unfiltered, for a map frozen before rules were).
    Raises ``ValueError`` for anything but a bounded flat string-to-string map."""
    if (not isinstance(value, dict) or len(value) > _MAX_NAMES
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items())
            or sum(len(k) + len(v) for k, v in value.items()) > _MAX_BYTES):
        raise ValueError('client_env must be a map of variable names to string values')
    return {name: value[name] for name in sorted(value) if rules is None or _kept(name, rules)}


def retry_matches(committed: dict, request: dict) -> bool:
    """Whether a retried ``session.create`` (``request``: its params) carries the client environment the
    committed session (``committed``: its stored policy) froze. The complete retried map, normalised by
    the rules frozen with the session, must equal the stored one: an added name those rules keep, a
    missing stored name or a changed value is a different request; one they drop never counts. Staging
    and the transactional commit both judge by this. A session committed without a map (Desktop, one
    from before the field) still matches only a retry that sends none."""
    stored = committed.get('client_env_json')
    if stored is None or 'client_env' not in request:
        return stored is None and 'client_env' not in request
    rules = committed.get('client_env_rules_json')
    try:
        parsed_rules = None if rules is None else json.loads(rules)
        sent_all = normalise_client_env(request['client_env'], parsed_rules)
    except ValueError:
        return False
    explicit = set(parsed_rules.get('passthrough', ())) if isinstance(parsed_rules, dict) else set()
    sent_public = {name: value for name, value in sent_all.items() if name not in explicit}
    if sent_public != json.loads(stored):
        return False
    if committed.get('client_env_secret_ref'):
        sent_secret = {name: value for name, value in sent_all.items() if name in explicit}
        ref = str(committed['client_env_secret_ref'])
        expected = ref.rsplit('#', 1)[-1] if '#' in ref else ''
        if _secret_env_fingerprint(sent_secret) != expected:
            return False
    return True


def client_request(request_json, derived=None):
    """A frozen create request as the client sent it: an owner-resolved ``-m`` route (``model_requested``)
    compares by the name the client typed, not by the model and the *derived* fields (a receipt from
    before ``route_derived``: the endpoint) its ``${VAR}`` refs expanded to at the time. ``desktop_local``
    (``gateway.session_policy.LOCAL_DESKTOP_CHAT``), which an earlier owner stamped into the request, was
    never sent."""
    request = json.loads(request_json)
    request.pop('desktop_local', None)
    if derived is None:
        request.pop('route_derived', None)
    if 'model_requested' in request:
        request.pop('model', None)
        for key in ('base_url',) if derived is None else derived:
            request.pop(key, None)
    return request


def _changed_request_fields(saved_json: str, retry_json: str) -> list[str]:
    """The keys whose values differ between the frozen request and the retry, as
    ``same_create_request`` compares them; empty when it matches. Names only: a value may be
    a credential, and the refusal that carries them is logged and framed to the client."""
    saved_raw, retry_raw = json.loads(saved_json), json.loads(retry_json)
    derived = saved_raw.get('route_derived')
    saved = client_request(saved_json, derived)
    retry = client_request(retry_json, derived)
    if saved == retry:
        return []
    fallback = dict(retry_raw)
    if fallback.get('model_requested') == fallback.get('model'):
        fallback.pop('model_requested', None)
        fallback.pop('route_derived', None)
    if saved_raw == fallback:
        return []
    # ``route_derived`` is the owner's provenance (the fields the route filled), not a field the
    # client sent: naming it would send it chasing a value a retry cannot set. An explicit ``null``
    # differs from an omitted key (the policy keeps both), so absence is its own value.
    missing = object()
    keys = {key for key in set(saved) | set(retry)
            if key != 'route_derived' and saved.get(key, missing) != retry.get(key, missing)}
    # A route field the owner derived on one side and the client sent on the other (an alias's
    # ``provider`` sent explicitly) differs only in that provenance: name the field itself.
    sent_derived = _sent_vs_derived(saved_json, retry_json) | _sent_vs_derived(retry_json, saved_json)
    if 'base_url' in sent_derived and _same_typed_model(saved_raw, retry_raw):
        # An explicit base_url skips alias resolution and its model_requested stamp: the model
        # name the client typed is unchanged, only the endpoint's provenance moved.
        keys.difference_update(('model', 'model_requested'))
    # Owner-derived route values never pass for fields the client changed; only the ones whose
    # client-vs-owner provenance differs are named.
    keys.difference_update(_derived_names(saved_raw) | _derived_names(retry_raw))
    return sorted(keys | sent_derived) or ['request']


def _same_typed_model(a: dict, b: dict) -> bool:
    """Whether one request's resolved alias was typed as the other's literal ``model``."""
    return any(x.get('model_requested') is not None and x['model_requested'] == y.get('model')
               for x, y in ((a, b), (b, a)))


def _derived_names(request: dict) -> set[str]:
    """The recognised route fields a frozen request's ``route_derived`` says the owner filled."""
    derived = request.get('route_derived')
    return {name for name in derived if name in ('provider', 'base_url')} if isinstance(derived, list) else set()


def _sent_vs_derived(derived_json: str, sent_json: str) -> set[str]:
    """Route fields the owner derived in one request that the client sent itself in the other."""
    derived, sent = json.loads(derived_json), json.loads(sent_json)
    return {name for name in _derived_names(derived) - _derived_names(sent) if name in sent}


def same_create_request(saved_json, retry_json):
    """Whether a create retry carries the frozen request it resumes: one check for a retry that finds the
    session committed and one staged before it was. The saved receipt's provenance names the owner's
    fields; one from before a same-name alias got ``model_requested`` compares exactly, as it did."""
    return not _changed_request_fields(saved_json, retry_json)


def refused_retry_detail(saved_policy, retry_json, retry_params):
    """The ``detail`` of a refused exact retry (``same_create_retry`` said no): the frozen request's
    changed keys, plus ``client_env`` when the retried map is not the one the session froze. Names
    only — never a value, which may be a credential."""
    fields = _changed_request_fields(saved_policy['request_json'], retry_json)
    if not retry_matches(saved_policy, retry_params):
        fields.append('client_env')
    return f"a resumed request_id must carry the same frozen request; changed: {', '.join(fields)}"


def same_create_retry(saved_policy, retry_json, client_request):
    """The one exact-retry identity of a create: ``same_create_request`` on what the client sent, and its
    ``client_env`` (``client_request``: the retry's own, never stored) judged by the rules frozen with
    *saved_policy*. Used by a retry that finds the session committed, at commit, and by one overlapping
    the attempt that holds the session's key slot."""
    return same_create_request(saved_policy['request_json'], retry_json) and retry_matches(saved_policy, client_request)
