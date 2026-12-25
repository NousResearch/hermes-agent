"""Local chats on a provider of their profile that take its address and key from the profile's present config
(``gateway.chats_follow_provider_config``).

A local chat keeps the provider settings of its creation, and a key it finds changed refuses its turns. With the
setting on, a chat is marked when it is created, opened or given a model, if its address and key come from the
profile's config. A marked chat keeps its own provider and model; the address, the key, the provider entries and the
fallbacks are read from the config at each turn, and none of their private values is bound to the chat. The mark stays
with the chat, so a gateway that has the setting off reads it the same way. A chat on an address or a key of its own
(a launch flag, an alias) is never marked.
"""
import json
from dataclasses import replace

from persistence.core.errors import AuthorityRefusal

FOLLOWED = 'provider_followed'  # the mark, in the policy's own config
_CHATS_OWN = ('default', 'context_length', 'api_mode', 'selection_profile')  # of a ``model:`` block: its model's part
_KEYS = ('api_key', 'api', 'api_key_from', 'key_env', 'api_key_env')


def _url(block):
    from hermes_cli.route_identity import normalize_route_base_url
    return normalize_route_base_url(block.get('base_url'))


def _entry(block, config):
    from gateway.session_route_identity import _named_entry
    return _named_entry(str(block.get('provider') or ''), config)


def _local_server(block):
    """The name *block* gives Hermes's own model server, else ''. An entry of that name is the same server."""
    name = str(block.get('provider') or '').strip().lower().removeprefix('custom:')
    return name if name in ('llamacpp', 'llama.cpp', 'llama-cpp') else ''


def _identity(block, config):
    from gateway.session_route_identity import profile_route_identity
    return 'llamacpp' if _local_server(block) else profile_route_identity({**config, 'model': block})


def _present_block(block, live, model):
    """A chat's ``model:`` *block* with what *live* (the profile's config) has for its provider now. None when the
    provider is neither the profile's own nor one of its entries."""
    current, mine = live.get('model') or {}, _identity(block, live)
    own = {key: block[key] for key in _CHATS_OWN if key in block}
    if mine == _identity(current, live):
        if model == current.get('default'):
            return current
        return {**{key: value for key, value in current.items() if key not in _CHATS_OWN}, **own}
    name = _local_server(block) or (mine if _entry({'provider': mine}, live) else '')
    return {**own, 'provider': name} if name else None


def followed_block(config, live, model):
    """The ``model:`` block of a marked chat's next turn; *config* is the chat's own. When the profile left its
    provider, a chat on a server without a key stays there. One that had a key gets None and is refused until the user
    picks a model: no other key and no other provider takes over what was said."""
    block = config.get('model') or {}
    present = _present_block(block, live, model)
    if present is None and not _entry(block, config) and all(block.get(key, '') == '' for key in _KEYS):
        return block
    return present


def refusal(field, detail):
    return AuthorityRefusal('launch_credentials_unavailable', field=field, detail=detail)


def follow_provider(policy, live, *, launch_key=None, picked_in=None, marked=False):
    """*policy* marked, when *live* has the setting on (or the chat was *marked*) and its address and key are the
    profile's. *picked_in*: the config a ``/model`` pick was made in, which has to give the block both. Without a pick
    only the launch can have named another address, or a *launch_key*."""
    from gateway.session_policy import SURFACES, present_sections
    from hermes_cli.config import cfg_get
    request = json.loads(policy.request_json)
    if (policy.follows_provider or policy.ignore_user_config or launch_key or policy.credential_ref
            or policy.source not in SURFACES or request.get('follow_profile_config') is False
            or not marked and cfg_get(live, 'gateway', 'chats_follow_provider_config') is not True):
        return policy
    config = json.loads(policy.config_json)
    block, live = config.get('model') or {}, present_sections(live)
    if (_url(block) and _url(block) == _url(request) or picked_in is not None and not _gives(picked_in, block)
            or _present_block(block, live, policy.model) is None):
        return policy
    return replace(policy, config_json=json.dumps({**config, FOLLOWED: True}))


def _gives(config, block):
    """Whether *config* itself has the address and the key pointer of *block*. An alias's own are not there."""
    if _local_server(block):
        return True
    source = _entry(block, config) or config.get('model') or {}
    return ('api_key_from' not in block and _url(block) in ('', _url(source))
            and block.get('key_env') in (None, source.get('key_env')))


def earlier_pick(policy, home):
    """The config the last ``/model`` of an unmarked chat was made in: its own entries, which a pick freezes, and the
    ``model:`` block of the user's config.yaml, since a managed scope can pin another address by now."""
    from gateway.session_local import profile_env_scope
    from gateway.session_policy import present_sections
    from hermes_cli.config import _expand_env_vars, _normalize_root_model_keys, read_user_config_raw
    with profile_env_scope(home):
        own = _normalize_root_model_keys(_expand_env_vars(read_user_config_raw(home / 'config.yaml')))
    return {**json.loads(policy.config_json), 'model': present_sections(own).get('model') or {}}


def frozen_now(authority, session_id, policy):
    """A marked *policy* as a chat created now would hold it: no mark, the profile's present provider sections and their
    private values its own. A ``/model`` pick starts from it, so an alias's address or key ends in an ordinary chat."""
    from gateway.session_policy import FOLLOW_MODEL_SECTIONS, _extract_config_secrets, bind_launch_key
    from gateway.session_policy_credentials import recover_config_secrets
    live = policy.read_profile(authority)
    if live is None:
        raise refusal('config.yaml', 'it cannot be read')
    config = json.loads(policy.config_json)
    block = followed_block(config, live, policy.model)
    sections = {key: live[key] for key in FOLLOW_MODEL_SECTIONS if key in live}
    sections = json.loads(json.dumps({**sections, 'model': live.get('model') or {} if block is None else block}))
    secrets = recover_config_secrets(authority, policy) if policy.config_secret_ref else {}
    _extract_config_secrets(sections, secrets)
    config = {key: value for key, value in config.items() if key != FOLLOWED and key not in FOLLOW_MODEL_SECTIONS}
    return bind_launch_key(authority, session_id, replace(policy, config_json=json.dumps({**config, **sections})), None,
                           config_secrets=secrets)
