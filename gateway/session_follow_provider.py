"""Local chats that take their provider's address and key from the profile's present config
(``gateway.chats_follow_provider_config``).

A local chat keeps the provider settings of its creation, and a key it finds changed refuses its turns. With the
setting on, a chat is marked when it is created or opened. A marked chat keeps its own provider and model; the
address, the key, the provider entries and the fallbacks are read from the profile's config at each turn. The mark
stays with the chat, so a gateway that has the setting off reads it the same way. Tools, reasoning and the other
settings stay as in any chat.
"""
import json
from dataclasses import replace

# The mark, in the policy's own config: ``provider``, or ``address`` for a chat on an address picked for it.
FOLLOWED = 'provider_followed'
_CHOSEN = ('default', 'context_length')
_KEYS = ('api_key', 'api', 'api_key_from', 'key_env', 'api_key_env')


def _local_server(block):
    """The name *block* gives Hermes's own model server, else ''. An entry of that name is the same server."""
    name = str(block.get('provider') or '').strip().lower().removeprefix('custom:')
    return name if name in ('llamacpp', 'llama.cpp', 'llama-cpp') else ''


def _identity(block, config):
    from gateway.session_route_identity import profile_route_identity
    return 'llamacpp' if _local_server(block) else profile_route_identity({**config, 'model': block})


def _picked_address(policy, block, live):
    """Whether the address was picked for the chat, at its launch or with an alias that names one. Such an address
    is never replaced."""
    from hermes_cli.route_identity import normalize_route_base_url as normal
    sections = (live.get('model_aliases'), (live.get('model') or {}).get('aliases'))
    aliases = [entry for section in sections if isinstance(section, dict) for entry in section.values()
               if isinstance(entry, dict) and entry.get('model') == policy.model]
    named = [normal(entry.get('base_url')) for entry in (json.loads(policy.request_json), *aliases)]
    url = normal(block.get('base_url'))
    return bool(url) and (url in named or bool(block.get('api_key_from')))


def follow_provider(policy, live, *, picked=False, launch_key=None):
    """*policy* marked when *live* (the profile's config) has the setting on. *picked*: a ``/model`` pick, which
    decides the kind of mark anew. A launch key belongs to its launch, and a bypass launch never reads the profile."""
    from gateway.session_policy import SURFACES, present_sections
    from hermes_cli.config import cfg_get
    if (policy.follows_provider != picked or policy.ignore_user_config or launch_key or policy.credential_ref
            or policy.source not in SURFACES or json.loads(policy.request_json).get('follow_profile_config') is False
            or not picked and cfg_get(live, 'gateway', 'chats_follow_provider_config') is not True):
        return policy
    config = json.loads(policy.config_json)
    own = _picked_address(policy, config.get('model') or {}, present_sections(live))
    return replace(policy, config_json=json.dumps({**config, FOLLOWED: 'address' if own else 'provider'}))


def followed_model(config, live, model):
    """``(block, model)`` of a marked chat's next turn. *config*: its config with the profile's present provider
    sections, its own ``model:`` block still in place."""
    from gateway.session_route_identity import ROUTE_BOUND_KEYS, _named_entry
    block, current = config.get('model') or {}, live.get('model') or {}
    if config[FOLLOWED] == 'address':
        return block, model
    mine = _identity(block, live)
    if mine in ('auto', _identity(current, live)):
        return {**{key: value for key, value in current.items() if key not in _CHOSEN},
                **{key: block[key] for key in _CHOSEN if key in block}}, model
    if mine == 'custom':
        # The profile left the plain address this chat was on. The chat stays there, without a key: what was said to
        # a server of the user's never moves to another provider by itself.
        return {key: value for key, value in block.items() if key not in _KEYS}, model
    local = _local_server(block)
    if local or _named_entry(mine, live):
        block = {key: value for key, value in block.items() if key in _CHOSEN or key not in ROUTE_BOUND_KEYS}
        block['provider'] = local or mine
    return {key: value for key, value in block.items() if value is not None}, model
