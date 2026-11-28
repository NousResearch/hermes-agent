"""ORC-01 direct harness: stall verdict + the real production chain walk to the next provider."""
import sys
import time
import types
from pathlib import Path
ROOT = Path("C:/Users/User/AppData/Local/hermes/hermes-agent")
sys.path.insert(0, str(ROOT))
import os
os.environ.setdefault("HERMES_HOME", str(Path("C:/Users/User/AppData/Local/hermes/cache/scratch/fixture-home")))

# Stub only the deferred conversation_loop seam so no real-home I/O happens during the classifier
# and fallback walk. The chain switching logic itself is the production try_activate_fallback.
stub = types.ModuleType("agent.conversation_loop")
stub._arm_fallback_restart = lambda *args, **kwargs: args[2] if len(args) > 2 else ""
stub._credential_refresh_profile = lambda _agent: None
sys.modules["agent.conversation_loop"] = stub

from agent.chat_completion_helpers import try_activate_fallback
from agent.error_classifier import FailoverReason, classify_api_error

class _Agent:
    provider = "milionseek"
    model = "deepseek-v4.1-flash-free"
    base_url = "https://primary.invalid/v1"
    api_mode = "chat_completions"
    _fallback_chain = [
        {"provider": "commandcode", "model": "cc-bare", "base_url": "https://cc.invalid/v1"},
        {"provider": "xingchi", "model": "x", "base_url": "https://x.invalid/v1"},
        {"provider": "openrouter", "model": "openrouter/auto", "base_url": "https://openrouter.invalid/v1"},
    ]
    _fallback_index = 0
    _fallback_activated = False
    _unavailable_fallback_keys = set()
    _rate_limited_until = 0.0
    _rate_limit_backoff_count = 0
    _primary_runtime = {}
    _entitlement_rejected_models = set()
    _entitlement_rejected_models = set()
    _credential_pool = None
    _custom_providers = None
    _use_prompt_caching = False
    _use_native_cache_layout = False

    def _buffer_diagnostic_status(self, msg):
        self.last_status = msg

    def is_fallback_candidate_rejected(self, *a, **k):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


# Isolate the client-binding / native-compaction seams. The production chain walk,
# exhaustion guard, provider/model swap and fallback streak reset stay real.
import agent.chat_completion_helpers as helpers
import agent.route_binding as route_binding
def _bind(agent, fb, provider, model):
    agent.provider = provider
    agent.model = model
    agent._fallback_activated = True
    return ("deepseek-v4.1-flash-free", "milionseek")
route_binding.bind_route_entry = _bind
helpers.rewrite_prompt_model_identity = lambda agent, model, provider: None
helpers._log_fallback_activated = lambda *a, **k: None
helpers._buffer_fallback_notice = lambda agent, msg: None
nc = types.ModuleType("agent.native_compaction")
nc.resolve_native_compaction_capabilities = lambda **kw: {}
sys.modules["agent.native_compaction"] = nc

def _route_binding(agent, fb, provider, model):
    return (agent.provider, agent.model)

def _capabilities(**kwargs):
    return {}

error = TimeoutError(
    "Provider stream stalled: no chunks for 90s (threshold 90s) — aborting stalled stream so the retry/fallback path can recover."
)
c = classify_api_error(error, provider="milionseek", model="deepseek-v4.1-flash-free")
assert c.reason is FailoverReason.upstream_blocked and c.should_fallback and not c.is_auth and not c.retryable

agent = _Agent()
start = time.monotonic()
activated = try_activate_fallback(agent, reason=c.reason)
elapsed = time.monotonic() - start
assert activated is True
assert agent.provider == "commandcode", agent.provider
assert agent.model == "cc-bare", agent.model
print(f"STALL_FAILOVER_OK elapsed={elapsed:.4f}s from=milionseek to={agent.provider}/{agent.model}")
