"""The context-window floor Hermes Agent needs, and the typed refusal below it.

A model served with a window under the floor cannot run a Hermes turn at all:
``enforce_minimum_context`` refuses to build the agent, before any request is sent.
That refusal is a CONFIGURATION fault — the window the server serves, or the one
the model advertises — never a property of the conversation, so it carries its own
type and code. Without one, the provider-error classifier matches the refusal's
message text ("context window") and reads it as a request overflow, sending the
user to /compress and /new, which cannot help, and dropping their message.

The floor, the check and the message that names the real fix live here together
so they cannot drift apart.
"""

from __future__ import annotations

# Sessions, model switches and cron jobs reject models below this (too little working memory).
MINIMUM_CONTEXT_LENGTH = 64_000


class MinimumContextWindowError(ValueError):
    """The selected model's served context window is below the floor Hermes requires.

    Typed so the refusal keeps its identity end to end: the remedy is a larger served
    window (or a different model), never compressing the conversation.
    """

    error_code = "model_context_window_too_small"

    def __init__(self, message: str, *, model: str = "", window: int = 0,
                 minimum: int = MINIMUM_CONTEXT_LENGTH, remedy: str = "") -> None:
        super().__init__(message)
        self.model = model
        self.window = window
        self.minimum = minimum
        self.remedy = remedy
        # Retrying the same route reproduces the refusal; only the server's window or the
        # chosen model can change it.
        self.retryable = False


def enforce_minimum_context(agent) -> None:
    """Refuse to build an agent for a model whose served window is below the floor.

    Raises :class:`MinimumContextWindowError` naming the window, the floor and the fix.
    """
    from agent.process_transport import is_local_server

    # Reject windows below the 64K floor needed for reliable tool-calling; an explicit
    # positive model.context_length on LM Studio is allowed below the floor.
    _ctx = getattr(agent.context_compressor, "context_length", 0)
    # A local Ollama server serves num_ctx, not the GGUF's advertised window: a Modelfile or
    # model.ollama_num_ctx at 64K+ is a usable window even when the metadata says 40K (#100437).
    # Only a local endpoint can honour num_ctx, so a stale override never admits a hosted model.
    if agent._ollama_num_ctx and is_local_server(agent.base_url, agent.provider):
        _ctx = max(_ctx or 0, agent._ollama_num_ctx)
    _allow_lmstudio_explicit_below_floor = (
        str(agent.provider or "").strip().lower() == "lmstudio"
        and isinstance(agent._config_context_length, int)
        and not isinstance(agent._config_context_length, bool)
        and agent._config_context_length > 0
    )
    if _ctx and _ctx < MINIMUM_CONTEXT_LENGTH and not _allow_lmstudio_explicit_below_floor:
        floor_k = MINIMUM_CONTEXT_LENGTH // 1000
        if is_local_server(agent.base_url, agent.provider):
            # Any OpenAI-compatible local server (llama.cpp, vLLM, Ollama, ...) — the window is the
            # server's runtime setting, not the model's; never assume Ollama here (#87075).
            remedy = (
                f"Your local server is serving a {_ctx:,}-token window.  Start it with at least "
                f"{floor_k}K context (llama.cpp: -c {MINIMUM_CONTEXT_LENGTH}; vLLM: --max-model-len; "
                f"Ollama: OLLAMA_CONTEXT_LENGTH={MINIMUM_CONTEXT_LENGTH} or a Modelfile num_ctx), "
                f"or set model.ollama_num_ctx in config.yaml to the window it really serves "
                f"(at least {floor_k}K)."
            )
        else:
            remedy = (
                f"Choose a model with at least {floor_k}K context.  If your server "
                f"reports a window smaller than the model's true window, set "
                f"model.context_length in config.yaml to the real value "
                f"(this must be at least {floor_k}K)."
            )
        raise MinimumContextWindowError(
            f"Model {agent.model} has a context window of {_ctx:,} tokens, "
            f"which is below the minimum {MINIMUM_CONTEXT_LENGTH:,} required "
            f"by Hermes Agent.  {remedy}",
            model=agent.model, window=_ctx, minimum=MINIMUM_CONTEXT_LENGTH, remedy=remedy,
        )
