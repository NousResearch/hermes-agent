---
title: "Hermes on vLLM Spark boxes with an MLX Mac fallback"
description: "Run Hermes Agent against a vLLM OpenAI-compatible server on NVIDIA GB10 Spark boxes, with automatic fallback to an MLX server on a Mac"
---

# Hermes on vLLM Spark boxes with an MLX Mac fallback

This guide describes a two-machine local setup that we run every day:

- **Primary:** vLLM on one or more NVIDIA GB10 "Spark" boxes, serving an OpenAI-compatible API.
- **Fallback:** an MLX server on an Apple Silicon Mac, used only when the Spark server is down.

Hermes runs on the Mac (or on any machine that can reach both servers) and switches
between them with its built-in [fallback providers](../user-guide/features/fallback-providers.md).

It builds on pages that already exist, so it does not repeat them:

- [LLM and Model Providers](../integrations/providers.md) covers custom endpoints, named custom providers, `extra_body`, and the general vLLM tool-calling flags.
- [Run Local LLMs on Mac](./local-llm-on-mac.md) covers installing and serving MLX models on a Mac.
- [Fallback Providers](../user-guide/features/fallback-providers.md) covers when fallback triggers and how to check the chain.

Throughout, `<spark-host>` is the address of the Spark box that serves the API and
`<mac-host>` is the address of the Mac. Use LAN addresses or hostnames you control.
Model names are written as placeholders: `<spark-model>` is the id vLLM serves, and
`<mlx-model>` is the id the MLX server serves.

## 1. Serve the model with vLLM on the Spark

NVIDIA publishes vLLM container images for these boxes (`nvcr.io/nvidia/vllm`). The command
below shows a single-box server with the memory flags we use on GB10 boxes, plus the
tool-call and reasoning parser flags Hermes needs. Adjust the image tag, model path and
flags to your model. The parser names depend on the model: use the tool-call parser and
reasoning parser that match your model's chat template.

```bash
docker run -d --name vllm-hermes --gpus all --ipc=host --network=host \
  -v /path/to/models:/models:ro \
  nvcr.io/nvidia/vllm:<tag> \
  vllm serve /models/<model-dir> \
  --served-model-name <spark-model> \
  --host 0.0.0.0 --port 8010 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.70 \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser <tool-parser> \
  --reasoning-parser <reasoning-parser>
```

If the checkpoint keeps its chat template somewhere other than where vLLM looks for it,
chat requests fail with `As of transformers v4.44, default chat template is no longer
allowed, so you must provide a chat template if the tokenizer does not define one.`
Point vLLM at the template file with `--chat-template <path-to-chat-template>`.

A model that is split across several Sparks adds the usual multi-node flags
(`--tensor-parallel-size`, `--nnodes`, `--node-rank`, `--master-addr`). Nothing on the
Hermes side changes: Hermes only sees one OpenAI-compatible URL.

### Server flags that matter for Hermes

| Flag | Why it matters for Hermes |
|------|---------------------------|
| `--enable-auto-tool-choice` and `--tool-call-parser <tool-parser>` | Hermes is an agent and sends tools on every call. Without a matching tool-call parser, the model's tool calls can come back as plain text and nothing runs. Use the parser for your model's tool-call format. |
| `--reasoning-parser <reasoning-parser>` | With a reasoning parser, vLLM puts the thinking trace in the reasoning field and the answer in `content`. Hermes shows the reasoning separately and passes `content` on as the reply. Use the parser for your model family. |
| `--max-model-len` | The context window the server really serves. Hermes needs at least 64K. Set the same number in Hermes (see below). |
| `--gpu-memory-utilization` | The share of memory vLLM may use for weights, KV cache and graphs. On a unified-memory GB10 the operating system and page cache share the same memory, so leave headroom instead of pushing this toward 1.0. |
| `--kv-cache-dtype fp8` | Stores the KV cache in fp8, which fits more context tokens in the same memory. |

Check what the server is serving:

```bash
curl -s http://<spark-host>:8010/v1/models
```

The response lists the served id and `max_model_len`. Use both in the Hermes config.

## 2. Point Hermes at the Spark server

Define the Spark server as a named custom provider, then make it the default model.
In `~/.hermes/config.yaml`:

```yaml
model:
  default: <spark-model>
  provider: spark-vllm
  api_mode: chat_completions

providers:
  spark-vllm:
    name: vLLM on Spark
    api: http://<spark-host>:8010/v1
    transport: chat_completions
    default_model: <spark-model>
    discover_models: false
    models:
      <spark-model>:
        context_length: 131072    # the max_model_len the server reports
```

Set `context_length` to the window the server really serves. If Hermes picks a
different number, compression and the context meter use the wrong limit.

## 3. Add the MLX Mac server as the fallback

Serve an MLX model on the Mac as described in
[Run Local LLMs on Mac](./local-llm-on-mac.md). Any MLX server with an
OpenAI-compatible `/v1/chat/completions` endpoint works. In our setup the MLX server
listens on port 8000 and reports tool use, streaming and reasoning in `/v1/models`.

Add it as a second named provider and list it under `fallback_providers`:

```yaml
providers:
  mac-mlx:
    name: MLX on Mac
    api: http://<mac-host>:8000/v1
    transport: chat_completions
    default_model: <mlx-model>
    discover_models: false
    models:
      <mlx-model>:
        context_length: 1048576   # the context_length the MLX server reports

fallback_providers:
  - provider: mac-mlx
    model: <mlx-model>
```

A fallback entry can name a provider defined under `providers:`, so it does not need
its own `base_url`. When the Spark server fails with connection errors, timeouts or
server errors, Hermes moves the turn to the MLX model and keeps the conversation.
Fallback is turn-scoped: the next user message tries the Spark server again. See
[Fallback Providers](../user-guide/features/fallback-providers.md).

### Keeping the fallback model unloaded while the primary is healthy

The fallback model does not have to stay loaded. In our setup, port 8000 on the Mac is
a small on-demand proxy in front of the MLX server. It starts the MLX server on the
first request and stops it after an idle period. A separate launcher checks the Spark
server on a timer and sends the MLX server keep-warm requests while the Spark
server is down. Once the Spark server is healthy again, the keep-warm requests stop and
the proxy unloads the MLX server after its idle period. This is optional. A plain MLX server that is always running works with the same
Hermes config.

If you use an on-demand loader, make sure its start-up time fits inside the request
timeout, because the first fallback request waits for the model to load.

## 4. Thinking and reasoning effort

Set the reasoning effort once for the agent, and per model where you want to be explicit:

```yaml
agent:
  reasoning_effort: max
  reasoning_overrides:
    <spark-model>: max
    <mlx-model>: max
```

In our setup both the Spark model and the MLX fallback model run at `max`. A model maps
the requested level to the thinking levels it supports, so check what your model accepts.

Some servers also read thinking switches from the request body. A named provider can
send them with `extra_body`:

```yaml
providers:
  spark-vllm:
    extra_body:
      reasoning_effort: max
      chat_template_kwargs:
        thinking: true
        enable_thinking: true
```

Use the field names your model's chat template documents. Auxiliary tasks such as
compression, titles and vision have their own `auxiliary.<task>` entries, and they
accept `reasoning_effort` and `extra_body` too.

Reasoning uses output tokens. At a high effort, a long thinking trace can use up the
output budget before the answer or summary is finished (see Troubleshooting).

## 5. Verify the setup

1. **Both servers answer.**
   ```bash
   curl -s http://<spark-host>:8010/v1/models
   curl -s http://<mac-host>:8000/v1/models
   ```
2. **The fallback chain resolves.**
   ```bash
   hermes fallback list
   hermes fallback check --live
   ```
   `--live` sends one short request to each fallback entry.
3. **Tool calling works on the primary.** Start `hermes`, then ask it to do something
   that needs a tool, for example "list the files in this folder with the terminal
   tool". The tool should run. If the tool call is printed as text instead, check the
   tool-call parser flags.
4. **Reasoning is separated.** With `display.show_reasoning: true`, the thinking trace
   appears apart from the answer, and the answer itself is not empty.
5. **Fallback works.** This step interrupts the primary, so do it only when nobody is
   using it. Stop the Spark server, send a message, and look for a line like this in
   `~/.hermes/logs/agent.log`:
   ```text
   Fallback activated: <spark-model> → <mlx-model> (mac-mlx)
   ```
   Start the Spark server again and send another message. The new turn goes back to
   the primary.

## 6. Sessions and long context

- Start a fresh session with `/new` when you begin unrelated work. A long session
  carries its whole history, tool results included, into every call.
- Use `/compress` to compact a long session. See [Sessions](../user-guide/sessions.mdx).
- Long sessions do compress on a local reasoning model at high effort, but a summary
  call can take a few minutes.

## Troubleshooting

### Tool calls come back as text

The server was started without `--enable-auto-tool-choice` and a `--tool-call-parser`
that matches the model, or the parser name is wrong for this model. Restart vLLM with
the right parser and repeat verification step 3.

### Chat requests fail because no chat template is defined

The server starts and `/v1/models` answers, but `/v1/chat/completions` returns HTTP 400
with `default chat template is no longer allowed`. The checkpoint's chat template is not
where vLLM looks for it. Restart the server with `--chat-template` pointing at the
template file that ships with the checkpoint.

### The answer is empty but reasoning is present

The reasoning parser split the output and left `content` empty. Check that the
reasoning parser matches the model, and see the Qwen reasoning parser note in
[LLM and Model Providers](../integrations/providers.md).

### HTTP 524 from a tunnel or proxy

Cloudflare returns `524: A timeout occurred` when the origin behind its proxy or tunnel
does not respond in time. We have seen this response on a Cloudflare-fronted endpoint of
ours for requests that did not stream. A non-streaming request sends nothing until the
whole answer is ready, so a long prefill or long thinking can run past the proxy's limit.
Keep streaming on, which is the Hermes default, and prefer a direct LAN address for
Hermes when the machines are on the same network. Note that when a streaming request
fails with a 5xx, Hermes can re-issue that call without streaming.

### Context compression fails on a long session

On a long session with reasoning at `max`, we saw a compression summary fail with:

```text
Context compression summary was truncated (finish_reason=length): generation hit the output token cap and the summary is incomplete
```

In that case the next attempt, about a minute later, succeeded. If compression keeps
failing, check that `auxiliary.compression.timeout` gives a reasoning model enough time, and
start a new session with `/new` if the session cannot be compacted.

### Timeouts on large prompts

Prefill on a very long prompt can take a while before the first token. Hermes relaxes
streaming timeouts for local endpoints. If you still see timeouts, see
[Timeouts](./local-llm-on-mac.md#timeouts) in the Mac guide.
