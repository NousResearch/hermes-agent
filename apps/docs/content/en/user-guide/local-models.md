---
sidebar_position: 4
title: Local Models
description: Run models entirely on your own machine — no account, no API key, nothing leaves your computer.
---

# Local Models

Hermes can run open models entirely on your own machine. It downloads and
manages the inference engine (llama.cpp), picks the right build of each
model for your hardware, and handles memory so you never configure context
sizes, GPU layers, or quantization. You pick a model; Hermes does the rest.

Nothing leaves your computer: no account, no API key, and no network access
after a model is downloaded.

## Desktop availability and downloads

Local Models is on by default in the desktop app on macOS, Windows, and Linux
(x64 and arm64), on every release channel. On other platforms, launch the app
with `--local` to show it. Desktop bundles leave llama.cpp out of the base
installer (matching source installs) so users do not download unused GPU
backends up front; installing from **Settings → Providers → Local Models** or
Quickstart fetches only the pinned build for your hardware into PM's writable
tools store, not an arbitrary latest llama.cpp download. On Windows 11 with
Smart App Control enforced, upstream unsigned llama.cpp downloads can be
blocked until signed Windows runtime archives are hosted.

Use **Pause** and **Resume** on engine installs, engine updates, catalog models,
Hugging Face downloads, and quickstart. Paused jobs remain visible when you
leave and reopen Local Models. Pause stops the transfer at a chunk boundary;
unpacking, verification, and server activation are separate phases.

PM downloads every engine component, including CUDA runtime DLLs, from the
URLs and SHA-256 pins in `pm/lock.json`. Model weights, split GGUF parts,
vision projectors, and draft models use the same downloader. Byte progress
covers the whole download plan, including completed files and resumed ranges.
Quickstart labels engine and model progress as separate stages.

Partial downloads use PM's writable `cache/partials` area, outside a signed
app package. Range-capable hosts resume missing bytes. Hosts without Range
support restart the current file. Completed files are reused.

## Getting started

1. Open **Settings → Providers → Local Models** (or choose **Run models
   locally** during onboarding).
2. Click **Install runtime**. Hermes downloads the official llama.cpp
   build for your hardware (a few hundred MB), verifies it, and keeps it
   updated.
3. Pick a model from the catalog and click **Download**.
4. Click **Use**. New chats now run on the local model.

That's the whole flow. The server starts and stops with Hermes, restarts
survive app restarts, and switching back to a cloud provider is one click
in the model picker.

From a terminal, `hermes model` → **Local models** runs the same setup: it
lists the catalog priced for your machine (★ marks the recommendation),
installs the pinned engine, downloads the model with live progress, starts
the server, and makes the model your default. Models already on disk are
offered too. Ctrl+C pauses a download; choosing the model again resumes it.

## How Hermes picks what to download

Every model in the catalog is priced against **your machine** before you
download anything. Each row shows:

- **Memory fit** — green (*Fits your GPU*: runs entirely in GPU memory),
  amber (*Uses system RAM*: works, but slower), or red (*Too big for this
  machine*).
- **Context** — the window the model starts with and the maximum it can
  grow to.
- The download size of the build selected for your hardware.

Models ship in several quality grades (quantizations). Hermes picks the
highest-quality build that runs fully on your GPU; machines with less
memory get a more compact build of the same model with the same
guarantees. Below 4-bit the quality loss is too severe, so Hermes never
offers builds smaller than that — a machine that can't run the 4-bit
build spilled to system RAM simply can't run that model.

Models that don't fit stay visible with the reason, so you always know
what a hardware upgrade would unlock.

Hermes recommends the highest-quality model that runs entirely in GPU or
unified memory at a predicted 20 tokens per second or more. A machine's
maker can set a different default, and Hermes recommends that model
whenever it fits. When no model reaches the floor, Hermes recommends none,
and you can still choose any model that fits.

## How memory management works

Local models live or die by memory placement, so Hermes manages it
end-to-end and exposes no knobs:

- **Models start at a context window that fully fits your GPU** and grow
  toward their native maximum as your conversation needs more room. You
  may see "Context window grown" in the status feed during long sessions
  — that's the window expanding, not an error.
- **Every recommended model gets at least a 64K context window.** When a
  model is larger than your GPU's memory, Hermes deliberately places the
  overflow in system RAM in the order that hurts least (expert weights
  first, never the attention cache), trading some speed to protect the
  context guarantee.
- **Memory fit includes the launch configuration**, not just the model file:
  context state, runtime buffers, the vision projector, and MTP buffers all
  count. For multi-token prediction (MTP), Hermes uses smaller batches when
  larger batches would spill at the same context window. MTP stays enabled.
  The same calculation runs when a grown window is restored after restart.
- **Conversation compression follows a growth check.** If a larger window
  cannot fit, generation is too slow, or the native maximum is reached,
  Hermes compresses instead of claiming a window the server did not receive.
- Idle models are unloaded after 15 minutes to free GPU memory; they
  reload automatically on the next message.

## The status bar

Right-click the status bar and enable **System resources** to see live GPU
utilization, GPU memory, and RAM while local models run. The context meter
always reflects the window the model is actually running with.

## Finding more models

The catalog is a curated starting point, not a boundary. The **Find more
models** section on the same page searches all of Hugging Face:

- Results show download counts and a per-file fit check sized to your
  machine, so you know before downloading whether a build runs fully on
  your GPU.
- Anything you download behaves exactly like a catalog model — Hermes
  reads the model file itself to pick its context window and memory
  placement. The only difference: community models don't carry our
  "validated" testing badge.
- Already have a `.gguf` file on disk? **Add model file** links it into
  your library without copying it (the original stays where it is), and
  it's usable immediately.

## Using your own llama-server

If a llama-server is already running on your machine, Hermes detects it
and uses it instead of starting its own. Point a custom endpoint at any
OpenAI-compatible server for full manual control — the managed runtime is
a default, not a requirement. You can enter the server root (for example
`http://127.0.0.1:8080`) or the full `/v1` URL: the endpoint test tries
both and saves the variant that actually served `/models`, so chat
requests go to the same prefix the model list came from. For manual setups (Ollama, MLX, custom
builds, headless CLI machines), see
[Run Hermes Locally with Ollama](../guides/local-ollama-setup.md) and
[Run Local LLMs on Mac](../guides/local-llm-on-mac.md).

### Share a router across macOS accounts

Hermes profiles under one macOS account can reuse the same downloaded
weights. Different macOS accounts have separate home directories. Linking
the same GGUF files into both homes saves storage, but each account can
still start its own inference process.

To share inference as well, have an administrator run one trusted
llama.cpp router on loopback. Keep the weights read-only for clients and
leave each user's Hermes home, credentials, and chats separate. Users
connecting to the router don't need local copies of the weights.

From a source checkout, run this as a regular user, replacing `18080` with the router's port:

```sh
python scripts/shared_llama_aliases.py --port 18080
```

The script reads `/v1/models` once and prints a YAML snippet. It doesn't
start a server, download models, or write configuration. Review the model
IDs and merge only the aliases you want under `model_aliases` in your
profile's `config.yaml`. Don't replace existing aliases or add a second
`model_aliases` section. For example, a router advertising `mini` gives
you `/model shared-mini` for the current session. Rerun the script to see
new models. Use these aliases rather than starting the managed runtime.

**Trust boundary:** Loopback prevents direct network access but doesn't
identify the macOS user. Only use this example on a trusted Mac with a
trusted service. The `local-only` placeholder isn't authentication. If the
router requires credentials, configure it manually with an alias-specific
`key_env` instead. Don't share private server keys or enable prompt logging
across accounts.

### Comparing two local servers

Wondering whether another server (an MLX server on a Mac, say) beats the
managed llama-server on your machine? The repository ships an opt-in
comparison harness in
[`evals/local_inference_compare`](https://github.com/NousResearch/hermes-agent/tree/main/evals/local_inference_compare).
It sends the same vision, tool-call and text cases to each local server with
matched model, quantization and sampling settings, and records first-token
time for cold and warm runs, the server's peak memory, and every failed case.
Memory and restart readiness count only for a PID that itself owns the
server's loopback listener; any other PID leaves that evidence missing.
It refuses mismatched setups, non-local addresses, proxies and redirects,
sends nothing until you pass `--run`, and never changes your Hermes settings.
A candidate is only reported as clearing the bar when memory, cold timings and
the servers' context windows were all measured; missing evidence counts as
insufficient, not as a pass. No Apple hardware
results have been published from it yet.

## Configuration

The managed runtime is controlled by the `local_runtime` section of
`config.yaml`. The desktop UI writes these values for you; they're
documented for CLI and headless use:

```yaml
local_runtime:
  enabled: false     # true = start the managed server with Hermes.
                     # The desktop "Use" button sets this automatically.
  backend: auto      # auto | cuda | metal | vulkan | hip | cpu
  detect_ports: [8081]  # extra ports to probe for a llama-server you run
                        # yourself (probe order: :8080, these ports, then
                        # :9931, llama-server's default in current builds)
```

Running `llama-server` yourself on a fixed port works with the same
`model.provider: llamacpp` selection — either list the port in
`local_runtime.detect_ports`, or define the endpoint explicitly under
`providers:` (an explicit entry wins over server detection):

```yaml
providers:
  llamacpp:
    base_url: http://127.0.0.1:8081/v1
    model: my-model
```

The `/model` → **Local** picker row and `provider: llamacpp` resolve to that
server; with no server reachable the error names the local runtime ("the local
model server isn't running") instead of an unknown-provider or missing-API-key
message.

Engine versions come only from PM's lockfile, not a `local_runtime.tag`
override. Boot uses an installed PM engine without downloading. When a new
pin is available, install it with the desktop update button.

Models live in `models/`, shared by profiles under the same OS account. Engine binaries live
in PM's store; `runtimes/llamacpp/` holds mutable presets and server state.
Selecting a local model as your main model uses the standard
`model.provider: llamacpp` + `model.default` settings.

## Requirements and limits

- **Windows:** CUDA on supported NVIDIA targets, Vulkan on x64, or CPU.
  **Linux:** CUDA on x64 and arm64 NVIDIA (needs a CUDA 13 driver), Vulkan, or CPU.
  **macOS:** Metal or CPU. HIP/ROCm is an explicit choice on supported x64
  targets. Unsupported backend/target pairs fail before any download.
- `backend: auto` prefers CUDA for NVIDIA and Vulkan for AMD and Intel GPUs,
  then falls back to the builds listed above for your platform (CPU when no
  GPU is found). The CUDA build runs RTX 30, 40 and 50 series cards on any
  CUDA 13 driver. An older NVIDIA GPU (RTX 20, GTX 16, T4, A100, H100) needs a
  driver at least as new as the build's CUDA toolkit; on an older driver
  `auto` uses Vulkan, and updating the driver brings CUDA back. `auto` also
  uses Vulkan with a driver from before CUDA 13, and with a GTX 10 series or
  older card, which the CUDA build does not support. `backend: cuda`
  is used as given. Behind a Vulkan or HIP engine, a discrete card is sized from
  its own memory (system RAM is spill space) and each launch subtracts what
  other programs hold on it; an integrated GPU shares system RAM and is sized
  from that. Quickstart installs the engine before choosing the model, so the
  pick reflects the card.
- A GPU with 8 GB+ of memory runs the small catalog models comfortably;
  16 GB+ runs the 27–35B models at high quality.
- Model completeness is checked against the server's response, not catalog
  size estimates. Interrupted transfers retain partials for resume; incomplete
  files are not published. Engine archives are SHA-256 verified before use.
- Deleting a model removes every file it staged, including vision
  adapters and speculative-decoding companions.
