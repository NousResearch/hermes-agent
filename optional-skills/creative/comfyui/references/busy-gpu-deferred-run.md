# Deferred generation on an occupied GPU

Use when the target GPU is running another workload (training, another inference
job) and generation should run once it is free instead of competing with it.

> **Scope.** Local runs only — Comfy Cloud jobs are queued by Comfy (1–5
> concurrent by tier), so there is no GPU to poll and no wait to manage.
> The detection commands below are NVIDIA (`nvidia-smi`); the runner +
> watchdog pattern is unchanged on AMD (`rocm-smi`) and Apple Silicon —
> only the free-detection probe differs, and macOS has no direct `nvidia-smi`
> equivalent (probe via a PyTorch MPS memory query or unified-memory stats).

## 1. Detect contention, then get a decision

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits
```

If busy (e.g. >10% util or >5GB in use), ask the user once: **run now (slow)** /
**wait for the GPU** / **kill the other workload**. Never assume — the competing
job belongs to the user, and killing it is destructive.

## 2. Do the GPU-independent work in parallel

- Model downloads are network-bound: start them while the GPU-wait runs.
- Fresh installs ship with **no models** — every `models/` subdirectory is
  placeholders only. Verify a checkpoint matching the workflow's `ckpt_name`
  exists before promising generation (names must match exactly, incl. extension).
- Resume an interrupted download with `curl -C -` (HuggingFace supports Range).

## 3. Don't let the wait live in one bounded process

Terminal background jobs have a timeout ceiling; a GPU-wait that may take hours
gets killed mid-wait and the queued generation is lost with it. Split it:

- **Bounded runner** (one background process, notify-on-exit):
  download model if missing → poll GPU until free (with a hard deadline cap)
  → run generation → exit. Every stage is idempotent and state lives on disk,
  so a kill loses progress, not data.
- **Self-rearming watchdog** (one-shot cronjob, scheduled just past the runner's
  timeout window): checks state and either completes the job or schedules the
  next watchdog. This makes the wait survive indefinitely without a live
  supervising process.

### Free criterion (avoids false positives)

Treat the GPU as free only when `util < 10` AND `mem_used < 5000MiB` is
**sustained ~30s** (two consecutive polls 15s apart). Long-running jobs dip
transiently; a single quiet poll is not a signal.

### Runner skeleton (bash)

```bash
DEST=<comfyui>/models/checkpoints/<ckpt_name>
URL=<model url>
# 1) download unless present:
[ -s "$DEST" ] || { curl -fL -C - --retry 3 --retry-delay 5 -o "$DEST.part" "$URL" && mv "$DEST.part" "$DEST"; }
# 2) wait loop with deadline (e.g. +12h):
#    read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used \
#      --format=csv,noheader,nounits | awk '{print $1, $2}')
#    # util = integer percent (0-100); mem = integer MiB  → both safe for -lt
#    [ "$util" -lt 10 ] && [ "$mem" -lt 5000 ] → sustained+=15, else sustained=0
#    break when sustained >= 30
# 3) generate (use the venv python that has requests):
#    <venv>/bin/python <skill>/scripts/run_workflow.py --workflow <w.json> \
#      --args '{"prompt": "...", "seed": -1, "steps": 30}' --output-dir <dir> --timeout 900
```

### Watchdog recipe (one-shot cronjob via `cronjob_manage`)

Create with `schedule: "in 45m"` (or just past the runner timeout), a
self-contained prompt (fresh session has no context), `deliver: origin`,
minimal toolsets (terminal/files). The prompt must enforce this decision
sequence, in order, and act — not just report:

1. **Output image exists?** → deliver it (`MEDIA:<abs path>` line in the final
   response) and stop.
2. **Runner still alive?** (`pgrep -f <runner script>`) → one status line, stop.
3. **Model missing?** → resume download (`curl -C -`), re-arm a new one-shot
   watchdog with the same prompt (`in 45m`), stop.
4. **Model present + GPU free?** → verify the server is up
   (`curl http://127.0.0.1:8188/system_stats`; start with
   `cd <comfyui> && nohup .venv/bin/python main.py --listen 0.0.0.0 --port 8188 >/tmp/comfyui.log 2>&1 &`),
   run the generation command, deliver the image.
5. **Model present + GPU busy** → re-arm the watchdog, stop.

Watchdog rules: never ask the user (autonomous job), never kill the other
workload, keep responses to 1–3 lines, and inline the full generation command,
model URL, and output dir in the prompt so it can act with zero context.
