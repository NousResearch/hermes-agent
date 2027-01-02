# First-token overhead: Hermes vs a direct call with the same bytes

`overhead.py` measures how much time Hermes adds before the first reply character appears, on three
surfaces: the classic CLI (`hermes chat` in tmux), the TUI (`hermes chat --tui` in tmux) and native
Desktop (Electron, driven over CDP by `desktop_driver.py`).

    overhead = (Enter -> first reply character drawn) - (direct POST of the byte-identical body -> first output byte)

After each Hermes turn, the harness replays the request body that turn put on the wire. It sends the
captured bytes with the same headers on one warm keep-alive connection, `--replays` times (default 2).
The two legs run back to back, so provider drift affects both. Provider time to first token on
Opus 5.5 varies by several seconds from call to call, so the e2e-minus-direct difference stays noisy
at N=10. The more stable number is **Hermes-side ms**: Enter -> first character drawn, minus this
turn's own provider leg (request headers sent -> first output byte), measured on one clock.

## What is stamped (one wall clock, `time.time()` on one host)

| stage | where |
|---|---|
| `enter` | harness, right before the Enter key (tmux `send-keys`, or CDP `Input.dispatchKeyEvent`) |
| `client_submit` | client wrote `prompt.submit` to the gateway socket (classic: `GatewayClient.rpc`; TUI: wrapped global `WebSocket.send`; Desktop: in-page `WebSocket.prototype.send`) |
| `received` ... `http_send` | the gateway's own `Turn timing` hops (`agent/stream_diag.py`), mapped from monotonic to wall clock |
| `send_headers`, `resp_headers` | httpcore trace on the provider request (`http11.send_request_headers.started`, `receive_response_headers.complete`) |
| `first_output` | first response chunk that carries model output (not the role-only opener) |
| `first_delta` | gateway `Turn timing` first visible output |
| `client_recv` | first `message.delta` frame read by the client |
| `client_cb` | classic only: the delta handed to the CLI's stream callback |
| `screen` | first frame showing a reply `@` below this turn's prompt (tmux `capture-pane` every ~4 ms; Desktop: rAF sampler on the assistant row) |
| `screen_body` | tmux only: first frame showing the reply body line itself (the classic CLI previews the first tokens in its spinner row before this) |

Connection reuse: the provider call's httpcore trace shows `connect_tcp`/`start_tls` only when it
opened a new connection. Rows report `conn: fresh|reused` and `connect_ms`.

`witness/sitecustomize.py` (on `PYTHONPATH` for the gateway and the classic client) and
`witness/ws_witness.cjs` (`NODE_OPTIONS=--require` for the TUI) only add timestamps. They do not change
behaviour. The sitecustomize also writes every provider request body to `<run>/bodies/<rid>.body`,
exactly as httpx sends it, with headers in `<rid>.json` (Authorization redacted). The replayer
re-adds the key at send time. A body is paired with its turn by a unique tag in the newest user
message. The gateway's `Turn timing` record is joined on the session id the client put in its
`prompt.submit` (each row says `turn_match: session`), because load sessions share the gateway and
the witness file. Rows recorded without that id fall back to the turn whose `http_send` matches one
of the body's own provider attempts within 50 ms, and are otherwise left unmatched. They are never
matched by time order. `first_output` comes from a buffered SSE decoder, shared by both legs.

## Run

Use the Python env the gateway runs on (needs httpx and websockets; Desktop also needs node/pnpm deps
in the worktree, see `desktop_driver.py`).

    PY=<hermes env python>; RUN=<private scratch dir>
    $PY overhead.py home --run $RUN                  # probe home; key read read-only from ~/.hermes/auth.json
    $PY overhead.py gateway start --run $RUN --python $PY
    $PY overhead.py run --run $RUN --surface cli     --label cli-quiet     --n 10
    $PY overhead.py run --run $RUN --surface tui     --label tui-quiet     --n 10 --boot 25
    $PY overhead.py run --run $RUN --surface desktop --label desktop-quiet --n 10
    $PY overhead.py load start --run $RUN --sessions 8    # 8 looping `hermes -z` essays on a cheap model
    ...same three runs with *-loaded labels...
    $PY overhead.py load stop --run $RUN             # (`load status` only reports; `load start` refuses a live batch)
    $PY overhead.py report $RUN/runs/*.jsonl --out $RUN/report.md
    $PY overhead.py gateway stop --run $RUN && $PY overhead.py forget --run $RUN

`python selftest.py` checks the harness's own logic offline (SSE detector, turn matcher, config
allowlist, `forget`, pid records), with no gateway and no spend.

`--tree <checkout>` points every process at another checkout, for a main-vs-head A/B. `--pane-log`
keeps every distinct tmux frame up to the reply, so you can see what the user saw. `reassemble`
rebuilds rows from the witness after a matcher change.

## What the harness touches

- **Probe home.** The run dir is 0700. `config.yaml` (0600) is your `~/.hermes/config.yaml` parsed
  with the safe YAML loader, re-dumped with only the allowlisted top-level keys (`CONFIG_ALLOW` in
  `overhead.py`: toolsets, agent, display, streaming, skills, memory, compression, prompt_caching,
  context, tool_output, platform_toolsets), plus its own `model:` block pointing at Nous. Aliases are
  resolved and comments are dropped. `agent.reasoning_effort` is set to `none` by default
  (`home --reasoning keep` keeps yours). Both legs send whatever Hermes sent, so the comparison holds
  either way, but no reasoning means less provider variance.
- **Source home.** `auth.json` and `config.yaml` are read from `get_hermes_home()`, so `HERMES_HOME`
  and profiles are honoured. Below, `~/.hermes` means that home.
- **Key.** The Portal agent key is read read-only from `~/.hermes/auth.json` into the probe home's
  `.env` (0600) at `home` and at each `gateway start`. Both refuse if the key expires within 30
  minutes. Only non-reversible fingerprints of each copied key are kept (`<run>/key_fingerprints`:
  sha256 plus a rolling hash used as a prefilter). `forget` deletes `.env`, then walks the run dir and
  every dir the harness created outside it (`<run>/outside_dirs`: the Electron unzip dir, the
  `fto-<pid>` socket dir, `--desktop-scratch`). Hidden files are included and every file is streamed
  whole, with no size limit. It reports any file holding a copied key, including one that has since
  rotated out of `auth.json`.
- **Tools.** `HERMES_RUNTIME_DIR` is `<run>/tools`, so Hermes provisions its own runtime there. Your
  `~/.hermes/tools` is never used. Warm-up: the first `gateway start` of a new run fills `<run>/tools`
  (a Python runtime and uv, a few hundred MB, from the network or the package cache). That makes the
  first start and the first turn slow. Let the warm-up turn (`--warmup`, default 1) absorb it, and
  never time a fresh run's first turn.
- **Desktop.** Xvnc gets no RFB TCP port (`-rfbport -1`). RFB is only on a 0600 unix socket in a
  0700 dir, removed at teardown. The harness writes into a checkout (copying a missing
  `pty.node` from `--pty-node <file>`, or running tsc/bundle for `--desktop-build` or a missing
  bundle) only when `--tree` lies under `<run>/trees`, or under `--owned-root` if you pass it
  explicitly. Any other checkout is refused, so prepare it yourself (pnpm install, node-pty build,
  bundle) and the harness only reads it.
- **Processes.** Only processes the harness started are signalled: its own gateway, the load loops,
  the tmux servers (each on a private `tmux -L` socket) and the Desktop rig. Pid files record each
  pid with its kernel start time, and nothing is signalled unless both still match. A reused PID, or
  a bare-pid record from an older run, is never touched.

## Limits

- Turns whose provider call failed and was retried (5xx) are left out of the tables and listed
  separately.
- The TUI witness clock has about ±2 ms resolution (Node `Date.now()` origin), so
  `first_delta->client_recv` can read slightly negative.
- Desktop uses the worktree's Vite dev renderer (dev React). `screen` is when the frame was sampled
  in the page, not when it was presented on the display.
- The replay uses HTTP/1.1 keep-alive (the env has no `h2`), the same protocol Hermes uses.
