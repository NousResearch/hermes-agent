# Deploy notes — IdentyClaw / Passport

Machine-specific and per-agent config, `.env`, and secrets live in the sibling
tree **`../hermes-agents-app`** (not in this repo).

## `deploy/idcp`

`idcp` is a **symlink** to the sibling monorepo package
[`hermes-identyclaw/packages/auth`](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/auth)
(Passport core, ≥ **0.4.7**). Agent containers mount it as `/opt/idcp`.

- **Do not** vendor or re-add LiveKit/Anam presence into this tree.
- Presence is a **separate** catalog plugin (`identyclaw-presence` →
  [`packages/presence`](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/presence)).
- Peer package docs (absolute; relative `../presence` only works inside the monorepo checkout):
  - [packages/auth](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/auth) → `identyclaw-auth`
  - [packages/presence](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/presence) → `identyclaw-presence`
  - [packages/webhooks](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/webhooks) → `identyclaw-webhooks`
  - [packages/a2a](https://github.com/discernible-io/hermes-identyclaw/tree/main/packages/a2a) → `identyclaw-a2a`

## Catalog shape (generic)

| Profile shape | Install | Tools expected |
|---------------|---------|----------------|
| Passport-only | `identyclaw-auth` alone | enroll / HOLA / QR·MFSK / filesign / sidecar — **no** `presence_*` |
| Presence-enabled | **both** `identyclaw-auth` **and** `identyclaw-presence` | auth tools unchanged + `identyclaw_presence_{status,start,stop,speak}` (LiveKit/Anam and/or Recall Zoom·Teams·Meet) |

```bash
hermes plugins install identyclaw-auth --enable
# face-enabled agents also:
hermes plugins install identyclaw-presence --enable
```

Clone pins (same monorepo SHA as the catalog entries):

```text
discernible-io/hermes-identyclaw#packages/auth
discernible-io/hermes-identyclaw#packages/presence
```

CLI for presence is `hermes presence <status|start|stop|speak>` — **not**
`hermes identyclaw presence_status`.

Which agents get which plugins, and any `IDENTYCLAW_PRESENCE_CONTROL_URL` wiring,
are recorded under `../hermes-agents-app` (see `IDENTYCLAW-PLUGINS.md` there).

## Secrets (invariant)

- **Never** put `ANAM_*` / LiveKit / `RECALL_*` secrets in Hermes auth, presence, or
  agent profiles. Those stay on [livekitworker-idc](https://github.com/discernible-io/livekitworker-idc).
- Real `start|stop|speak|status` (including `channel=recall`) waits on worker
  **TODO item 14** +
  [`docs/PRESENCE-CONTROL-PLANE.md`](https://github.com/discernible-io/livekitworker-idc/blob/main/docs/PRESENCE-CONTROL-PLANE.md).
  Until then, leave the control URL unset (contract stub is correct).

## Catalog

See `plugin-catalog/identyclaw-auth.yaml` and `plugin-catalog/identyclaw-presence.yaml`
(pinned to the hermes-identyclaw commit that landed `packages/presence`).
