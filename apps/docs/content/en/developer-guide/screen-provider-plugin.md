---
sidebar_position: 20
title: "Bot Screen Provider Plugins"
sidebar_label: "Bot Screen provider plugins"
description: "How to serve a profile's Bot Screen from a plugin instead of the core Linux desktop"
---

# Bot Screen Provider Plugins

A **Bot Screen provider** supplies the desktop behind a profile's [Bot Screen](../user-guide/features/bot-screen.md):
the Screen pane, the `/api/display/ws` viewer, Take Over / Hand Back, and the agent's own pause. Core
normally serves it as a headless Xfce desktop on a Linux gateway host (or inside the profile's terminal
sandbox). A provider replaces *where the screen comes from* while keeping every contract around it:

| Core keeps | The provider supplies |
|---|---|
| Host/Origin policy, the single-use 30 s `display.observe` ticket, browser sign-out tracking | — |
| The `/api/display/ws` bridge and its RFB byte pump | an RFB stream (a Unix socket, by default) |
| The control lease (Take Over / Hand Back / `computer_use` pause) and the input gate over viewer bytes | the framebuffer |
| `display.status` / `start` / `stop` / `thumbnail` RPC shapes and profile scoping | the screen's state, lifecycle and preview |

So a provider **never** sees an unauthenticated viewer, never implements Take Over, and never opens a
listener of its own: the viewer arrives with a ticket core already consumed.

## Discovery

Providers are registered by a general plugin's `register(ctx)` with
`ctx.register_screen_provider(provider)`, so any of the usual plugin sources works (bundled, user,
project, pip entry point):

```python
# ~/.hermes/plugins/host-screen/__init__.py
from pathlib import Path

from bots.desktop.screen_provider import BotScreenProvider
from hermes_cli.config import load_config_readonly


class HostScreen(BotScreenProvider):
    name = "host-screen"

    def serves(self, profile_key):
        # The per-profile opt-in, asked on every display.* call (HERMES_HOME is the served profile's).
        return bool((load_config_readonly() or {}).get("host_screen", {}).get("enabled"))

    def status(self, profile_key):
        sock = self.socket_path()
        return {"running": sock is not None, "display": "Host desktop", "geometry": "1280x800",
                "socket": str(sock) if sock else None}

    def start(self, *, wait_seconds):
        ...

    def stop(self):
        ...

    def socket_path(self):
        ...


def register(ctx):
    ctx.register_screen_provider(HostScreen())
```

There is no config key to select a provider *by name* (unlike `browser.cloud_provider`): a provider
claims a profile by answering `serves(profile_key)`, which is asked on every `display.*` call and
before every bridge, with that profile's `HERMES_HOME` bound. `profile_key` is the served profile's home
path. Several providers may be loaded at once; the first in name order that claims the profile wins, so
a profile it does not claim keeps byte-identical core behaviour.

## The contract

`BotScreenProvider` (`bots.desktop.screen_provider`) is a normal provider ABC: `name` (a stable
lowercase id) plus the methods below. Everything is optional to *support*, never optional to *declare*.

- **`serves(profile_key) -> bool`** — the per-profile opt-in. Keep it cheap and local (a config read and
  a file or socket probe): it runs on every status call. It must not raise; a provider whose `serves()`
  raises is skipped with one logged warning, so a broken plugin cannot take down the profiles it does
  not serve.
- **`status(profile_key) -> Mapping`** — at least `{"running": bool}`, plus any of `display`, `geometry`,
  `socket`, `blocker`, `pid`, `installed`, `missing`, `browser`, `install_command`,
  `memory_available_mb`, `memory_limit_mb`, `placement`, `image_switch`. Missing keys keep core's
  defaults: `supported` and `installed` are `True` (the provider decides what "installed" means),
  `socket` is `socket_path()` while running, `geometry` comes from `bot_desktop.geometry`, and
  `placement` stays `"gateway"`.
- **`start(*, wait_seconds)`** — bring the screen up and return (or raise `RuntimeError` with a
  user-facing reason, which the pane shows verbatim). Idempotent.
- **`stop() -> bool`** — take it down; `True` when something was running and is now stopped.
- **Targets the provider does not own** (a browser in another container, a mirrored phone, a machine
  behind an IP KVM): `start` attaches and `stop` detaches. Neither launches, closes or resets the
  target, so a human can sign in, close the viewer, and the agent carries on in the same session.
- **`socket_path() -> Optional[Path]`** — the host path of the RFB Unix socket while the screen is up.
  This is the whole frames contract for most providers: core dials it for `display.observe`'s
  precondition and for the bridge.
- **`thumbnail(max_size, quality) -> Optional[str]`** — an optional `data:image/jpeg;base64,…` preview
  for the pane hero. Core calls it only while the screen is running and never while a human holds the
  lease (the frame may show what they are typing).
- **`open_rfb() -> (reader, writer)`** — an optional override of the default "connect to
  `socket_path()`". Return an asyncio stream pair when the frames are not on this filesystem (another
  process, a remote host, a piped relay). Raise `OSError` when nothing is listening: the viewer is then
  closed with 4001.

### Frames: RFB, and what core does with it

The stream must speak RFB (RFC 6143) 3.8 with no security type — core has already authenticated the
viewer with the ticket, so the provider offers `None`. RFB 3.3 is accepted for older clients. Core
pumps the bytes between the viewer's WebSocket and your stream and runs the client→server direction
through `bots.desktop.rfb_filter.RfbClientFilter`, which forwards only non-input messages from a viewer
that does not hold the lease. That is why Take Over works for a provider with no extra code: keyboard,
pointer, clipboard and `SetDesktopSize` reach the screen only while the profile's lease names the
viewer.

### What Take Over covers — and what it does not

The lease is core's, and it is enforced by *provenance*, not by which tool is called. While a human
holds it, everything that reaches their screen or the browser core launched for the profile is
refused: the viewer's input never passes `RfbClientFilter`, `computer_use` against the profile's
screen is refused, pane capture and `display.thumbnail` are suppressed, and the browser tools
(`browser_exec`, the `browser_vault` page operations) are refused when they drive the local browser —
`browser.session.shares_bot_desktop_browser()` keys on the session, not on the transport, and a
command whose run a takeover interrupts mid-flight loses its result.

A browser an operator attached with `browser.cdp_url` — another container, a cloud provider session, a
browser someone else started — is a *different* browser to core: `browser_exec` and `browser_cdp`
against it are not fenced, and `browser_cdp` dials nothing except that override. So a provider that
puts a *viewer* on a browser the agent also drives over CDP gives you Take Over over the screen, not
over those commands. If you need the agent to stop there too, keep the browser on the profile's own
display (core-launched, so fenced) instead of attaching it by override.

Two more limits apply to a provider that serves a desktop core did not start:

- **The lease belongs to a profile, not to a screen.** If one provider serves the same physical desktop to
  several profiles, taking over from profile A does not pause profile B's agent on that desktop.
- **An abandoned takeover is not timed out.** Closing the viewer hands control back, but a dropped
  connection keeps the human's lease, in case they are mid-login. Core's idle stop
  (`bot_desktop.idle_stop_minutes`) later clears such a lease only for screens core launched. On a
  provider's screen the agent stays paused until someone hands control back.

## Fallbacks, and what "no provider" means

With nothing registered — the default — every hook is a registry lookup that returns `None`, and core
runs its own path with no behavioural difference.

For a profile a provider **does** claim:

- `status()` failing reports the failure as the status (`supported: false` with `blocker` naming the
  error). It never merges the host's own desktop into a profile the provider owns.
- `start()` raising `RuntimeError` is passed through to the caller, exactly like core's own refusals.
- Any other exception (from `status`, `start`, `stop`, `thumbnail`, `open_rfb`) is a broken plugin:
  it is logged as one warning and core's behaviour answers instead.

`on_unload` and a force reload release the registration; the profile immediately answers from core
again.

## Isolation

`register_screen_provider` runs in-process only. A screen provider hands the bridge a live asyncio
stream on the gateway's event loop, which no process boundary can carry, so under
`plugins.isolation: host` the registrar is refused with a stated reason (the plugin still loads; that
one registration does not). General plugins that only touch tools or hooks are unaffected.

## Testing a provider

Core's own suites are the contract: `tests/bots/desktop/test_bot_desktop_screen_provider.py` registers a
fake provider through `ctx.register_screen_provider` and asserts status/start/stop delegation,
per-profile scoping, the fail-safe fallbacks, ticket-before-provider ordering, and an end-to-end RFB
round trip over the real bridge with the lease still authoritative. Mirror it for a real provider: a
fake screen behind a temporary Unix socket is enough to check the handshake, that the pane's bytes
arrive, and that a key event from a viewer without the lease never reaches your screen.