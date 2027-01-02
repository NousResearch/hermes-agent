---
sidebar_position: 20
title: "Bot Screen Provider Plugins"
sidebar_label: "Bot Screen provider plugins"
description: "How to serve a profile's Bot Screen from a plugin instead of the core Linux desktop"
---

# Bot Screen Provider Plugins

:::caution[Not covered by the Python SDK yet]
`hermes_sdk` does not cover `ctx.register_screen_provider` yet. The catalog deadline applies to plugins that use it too: starting January 31, 2027, plugin catalog CI rejects Python plugins that do not use the [Python SDK](./plugins/sdk-guide.md). If your plugin needs this API, [ask for a seam now](./plugins/sdk-guide.md#outside-the-current-sdk).
:::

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

    def screen_id(self, profile_key):
        # The machine Hermes runs on: every profile that drives this desktop shares one takeover. Without
        # this method the screen counts as private to the profile.
        return "host"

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
path. Several providers may be loaded at once; the first in name order that claims the profile wins.
After a profile is bound, its owner is asked first: while it still serves the profile, a new provider
cannot take it. When the owner answers `False`, core releases that binding; another eligible provider
may then claim the profile. A raising `serves()` from a provider that does not own the profile is logged
and skipped; a raising `serves()` from the owner is an error for that profile.

`screen_id(profile_key)` names the screen, not the profile. `None` means a private screen for that
profile. The exact string `"host"` means the machine Hermes runs on. Every other non-empty string is
namespaced by core as `"<provider name>:<id>"`. Profiles that resolve to the same screen name share
one takeover and one lease, including across Hermes processes. Keep `screen_id` cheap and local, like
`serves`: core asks it before agent screen actions, not only when the pane is open.

The shared record lives in the gateway lock directory, which belongs to one OS user. Processes that run
as different users, or with a different `HERMES_GATEWAY_LOCK_DIR` or `XDG_STATE_HOME`, do not see each
other's takeovers. Writers are serialized with a file lock on Linux, macOS and Windows. On a system whose
Python has no file locks, core refuses a shared `screen_id` and the profile gets that error; private
screens still work.

| Profile | `screen_id` | Effective screen | Effect of Take Over |
|---|---|---|---|
| `vm-east-a` | `"east"` | `host-screen:east` | Pauses every profile bound to `host-screen:east`. |
| `vm-east-b` | `"east"` | `host-screen:east` | Shares the same takeover with `vm-east-a`. |
| `vm-west` | `"west"` | `host-screen:west` | Independent; work on this screen continues. |

There is no provider fallback for a profile it serves or owns. If `screen_id`, `status`, `start`,
`stop`, `socket_path`, `thumbnail`, or `open_rfb` fails, that profile gets the provider's error (or
unavailable status); core never shows or drives its own or another screen instead. A provider that
raises from `serves()` without owning the profile is different: the registry logs and skips it.

### One plugin for the driver and the screen

A plugin can supply both the [`computer_use` driver](./plugins/index.md#computer-use-backend-plugins) and the
screen. Declare `kind: standalone` in `plugin.yaml`: without it, a plugin that mentions the computer-use
provider API is treated as driver-only, and `ctx.register_screen_provider` never runs. Then select the driver
with `computer_use.backend` and list the plugin in `plugins.enabled`. Core loads it once for each role, and each
load offers only its own registrar, so check before calling:

```python
def register(ctx):
    if hasattr(ctx, "register_computer_use_provider"):
        ctx.register_computer_use_provider(MyDriver())
    if hasattr(ctx, "register_screen_provider"):
        ctx.register_screen_provider(MyScreen())
```

The two loads are separate module objects. Keep state that both halves need outside the module's globals, for
example in a socket or file under the profile's home.

### Profiles with a sandboxed terminal

A provider supplies what people see and control, not the display that tools run on. When the profile's
terminal backend is a sandbox that can host a screen (`docker`, `ssh`), the agent's browser and
`computer_use` run inside that sandbox on its own headless screen. Core starts that screen when a tool first
needs it, without calling your `start()`, and stops it when it has been idle. The Screen pane, Start and Stop
stay yours, and Take Over on your screen pauses the sandboxed tools too. A sign-in made on your screen does
not reach the sandbox's browser: the two are separate desktops.

## The contract

`BotScreenProvider` (`bots.desktop.screen_provider`) is a normal provider ABC: `name` (a stable
lowercase id) plus the methods below. Everything is optional to *support*, never optional to *declare*.

- **`serves(profile_key) -> bool`** — the per-profile opt-in. Keep it cheap and local (a config read and
  a file or socket probe): it runs on every status call. It must not raise. A provider whose `serves()`
  raises is skipped with one logged warning for profiles it does not own, so a broken plugin cannot take
  down the profiles it does not serve; for a profile it owns, the error is that profile's error.
- **`status(profile_key) -> Mapping`** — at least `{"running": bool}`, plus any of `display`, `geometry`,
  `socket`, `blocker`, `pid`, `installed`, `missing`, `browser`, `install_command`,
  `memory_available_mb`, `memory_limit_mb`, `placement`, `image_switch`. Missing keys keep core's
  defaults: `supported` and `installed` are `True` (the provider decides what "installed" means),
  `socket` is `socket_path()` while running, `geometry` comes from `bot_desktop.geometry`, and
  `placement` stays `"gateway"`.
- **`start(*, wait_seconds)`** — bring the screen up and return (or raise `RuntimeError` with a
  user-facing reason, which the pane shows verbatim). Idempotent.
- **`stop() -> bool`** — stop or detach this provider's screen; `True` when something was running and
  is now stopped. An explicit Stop in Hermes stops a shared screen for every profile on it, and core
  refuses Stop while a human holds that screen. If other profiles may still need the machine, detach
  this profile rather than stopping the shared machine.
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

The stream must speak RFB (RFC 6143) 3.8 with no security type: core has already authenticated the
viewer with its ticket, so the provider offers no RFB security type. If the target requires a password,
the plugin must sign in to that target and hand core an already-open RFB stream; core does not pass a
password through or negotiate the target's login. Core pumps bytes between the viewer's WebSocket and
your stream, and runs the client→server direction through `bots.desktop.rfb_filter.RfbClientFilter`,
which forwards only non-input messages from a viewer that does not hold the lease. That is why Take
Over works for a provider with no extra code: keyboard, pointer and clipboard reach the screen only
while the profile's lease names the viewer.

### What Take Over covers — and what it does not

The lease is core's, and it is enforced by *provenance*, not by which tool is called. While a human
holds it, everything that reaches their screen or the browser core launched for the profile is
refused: the viewer's input never passes `RfbClientFilter`, `computer_use` against the profile's
screen is refused, pane capture and `display.thumbnail` are suppressed, and the browser tools
(`browser_exec`, the `browser_vault` page operations) are refused when they drive the local browser on
that screen. On a shared or host screen that means a browser whose window is visible there; a headless
one keeps running. `browser.session.shares_bot_desktop_browser()` keys on the session, not on the
transport, and a command whose run a takeover interrupts mid-flight loses its result.

A browser an operator attached with `browser.cdp_url` — another container, a cloud provider session, a
browser someone else started — is a *different* browser to core: `browser_exec` and `browser_cdp`
against it are not fenced, and `browser_cdp` dials nothing except that override. So a provider that
puts a *viewer* on a browser the agent also drives over CDP gives you Take Over over the screen, not
over those commands. If you need the agent to stop there too, keep the browser on the profile's own
display (core-launched, so fenced) instead of attaching it by override.

If something outside Hermes also drives the screen, have it ask who is in control before it acts. Run
`hermes computer-use screen status --json` for that profile and read `lease.holder`, which is `"human"` or
`"agent"`. It covers private and shared screens, and an unreadable record reads as `"human"`. The exit code says
whether the screen is running, not who holds it. Do not read `lease.json` yourself: which file decides depends
on the screen. This is a check, not a fence, so a takeover that starts right after it does not interrupt an
action already under way.

Two more limits apply to a provider that serves a desktop core did not start:

- **The lease belongs to the screen.** If a provider serves the same physical desktop to several profiles,
  they share one takeover: taking over from profile A pauses every profile on that screen, while profiles
  on other screens keep working. A single shared lease serializes control across Hermes processes too.
- **An abandoned takeover is not timed out.** A clean hand-back returns control, but a dropped connection
  keeps the human's lease in case they are mid-login. Core's idle stop never stops a provider screen or
  releases its lease. Core ends a takeover of its own screen when that screen is gone; it cannot tell that
  about yours. On a provider's screen the agent stays paused until someone hands control back.

### Stop, upgrades, and recovery

An explicit Stop is refused while a human holds the screen, whichever profile took over. When it is
allowed, it stops that screen for every profile sharing it; implement `stop()` as a detach when other
profiles may still need the machine. This is separate from core's idle stop: idle cleanup only judges
core's own launcher and never calls a provider or hands back a provider-screen takeover.

When several profiles share a screen, stop every older Hermes process before starting the first new
version. An older process records Take Over only in its own profile's private lease: that profile stays
paused, but another profile on the same screen can be admitted until the new version binds the first
profile and carries its lease to the shared record. An epoch-checked release does not clear that leftover
private takeover. The watcher announces it only after it is carried; do not rely on mixed-version
processes to coordinate the shared screen.

If only the shared takeover remains after a crash, Take Over followed by Hand Back from any profile
on that screen clears it. If the crash interrupted a carry, the original profile can still hold a
private takeover. Reopen that profile with the provider loaded so it binds to the shared screen,
then use Take Over and Hand Back there. Handing back from a different profile clears only the shared
record; the next bind of the original profile can pause the screen again.

A provider's own start or stop performed outside Hermes is not announced to agents and does not update
the Screen pane. Changes made through Hermes are the ones the gateway observes.

## Fallbacks, and what "no provider" means

For a profile a provider **does** serve or own, there is no fallback:

- A provider failure is that profile's error. `status()` returns an unavailable status with a blocker;
  errors from `start()` and `stop()` reach the caller; failures in `thumbnail()`, `socket_path()` or
  `open_rfb()` do not make core show or drive another screen.
- The owner is asked before other providers for a bound profile. While it still serves the profile, a
  new provider cannot take that binding. If the owner answers `False`, core releases its binding (and
  may select another provider that independently serves the profile).
- A raising `serves()` from a provider that does not own the profile is logged and skipped. A raising
  `serves()` from the owner is an error; core does not try another provider or its own screen.

With nothing registered and no binding, every hook is a registry lookup that returns `None`, and core
runs its own path with no behavioural difference.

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