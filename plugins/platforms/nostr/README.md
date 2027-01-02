# Nostr platform adapter (direct nostr-sdk, no daemon)

Hermes gateway adapter for **Nostr**: encrypted direct messages over
**NIP-44 (v2)** payloads and **NIP-17 gift-wrap** (NIP-59, kind 1059 /
kind-14 rumor).

## How this differs from the daemon-backed catalog adapter

There are two Nostr options; they are not duplicates:

| | **This plugin (`plugins/platforms/nostr`)** | **`plugin-catalog/nostr.yaml` (hermes-nostr-gateway)** |
|---|---|---|
| Shape | Direct **nostr-sdk** adapter, in-process | Separate **`hermes-nostr-gateway` daemon**, adapter talks to its Unix socket |
| Keys | Hermes env / profile config (`NOSTR_NSEC`) | Held by the daemon |
| DMs | NIP-44 + NIP-17 gift-wrapped DMs | NIP-17 + NIP-04 DMs, kind-1 mentions/feeds, Concord channels, Marmot groups |
| Trust/routing | Hermes config (`relays`, home channel) | The gateway daemon's own policy decides reach/authority |
| Extra install | `nostr-sdk` (declared in plugin.yaml) | The daemon itself (`hng serve`), plus `nak` for npub destinations |

Use this plugin when you want **no extra daemon** and just encrypted DMs;
use the daemon-backed adapter when you want its policy engine and the wider
event stream.

## Setup

- `hermes setup` → Nostr, or set `NOSTR_NSEC` (nsec private key) and optionally
  `NOSTR_RELAYS` (comma-separated) and `NOSTR_HOME_CHANNEL` (recipient pubkey
  hex for cron delivery).
- Relays default to `wss://relay.damus.io`, `wss://relay.primal.net`,
  `wss://relay.snort.social`.
- The listener subscribes to kinds **1059** and **44**, restricted to events
  addressed to the configured public key (`#p`), **before** the adapter
  reports itself connected; an unexpected end of the notification loop is
  surfaced to the gateway (fatal → reconnect), not only logged.
- Standard NIP-17 flow: the kind-14 rumor carries **plaintext** inside the
  encrypted envelope — no extra NIP-44 encryption of the rumor content, and
  no second decryption after unwrapping.
- Per-profile configuration is **scoped** (owning profile's env/secret scope,
  then its YAML `extra`) — a secondary multiplex profile never reads another
  profile's process environment. A scoped lock prevents two profiles from
  sharing one nsec.
- `hermes cron` delivery works out of process: the standalone sender shares
  the same SDK connection helper and DM flow as the live adapter.
