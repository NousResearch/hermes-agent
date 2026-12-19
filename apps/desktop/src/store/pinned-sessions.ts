import { connectionScopedAtom } from '@/lib/connection-scoped'
import { Codecs } from '@/lib/persisted'

const SIDEBAR_PINNED_STORAGE_KEY = 'hermes.desktop.pinnedSessions'

// Pins are CONNECTION-scoped, not global: they are lists of session ids owned by
// one gateway's state.db, and multiple windows in this app can be connected to
// different gateways while sharing one localStorage area. A global key here is
// how one gateway's pins bleed into another window's sidebar (#77318). The local
// connection keeps the bare legacy key; remote connections get their own
// namespaced keys.
//
// Pins omit the profile from that key: `sessions.pinned` is gateway-wide, and a
// per-profile localStorage copy is how an unpin in profile A comes back when the
// window rescopes to B (stale ids flush as pinned=true).
//
// Pins made in this app whose pinned=true write the gateway has not yet
// acknowledged (offline, or the row never loaded). Boot replays only these, not
// the whole cached set. Declared first so a rescope repaints it before the pin
// list, whose listener reads it.
export const $unsyncedPinIds = connectionScopedAtom(
  'hermes.desktop.unsyncedPins',
  [] as string[],
  Codecs.stringArray,
  { includeProfile: false }
)

export const $pinnedSessionIds = connectionScopedAtom(
  SIDEBAR_PINNED_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray,
  { includeProfile: false }
)
