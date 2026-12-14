import { connectionScopedAtom } from '@/lib/connection-scoped'
import { Codecs } from '@/lib/persisted'
import { insertUniqueId, persistStringArray, storedStringArray } from '@/lib/storage'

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
export const $pinnedSessionIds = connectionScopedAtom(
  SIDEBAR_PINNED_STORAGE_KEY,
  [] as string[],
  Codecs.stringArray,
  { includeProfile: false }
)

/** Undo can finish after a switch. Merge into that gateway's latest order without rescoping the window. */
export function restoreInactivePin(suffix: string, id: string, index: number) {
  const key = SIDEBAR_PINNED_STORAGE_KEY + suffix
  persistStringArray(key, insertUniqueId(storedStringArray(key), id, index))
}
