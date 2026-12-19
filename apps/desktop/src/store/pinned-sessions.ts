import type { WritableAtom } from 'nanostores'

import { activeGatewayScopeSuffix, connectionScopedAtom } from '@/lib/connection-scoped'
import { Codecs } from '@/lib/persisted'
import { readKey, writeKey } from '@/lib/storage'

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
const UNSYNCED_PINS_KEY = 'hermes.desktop.unsyncedPins'
const UNSYNCED_UNPINS_KEY = 'hermes.desktop.unsyncedUnpins'

export const $unsyncedPinIds = connectionScopedAtom(UNSYNCED_PINS_KEY, [] as string[], Codecs.stringArray, {
  includeProfile: false
})

/** The same journal for unpins: an unpin made here whose pinned=false write was not acknowledged.
 *  Without it an offline unpin came back after a restart, read from the server's old value. */
export const $unsyncedUnpinIds = connectionScopedAtom(UNSYNCED_UNPINS_KEY, [] as string[], Codecs.stringArray, {
  includeProfile: false
})

const journalKeys = new Map<WritableAtom<string[]>, string>([
  [$unsyncedPinIds, UNSYNCED_PINS_KEY],
  [$unsyncedUnpinIds, UNSYNCED_UNPINS_KEY]
])

/** Add or drop `id` in a journal, merged into what storage holds now: another window on the same
 *  gateway shares the key, and writing this window's copy back would drop its entries. `scope` names
 *  the gateway the entry belongs to (default: the current one); a write the previous gateway
 *  acknowledged after a switch still clears its own entry there. */
export function setJournaled(
  journal: WritableAtom<string[]>,
  id: string,
  on: boolean,
  scope = activeGatewayScopeSuffix()
): void {
  const key = journalKeys.get(journal)! + scope
  const current = scope === activeGatewayScopeSuffix()
  const raw = readKey(key)
  let stored = current ? journal.get() : []

  if (raw !== null) {
    try {
      stored = Codecs.stringArray.decode(raw)
    } catch {
      // A malformed copy: keep this window's.
    }
  }

  const next = on ? [...stored.filter(other => other !== id), id] : stored.filter(other => other !== id)

  if (!current) {
    if (next.length !== stored.length || on) {
      writeKey(key, Codecs.stringArray.encode(next))
    }

    return
  }

  const shown = journal.get()

  if (next.length !== shown.length || next.some((other, index) => other !== shown[index])) {
    journal.set(next)
  }
}

export const $pinnedSessionIds = connectionScopedAtom(SIDEBAR_PINNED_STORAGE_KEY, [] as string[], Codecs.stringArray, {
  includeProfile: false
})
