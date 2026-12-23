import { activeGatewayScopeSuffix, connectionScopedAtom, isLoadingScopedValue } from '@/lib/connection-scoped'
import { Codecs } from '@/lib/persisted'
import { insertUniqueId, persistStringArray, readKey, storedStringArray, writeKey } from '@/lib/storage'

const SIDEBAR_PINNED_STORAGE_KEY = 'hermes.desktop.pinnedSessions'
const PIN_INTENTS_STORAGE_KEY = 'hermes.desktop.pinIntents'

/** A pin or unpin the user made here whose write the gateway has not acknowledged. */
export interface PinIntent {
  pinned: boolean
  /** Moves on every edit of this id: an acknowledgement clears only the edit it answered. */
  rev: number
  /** The chat's owner when the edit was made, so a replay writes that chat and no same-id one. */
  profile: null | string
  connectionId: null | string
  /** Set once first dispatch froze the effective route, distinguishing primary (`connectionId: null`) from unresolved. */
  routeLocked?: true
}

export type PinIntents = Record<string, PinIntent>

function sanitizeIntents(value: unknown): PinIntents {
  const intents: PinIntents = {}

  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return intents
  }

  for (const [id, raw] of Object.entries(value as Record<string, unknown>)) {
    const intent = raw as null | Partial<PinIntent>

    if (id && intent && typeof intent.pinned === 'boolean' && typeof intent.rev === 'number') {
      intents[id] = {
        pinned: intent.pinned,
        rev: intent.rev,
        profile: typeof intent.profile === 'string' ? intent.profile : null,
        connectionId: typeof intent.connectionId === 'string' ? intent.connectionId : null,
        ...(intent.routeLocked === true ? { routeLocked: true as const } : {})
      }
    }
  }

  return intents
}

const intentCodec = Codecs.json<PinIntents>(sanitizeIntents)

// The user's own pins and unpins, journaled where they are made and dropped once the gateway
// acknowledges them. Unlike the pin list below (a cache the server answers for), each is intent
// the server may never have seen, so a restart still sends it. Scoped like the pins, and declared
// first so a rescope repaints it before the pin list, whose listener reads it.
export const $pinIntents = connectionScopedAtom(PIN_INTENTS_STORAGE_KEY, {} as PinIntents, intentCodec, {
  includeProfile: false
})

/**
 * Set or clear `id`'s intent, merged into what storage holds now: another window on the same
 * gateway shares the key, and writing this window's copy back would drop its entries. `scope`
 * names the gateway it belongs to (default: the current one), so an acknowledgement arriving
 * after a switch clears its own gateway's entry; `onlyRev` clears it only while it is still that
 * edit, so a late acknowledgement never clears a newer one.
 */
export function updatePinIntent(
  id: string,
  intent: null | PinIntent,
  { onlyRev, scope = activeGatewayScopeSuffix() }: { onlyRev?: number; scope?: string } = {}
): void {
  const stored = readPinIntents(scope)
  const next = { ...stored }

  if (onlyRev === undefined || stored[id]?.rev === onlyRev) {
    if (intent) {
      next[id] = intent
    } else {
      delete next[id]
    }
  }

  // Written through at once: the atom persists on its own listener, which a batch defers, and
  // a second edit in that batch would read storage without the first.
  writeKey(PIN_INTENTS_STORAGE_KEY + scope, intentCodec.encode(next))

  if (scope === activeGatewayScopeSuffix()) {
    $pinIntents.set(next)
  }
}

/** The intents storage holds for a gateway (default: the current one), other windows' included. */
export function readPinIntents(scope = activeGatewayScopeSuffix()): PinIntents {
  const raw = readKey(PIN_INTENTS_STORAGE_KEY + scope)

  if (raw !== null) {
    try {
      return intentCodec.decode(raw)
    } catch {
      // A malformed copy: keep this window's.
    }
  }

  return scope === activeGatewayScopeSuffix() ? $pinIntents.get() : {}
}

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
export const $pinnedSessionIds = connectionScopedAtom(SIDEBAR_PINNED_STORAGE_KEY, [] as string[], Codecs.stringArray, {
  includeProfile: false
})

type PinIntentSink = (id: string, pinned: boolean) => void

let pinIntentSink: null | PinIntentSink = null
let quiet = 0

/** The pin sync journals the user's edits; without it (no sync running) nothing is kept. */
export function setPinIntentSink(sink: null | PinIntentSink): void {
  pinIntentSink = sink
}

/** Move the pin set to match what the gateway holds (a page's pin, a gone chat): no intent. */
export function withoutPinIntent(change: () => void): void {
  quiet += 1

  try {
    change()
  } finally {
    quiet -= 1
  }
}

// Every other write to the pin set is the user's own pin or unpin (the sidebar, a drag, the SDK),
// so it is journaled here, at the write, before any listener runs: nanostores may queue those
// (batch), and by then nothing tells the user's edit from the app's. A rescope loading another
// gateway's stored pins is no edit either: those are a cache the server answers for.
const writePinnedSessionIds = $pinnedSessionIds.set.bind($pinnedSessionIds)

$pinnedSessionIds.set = (next: string[]) => {
  const previous = $pinnedSessionIds.get()

  if (pinIntentSink && !quiet && !isLoadingScopedValue($pinnedSessionIds)) {
    const before = new Set(previous)
    const after = new Set(next)
    next.filter(id => !before.has(id)).forEach(id => pinIntentSink?.(id, true))
    previous.filter(id => !after.has(id)).forEach(id => pinIntentSink?.(id, false))
  }

  writePinnedSessionIds(next)
}

/** Undo can finish after a switch. Merge into that gateway's latest order without rescoping the window. */
export function restoreInactivePin(suffix: string, id: string, index: number) {
  const key = SIDEBAR_PINNED_STORAGE_KEY + suffix
  persistStringArray(key, insertUniqueId(storedStringArray(key), id, index))
}
