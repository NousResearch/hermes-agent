import { activeGatewayScopeSuffix, connectionScopedAtom, isLoadingScopedValue } from '@/lib/connection-scoped'
import { Codecs } from '@/lib/persisted'
import { readKey, storedStringArray, writeKey } from '@/lib/storage'

const SIDEBAR_PINNED_STORAGE_KEY = 'hermes.desktop.pinnedSessions'
const PIN_INTENTS_STORAGE_KEY = 'hermes.desktop.pinIntents'

/** The pins saved for every gateway this app has shown, each list in the order it was kept in. */
export function savedPinLists(): string[][] {
  const keys: string[] = []

  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)

      if (key?.startsWith(SIDEBAR_PINNED_STORAGE_KEY)) {
        keys.push(key)
      }
    }
  } catch {
    // Storage is blocked: there is nothing saved to carry over.
  }

  return keys.map(storedStringArray)
}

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
  /** The edit targets the primary pool — a row with no connection tag — not the gateway in front.
   *  Kept apart from a named `connectionId` so the write keeps routing through the primary (and its
   *  per-profile remote override) instead of the foreground gateway or a literal `local`. */
  primaryRoute?: true
}

export type PinIntents = Record<string, PinIntent>

/** A NUL never appears in a session id, so it can separate the id from its owner. */
const PIN_INTENT_OWNER_SEPARATOR = '\u0000'

/** The journal key one edit lives under. The bare session id names this window's own scope and is
 *  the format earlier releases wrote, so existing entries stay readable. An edit of a same-id copy
 *  on another machine or profile is owner-qualified: machine B's and machine C's copies of one id
 *  then keep separate intents instead of overwriting — or skipping — each other (#148392). */
export function pinIntentKey(id: string, owner?: { connectionId?: null | string; profile?: null | string }): string {
  const connectionId = owner?.connectionId?.trim() || ''
  const profile = owner?.profile?.trim() || ''

  if (!connectionId && !profile) {
    return id
  }

  return [id, connectionId, profile].join(PIN_INTENT_OWNER_SEPARATOR)
}

/** The session id a journal key targets, whatever owner it was qualified with. */
export function pinIntentSessionId(key: string): string {
  const separator = key.indexOf(PIN_INTENT_OWNER_SEPARATOR)

  return separator === -1 ? key : key.slice(0, separator)
}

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
        ...(intent.routeLocked === true ? { routeLocked: true as const } : {}),
        ...(intent.primaryRoute === true ? { primaryRoute: true as const } : {})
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

/** The row an explicit pin edit belongs to: the journal names its owner, so a replay writes that
 *  chat (and machine), not a same-id one in whatever profile is ambient at replay time. */
export interface PinIntentRow {
  connection_id?: null | string
  id: string
  profile?: null | string
}

type PinIntentSink = (id: string, pinned: boolean, row?: PinIntentRow) => void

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
