// Local changes not yet confirmed by the machine's store, kept across reloads:
// a change made right before the tab reloads or closes must still win over the
// older store value on the next load, and be written then. One outbox PER TAB
// (its id rides in sessionStorage, which survives a reload): same-origin tabs
// share localStorage, and one shared outbox let each tab overwrite the others'
// unsent changes. A tab that closed with changes unsent (inside the debounce,
// offline, during a lock retry) leaves its outbox behind: the next tab of this
// origin adopts it once its owner is gone, so the change is still written and
// the key is removed (#145536 re-review). Each change keeps the value it was
// made on (`bases`), so whoever sends it rebases it onto the store's current
// value instead of writing it whole. Not shared keys themselves.
import { parseList, parseRecord, rebaseWrite } from '../../../../shared/src/ui-preferences-merge'

import { isSharedPreferenceKey } from './keys'

const OUTBOX_PREFIX = 'hermes:ui-preferences:outbox:'
const TAB_KEY = 'hermes:ui-preferences:tab'
// A live tab with unsent changes re-stamps its outbox this often. A hidden
// tab's timers can be throttled to once a minute, so an owner counts as gone
// only well past that, or once its page was hidden for good (`closed`).
export const OUTBOX_HEARTBEAT_MS = 10_000
const OUTBOX_DEAD_MS = 90_000

interface OutboxDoc {
  /** The tab taking this outbox over: it re-reads the mark before sending,
   *  and the owner, seeing it, stops sending (one sender per change). */
  adopter?: string
  bases: Record<string, null | string>
  beat: number
  closed?: boolean
  /** Record entries each change fills only where the store has none (a
   *  migration), kept so a reload still cannot overwrite a newer answer. */
  fillFields?: Record<string, string[]>
  values: Record<string, null | string>
}

/** Unsent changes, the value each was made on, and their fill-only entries. */
export interface Outbox {
  bases: Map<string, null | string>
  fillFields: Map<string, string[]>
  values: Map<string, null | string>
}

let outboxKey: null | string = null
// Set once the page is going away (pagehide), cleared if it comes back from the
// back/forward cache: every save from then on marks the outbox closed, since
// pagehide and visibilitychange fire in either order and a send in flight may
// still settle.
let pageClosing = false
// True while this tab's last save stored unsent changes: only then does a
// missing outbox mean another tab took it (not full or blocked storage).
let outboxHeld = false

function readRaw(key: string): null | string {
  try {
    return window.localStorage.getItem(key)
  } catch {
    return null
  }
}

function writeRaw(key: string, value: null | string) {
  try {
    if (value === null) {
      window.localStorage.removeItem(key)
    } else {
      window.localStorage.setItem(key, value)
    }
  } catch {
    // Storage is best-effort.
  }
}

function parseOutbox(raw: null | string): null | OutboxDoc {
  try {
    const doc = JSON.parse(raw ?? 'null') as null | Partial<OutboxDoc>
    const values = doc?.values

    if (!doc || !values || typeof values !== 'object' || Array.isArray(values)) {
      return null
    }

    const entries = (record: unknown) =>
      Object.fromEntries(
        Object.entries(record && typeof record === 'object' ? record : {}).filter(
          (entry): entry is [string, null | string] =>
            isSharedPreferenceKey(entry[0]) && (entry[1] === null || typeof entry[1] === 'string')
        )
      )

    const fillFields =
      doc.fillFields && typeof doc.fillFields === 'object' && !Array.isArray(doc.fillFields)
        ? Object.fromEntries(
            Object.entries(doc.fillFields).flatMap(([name, fields]) =>
              isSharedPreferenceKey(name) && Array.isArray(fields)
                ? [[name, fields.filter((field): field is string => typeof field === 'string')] as const]
                : []
            )
          )
        : {}

    return {
      ...(typeof doc.adopter === 'string' && { adopter: doc.adopter }),
      bases: entries(doc.bases),
      beat: typeof doc.beat === 'number' ? doc.beat : 0,
      closed: doc.closed === true,
      ...(Object.keys(fillFields).length > 0 && { fillFields }),
      values: entries(values)
    }
  } catch {
    return null
  }
}

function outboxKeys(): string[] {
  const keys: string[] = []

  try {
    for (let index = 0; index < window.localStorage.length; index += 1) {
      const key = window.localStorage.key(index)

      if (key?.startsWith(OUTBOX_PREFIX)) {
        keys.push(key)
      }
    }
  } catch {
    // Restricted storage reads as empty.
  }

  return keys
}

/** Claim another load's outbox and remove it: mark this tab as adopter, then
 *  re-read. Null when it is gone or another tab (or its owner, re-saving)
 *  wrote after the mark: that one sends it, not this tab. */
function takeOutbox(key: string): null | OutboxDoc {
  const doc = parseOutbox(readRaw(key))

  if (!doc) {
    writeRaw(key, null)

    return null
  }

  writeRaw(key, JSON.stringify({ ...doc, adopter: outboxKey }))
  const claimed = parseOutbox(readRaw(key))

  if (claimed?.adopter !== outboxKey) {
    return null
  }

  writeRaw(key, null)

  return claimed
}

/**
 * Take over the outboxes of this origin's tabs that are gone, oldest first so
 * a later change to a key wins, and remove them. An entry is taken only while
 * this origin's cache still holds its value: anything since (an edit here, a
 * newer store value a live tab adopted) superseded it.
 */
export function adoptOrphanedOutboxes(): Outbox {
  const now = Date.now()
  const own = outboxKey

  const orphans = outboxKeys()
    .filter(key => key !== own)
    .map(key => ({ doc: parseOutbox(readRaw(key)), key }))
    .filter(({ doc }) => !doc || doc.closed || now - doc.beat > OUTBOX_DEAD_MS)
    .sort((left, right) => (left.doc?.beat ?? 0) - (right.doc?.beat ?? 0))

  const adopted: Outbox = { bases: new Map(), fillFields: new Map(), values: new Map() }

  for (const { key } of orphans) {
    const doc = takeOutbox(key)

    for (const [name, value] of Object.entries(doc?.values ?? {})) {
      if (readRaw(name) === value) {
        mergeEntry(adopted, doc as OutboxDoc, name)
      }
    }
  }

  return adopted
}

/** One window's unsent change for a key: its value, the value it was made on, and the record
 *  entries it only fills (a migration). */
export interface PendingChange {
  base: null | string
  fillFields: readonly string[]
  value: null | string
}

/** A side's explicit edit of *field*: it moved from that side's own base and is not fill-only
 *  there. */
function editedField(change: PendingChange, field: string): boolean {
  if (change.fillFields.includes(field)) {
    return false
  }

  return parseRecord(change.base)?.[field] !== parseRecord(change.value)?.[field]
}

const sameJson = (left: unknown, right: unknown) => JSON.stringify(left) === JSON.stringify(right)
const keyOf = (value: unknown) => JSON.stringify(value)

/** Records: a property the incoming change edited keeps the value IT started from, everything else
 *  keeps this window's base. A null base reads as an empty record (a first write). */
function mergedRecordBase(held: PendingChange, incoming: PendingChange): null | string {
  const base = { ...(parseRecord(incoming.base) ?? {}) }
  const value = parseRecord(incoming.value) ?? {}
  const merged: Record<string, unknown> = { ...(parseRecord(held.base) ?? {}) }

  for (const name of new Set([...Object.keys(base), ...Object.keys(value)])) {
    if (sameJson(base[name], value[name])) {
      continue
    }

    if (Object.hasOwn(base, name)) {
      merged[name] = base[name]
    } else {
      delete merged[name]
    }
  }

  if (held.base === null && incoming.base === null && Object.keys(merged).length === 0) {
    return null
  }

  return JSON.stringify(merged)
}

/** Lists: items the incoming change added leave the merged base, items it removed come back. */
function mergedListBase(held: PendingChange, incoming: PendingChange): null | string {
  const base = parseList(incoming.base) ?? []
  const value = parseList(incoming.value) ?? []
  const baseKeys = new Set(base.map(keyOf))
  const valueKeys = new Set(value.map(keyOf))
  const merged = (parseList(held.base) ?? []).filter(item => {
    const key = keyOf(item)

    return baseKeys.has(key) || !valueKeys.has(key)
  })

  for (const item of base) {
    const key = keyOf(item)

    if (!valueKeys.has(key) && !merged.some(entry => keyOf(entry) === key)) {
      merged.push(item)
    }
  }

  if (held.base === null && incoming.base === null && merged.length === 0) {
    return null
  }

  return JSON.stringify(merged)
}

/** The base the merged change was made on. Whatever the incoming change touched keeps the value it
 *  started from — rebasing the merge later must still see that edit — and everything else keeps
 *  this window's base. */
function mergeBase(held: PendingChange, incoming: PendingChange): null | string {
  const recordBases = [held.base, incoming.base].every(raw => raw === null || parseRecord(raw) !== null)
  const listBases = [held.base, incoming.base].every(raw => raw === null || parseList(raw) !== null)

  if (parseRecord(held.value) && parseRecord(incoming.value) && recordBases) {
    return mergedRecordBase(held, incoming)
  }

  if (parseList(held.value) && parseList(incoming.value) && listBases) {
    return mergedListBase(held, incoming)
  }

  return incoming.base
}

/** Two unsent changes for one key, as a reload or a live hand-off joins them: an explicit delete
 *  wins, a JSON record merges per property (the incoming change rebased from its own base onto the
 *  held value, its fill-only entries never overwriting an explicit edit), and an entry stays
 *  fill-only only while neither side edited it — an untouched migration survives a neighbouring
 *  toggle (#167887 review). */
export function mergePending(
  held: PendingChange,
  incoming: PendingChange
): { base: null | string; fillFields: string[]; value: null | string } {
  // The incoming change is the newer one: its delete wins, and its choice beats an older reset.
  if (incoming.value === null) {
    return { base: incoming.base, fillFields: [], value: null }
  }

  if (held.value === null) {
    return { base: incoming.base, fillFields: [...new Set(incoming.fillFields)], value: incoming.value }
  }

  const fillFields = [...new Set([...held.fillFields, ...incoming.fillFields])].filter(
    field => !editedField(held, field) && !editedField(incoming, field)
  )

  const value =
    held.value === incoming.value
      ? incoming.value
      : rebaseWrite(incoming.base, held.value, incoming.value, new Set(incoming.fillFields))

  return { base: mergeBase(held, incoming), fillFields, value }
}

/** One key's entry from another tab or an earlier load, merged into this outbox. */
function mergeEntry(into: Outbox, doc: OutboxDoc, name: string) {
  const incoming: PendingChange = {
    base: doc.bases[name] ?? null,
    fillFields: doc.fillFields?.[name] ?? [],
    value: doc.values[name] ?? null
  }

  // The adopted entry matched the shared cache, so it is what this origin last showed. The previous
  // load is merged last, not necessarily written last, and a reset and a choice have no fields to
  // combine: keep the entry the cache agrees with.
  if (into.values.has(name) && (into.values.get(name) === null || incoming.value === null)) {
    return
  }

  const merged = into.values.has(name)
    ? mergePending(
        {
          base: into.bases.get(name) ?? null,
          fillFields: into.fillFields.get(name) ?? [],
          value: into.values.get(name) ?? null
        },
        incoming
      )
    : { base: incoming.base, fillFields: [...new Set(incoming.fillFields)], value: incoming.value }

  into.values.set(name, merged.value)

  if (merged.fillFields.length > 0) {
    into.fillFields.set(name, merged.fillFields)
  } else {
    into.fillFields.delete(name)
  }

  // The merged base carries the value each side's edit started from, so rebasing it onto the
  // store later keeps both edits.
  into.bases.set(name, merged.base)
}

/** True when this tab's unsent changes were taken over by another tab (its
 *  outbox is gone or carries another adopter): it must not send them. */
export function outboxTakenOver(): boolean {
  const doc = parseOutbox(readRaw(claimOutboxKey()))

  const taken = doc ? doc.adopter !== undefined && doc.adopter !== outboxKey : outboxHeld

  // Reported once: changes saved after this are this tab's again.
  outboxHeld = outboxHeld && !taken

  return taken
}

/** Keys another tab of this origin changed and has not stored yet: its edit
 *  is newer than the store's value, so no tab adopts the older value over it
 *  in the cache they share (and the orphan stays adoptable). */
export function siblingPendingKeys(): Set<string> {
  const own = claimOutboxKey()

  return new Set(
    outboxKeys()
      .filter(key => key !== own)
      .flatMap(key => Object.keys(parseOutbox(readRaw(key))?.values ?? {}))
  )
}

/** This tab's outbox key, claimed once per page load. The previous load of this
 *  tab (same sessionStorage) hands its unsent changes over, and the outboxes
 *  of tabs that are gone join them. */
export function claimOutboxKey(): string {
  if (outboxKey) {
    return outboxKey
  }

  const id = `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`
  let previous: null | string = null

  try {
    previous = window.sessionStorage.getItem(TAB_KEY)
    window.sessionStorage.setItem(TAB_KEY, id)
  } catch {
    // No sessionStorage: this load's outbox is still its own.
  }

  outboxKey = `${OUTBOX_PREFIX}${id}`
  const carried = previous ? takeOutbox(`${OUTBOX_PREFIX}${previous}`) : null
  const outbox = adoptOrphanedOutboxes()

  for (const name of Object.keys(carried?.values ?? {})) {
    mergeEntry(outbox, carried as OutboxDoc, name)
  }

  saveOutbox(outbox.values, { bases: outbox.bases, fillFields: outbox.fillFields })

  return outboxKey
}

export function readOutbox(): Outbox {
  const doc = parseOutbox(readRaw(claimOutboxKey()))

  return {
    bases: new Map(Object.entries(doc?.bases ?? {})),
    fillFields: new Map(Object.entries(doc?.fillFields ?? {})),
    values: new Map(Object.entries(doc?.values ?? {}))
  }
}

/** Store this tab's unsent changes (and the value each was made on) with a
 *  fresh liveness stamp; `closed` once the page is going away, so the next
 *  tab need not wait for the stamp to age. */
export function saveOutbox(
  pending: ReadonlyMap<string, null | string>,
  {
    bases = new Map(),
    closed = pageClosing,
    fillFields = new Map()
  }: {
    bases?: ReadonlyMap<string, null | string>
    closed?: boolean
    fillFields?: ReadonlyMap<string, string[]>
  } = {}
) {
  const key = claimOutboxKey()

  const filled = Object.fromEntries(
    [...fillFields].filter(([name, fields]) => pending.has(name) && fields.length > 0)
  )

  const doc: OutboxDoc = {
    bases: Object.fromEntries([...bases].filter(([name]) => pending.has(name))),
    beat: Date.now(),
    ...(closed && { closed }),
    ...(Object.keys(filled).length > 0 && { fillFields: filled }),
    values: Object.fromEntries(pending)
  }

  writeRaw(key, pending.size === 0 ? null : JSON.stringify(doc))
  outboxHeld = pending.size > 0 && readRaw(key) !== null
}

/** Heartbeat and page-lifecycle hooks for one running sync. `touch()` after
 *  every outbox save arms the heartbeat (`onOrphans`: adopt, re-stamp, touch)
 *  while the outbox holds changes, and only then: an idle tab runs no timer.
 *  Another tab's outbox saved as `closed` is an orphan the moment its page goes. */
export function watchOutbox({
  hasPending,
  onLeave,
  onOrphans,
  onReturn
}: {
  hasPending: () => boolean
  onLeave: () => void
  onOrphans: () => void
  onReturn: () => void
}): { stop: () => void; touch: () => void } {
  let timer: null | ReturnType<typeof setTimeout> = null

  const touch = () => {
    if (timer === null && hasPending()) {
      timer = setTimeout(() => {
        timer = null
        onOrphans()
      }, OUTBOX_HEARTBEAT_MS)
    }
  }

  const hide = () => {
    pageClosing = true
    onLeave()
  }

  const show = () => {
    pageClosing = false
    onReturn()
  }

  const visibility = () => {
    if (document.visibilityState === 'hidden') {
      onLeave()
    }
  }

  const storage = (event: StorageEvent) => {
    if (event.key?.startsWith(OUTBOX_PREFIX) && event.key !== outboxKey && parseOutbox(event.newValue)?.closed) {
      onOrphans()
    }
  }

  window.addEventListener('pagehide', hide)
  window.addEventListener('pageshow', show)
  window.addEventListener('storage', storage)
  document.addEventListener('visibilitychange', visibility)

  return {
    stop: () => {
      if (timer !== null) {
        clearTimeout(timer)
      }

      window.removeEventListener('pagehide', hide)
      window.removeEventListener('pageshow', show)
      window.removeEventListener('storage', storage)
      document.removeEventListener('visibilitychange', visibility)
    },
    touch
  }
}
