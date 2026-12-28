import { type RefObject, useRef, useState } from 'react'

import type { CanonicalGroupEvent } from './canonical-group-history'

/** The most events a gateway answers in one groups.log page (its limit since group chats shipped). */
const LOG_PAGE = 500
/** A longer room opens on this many newest events while the rest loads. */
const LOG_TAIL = 200

interface LogPage {
  events: CanonicalGroupEvent[]
  has_more?: boolean
}
export type ReadLogPage = (sinceSeq: number, limit: number) => Promise<LogPage>

/** The log a room view holds: consecutive events of one authority epoch, ending at its cursor. `replaced` says the
 *  gateway no longer has this log, so the next read starts again. */
export interface AppliedLog {
  epoch?: number
  log: CanonicalGroupEvent[]
  replaced?: true
}

/** Whether `events` starts at the room's first event. Until it does, whatever needs an earlier event (round,
 *  outcomes, a pause's count) is unknown, never guessed. */
export const isWholeLog = (events: readonly { seq: number }[]) => (events[0]?.seq ?? 1) <= 1

/** Where a first read starts: at 0 when one page holds the room (or its length is unknown), else near the end. */
function firstReadCursor(latest?: number) {
  if (latest === undefined || latest <= LOG_PAGE) {
    return 0
  }
  const older = latest - LOG_TAIL
  // Older pages overlap by one event (readPageAfter). The tail takes the few events that would cost one page more.
  const step = LOG_PAGE - 1
  const left = older % step

  return left <= older / step ? older - left : older
}

/** The events of one groups.log page read after `cursor`, or null when the page would leave a hole. The log
 *  is append-only with one seq per event, so a page applies only from cursor+1 on: an event the view already
 *  holds is skipped, and a gap is refused, so the view never has a hole. */
export function roomLogPageAfter<T extends { seq: number }>(cursor: number, page: readonly T[]): null | T[] {
  const fresh = page.filter(event => event.seq > cursor)

  return fresh.every((event, index) => event.seq === cursor + index + 1) ? fresh : null
}

const sameEvent = (one: CanonicalGroupEvent | undefined, other: CanonicalGroupEvent) =>
  JSON.stringify(one) === JSON.stringify(other)

/** The events of one groups.log page after `last` (or, with nothing read yet, after `start`), or null when the room
 *  has another log by now: restored from a backup, cleared, re-hosted. Fitting seqs do not tell, so the page is asked
 *  to begin with `last` itself. The gateway only ever appends events, each with its own id and time, so a log that
 *  holds `last` byte for byte also holds everything before it. */
async function readPageAfter(
  readPage: ReadLogPage,
  last: CanonicalGroupEvent | undefined,
  start: number,
  invalidCursor: string,
  limit = LOG_PAGE
) {
  const { events, has_more: more } = await readPage(last ? last.seq - 1 : start, limit)

  if (last && !sameEvent(events[0], last)) {
    return null
  }
  const fresh = roomLogPageAfter(last?.seq ?? start, events)

  // A hole, or a page that says there is more but brings nothing: the cursor cannot move.
  if (!fresh || (more && !fresh.length)) {
    throw new Error(invalidCursor)
  }

  return { fresh, more }
}

/** The log pages after `last` or `start`, each proven to continue the one before: collected, then joined onto the
 *  applied log once instead of recopied per page. Null when the log was replaced on the way. */
async function readLogAfter(
  readPage: ReadLogPage,
  last: CanonicalGroupEvent | undefined,
  start: number,
  invalidCursor: string
) {
  const pages: CanonicalGroupEvent[][] = []

  for (;;) {
    const page = await readPageAfter(readPage, last, start, invalidCursor)

    if (!page) {
      return null
    }

    if (page.fresh.length) {
      pages.push(page.fresh)
    }
    last = page.fresh.at(-1) ?? last

    if (!page.more) {
      return pages
    }
  }
}

/** How many events the kept logs may hold together. */
const KEPT_EVENTS = 20_000
/** The logs this window has read, by room key, longest unused first. */
export const keptLogs = new Map<string, AppliedLog>()

/** Holds a room's log for its next open in this window, dropping the longest-unused rooms over the limit. A room
 *  over the limit by itself is not held: it would push every other one out. */
export function keepRoomLog(roomKey: string, applied: AppliedLog) {
  keptLogs.delete(roomKey)

  if (applied.log.length && applied.log.length <= KEPT_EVENTS) {
    keptLogs.set(roomKey, applied)
  }
  let held = [...keptLogs.values()].reduce((sum, { log }) => sum + log.length, 0)

  for (const [key, { log }] of keptLogs) {
    if (held <= KEPT_EVENTS) {
      break
    }
    keptLogs.delete(key)
    held -= log.length
  }
}

/** The log a room view applies to. A room this window opened before starts from the log it had read then, unshown
 *  until its first read proves it. */
export function useAppliedLog(roomKey: string) {
  const [opened] = useState(() => keptLogs.get(roomKey))
  // Not inside the returned object: the React Compiler caches that, and the hooks in it, after the first render.
  const applied = useRef<AppliedLog>(opened ?? { log: [] })
  const unproven = useRef(!!opened)

  return { applied, unproven }
}

/** Reads the page after a kept log beside groups.state, so proving that log adds no round trip. Null when the room
 *  has another log, or is more than one page ahead: it then opens like a new one. */
export const proveKeptLog = (readPage: ReadLogPage, { log }: AppliedLog, invalidCursor: string) =>
  readPageAfter(readPage, log.at(-1), 0, invalidCursor)
    .then(page => (page && !page.more ? [page.fresh].filter(fresh => fresh.length) : null))
    .catch(() => null)

/** What a room's state adds to the log a view holds: whether that log still counts, and the pages after it. `kept`
 *  is the proof of a log from an earlier view, absent for the view's own. */
export async function readNewEvents(
  readPage: ReadLogPage,
  base: AppliedLog,
  room: { authority_epoch?: number; latest_seq?: number; updated_at?: number },
  invalidCursor: string,
  kept?: ReturnType<typeof proveKeptLog>
): Promise<{ continues: boolean; pages: CanonicalGroupEvent[][] }> {
  const { authority_epoch: epoch, latest_seq: latest, updated_at: updatedAt } = room
  const last = base.log.at(-1)

  // The log only grows within one authority epoch. A new epoch (the room re-hosted) or a log behind the view
  // starts it again, even when the new log is as long as the old.
  if (last && !base.replaced && epoch === base.epoch && (latest ?? Infinity) >= last.seq) {
    // A state that names no event past the cursor (a status-only push, an idle backstop) reads no log page. Every
    // append stamps the room with its event's time, so another time on a log just as long means another log.
    // An append after the state read moves next_seq, so its own push (or the backstop) brings it.
    const unmoved = latest === last.seq && [undefined, last.created_at].includes(updatedAt)
    const pages = kept ? await kept : unmoved ? [] : await readLogAfter(readPage, last, 0, invalidCursor)

    if (pages) {
      return { continues: true, pages }
    }
  }

  const start = firstReadCursor(latest)
  const pages = latest === start ? [] : await readLogAfter(readPage, undefined, start, invalidCursor)

  // Replaced during this read: the retry finds one log.
  if (!pages || (start && !pages.length)) {
    throw new Error(invalidCursor)
  }

  return { continues: false, pages }
}

interface BackfillOptions {
  alive: RefObject<boolean>
  applied: RefObject<AppliedLog>
  describe: (error: unknown) => string
  invalidCursor: string
  onFilled: (log: CanonicalGroupEvent[]) => void
  /** Asks for another room read soon: this load failed, or found the log replaced. */
  onRetry: () => void
  readPage: ReadLogPage
}

/** Loads the events before a tail that opened first and joins them on in one step. It runs beside the room's own
 *  reads, so sends, replies and status never wait for it. A failed run is resumed by the next one; `error` stays
 *  until the missing events arrive or another log takes the tail's place, whatever else succeeds meanwhile. */
export function useLogBackfill({
  alive,
  applied,
  describe,
  invalidCursor,
  onFilled,
  onRetry,
  readPage
}: BackfillOptions) {
  const running = useRef(false)
  const older = useRef<{ before?: CanonicalGroupEvent; events: CanonicalGroupEvent[] }>({ events: [] })
  const [error, setError] = useState('')

  const fill = async () => {
    while (alive.current && !isWholeLog(applied.current.log)) {
      const before = applied.current.log[0]
      const current = () => alive.current && applied.current.log[0] === before

      // Another first event is another log (the room was replaced): nothing read, or failed, for the old one counts.
      if (older.current.before !== before) {
        older.current = { before, events: [] }
        setError('')
      }

      const { events } = older.current
      const last = events.at(-1)

      try {
        // Up to and including the tail's own first event, which proves the last page against the tail.
        const page = await readPageAfter(
          readPage,
          last,
          0,
          invalidCursor,
          Math.min(LOG_PAGE, before.seq - (last ? last.seq - 1 : 0))
        )

        if (!current()) {
          continue
        }
        const end = page?.fresh.at(-1)

        if (!page || !end || (end.seq === before.seq && !sameEvent(end, before))) {
          applied.current = { ...applied.current, replaced: true }
          older.current = { events: [] }

          return onRetry()
        }

        events.push(...page.fresh)

        if (end.seq === before.seq) {
          applied.current = { ...applied.current, log: events.slice(0, -1).concat(applied.current.log) }
          older.current = { events: [] }
          onFilled(applied.current.log)
        }
      } catch (failure) {
        if (!current()) {
          continue
        }
        setError(describe(failure))

        return onRetry()
      }
    }

    if (alive.current) {
      setError('')
    }
  }

  const backfill = async () => {
    if (running.current) {
      return
    }
    running.current = true
    await fill().finally(() => {
      running.current = false
    })
  }

  return { backfill, error }
}
