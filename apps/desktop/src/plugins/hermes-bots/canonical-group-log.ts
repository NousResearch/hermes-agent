import { type RefObject, useRef } from 'react'

import type { CanonicalGroupEvent } from './canonical-group-history'

/** The most events a gateway answers in one groups.log page (its limit since group chats shipped). */
const LOG_PAGE = 500
/** A longer room opens on this many newest events while the rest loads. */
const LOG_TAIL = 200

interface LogPage { events: CanonicalGroupEvent[]; has_more?: boolean }
export type ReadLogPage = (sinceSeq: number, limit: number) => Promise<LogPage>

/** The log a room view holds: consecutive events of one authority epoch, ending at its cursor. */
export interface AppliedLog { epoch?: number; log: CanonicalGroupEvent[] }

/** Whether `events` starts at the room's first event. Until it does, whatever needs an earlier event (round,
 *  outcomes, a pause's count) is unknown, never guessed. */
export const isWholeLog = (events: readonly { seq: number }[]) => (events[0]?.seq ?? 1) <= 1

/** Where a first read starts: at 0 when one page holds the room (or its length is unknown), else near the end. */
export const firstReadCursor = (latest?: number) => latest !== undefined && latest > LOG_PAGE ? latest - LOG_TAIL : 0

/** The events of one groups.log page read after `cursor`, or null when the page would leave a hole. The log
 *  is append-only with one seq per event, so a page applies only from cursor+1 on: an event the view already
 *  holds is skipped, and a gap is refused, so the view never has a hole. */
export function roomLogPageAfter<T extends { seq: number }>(cursor: number, page: readonly T[]): null | T[] {
  const fresh = page.filter(event => event.seq > cursor)

  return fresh.every((event, index) => event.seq === cursor + index + 1) ? fresh : null
}

/** The log pages after `cursor`, each validated to start right after the last: collected, then joined onto
 *  the applied log once instead of recopied per page. */
export async function readLogAfter(readPage: ReadLogPage, cursor: number, invalidCursor: string) {
  const pages: CanonicalGroupEvent[][] = []

  for (;;) {
    const page = await readPage(cursor, LOG_PAGE)
    const fresh = roomLogPageAfter(cursor, page.events)

    // A hole, or a page that says there is more but brings nothing: the cursor cannot move.
    if (!fresh || (page.has_more && !fresh.length)) {throw new Error(invalidCursor)}

    if (fresh.length) {
      pages.push(fresh)
      cursor = fresh[fresh.length - 1].seq
    }

    if (!page.has_more) {return pages}
  }
}

interface BackfillOptions {
  alive: RefObject<boolean>
  applied: RefObject<AppliedLog>
  invalidCursor: string
  onFilled: (log: CanonicalGroupEvent[]) => void
  readPage: ReadLogPage
}

/** Loads the events before a tail that opened first and joins them on in one step. It runs beside the room's own
 *  reads, so sends, replies and status never wait for it. A failed run rejects; the next one resumes. */
export function useLogBackfill({ alive, applied, invalidCursor, onFilled, readPage }: BackfillOptions) {
  const running = useRef(false)
  const older = useRef<{ before?: CanonicalGroupEvent; events: CanonicalGroupEvent[] }>({ events: [] })

  return async () => {
    if (running.current) {return}
    running.current = true

    try {
      while (alive.current && !isWholeLog(applied.current.log)) {
        const before = applied.current.log[0]

        // Another first event is another log (the room was re-hosted): nothing read for the old one counts.
        if (older.current.before !== before) {older.current = { before, events: [] }}
        const { events } = older.current
        const cursor = events.at(-1)?.seq ?? 0
        const fresh = roomLogPageAfter(cursor, (await readPage(cursor, Math.min(LOG_PAGE, before.seq - 1 - cursor))).events)

        if (!alive.current || applied.current.log[0] !== before) {continue}

        if (!fresh?.length) {throw new Error(invalidCursor)}
        events.push(...fresh)

        if (events[events.length - 1].seq === before.seq - 1) {
          applied.current = { ...applied.current, log: events.concat(applied.current.log) }
          older.current = { events: [] }
          onFilled(applied.current.log)
        }
      }
    } finally {
      running.current = false
    }
  }
}
