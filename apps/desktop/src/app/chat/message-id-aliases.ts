import type { AppendMessage, ThreadMessage } from '@assistant-ui/react'
import { createContext, useCallback, useRef, useState } from 'react'

/**
 * The id a transcript message is shown to assistant-ui under, kept across the
 * renderer id changes one message goes through.
 *
 * A live turn renders as `user-<uuid>` / `assistant-stream-*` rows, is bound to
 * its durable rows when it completes, then the stored re-read hands every row a
 * new renderer id (`<ts>-<index>-<role>`). assistant-ui binds each message
 * instance to its id, so that swap unmounted and remounted every message of the
 * turn in one commit: for a long agent run, hundreds of milliseconds of render,
 * markdown and layout at the moment the turn settles. A message keeps the id it
 * was first shown under while it shares a durable row (or, with no rows yet, its
 * own id) with a message of the previous build.
 *
 * Presented ids live only between the runtime repository and assistant-ui. The
 * session store, the backend and every id-shape reader (`isLiveTailRow`,
 * `isSyntheticRendererId`, rewind planning) keep the real ids: anything that
 * takes an id out of assistant-ui back to the app maps it through `realId`, and
 * anything matching a store id against the rendered DOM maps it through
 * `presentedId`.
 */
export class MessageIdAliases {
  private presentedByRow = new Map<number, string>()
  private presentedByReal = new Map<string, string>()
  private realByPresented = new Map<string, string>()
  private rowsByReal = new Map<string, readonly number[]>()

  /**
   * Presented ids for one build, indexed like `messages` (unique real ids, in
   * order). Idempotent per input, so a re-run render reads the same ids.
   */
  resolve(messages: readonly { id: string; rows: readonly number[] }[]): string[] {
    const realIds = new Set(messages.map(message => message.id))
    const presentedByRow = new Map<number, string>()
    const presentedByReal = new Map<string, string>()
    const realByPresented = new Map<string, string>()
    const rowsByReal = new Map<string, readonly number[]>()

    const presented = messages.map(({ id, rows }) => {
      const carried = this.carried(id, rows)
      // Never present another message's real id: then `realId` and
      // `presentedId` are each unambiguous for every id of the build.
      const shown = carried && carried !== id && !realIds.has(carried) && !realByPresented.has(carried) ? carried : id

      presentedByReal.set(id, shown)
      realByPresented.set(shown, id)
      rowsByReal.set(id, rows)

      for (const row of rows) {
        if (!presentedByRow.has(row)) {
          presentedByRow.set(row, shown)
        }
      }

      return shown
    })

    this.presentedByRow = presentedByRow
    this.presentedByReal = presentedByReal
    this.realByPresented = realByPresented
    this.rowsByReal = rowsByReal

    return presented
  }

  // A durable row outranks an id: a stored row's renderer id is its timestamp
  // and page position, so a slid page can hand the same id to a different row.
  // An id carries only while the rows it stood for still agree.
  private carried(id: string, rows: readonly number[]): string | undefined {
    const byRow = rows.map(row => this.presentedByRow.get(row)).find(shown => shown !== undefined)

    if (byRow !== undefined) {
      return byRow
    }

    const previousRows = this.rowsByReal.get(id)
    const agrees =
      previousRows !== undefined &&
      (previousRows.length === 0 || rows.length === 0 || previousRows.some(row => rows.includes(row)))

    return agrees ? this.presentedByReal.get(id) : undefined
  }

  /** The store id behind an id assistant-ui handed out (itself when not aliased). */
  realId(presented: string): string {
    return this.realByPresented.get(presented) ?? presented
  }

  /** The id assistant-ui shows a store message under (itself when not aliased). */
  presentedId(real: string): string {
    return this.presentedByReal.get(real) ?? real
  }

  /** Forget every alias: another session's rows must never inherit this one's ids. */
  reset(): void {
    this.presentedByRow = new Map()
    this.presentedByReal = new Map()
    this.realByPresented = new Map()
    this.rowsByReal = new Map()
  }
}

/** The transcript's alias ledger. A stable object: reading it never re-renders. */
export const MessageIdAliasContext = createContext<Pick<MessageIdAliases, 'presentedId' | 'realId'>>({
  presentedId: id => id,
  realId: id => id
})

interface AliasedCallbacks {
  onEdit: (message: AppendMessage) => Promise<void>
  onReload: (parentId: string | null) => Promise<void>
  onThreadMessagesChange: (messages: readonly ThreadMessage[]) => void
}

/**
 * The runtime boundary's alias ledger, scoped to one stored session, and the
 * runtime callbacks mapped back to the store's real ids.
 */
export function useMessageIdAliases(storedId: string | null, callbacks: AliasedCallbacks) {
  const [aliases] = useState(() => new MessageIdAliases())
  const sessionRef = useRef(storedId)

  // A session switch forgets the aliases before the next build: another
  // session's durable rows must never inherit this one's presented ids. A
  // draft gaining its stored id is the same transcript and keeps them.
  if (storedId && storedId !== sessionRef.current) {
    if (sessionRef.current) {
      aliases.reset()
    }

    sessionRef.current = storedId
  }

  const { onEdit, onReload, onThreadMessagesChange } = callbacks
  const realId = useCallback((id: string | null) => (id === null ? null : aliases.realId(id)), [aliases])

  const setThreadMessages = useCallback(
    (next: readonly ThreadMessage[]) =>
      onThreadMessagesChange(
        next.map(message => {
          const id = aliases.realId(message.id)

          return id === message.id ? message : ({ ...message, id } as ThreadMessage)
        })
      ),
    [aliases, onThreadMessagesChange]
  )

  const editMessage = useCallback(
    (message: AppendMessage) =>
      onEdit({ ...message, parentId: realId(message.parentId), sourceId: realId(message.sourceId) }),
    [onEdit, realId]
  )

  const reloadMessage = useCallback((parentId: string | null) => onReload(realId(parentId)), [onReload, realId])

  return { aliases, editMessage, reloadMessage, setThreadMessages }
}
