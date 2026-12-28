import { requireHistoryReads } from '@/api/history-reads'
import {
  getAllSessionMessages,
  getLatestSessionMessages,
  getSessionMessages,
  LATEST_SESSION_MESSAGES_LIMIT,
  type ProfileScope,
  TOOL_OUTPUT_PREVIEW_CHARS
} from '@/hermes'
import { isUnroutedRestPath } from '@/lib/gateway-rpc'
import type { SessionOwnerScope } from '@/store/session-request-router'
import type { SessionMessage } from '@/types/hermes'

import type { GatewayRequest } from './utils'

// History-only reads for the typed slash commands (#173070). A bare `session.resume` inlines the whole
// transcript (tens of MB in a long chat; an older gateway refuses it with 4130) and attaches a live session
// the caller only wanted to read. These go through the paginated REST transcript instead, routed to the
// session owner's connection + profile exactly like a session tile's read.

const OLDER_PAGE_CAP = 25

// Past this much JSON (mostly tool arguments `/history` never prints) the owner's bounded snapshot is quicker.
const HISTORY_READ_MAX_CHARS = 16_000_000

/** The REST read scope for a session owner: the owner's connection and the profile it actually stores
 *  under (`targetProfile` wins); a bare profile string or no owner stays ambient. */
export function ownerRestScope(owner: SessionOwnerScope): ProfileScope {
  return owner && typeof owner === 'object'
    ? { connectionId: owner.connectionId, profile: owner.targetProfile || owner.profile }
    : owner
}

/** A REST transcript row in the shape the gateway's `session.resume` snapshot used (`row_id`, `archived`):
 *  REST ships the durable id as `id` and marks compaction-archived rows `compacted && !active`. */
export function asSnapshotRow(row: SessionMessage): SessionMessage {
  const archived = Boolean(row.archived) || (Boolean(row.compacted) && !row.active)

  return {
    ...row,
    ...(row.row_id === undefined && row.id !== undefined ? { row_id: row.id } : {}),
    ...(archived ? { archived: true } : {})
  }
}

const COMPACTION_MARKERS = ['[CONTEXT COMPACTION', '[CONTEXT SUMMARY]:', '[END OF PRIOR CONTEXT']

/** A human-authored, live user turn a rewind may target (`split_user_originated_turn`): no display-only
 *  kind other than a typed /steer, a durable row id, not archived, not a compaction handoff carrier.
 *  The one predicate both the target pick (`userTurnFromEnd`) and the backward page search count by. */
export function isSelectableUserTurn(row: SelectableRow): boolean {
  return (
    row.role === 'user' &&
    (!row.display_kind || row.display_kind === 'steer') &&
    Number.isSafeInteger(row.row_id) &&
    !row.archived &&
    !(typeof row.content === 'string' && COMPACTION_MARKERS.some(marker => String(row.content).includes(marker)))
  )
}

export interface SelectableRow {
  archived?: unknown
  content?: unknown
  display_kind?: unknown
  role?: unknown
  row_id?: unknown
}

/** The bounded backward search ran out of its page budget before finding the requested turn. */
export class StoredHistorySearchExhaustedError extends Error {
  constructor() {
    super('Searched the most recent stored history without finding that many earlier turns; use a smaller count.')
    this.name = 'StoredHistorySearchExhaustedError'
  }
}

function tipSessionId(rows: readonly SessionMessage[]): string | undefined {
  let tip: SessionMessage | undefined

  for (const row of rows) {
    const id = row.row_id ?? row.id

    if (row.session_id && typeof id === 'number' && (!tip || id > (tip.row_id ?? tip.id ?? -1))) {
      tip = row
    }
  }

  return tip?.session_id
}

/** Mark rows of a rotated ancestor segment `archived`: a compression rotation leaves the parent's rows
 *  `active=1` under their own `session_id`, but only the live tip segment (the newest row's) is
 *  a valid rewind target; the owner refuses anything older. */
function markAncestorSegments(rows: SessionMessage[], tip = tipSessionId(rows)): SessionMessage[] {
  return tip ? rows.map(row => (row.session_id && row.session_id !== tip ? { ...row, archived: true } : row)) : rows
}

/** The live transcript a rewind derives its target from, newest page first, widened page by page only
 *  until it holds `minUserTurns` selectable turns. Read as the ACTIVE view (`include_compacted=false`):
 *  it keeps the live `model_only` micro-compaction rows the display view hides, and the live segment
 *  of a rotated lineage. A backend that does not advertise that view is refused
 *  (`HistoryReadsUnsupportedError`): it hides those rows, and the wrong turn would be rewound. Does not
 *  register a tail for "Show earlier" (that is the display view's). */
export async function readRecentStoredRows(
  storedSessionId: string,
  owner: SessionOwnerScope,
  minUserTurns: number
): Promise<SessionMessage[]> {
  const scope = ownerRestScope(owner)

  const read = (beforeCursor?: string) =>
    getSessionMessages(storedSessionId, scope, {
      includeCompacted: false,
      limit: LATEST_SESSION_MESSAGES_LIMIT,
      order: 'latest',
      toolPreviewChars: TOOL_OUTPUT_PREVIEW_CHARS,
      ...(beforeCursor ? { beforeCursor } : {})
    })

  let page = requireHistoryReads(await read())
  const newest = page.messages ?? []
  const tip = tipSessionId(newest)
  let rows = markAncestorSegments(newest, tip)
  const turns = () => rows.filter(row => isSelectableUserTurn(asSnapshotRow(row))).length

  for (let pages = 0; turns() < minUserTurns; pages += 1) {
    const { pagination } = page

    // Older rows of a rotated segment are archived, never a target: nothing older can help.
    if (!pagination?.has_more || !pagination.next_cursor || rows.some(row => row.archived)) {
      return rows
    }

    if (pages >= OLDER_PAGE_CAP) {
      throw new StoredHistorySearchExhaustedError()
    }

    page = await read(pagination.next_cursor)

    if (!page.messages?.length) {
      return rows
    }

    rows = [...markAncestorSegments(page.messages, tip), ...rows]
  }

  return rows
}

/** Read stored history, falling back to the legacy sidecar's own `session.resume` snapshot only when
 *  the REST route is missing AND the connection is not canonical (never a bare resume on a canonical
 *  gateway: it inlines the whole transcript). */
export async function readWithLegacyResumeFallback(
  read: () => Promise<SessionMessage[]>,
  fallback: { canonical: boolean; requestGateway: GatewayRequest; sessionId: string }
): Promise<SessionMessage[]> {
  try {
    return await read()
  } catch (err) {
    if (fallback.canonical || !isUnroutedRestPath(err)) {
      throw err
    }

    const snapshot = await fallback.requestGateway<{ messages?: SessionMessage[] }>('session.resume', {
      session_id: fallback.sessionId
    })

    if (!Array.isArray(snapshot?.messages)) {
      throw err
    }

    return snapshot.messages
  }
}

/** The complete transcript for `/history`, read page by page without tool outputs (it prints none). Any read that
 *  does not finish (an older backend, a missing route, a chat past the safe-load limit) takes the owner's own
 *  `session.resume` snapshot instead: that one is bounded by the gateway, so `/history` always has it to print. */
export async function readHistoryRows(
  storedSessionId: null | string | undefined,
  owner: SessionOwnerScope,
  fallback: { requestGateway: GatewayRequest; sessionId: string }
): Promise<SessionMessage[]> {
  if (storedSessionId) {
    try {
      const read = await getAllSessionMessages(storedSessionId, ownerRestScope(owner), {
        maxJsonChars: HISTORY_READ_MAX_CHARS,
        omitToolOutputs: true
      })

      return read.messages
    } catch {
      // The snapshot below answers, or raises the error the user sees.
    }
  }

  const snapshot = await fallback.requestGateway<{ messages?: SessionMessage[] }>('session.resume', {
    session_id: fallback.sessionId
  })

  return Array.isArray(snapshot?.messages) ? snapshot.messages : []
}

/** The newest page, for repainting a view. */
export async function readLatestStoredRows(
  storedSessionId: string,
  owner: SessionOwnerScope
): Promise<SessionMessage[]> {
  return (await getLatestSessionMessages(storedSessionId, ownerRestScope(owner))).messages ?? []
}
