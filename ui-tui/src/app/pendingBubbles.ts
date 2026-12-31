import type { GatewayEvent } from '@hermes/shared/gateway-events'
import type { SessionInfo } from '@hermes/shared/gateway-types'

import { startNoticeRows } from '../domain/messages.js'
import type { Msg } from '../types.js'

import { takePastes } from './pasteStore.js'

export type PendingRow = NonNullable<SessionInfo['pending_submissions']>[number]

// Inputs whose transcript bubble this client already painted at submit time.
// A busy-time admission defers its bubble until the authority starts it, so
// the bubble lands after the in-flight assistant reply instead of inside it.
const shown = new Set<string>()

export const markBubbleShown = (inputId?: string) => { if (inputId) { shown.add(inputId) } }

// Admissions whose card `message.start` painted: their pending row carries only
// the model's text, which must not follow the card as a prompt the user typed.
const carded = new Set<string>()

/** A turn a background result started opens with that result's card. A re-sent `message.start` paints nothing. */
export function paintStartNotice(ev: GatewayEvent<'message.start'>, appendMessage: (msg: Msg) => void): void {
  const rows = startNoticeRows(ev.payload)

  if (!rows.length || (ev.admission_id && carded.has(ev.admission_id))) {
    return
  }

  if (ev.admission_id) {
    carded.add(ev.admission_id)
  }

  rows.forEach(row => appendMessage(row))
}

export const resetBubbleLedger = () => { shown.clear(); carded.clear() }

// Rows the authority just moved queued → started whose bubble nobody painted.
// Only a transition observed by THIS client counts: a resume snapshot's started
// row already lives in the replayed history.
function newlyStartedRows(previous: PendingRow[] | undefined, incoming: PendingRow[] | undefined): PendingRow[] {
  if (!previous || !incoming) { return [] }
  const wasQueued = new Set(previous.filter(row => row.status === 'queued').map(row => row.admission_id))

  return incoming.filter(row => row.status === 'started' && wasQueued.has(row.admission_id)
    && !carded.has(row.admission_id) && !(row.input_id && shown.has(row.input_id)))
}

/** Paint the bubble of each busy-time prompt the authority just started. */
export function paintStartedBubbles(
  previous: PendingRow[] | undefined,
  incoming: PendingRow[] | undefined,
  appendMessage: (msg: Msg) => void
): void {
  for (const started of newlyStartedRows(previous, incoming)) {
    markBubbleShown(started.input_id)
    // Submitted here: show it as it was typed, chips and their sections.
    const pastes = started.user ? takePastes(started.user) : undefined
    appendMessage({ role: 'user', text: pastes?.display ?? started.user, ...(pastes && { pastes: pastes.pastes }) })
  }
}

export const isServerQueued = (row: PendingRow) => row.status === 'queued' || row.status === 'unknown'
