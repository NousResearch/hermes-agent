import type { ChatMessage } from './chat-messages'

export interface TurnInputRow {
  role: string
  display_kind?: null | string
  completion_admission?: boolean
}

/** Stored policy is authoritative. Legacy hidden user rows still represent real turns. */
export function isSpeechTurnBoundary(row: TurnInputRow): boolean {
  if (row.display_kind === 'internal_notification') {
    return !row.completion_admission
  }

  if (row.display_kind === 'hidden' || MACHINE_KINDS.has(row.display_kind ?? '')) {
    return false
  }

  return row.role === 'user'
}

const MACHINE_KINDS = new Set([
  'model_switch',
  'async_delegation_complete',
  'process_complete',
  'auto_continue',
  'personality_switch',
  'failed_turn',
  'content_refused'
])

/** A provenance-only frame precedes reply text, including complete-only replies.
 * Never invent a boundary for an unmarked lifecycle start from an older core.
 */
export function applyLiveTurnInput(messages: ChatMessage[], payload: Record<string, unknown>): ChatMessage[] {
  const row = payload.input_row as TurnInputRow | undefined
  const inputId = payload.input_id

  if (!row || typeof inputId !== 'string' || !isSpeechTurnBoundary(row)) {
    return messages
  }

  const id = `turn-input-${inputId}`

  if (
    messages.some(
      message =>
        message.id === id || (typeof payload.input_row_id === 'number' && message.rowId === payload.input_row_id)
    )
  ) {
    return messages
  }

  // The submitting client already painted an optimistic/queued human row.
  const last = messages.at(-1)

  if (row.role === 'user' && !row.display_kind && last?.role === 'user') {
    return messages
  }

  return [
    ...messages,
    {
      id,
      role: row.display_kind === 'internal_notification' ? 'system' : 'user',
      ...(typeof payload.input_row_id === 'number' ? { rowId: payload.input_row_id } : {}),
      parts: [],
      hidden: true,
      ...(row.display_kind === 'internal_notification' ? { internalNotification: 'turn' as const } : {})
    }
  ]
}
