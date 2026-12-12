import { type ChatMessage, type GatewayEventPayload, toChatMessages } from '@/lib/chat-messages'

/**
 * The prompt row of an automation turn, painted from its `message.start`.
 *
 * A turn the backend starts on its own (a background process finishing, an
 * async delegation batch) carries its async-result card on `message.start`
 * (`display_kind`, `display_text`, `text`: tui_gateway MessageStartPayload), so
 * a viewer that did not submit it paints the header the stored row will have.
 * Without that row the woken turn streams on as part of the reply before it:
 * its first thought lands after the answer, and "Worked for" folds the answer
 * away until a transcript read brings the stored notice row in.
 *
 * Nothing when the start carries no card, or the turn's prompt is already the
 * newest visible row (a resumed in-flight projection, a queued prompt). The
 * `user-inflight-` id keeps it an uncommitted prompt: a transcript read matches
 * it to its stored twin like any optimistic prompt.
 */
export function automationPromptRows(
  messages: ChatMessage[],
  start: GatewayEventPayload | undefined,
  turnId: string
): ChatMessage[] {
  const kind = typeof start?.display_kind === 'string' ? start.display_kind : ''
  const displayText = typeof start?.display_text === 'string' ? start.display_text : ''

  if (!kind || !displayText.trim() || messages.findLast(message => !message.hidden)?.role === 'user') {
    return []
  }

  const category = start?.notification_category === 'diagnostic' ? { notification_category: 'diagnostic' } : {}
  const content = typeof start?.text === 'string' && start.text.trim() ? start.text : displayText

  return toChatMessages([
    {
      role: 'user',
      content,
      display_kind: kind,
      display_metadata: { display_text: displayText, ...category },
      timestamp: Date.now() / 1000
    }
  ]).map((message, index) => ({ ...message, id: `user-inflight-automation-${turnId || Date.now()}-${index}` }))
}
