import { type ChatMessage, chatMessageText } from '@/lib/chat-messages'

/** A history page is authoritative for an immutable card already received live. */
export function withoutStoredPluginCards(stored: ChatMessage[], live: ChatMessage[]): ChatMessage[] {
  const storedCards = new Set(
    stored.flatMap(message =>
      message.pluginCard ? [JSON.stringify([message.pluginCard.pluginId, message.pluginCard.cardId])] : []
    )
  )

  return live.filter(
    message =>
      !message.pluginCard || !storedCards.has(JSON.stringify([message.pluginCard.pluginId, message.pluginCard.cardId]))
  )
}

/** True when an unbound live background completion card is already committed on the refreshed page.
 *  A committed row can stand for only one live card: two distinct delegations may share wording, and
 *  collapsing both onto one stored row would hide a completion. */
export function isRepresentedByStoredBackgroundCard(
  overlaid: ChatMessage[],
  committedNewRow: (message: ChatMessage) => boolean,
  current: ChatMessage,
  claimed: Set<string>
): boolean {
  if (
    current.role !== 'system' ||
    !current.asyncResultKind ||
    current.rowId !== undefined
  ) {
    return false
  }

  const match = overlaid.find(
    message =>
      message.id !== current.id &&
      message.role === 'system' &&
      message.rowId !== undefined &&
      committedNewRow(message) &&
      !claimed.has(message.id) &&
      message.asyncResultKind === current.asyncResultKind &&
      chatMessageText(message) === chatMessageText(current) &&
      (message.asyncResult ?? '') === (current.asyncResult ?? '')
  )

  if (!match) {
    return false
  }

  claimed.add(match.id)

  return true
}
