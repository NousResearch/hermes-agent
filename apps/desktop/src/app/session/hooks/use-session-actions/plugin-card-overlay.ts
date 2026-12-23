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

/** True when an unbound live background completion card is already committed on the refreshed page. */
export function isRepresentedByStoredBackgroundCard(
  overlaid: ChatMessage[],
  committedNewRow: (message: ChatMessage) => boolean,
  current: ChatMessage
): boolean {
  return (
    current.role === 'system' &&
    Boolean(current.asyncResultKind) &&
    current.rowId === undefined &&
    overlaid.some(
      message =>
        message.id !== current.id &&
        message.role === 'system' &&
        message.rowId !== undefined &&
        committedNewRow(message) &&
        message.asyncResultKind === current.asyncResultKind &&
        chatMessageText(message) === chatMessageText(current) &&
        (message.asyncResult ?? '') === (current.asyncResult ?? '')
    )
  )
}
