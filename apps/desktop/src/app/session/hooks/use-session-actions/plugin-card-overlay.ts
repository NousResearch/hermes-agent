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

/** Every stored row a message already on screen represents. A committed row can stand for
 *  only one live card: two distinct delegations may share wording, and collapsing both onto
 *  one stored row would hide a completion. */
export function claimedRowIds(messages: ChatMessage[]): Set<number> {
  const claimed = new Set<number>()

  for (const message of messages) {
    if (message.rowId !== undefined) {
      claimed.add(message.rowId)
    }
  }

  return claimed
}

/** True when an unbound live background completion card is already committed on the refreshed page.
 *  Identity first: two cards with different `messageUid`s are different turns even when their
 *  rendered text matches. Without uids, a stored row covers at most one live card. */
export function isRepresentedByStoredBackgroundCard(
  overlaid: ChatMessage[],
  committedNewRow: (message: ChatMessage) => boolean,
  current: ChatMessage,
  claimed: Set<number>
): boolean {
  if (
    current.role !== 'system' ||
    !current.asyncResultKind ||
    current.rowId !== undefined
  ) {
    return false
  }

  const match = overlaid.find(message => {
    const rowId = message.rowId

    return (
      message.id !== current.id &&
      message.role === 'system' &&
      rowId !== undefined &&
      committedNewRow(message) &&
      !claimed.has(rowId) &&
      (!message.messageUid || !current.messageUid || message.messageUid === current.messageUid) &&
      message.asyncResultKind === current.asyncResultKind &&
      chatMessageText(message) === chatMessageText(current) &&
      (message.asyncResult ?? '') === (current.asyncResult ?? '')
    )
  })

  if (!match || match.rowId === undefined) {
    return false
  }

  claimed.add(match.rowId)

  return true
}
