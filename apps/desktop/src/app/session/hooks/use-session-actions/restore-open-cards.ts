import { type ChatMessage, type GatewayEventPayload, restorePendingBlockingToolCall } from '@/lib/chat-messages'
import { $cards, CARD_ARG, type ChatCard, dropCards, isCardSettled, openCards } from '@/store/cards'
import { connectOffer, isCatalogOffer } from '@/store/connect-card'
import { askReleased, releasedCardId } from '@/store/released-connection-card'
import type { SessionResumeResult } from '@/types/hermes'

/** A Connect card's call as the model made it, for a row that `tool.start` has not drawn yet. */
function connectArgs(card: ChatCard) {
  const offer = connectOffer(card)

  if (!offer) {
    return {}
  }

  if (offer.data.display) {
    return { action: 'display', connectors: offer.data.display.suggested }
  }

  const [first] = offer.targets

  return isCatalogOffer(offer)
    ? {
        action: 'install',
        items: offer.targets.map(({ kind, name }) => ({ id: name, kind }))
      }
    : {
        action: first?.action,
        connectors: offer.targets.map(({ kind, name }) => ({
          mcp: kind === 'mcp',
          name
        }))
      }
}

/** The tool row an open card is drawn on (upserted onto the `tool.start` row when that arrived). The row keeps the
 *  card id, so it stays this card's after a later call reuses the call id. */
export function cardToolPayload(card: ChatCard): GatewayEventPayload & { name: string } {
  const offer = connectOffer(card)

  return {
    args: { ...connectArgs(card), [CARD_ARG]: card.card_id },
    name: offer && isCatalogOffer(offer) ? 'manage_catalog' : 'manage_connections',
    tool_id: card.tool_call_id ?? undefined
  }
}

/** The revision of every card open in this window, taken before a resume is asked for. */
export const openCardRevisions = (): ReadonlyMap<string, number> =>
  new Map(Object.values($cards.get()).flatMap(card => (isCardSettled(card) ? [] : [[card.card_id, card.rev] as const])))

/** The cards still waiting are the ones the resumed backend lists; they are held by the time it answers. One held
 *  since before the resume, unchanged and not listed settled while this window was away; one that moved during the
 *  resume is newer than the list. True when a card waits. */
export function restoreOpenCards(
  response: Pick<SessionResumeResult, 'open_requests' | 'pending_connection'>,
  sessionId: string,
  heldAtStart: ReadonlyMap<string, number>
): boolean {
  const listed = new Set((response.open_requests ?? []).map(request => request.id))

  const operation = response.pending_connection
  // The card of the operation still open. Between two questions it is not among the requests.
  const connecting = operation && (operation.card_id ?? releasedCardId(operation))

  if (operation && !operation.card_id && operation.seq >= ($cards.get()[releasedCardId(operation)]?.rev ?? 0)) {
    askReleased(operation, sessionId)
  }

  const waits = (card: ChatCard) =>
    listed.has(card.requestId ?? '') || (card.card_id === connecting && (card.requestId === null || !operation?.card_id))

  dropCards(
    openCards(sessionId)
      .filter(card => heldAtStart.get(card.card_id) === card.rev && !waits(card))
      .map(card => card.card_id)
  )

  return openCards(sessionId).length > 0
}

/** Add the open cards' rows to a projected transcript; null when no card waits. */
export function projectOpenCards(
  messages: ChatMessage[],
  sessionId: string
): { messages: ChatMessage[]; streamId: string } | null {
  return openCards(sessionId)
    .filter(card => card.tool_call_id)
    .reduce<{ messages: ChatMessage[]; streamId: string } | null>(
      (projected, card) => restorePendingBlockingToolCall(projected?.messages ?? messages, cardToolPayload(card)),
      null
    )
}
