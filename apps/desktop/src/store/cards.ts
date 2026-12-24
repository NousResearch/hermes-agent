/**
 * Every chat card, whatever its type: one entry per card id, kept after it settles so its row can say how it ended.
 *
 * The backend owns a card's state. A `card` request makes it answerable and `card.update` moves it; both carry the
 * whole card, and the higher `rev` wins, so a late frame never brings back what the person already left behind.
 */

import type { CardAnswerResult, CardRequestParams, CardUpdatePayload } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { respondToServerRequest } from './server-requests'
import { setCardOpen } from './session-card-wait'

export interface ChatCard extends CardUpdatePayload {
  /** The open server request an answer goes to; null while the backend works, or once the card settled. */
  requestId: null | string
  sessionId: string
}

export const $cards = atom<Record<string, ChatCard>>({})

export const isCardSettled = (card: Pick<ChatCard, 'state'>): boolean =>
  card.state !== 'open' && card.state !== 'working'

const openCardsOf = (sessionId: string): ChatCard[] =>
  Object.values($cards.get()).filter(card => card.sessionId === sessionId && !isCardSettled(card))

function put(card: ChatCard): void {
  $cards.set({ ...$cards.get(), [card.card_id]: card })
  setCardOpen(card.sessionId, openCardsOf(card.sessionId).length > 0)
}

/** A `card` request: the card as it can be answered now. A replayed request replaces the one it repeats. False for
 *  one older than what is held: nothing on screen may change for it. */
export function parkCard({ session_id: sessionId, ...card }: CardRequestParams, requestId: string): boolean {
  const held = $cards.get()[card.card_id]

  if (held && (card.rev < held.rev || isCardSettled(held))) {
    return false
  }

  put({ ...card, requestId, sessionId })

  return true
}

/** False for a frame that is not newer than the card held. */
export function updateCard(sessionId: string, update: CardUpdatePayload): boolean {
  const held = $cards.get()[update.card_id]

  if (held && update.rev <= held.rev) {
    return false
  }

  put({ ...update, requestId: null, sessionId })

  return true
}

/** `request.cancel`: the question is closed. Its `card.update` says how the card ended. */
export function closeCardRequest(requestId: string): boolean {
  const card = Object.values($cards.get()).find(entry => entry.requestId === requestId)

  if (card) {
    put({ ...card, requestId: null })
  }

  return Boolean(card)
}

/** Answer with one of the card's actions, or null for "I sent a message instead". False when it cannot be sent. */
export function answerCard(card: ChatCard, action: null | string, values: CardAnswerResult['values'] = {}): boolean {
  const answer: CardAnswerResult = { action, rev: card.rev, values }

  if (!card.requestId || !respondToServerRequest(card.requestId, { ...answer })) {
    return false
  }

  closeCardRequest(card.requestId)

  return true
}

/** The person sent a message: every card waiting in that chat steps aside, granting nothing. */
export const dismissCards = (sessionId: string): void =>
  openCardsOf(sessionId).forEach(card => void answerCard(card, null))

/** A turn that is over leaves no card waiting: a backend that died sends no frame that settles one. */
export function forgetOpenCards(sessionId: string): void {
  const gone = new Set(openCardsOf(sessionId).map(card => card.card_id))

  if (gone.size > 0) {
    $cards.set(Object.fromEntries(Object.entries($cards.get()).filter(([id]) => !gone.has(id))))
    setCardOpen(sessionId, false)
  }
}

/** The card a tool row draws: the newest one its call opened. */
export const toolCard = (sessionId: null | string, toolCallId: string) =>
  computed(
    $cards,
    cards =>
      Object.values(cards)
        .filter(card => card.sessionId === sessionId && card.tool_call_id === toolCallId)
        .at(-1) ?? null
  )
