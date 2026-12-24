/**
 * Every chat card, whatever its type: one entry per card id, kept after it settles so its row can say how it ended.
 *
 * The backend owns a card's state. A `card` request makes it answerable and `card.update` moves it; both carry the
 * whole card, and the higher `rev` wins, so a late frame never brings back what the person already left behind.
 */

import type { ToolCallMessagePart } from '@assistant-ui/react'
import type { CardAnswerResult, CardRequestParams, CardUpdatePayload } from '@hermes/shared'
import { replaceEqualDeep } from '@tanstack/react-query'
import { atom, computed } from 'nanostores'

import { respondToServerRequest } from './server-requests'
import { setCardOpen } from './session-card-wait'

export interface ChatCard extends CardUpdatePayload {
  requestId: null | string
  /** The actions pressed since the question now open was asked, or waiting for the next one. */
  pressed: readonly string[]
  sessionId: string
}

interface Press {
  action: null | string
  values: CardAnswerResult['values']
  /** Whether the card asked now still shows what was pressed. */
  stands: (card: ChatCard) => boolean
}

// Presses made between two questions of a card. Outside the store: the values can hold a secret.
const waitingPresses = new Map<string, Press[]>()

export const $cards = atom<Record<string, ChatCard>>({})

export const isCardSettled = (card: Pick<ChatCard, 'state'>): boolean =>
  card.state !== 'open' && card.state !== 'working'

export const openCards = (sessionId: string): ChatCard[] =>
  Object.values($cards.get()).filter(card => card.sessionId === sessionId && !isCardSettled(card))

function put(card: ChatCard): void {
  $cards.set({ ...$cards.get(), [card.card_id]: card })

  if (isCardSettled(card)) {
    waitingPresses.delete(card.card_id)
  }

  setCardOpen(card.sessionId, openCards(card.sessionId).length > 0)
}

// Every frame carries the whole card. The parts that did not change keep their identity, so an open form stays as it is.
const adopt = (held: ChatCard | undefined, update: CardUpdatePayload): CardUpdatePayload => ({
  ...update,
  card: replaceEqualDeep(held?.card, update.card)
})

export function parkCard({ session_id: sessionId, ...card }: CardRequestParams, requestId: string): boolean {
  const held = $cards.get()[card.card_id]

  if (held && (card.rev < held.rev || isCardSettled(held))) {
    return false
  }

  put({ ...adopt(held, card), pressed: [], requestId, sessionId })
  sendWaitingPress(card.card_id)

  return true
}

export function updateCard(sessionId: string, update: CardUpdatePayload): boolean {
  const held = $cards.get()[update.card_id]

  if (held && update.rev <= held.rev) {
    return false
  }

  put({
    ...adopt(held, update),
    pressed: held?.pressed ?? [],
    requestId: null,
    sessionId
  })

  return true
}

function sendWaitingPress(cardId: string): void {
  const card = $cards.get()[cardId]
  const offered = new Set<null | string>([null, ...(card.view.actions ?? []).map(action => action.id)])
  const waiting = (waitingPresses.get(cardId) ?? []).filter(press => offered.has(press.action) && press.stands(card))
  const [next, ...rest] = waiting

  const sent = next && answerCard(card, next.action, next.values)

  waitingPresses.set(cardId, sent ? rest : waiting)

  if (sent && rest.length > 0) {
    put({
      ...$cards.get()[cardId],
      pressed: waiting.flatMap(press => press.action ?? [])
    })
  }
}

/** `answerCard` for a card that is asked again after every answer: a press made in between waits for the next
 *  question, and goes with it only if it still `stands` there. False only when the answer could not be sent. */
export function pressCard(
  cardId: string,
  action: null | string,
  values: CardAnswerResult['values'] = {},
  stands: Press['stands'] = () => true
): boolean {
  const card = $cards.get()[cardId]

  if (!card || isCardSettled(card)) {
    return true
  }

  if (card.requestId) {
    return answerCard(card, action, values)
  }

  waitingPresses.set(cardId, [...(waitingPresses.get(cardId) ?? []), { action, stands, values }])
  put({
    ...card,
    pressed: [...card.pressed, ...(action === null ? [] : [action])]
  })

  return true
}

export function closeCardRequest(requestId: string): boolean {
  const card = Object.values($cards.get()).find(entry => entry.requestId === requestId)

  if (card) {
    put({ ...card, requestId: null })
  }

  return Boolean(card)
}

export function answerCard(card: ChatCard, action: null | string, values: CardAnswerResult['values'] = {}): boolean {
  const answer: CardAnswerResult = { action, rev: card.rev, values }

  if (!card.requestId || !respondToServerRequest(card.requestId, { ...answer })) {
    return false
  }

  put({ ...card, pressed: action === null ? [] : [action], requestId: null })

  return true
}

export const dismissCards = (sessionId: string): void =>
  openCards(sessionId).forEach(card => void pressCard(card.card_id, null))

export function dropCards(ids: readonly string[]): void {
  const gone = ids.flatMap(id => $cards.get()[id] ?? [])

  if (gone.length === 0) {
    return
  }

  ids.forEach(id => waitingPresses.delete(id))
  $cards.set(Object.fromEntries(Object.entries($cards.get()).filter(([id]) => !ids.includes(id))))
  new Set(gone.map(card => card.sessionId)).forEach(id => setCardOpen(id, openCards(id).length > 0))
}

export const forgetOpenCards = (sessionId: string): void => dropCards(openCards(sessionId).map(card => card.card_id))

/** Models reuse call ids (`call_0` on every turn), so the card id names a row's card. */
export const CARD_ARG = 'hermes_card'

export const toolCard = (
  sessionId: null | string,
  toolCallId: string,
  args: ToolCallMessagePart['args'],
  running: boolean
) => {
  return computed($cards, cards => {
    if (CARD_ARG in args) {
      return cards[String(args[CARD_ARG])] ?? null
    }

    let only: ChatCard | null = null

    for (const card of Object.values(cards)) {
      if (card.sessionId === sessionId && card.tool_call_id === toolCallId) {
        if (only !== null) {
          return null
        }

        only = card
      }
    }

    return only && isCardSettled(only) !== running ? only : null
  })
}
