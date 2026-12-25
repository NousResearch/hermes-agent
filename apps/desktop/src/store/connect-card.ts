/** The Connect card: what its rows are, and the presses it takes (`tools/cards/connect.py`). */

import type { ConnectData } from '@hermes/shared'

import { $cards, type ChatCard, dropCards, isCardSettled, openCards, pressCard } from './cards'
import { type ConnectionTarget, isCatalogKind, parseConnectionTarget } from './connection-target'
import { registerParkedCardAnswer } from './parked-card-answers'
import { answerDelivered } from './released-connection-card'

export interface ConnectOffer {
  cardId: string
  data: ConnectData
  sessionId: string
  settled: boolean
  targets: ConnectionTarget[]
  /** Whether a press on the row is on its way or being carried out. */
  busy: (name: string) => boolean
}

// A row that did not change keeps its wire object (store/cards.ts), and with it its parsed one.
const parsed = new WeakMap<ConnectData['targets'][number], ConnectionTarget | null>()

function targetOf(entry: ConnectData['targets'][number]): ConnectionTarget | null {
  if (!parsed.has(entry)) {
    parsed.set(entry, parseConnectionTarget(entry))
  }

  return parsed.get(entry) ?? null
}

export function connectOffer(card: ChatCard): ConnectOffer | null {
  if (card.card.type !== 'connect') {
    return null
  }

  const { data } = card.card

  return {
    busy: name => Boolean(data.working?.includes(name)) || card.pressed.includes(`run:${name}`),
    cardId: card.card_id,
    data,
    sessionId: card.sessionId,
    settled: isCardSettled(card),
    targets: data.targets.flatMap(entry => targetOf(entry) ?? [])
  }
}

export const isCatalogOffer = (offer: ConnectOffer): boolean => offer.targets.some(target => isCatalogKind(target.kind))

const rowOf = (data: ConnectData, name: string) => data.targets.find(target => target.name === name)

/** Consent to a waiting row, or Try again on a failed one. `env` holds text; the card says which fields are switches. */
export function runTarget(offer: ConnectOffer, name: string, env: Record<string, string> = {}): boolean {
  const fields = new Map($cards.get()[offer.cardId]?.view.fields?.map(field => [field.id, field.kind]))

  const values = Object.entries(env).flatMap(([key, value]) => {
    const id = `${key}:${name}`
    const kind = fields.get(id)

    return kind ? [[id, kind === 'toggle' ? value === '1' : value] as const] : []
  })

  // Consent covers the row as it was shown: a changed command or repository needs a press of its own.
  const shown = rowOf(offer.data, name)
  const unchanged = ({ card }: ChatCard) => card.type === 'connect' && rowOf(card.data, name) === shown

  return pressCard(offer.cardId, `run:${name}`, Object.fromEntries(values), unchanged)
}

export const skipTarget = (offer: ConnectOffer, name: string): boolean => pressCard(offer.cardId, `skip:${name}`)

/** Not now: skips what still waits on the person and leaves running installs alone. */
export const skipRemainingTargets = (offer: ConnectOffer): boolean => pressCard(offer.cardId, 'skip_rest')

/** Continue: end the operation now with whatever is unresolved. */
export const continueConnect = (offer: ConnectOffer): boolean => pressCard(offer.cardId, 'continue')

const openDirectory = (sessionId: string): ConnectOffer | null =>
  openCards(sessionId)
    .map(connectOffer)
    .find(offer => offer?.data.display) ?? null

registerParkedCardAnswer('connector-directory', {
  onboardingOnly: true,
  $requests: $cards,
  // The composer's words answer an open connector directory card; the tool returns them as `said`.
  answer: (sessionId, text) => {
    const offer = text.trim() ? openDirectory(sessionId) : null

    if (!offer) {
      return null
    }

    return pressCard(offer.cardId, 'say', { said: text.trim() }) ? answerDelivered(offer.cardId) : Promise.resolve(false)
  },
  waiting: sessionId => openDirectory(sessionId) !== null
})

/** Consecutive connect calls show one card: opening one takes the settled one before it off its row. An install card
 *  stays where it is. */
export function dropSupersededConnectCards(opened: ChatCard): void {
  const offer = connectOffer(opened)

  if (!offer || isCatalogOffer(offer)) {
    return
  }

  const superseded = Object.values($cards.get())
    .filter(card => card.sessionId === opened.sessionId && card.card_id !== opened.card_id)
    .flatMap(card => connectOffer(card) ?? [])
    .filter(other => other.settled && !isCatalogOffer(other))

  dropCards(superseded.map(other => other.cardId))
}
