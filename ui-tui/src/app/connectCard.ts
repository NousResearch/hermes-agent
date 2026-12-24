import type {
  CardRequestParams,
  CardUpdatePayload,
  ConnectData,
  ConnectionOperationTarget
} from '@hermes/shared/gateway-events'
import { atom } from 'nanostores'

import { t } from '../i18n/runtime.js'

import { patchOverlayState } from './overlayStore.js'
import { respondToServerRequest } from './serverRequestStore.js'

export interface ConnectCardState {
  cardId: string
  data: ConnectData
  /** The open question; null while the backend carries a press out. */
  requestId: null | string
  rev: number
}

export const $connectCard = atom<ConnectCardState | null>(null)

const settledCards = new Set<string>()
const dismissedCards = new Set<string>()

/** Field ids carry their row: the same variable can be asked for by two servers. */
export const connectFieldId = (field: string, target: string): string => `${field}:${target}`

const outcomeWord = (target: ConnectionOperationTarget): string => {
  if (target.state === 'connected') {
    return 'connected'
  }

  return target.state === 'skipped' ? 'skipped' : 'not connected'
}

// The card is gone once a row connects, so the account name the agent chose is told here.
const settledLines = (target: ConnectionOperationTarget): string[] => {
  const outcome = `${target.name}${target.alias ? ` (${target.alias})` : ''}: ${outcomeWord(target)}`

  return target.state === 'connected' && target.alias
    ? [outcome, t('connection.namedAccount', target.name, target.alias)]
    : [outcome]
}

/** False for the cards only the desktop draws: the list of apps, and catalog installs. */
const drawsHere = (data: ConnectData): boolean =>
  !data.display && data.targets.every(target => target.kind === 'connector' || target.kind === 'mcp')

export function openConnectCard(
  requestId: string,
  { card_id: cardId, rev }: Pick<CardRequestParams, 'card_id' | 'rev'>,
  data: ConnectData
): boolean {
  if (!drawsHere(data)) {
    return false
  }

  if (settledCards.has(cardId) || dismissedCards.has(cardId)) {
    return true
  }

  const current = $connectCard.get()

  // A resume can repeat a question that was asked again since.
  if (current?.cardId === cardId && rev < current.rev) {
    return true
  }

  $connectCard.set({ cardId, data, requestId, rev })
  patchOverlayState({ connection: { cardId } })

  return true
}

/** `card.update` of a Connect card: the lines to write once it has settled. */
export function updateConnectCard(update: CardUpdatePayload, data: ConnectData): string[] {
  const current = $connectCard.get()
  const shown = current?.cardId === update.card_id ? current : null

  if (update.state !== 'open' && update.state !== 'working') {
    settledCards.add(update.card_id)

    if (!shown && !dismissedCards.has(update.card_id)) {
      return []
    }

    if (shown) {
      clearConnectCard()
    }

    return data.targets.flatMap(settledLines)
  }

  if (shown && update.rev > shown.rev) {
    $connectCard.set({ ...shown, data, requestId: null, rev: update.rev })
  }

  return []
}

/** `request.cancel`: the question is withdrawn. The same card comes back, or its `card.update` closes it. */
export function withdrawConnectCard(requestId: string): void {
  const current = $connectCard.get()

  if (current?.requestId === requestId) {
    $connectCard.set({ ...current, requestId: null })
  }
}

export function pressConnectCard(action: string, values: Record<string, string> = {}): void {
  const current = $connectCard.get()

  if (current?.requestId && respondToServerRequest(current.requestId, { action, rev: current.rev, values })) {
    $connectCard.set({ ...current, requestId: null })
  }
}

export function clearConnectCard(): void {
  $connectCard.set(null)
  patchOverlayState({ connection: null })
}

/** After a resume: the card held since before it, unchanged and not listed as open, settled in the meantime. */
export function dropSettledConnectCard(before: ConnectCardState | null, open: readonly { params?: unknown }[]): void {
  const current = $connectCard.get()

  const listed = open.some(({ params }) => {
    // SAFETY: only the id is read, and a request without one matches no card.
    return (params as Partial<CardRequestParams> | undefined)?.card_id === current?.cardId
  })

  if (current && !listed && before?.cardId === current.cardId && before.rev === current.rev) {
    clearConnectCard()
  }
}

/** Esc on a finished card: the outcome is still wanted, but this card must never come back. */
export function dismissConnectCard(cardId: string): void {
  dismissedCards.add(cardId)
  clearConnectCard()
}

export function resetConnectCardForTests(): void {
  settledCards.clear()
  dismissedCards.clear()
  clearConnectCard()
}
