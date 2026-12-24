import type { CardRequestParams, CardUpdatePayload } from '@hermes/shared/gateway-events'
import type { ServerRequest } from '@hermes/shared/json-rpc-channel'

import { openExternalUrl } from '../lib/openExternalUrl.js'

import { openConnectCard, updateConnectCard } from './connectCard.js'
import { patchOverlayState } from './overlayStore.js'
import { respondToServerRequest } from './serverRequestStore.js'

// The card on screen. Asked again at a later revision it only reopens: its words are already in the transcript.
let shown = { cardId: '', requestId: '', rev: 0 }

/** `card.update`: closes the prompt of a card that settled anywhere, and writes the line that says how. */
export function reportSettledCard(update: CardUpdatePayload | undefined, sys: (text: string) => void): void {
  if (update?.card.type === 'connect') {
    updateConnectCard(update, update.card.data).forEach(sys)

    return
  }

  if (!update || update.card_id !== shown.cardId || update.state === 'open' || update.state === 'working') {
    return
  }

  shown = { ...shown, rev: Number.MAX_SAFE_INTEGER }
  patchOverlayState(prev => (prev.confirm?.requestId === shown.requestId ? { ...prev, confirm: null } : prev))

  if (update.outcome) {
    sys(update.outcome)
  }
}

/**
 * A chat card as a confirm prompt. With a link the person answers on that page, so the main button opens it and the
 * answer only tells the backend to look there. False for a card with a form, which another client may draw.
 */
export function openCard(request: ServerRequest, sys?: (text: string) => void): boolean {
  // SAFETY: the backend validates every `card` frame against CardRequestParams before it sends it.
  const params = request.params as unknown as CardRequestParams
  const { card, card_id: cardId, rev, view } = params

  if (card.type === 'connect') {
    return openConnectCard(request.id, params, card.data)
  }

  const primary = view.actions?.find(action => action.role === 'primary')
  const decline = view.actions?.find(action => action.role === 'decline')
  const link = view.link

  if (!primary || !decline || view.fields?.length) {
    return false
  }

  if (shown.cardId === cardId && rev < shown.rev) {
    return true
  }

  const details = [
    view.detail ? `“${view.detail}”` : '',
    ...(view.facts ?? []).map(fact => `${fact.label}: ${fact.value}`)
  ].filter(Boolean)

  if (shown.cardId !== cardId) {
    sys?.([view.title, ...details, ...(link ? [`${link.label}: ${link.url}`] : [])].join('\n'))
  }

  shown = { cardId, requestId: request.id, rev }

  const answer = (action: null | string) => void respondToServerRequest(request.id, { action, rev })

  patchOverlayState({
    confirm: {
      cancelLabel: decline.label,
      confirmLabel: link?.label ?? primary.label,
      detail: details.join(' · '),
      link: link?.url,
      onCancel: () => answer(decline.id),
      onConfirm: () => {
        if (link) {
          openExternalUrl(link.url)
        }

        answer(primary.id)
      },
      onDismiss: () => answer(null),
      requestId: request.id,
      title: view.title
    }
  })

  return true
}
