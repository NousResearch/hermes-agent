import type { CardRequestParams, ServerRequest } from '@hermes/shared'

import { cardToolPayload } from '@/app/session/hooks/use-session-actions/restore-open-cards'
import { translateNow } from '@/i18n'
import { $cards, parkCard } from '@/store/cards'
import { dropSupersededConnectCards } from '@/store/connect-card'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { forgetServerRequest, rememberServerRequest } from '@/store/server-requests'

import type { GatewayEventDeps } from './types'

/** A card waits for the person. The same card is asked again whenever it changes; they are called to it once. */
export function openCardRequest(
  deps: Pick<GatewayEventDeps, 'updateSessionState' | 'upsertToolCall'>,
  sessionId: string,
  request: ServerRequest,
  params: CardRequestParams
): void {
  const isNew = !(params.card_id in $cards.get())

  // Before it is parked: a press waiting for this question is answered at once.
  rememberServerRequest(request)

  if (!parkCard(params, request.id)) {
    forgetServerRequest(request.id)

    return
  }

  const card = $cards.get()[params.card_id]

  // The row the card is drawn on: `tool.start` may not have arrived yet.
  if (card.tool_call_id) {
    deps.upsertToolCall(sessionId, cardToolPayload(card), 'running')
  }

  deps.updateSessionState(sessionId, state => ({
    ...state,
    needsInput: true
  }))

  if (!isNew) {
    return
  }

  dropSupersededConnectCards(card)

  if (!request.replayed) {
    dispatchNativeNotification({
      body: params.view.title,
      kind: 'input',
      sessionId,
      title: translateNow('notifications.native.inputTitle')
    })
  }
}
