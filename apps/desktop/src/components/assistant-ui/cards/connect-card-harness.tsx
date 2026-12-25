/** Test support: a Connect card held as the backend's frames leave it, and the answers sent back. */

import type { ConnectionOperationTarget } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { render } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { act } from 'react'
import { vi } from 'vitest'

import { type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { I18nProvider } from '@/i18n'
import { $cards, parkCard, updateCard } from '@/store/cards'
import { releasedCard, type ReleasedOperation } from '@/store/released-connection-card'
import { rememberServerRequest, resetServerRequestsForTests } from '@/store/server-requests'

import { CardHost } from './card-host'

export const SESSION_ID = 'session-1'

/** What the client answered, newest last. */
export const answers = vi.fn()

export function sessionView(sessionId = SESSION_ID, storedId = sessionId): SessionView {
  return {
    $awaitingResponse: atom(false),
    $busy: atom(false),
    $cwd: atom(''),
    $fast: atom(false),
    $lastVisibleIsUser: atom(false),
    $messages: atom([]),
    $messagesEmpty: atom(false),
    $model: atom(''),
    $provider: atom(''),
    $reasoningEffort: atom(''),
    $reasoningEffortPending: atom(false),
    $reasoningEffortWire: atom(''),
    $runtimeId: atom(sessionId),
    $storedId: atom(storedId),
    $transcriptStoredId: atom(storedId),
    $turnStartedAt: atom(null),
    kind: 'primary'
  }
}

export interface Shown extends Partial<ReleasedOperation> {
  targets: ConnectionOperationTarget[]
  working?: string[]
}

export const CARD_ID = 'connection:operation-1'

const frame = ({ working, ...operation }: Shown, sessionId = SESSION_ID) => {
  const params = releasedCard(
    {
      deadline_at: 1_800_000_000,
      op_id: 'operation-1',
      seq: 1,
      tool_call_id: 'call-1',
      ...operation
    },
    sessionId
  )

  return params.card.type === 'connect'
    ? {
        ...params,
        card: { ...params.card, data: { ...params.card.data, working } }
      }
    : params
}

/** A `card` request, or the `card.update` that settles it. */
export function show(shown: Shown, sessionId = SESSION_ID): void {
  const { session_id: _session, ...params } = frame(shown, sessionId)

  if (shown.settled) {
    updateCard(sessionId, params)

    return
  }

  const id = `srq-${params.rev}`

  rememberServerRequest({
    fail: vi.fn(),
    id,
    method: 'card',
    params: { ...params, session_id: sessionId },
    respond: answers
  })
  parkCard({ ...params, session_id: sessionId }, id)
}

export const move = (shown: Shown): void => act(() => show(shown))

function Card() {
  const card = useStore($cards)[CARD_ID]

  return card ? <CardHost card={card} /> : null
}

export const renderCard = (wrap: (card: ReactNode) => ReactNode = card => card) =>
  render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionViewProvider value={sessionView()}>{wrap(<Card />)}</SessionViewProvider>
    </I18nProvider>
  )

export function resetCards(): void {
  $cards.set({})
  answers.mockReset()
  resetServerRequestsForTests()
}
