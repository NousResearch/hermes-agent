import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $profiles } from '@/store/profile'
import { $connection, $gatewayState, setSessions } from '@/store/session'
import { $sessionStates, $sessionTiles, type SessionTileDelegate, setSessionTileDelegate } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { SessionTilePane } from './session-tile'

const STORED_ID = 'stale-chat'
const STILL_AVAILABLE = 'Session is still available — retry resuming it.'

const resumeTile = vi.fn<SessionTileDelegate['resumeTile']>()

function installDelegate(): void {
  const updateSession: SessionTileDelegate['updateSession'] = (runtimeId, updater) => {
    const current = $sessionStates.get()[runtimeId] ?? createClientSessionState(STORED_ID)
    const next = updater(current)
    $sessionStates.set({ ...$sessionStates.get(), [runtimeId]: next })

    return next
  }

  setSessionTileDelegate({
    archiveSession: vi.fn(async () => undefined),
    branchSession: vi.fn(async () => undefined),
    branchSessionAtMessage: vi.fn(async () => true),
    deleteSession: vi.fn(async () => undefined),
    executeSlash: vi.fn(async () => undefined),
    interruptSession: vi.fn(async () => undefined),
    resumeTile,
    submitToSession: vi.fn(async () => ({ runtimeSessionId: 'rt-1', storedSessionId: null })),
    updateSession
  })
}

function renderTile() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <SessionTilePane storedSessionId={STORED_ID} />
    </I18nProvider>
  )
}

beforeEach(() => {
  resumeTile.mockReset()
  $shellChoice.set(false)
  $connection.set(null)
  $profiles.set([])
  $gatewayState.set('open')
  // A durable row the resume path can prove exists without touching the
  // network: $profiles is empty, so probeStoredSession() short-circuits on the
  // cached row and never calls getSession().
  setSessions([{ id: STORED_ID, title: 'Stale chat' } as never])
  $sessionTiles.set([{ storedSessionId: STORED_ID }])
  $sessionStates.set({})
  installDelegate()
})

afterEach(() => {
  cleanup()
  $gatewayState.set('idle')
  $connection.set(null)
  $sessionTiles.set([])
  setSessions([])
  $sessionStates.set({})
  $shellChoice.set(null)
})

it('turns the canonical 4001/not_found refusal into the retry affordance, not the raw word', async () => {
  resumeTile.mockRejectedValue(new JsonRpcGatewayError('not_found', { code: 4001, data: { reason: 'not_found' } }))
  renderTile()

  await waitFor(() => expect(resumeTile).toHaveBeenCalledWith(STORED_ID))
  expect(await screen.findByText(STILL_AVAILABLE)).toBeTruthy()
  expect(screen.queryByText('not_found')).toBeNull()
})

it('still paints a non-not-found 4001 refusal verbatim', async () => {
  resumeTile.mockRejectedValue(
    new JsonRpcGatewayError('permission_denied', { code: 4001, data: { reason: 'permission_denied' } })
  )
  renderTile()

  await waitFor(() => expect(resumeTile).toHaveBeenCalledWith(STORED_ID))
  expect(await screen.findByText('permission_denied')).toBeTruthy()
  expect(screen.queryByText(STILL_AVAILABLE)).toBeNull()
})
