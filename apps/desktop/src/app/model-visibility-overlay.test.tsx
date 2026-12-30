import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  $activeSessionId,
  $gatewayState,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { ModelVisibilityOverlay } from './model-visibility-overlay'

const startManualOnboarding = vi.hoisted(() => vi.fn())
const dialog = vi.hoisted(() => vi.fn())
const requestGatewayForAgent = vi.hoisted(() => vi.fn(async () => ({ providers: [] })))
const isAuxiliaryWindow = vi.hoisted(() => vi.fn(() => false))

vi.mock('@/store/onboarding', () => ({ startManualOnboarding }))

const focus = await vi.hoisted(async () => (await import('nanostores')).atom<null | string>(null))

vi.mock('@/store/session-focus', async importOriginal => ({
  ...(await importOriginal<object>()),
  $focusedStoredSessionId: focus
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  requestGatewayForAgent
}))

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<object>()),
  isAuxiliaryWindow
}))

vi.mock('@/components/model-visibility-dialog', () => ({
  ModelVisibilityDialog: (props: { onOpenProviders: () => void }) => {
    dialog(props)

    return <button onClick={props.onOpenProviders}>add provider</button>
  }
}))

const addProvider = () => {
  const onOpenProviders = vi.fn()

  render(
    <ModelVisibilityOverlay onOpenProviders={onOpenProviders} ownerConnectionId="connection-a" profile="profile-a" />
  )
  fireEvent.click(screen.getByText('add provider'))

  return onOpenProviders
}

describe('ModelVisibilityOverlay Add provider', () => {
  beforeEach(() => {
    $gatewayState.set('open')
    // With no tile pane focused, the focused session is the selected one.
    $selectedStoredSessionId.set('primary')
    focus.set('primary')
    $sessionTiles.set([])
  })

  afterEach(() => {
    cleanup()
    focus.set(null)
    _resetSessionOwnerHintsForTests({ storage: true })
    startManualOnboarding.mockClear()
    isAuxiliaryWindow.mockReturnValue(false)
  })

  it("configures the current window's connection and profile", () => {
    addProvider()

    expect(startManualOnboarding).toHaveBeenCalledWith(undefined, {
      connectionId: 'connection-a',
      profile: 'profile-a'
    })
  })

  it('opens Settings in a window that has no onboarding overlay', () => {
    isAuxiliaryWindow.mockReturnValue(true)

    expect(addProvider()).toHaveBeenCalledWith({ connectionId: 'connection-a', profile: 'profile-a' })
    expect(startManualOnboarding).not.toHaveBeenCalled()
  })

  it('uses the open chat’s own agent while the window stays on another one', () => {
    $activeSessionId.set('runtime-primary')
    setSessionOwnerHint('primary', { connectionId: 'connection-b', profile: 'research' })

    addProvider()

    const owner = { connectionId: 'connection-b', profile: 'research' }

    expect(startManualOnboarding).toHaveBeenCalledWith(undefined, owner)
    expect(dialog.mock.lastCall?.[0]).toMatchObject({ ownerConnectionId: 'connection-b', profile: 'research' })
  })

  it.each([undefined, 'runtime-b'])('lists and sets up the focused tile’s agent (runtime %s)', async runtimeId => {
    $activeSessionId.set('runtime-primary')
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'connection-b', profile: 'profile-b' }, runtimeId, storedSessionId: 'tile' }
    ] as never)
    focus.set('tile')

    addProvider()

    const owner = { connectionId: 'connection-b', profile: 'profile-b' }
    const props = dialog.mock.lastCall?.[0]

    expect(startManualOnboarding).toHaveBeenCalledWith(undefined, owner)
    expect(props).toMatchObject({ ownerConnectionId: 'connection-b', profile: 'profile-b' })
    expect(props.sessionId ?? undefined).toBe(runtimeId)

    await props.request('model.options', {})
    expect(requestGatewayForAgent.mock.lastCall?.slice(0, 3)).toEqual(['connection-b', 'profile-b', 'model.options'])
  })
})
