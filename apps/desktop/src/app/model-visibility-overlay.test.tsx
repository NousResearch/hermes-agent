import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { ModelVisibilityOverlay } from './model-visibility-overlay'

const startManualOnboarding = vi.hoisted(() => vi.fn())
const isAuxiliaryWindow = vi.hoisted(() => vi.fn(() => false))

vi.mock('@/store/onboarding', () => ({ startManualOnboarding }))

vi.mock('@/store/windows', async importOriginal => ({
  ...(await importOriginal<object>()),
  isAuxiliaryWindow
}))

vi.mock('@/components/model-visibility-dialog', () => ({
  ModelVisibilityDialog: ({ onOpenProviders }: { onOpenProviders: () => void }) => (
    <button onClick={onOpenProviders}>add provider</button>
  )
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
    $sessionTiles.set([])
  })

  afterEach(() => {
    cleanup()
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
})
