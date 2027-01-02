import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { VoiceEngineRows } from '@/app/chat/composer/voice-engine-rows'
import { ModelMenuPanel } from '@/app/shell/model-menu-panel'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $gatewayState,
  $modelPickerOpen,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $voiceLiveStatus } from '@/store/voice-live'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ModelPickerOverlay } from './model-picker-overlay'

const setup = vi.hoisted(() => ({ startManualOnboarding: vi.fn(), startManualProviderOAuth: vi.fn() }))

vi.mock('@/store/onboarding', async importOriginal => ({ ...(await importOriginal<object>()), ...setup }))

stubResizeObserver()
stubMenuDomApis()

const EXPIRED = { models: [], name: 'Nous Portal', reauth_required: true, slug: 'nous' }
const requestGateway = vi.fn(async () => ({ model: '', provider: '', providers: [EXPIRED] }))

// The window is on the agent `default` of this device; the open main chat belongs to someone else.
beforeEach(() => {
  $activeGatewayProfile.set('default')
  $gatewayState.set('open')
  $selectedStoredSessionId.set('chat')
  $activeSessionId.set('runtime-chat')
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $modelPickerOpen.set(false)
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  $gatewayState.set('idle')
  _resetSessionOwnerHintsForTests({ storage: true })
})

const show = (node: React.ReactNode) =>
  render(
    <MemoryRouter>
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        {node}
      </QueryClientProvider>
    </MemoryRouter>
  )

it('opens the voice engine key page for the chat, not for the agent Settings last showed', async () => {
  $settingsScopeOverride.set('elsewhere')
  $voiceLiveStatus.set({
    available: true,
    engines: { 'gemini-live': { available: false } },
    mode: 'chained',
    selected: 'chained'
  } as never)
  show(
    <DropdownMenu open>
      <DropdownMenuContent>
        <VoiceEngineRows disabled={false} />
      </DropdownMenuContent>
    </DropdownMenu>
  )

  fireEvent.click(await screen.findByRole('menuitem', { name: /Gemini Live: add a Gemini API key/ }))
  expect($settingsScopeOverride.get()).toBeNull()
  $voiceLiveStatus.set(null)
})

describe.each([
  { connectionId: 'local', profile: 'research' },
  { connectionId: 'studio', profile: 'research' }
])('a main chat of $profile on $connectionId, with the window on another agent', owner => {
  beforeEach(() => setSessionOwnerHint('chat', owner))

  it('signs that agent in from an expired row in the model menu', async () => {
    show(
      <DropdownMenu open>
        <DropdownMenuContent>
          <ModelMenuPanel
            onSelectModel={vi.fn()}
            ownerConnectionId="local"
            profile="default"
            requestGateway={requestGateway as never}
          />
        </DropdownMenuContent>
      </DropdownMenu>
    )

    fireEvent.click(await screen.findByRole('menuitem', { name: /Sign in again/ }))
    expect(setup.startManualProviderOAuth).toHaveBeenCalledWith('nous', owner)
  })

  it('adds a provider for that agent from the full model picker, and lists its models', async () => {
    $modelPickerOpen.set(true)
    show(
      <ModelPickerOverlay
        onSelect={vi.fn()}
        ownerConnectionId="local"
        profile="default"
        requestGateway={requestGateway as never}
      />
    )

    // Asked by session, which the dispatcher sends to the agent that owns the chat.
    await waitFor(() =>
      expect(requestGateway).toHaveBeenCalledWith(
        'model.options',
        expect.not.objectContaining({ profile: expect.anything() })
      )
    )
    fireEvent.click(await screen.findByRole('button', { name: 'Add provider' }))
    expect(setup.startManualOnboarding).toHaveBeenCalledWith(undefined, owner)
  })
})
