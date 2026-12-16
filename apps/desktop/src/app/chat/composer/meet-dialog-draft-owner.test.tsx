// @vitest-environment jsdom
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import type * as Hermes from '@/hermes'
import { I18nProvider } from '@/i18n'
import { _resetConnectionsForTests, setConnectionsRegistry } from '@/store/connections'
import {
  activeGatewayConnectionId,
  closeSecondaryGateways,
  configureGatewayRegistry,
  setPrimaryGateway,
  setPrimaryGatewayConnection
} from '@/store/gateway'
import { $meetInventory, $meetNotes, currentMeetOwner } from '@/store/meet'
import { $activeGatewayProfile, $newChatProfile, $newChatRoute, newSessionInAgent } from '@/store/profile'
import { $selectedStoredSessionId, setConnection } from '@/store/session'

import { MeetDialog } from './meet-dialog'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'

const meetFetches = vi.hoisted(() => [] as string[])

vi.mock('@/app/contrib/hooks/use-background-sync', () => ({ resetLiveRuntimeTracking: vi.fn() }))
vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof Hermes>()

  return {
    ...actual,
    getProfiles: vi.fn(async () => ({ profiles: [{ name: 'default' }, { name: 'work' }] })),
    hermesApi: vi.fn(async ({ path, profile }: { path: string; profile?: string }) => {
      if (path.startsWith('/api/meetings')) {
        meetFetches.push(`${profile}:${path}`)
      }

      return { current: 'default', profiles: [{ name: 'default' }, { name: 'work' }] }
    }),
    HermesGateway: class {
      connectionState = 'closed'
      wsUrl = ''
      connect = async (url: string) => {
        this.wsUrl = url
        this.connectionState = 'open'
      }
      close = () => {
        this.connectionState = 'closed'
      }
      onEvent = () => () => undefined
      onState = () => () => undefined
      request = async () => ({})
    }
  }
})

const registry: DesktopConnectionsRegistry = {
  version: 2,
  primary: 'local',
  secureTokenStorage: true,
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null },
    { id: 'other', kind: 'remote', label: 'Other', tokenSet: true, tokenPreview: null }
  ]
}

function descriptor(connectionId: string, profile = 'default'): HermesConnection {
  return {
    connectionId,
    profile,
    registryScoped: true,
    isFullscreen: false,
    nativeOverlayWidth: 0,
    logs: [],
    windowButtonPosition: null,
    mode: connectionId === 'local' ? 'local' : 'remote',
    authMode: 'token',
    token: 'test',
    wsUrl: `ws://${connectionId}.invalid/ws`,
    baseUrl: `http://${connectionId}.invalid`
  }
}

// The other gateway never answers: its agent cannot be activated.
const getConnectionFor = vi.fn(async ({ connectionId, profile }: { connectionId: string; profile: string }) => {
  if (connectionId === 'other') {
    throw new Error('offline')
  }

  return descriptor(connectionId, profile)
})

const notesBox = () => screen.queryByRole('textbox', { name: 'Notes' }) as HTMLTextAreaElement | null
const mismatch = (view: ReturnType<typeof render>) => view.baseElement.querySelector('[data-meet-route-mismatch]')

async function settle() {
  await act(async () => {
    for (let i = 0; i < 10; i += 1) {
      await new Promise(resolve => setTimeout(resolve, 0))
    }
  })
}

beforeEach(() => {
  _resetConnectionsForTests()
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      getConnectionFor,
      getGatewayWsUrlFor: vi.fn(async ({ connectionId }) => ({ ok: true, wsUrl: `ws://${connectionId}.invalid/ws` })),
      api: vi.fn(async () => ({ current: 'default', profiles: [{ name: 'default' }] }))
    }
  })
  setConnectionsRegistry(registry)
  setPrimaryGateway({ connectionState: 'open', request: vi.fn(async () => ({})) } as never, 'default')
  setPrimaryGatewayConnection({ connectionId: 'local', mode: 'local' })
  setConnection(descriptor('local'))
  configureGatewayRegistry({ onEvent: vi.fn(), onActiveRouteChanged: profile => $activeGatewayProfile.set(profile) })
  $activeGatewayProfile.set('default')
  // The window's own agent already has notes.
  $meetNotes.set({ owner: currentMeetOwner(), text: 'local default notes' })
})

afterEach(() => {
  cleanup()
  closeSecondaryGateways()
  $newChatRoute.set(null)
  $newChatProfile.set(null)
  $selectedStoredSessionId.set(null)
  $meetNotes.set(null)
  $meetInventory.set(null)
  meetFetches.length = 0
})

it("never shows or starts the previous agent's notes on a draft pinned to an agent that failed to activate", async () => {
  const view = render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
        <MeetDialog onOpenChange={() => undefined} open />
      </ComposerScopeProvider>
    </I18nProvider>
  )

  await settle()
  // Control: the window agent's own draft sees its notes.
  expect(notesBox()?.value).toBe('local default notes')

  newSessionInAgent({ connectionId: 'other', profile: 'work' })
  await settle()
  await vi.waitFor(() => expect(getConnectionFor).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'other' })))
  await settle()

  // Activation failed: the draft stays pinned to other/work while the local gateway stays open.
  expect($newChatRoute.get()).toEqual({ connectionId: 'other', profile: 'work' })
  expect(activeGatewayConnectionId()).toBe('local')
  expect($activeGatewayProfile.get()).toBe('default')
  const fetchesBefore = meetFetches.length

  expect(mismatch(view)?.textContent).toContain('the work agent')
  expect(notesBox()).toBeNull()
  expect(screen.queryByRole('button', { name: 'Start notes' })).toBeNull()
  expect(screen.queryByRole('checkbox')).toBeNull()
  await settle()
  expect(meetFetches.length).toBe(fetchesBefore)

  // An existing chat on the main pane keeps the window agent's notes.
  act(() => $selectedStoredSessionId.set('stored-1'))
  expect(mismatch(view)).toBeNull()
  expect(notesBox()?.value).toBe('local default notes')

  // Back on the draft, re-pinning to the window's own agent clears the mismatch without remounting.
  act(() => $selectedStoredSessionId.set(null))
  expect(mismatch(view)?.textContent).toContain('the work agent')
  newSessionInAgent({ connectionId: 'local', profile: 'default' })
  await settle()
  expect(mismatch(view)).toBeNull()
  expect(notesBox()?.value).toBe('local default notes')
})
