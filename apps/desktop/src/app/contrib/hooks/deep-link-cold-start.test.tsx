/**
 * A `hermes://` link that starts the app is delivered before the first connection. An install opened then
 * belongs to no machine: the plugin review closed itself, and the skill install refused its destination.
 */
import { act, render, renderHook, screen, waitFor } from '@testing-library/react'
import { batch } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PluginInstallModal } from '@/app/settings/plugin-install-modal'
import type { HermesConnection } from '@/global'
import { setApiRequestConnection, setApiRequestProfile } from '@/hermes'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { closePluginInstallRequest } from '@/store/plugin-install-request'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection } from '@/store/session'

import { useDesktopIntegrations } from './use-desktop-integrations'

vi.mock('@/store/windows', async importOriginal => ({ ...(await importOriginal<object>()), isHudWindow: () => false }))
vi.mock('@/app/gateway/hooks/use-gateway-request', () => ({
  useGatewayRequest: () => ({ requestGateway: vi.fn(async () => ({ plugins: [] })) })
}))

type DeepLink = (payload: { kind: string; name: string; params: Record<string, string> }) => void

const desktopWindow = window as unknown as { hermesDesktop: unknown }
const originalBridge = desktopWindow.hermesDesktop
let deliver: DeepLink

/** The boot hook's order: profile and connection in one frame, then the request scope. */
const connect = () =>
  act(async () => {
    batch(() => {
      $activeGatewayProfile.set('work')
      $connection.set({ baseUrl: 'http://127.0.0.1:1', connectionId: 'local', mode: 'local' } as HermesConnection)
    })
    setApiRequestProfile('work')
    setApiRequestConnection('local')
  })

beforeEach(() => {
  desktopWindow.hermesDesktop = {
    onDeepLink: (listener: DeepLink) => {
      deliver = listener
    },
    signalDeepLinkReady: vi.fn()
  }
  $activeGatewayProfile.set('default')
  $connection.set(null)
  setApiRequestProfile(null)
  setApiRequestConnection(null)
  renderHook(() =>
    useDesktopIntegrations({
      activeProfile: 'default',
      chatOpen: false,
      hasPreview: false,
      locationPathname: '/',
      navigate: vi.fn(),
      profileReady: true,
      refreshSessions: vi.fn(),
      resumeExhaustedSessionId: null,
      resumeLastSession: false,
      routedSessionId: null,
      runtimeIdByStoredSessionId: { current: new Map() },
      sessions: []
    })
  )
})

afterEach(() => {
  closePluginInstallRequest()
  settleConfirm(false)
  $connection.set(null)
  setApiRequestProfile(null)
  setApiRequestConnection(null)
  desktopWindow.hermesDesktop = originalBridge
})

it('shows the plugin review, for the connected profile, once the app has connected', async () => {
  render(
    <MemoryRouter>
      <PluginInstallModal />
    </MemoryRouter>
  )

  act(() => deliver({ kind: 'plugin', name: 'install', params: { repo: 'owner/repo' } }))
  await connect()

  await waitFor(() => expect(screen.queryByRole('dialog')?.textContent).toContain('work'))
})

it('offers the skill install for the destination the app connected to', async () => {
  act(() => deliver({ kind: 'skill', name: 'install', params: { identifier: 'owner/repo/demo' } }))
  await connect()

  await waitFor(() => expect(JSON.stringify($confirmRequest.get())).toContain('work'))
})
