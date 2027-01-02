// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connection-registry-state'

import { hermesApi, setConnectionAnswering } from './client'

const REGISTRY = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    { cloudAccountId: 'a', cloudMachineId: 'm1', id: 'owl', kind: 'cloud', label: 'Night owl', tokenPreview: null, tokenSet: false }
  ],
  lastUsed: 'local',
  launchMode: 'primary',
  primary: 'local',
  secureTokenStorage: true,
  version: 2
} as unknown as DesktopConnectionsRegistry

const originalDesktop = window.hermesDesktop

it('treats an agent Light added from the Portal as a Cloud machine', async () => {
  const api = transport()
  vi.stubGlobal('navigator', { userActivation: { isActive: false } })
  $connectionsRegistry.set({
    ...REGISTRY,
    connections: [{ id: 'owl', kind: 'cloud', label: 'Night owl', portalAgentId: 'agt_1', tokenPreview: null, tokenSet: false }]
  } as unknown as DesktopConnectionsRegistry)
  await hermesApi({ connectionId: 'owl', path: '/api/status' })
  expect(api.mock.calls[0][0]).toMatchObject({ passive: true })
})

afterEach(() => {
  setConnectionAnswering('owl', false)
  $connectionsRegistry.set(null)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: originalDesktop, writable: true })
  vi.unstubAllGlobals()
})

function transport() {
  const api = vi.fn(async (_request: unknown) => ({}))
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api }, writable: true })
  $connectionsRegistry.set(REGISTRY)

  return api
}

const userActing = (isActive: boolean) =>
  vi.stubGlobal('navigator', { ...navigator, userActivation: { hasBeenActive: true, isActive } })

const sent = (api: ReturnType<typeof transport>) =>
  api.mock.calls.map(([request]) => (request as { passive?: boolean }).passive ?? false)

it('sends a Cloud machine’s automatic requests as background contact, and only those', async () => {
  const api = transport()

  // After a gateway restart, nobody clicked: the session reload must not wake the machine.
  userActing(false)
  await hermesApi({ connectionId: 'owl', path: '/api/sessions/s1' })
  // This device's own requests, and a machine whose socket is open (it is answering), go as before.
  await hermesApi({ connectionId: 'local', path: '/api/sessions/s1' })
  setConnectionAnswering('owl', true)
  await hermesApi({ connectionId: 'owl', path: '/api/sessions/s1/messages' })
  setConnectionAnswering('owl', false)
  // The user's own click or key press: it may wake the machine.
  userActing(true)
  await hermesApi({ connectionId: 'owl', path: '/api/sessions/s2' })

  expect(sent(api)).toEqual([true, false, false, false])
})
