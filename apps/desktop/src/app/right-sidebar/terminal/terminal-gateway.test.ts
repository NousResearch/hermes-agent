// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import { $connectionsRegistry } from '@/store/connections'
import { $connection } from '@/store/session'

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    {
      id: 'homelab',
      kind: 'remote',
      label: 'Homelab',
      tokenPreview: null,
      tokenSet: false,
      url: 'https://homelab.example'
    }
  ],
  primary: 'homelab',
  secureTokenStorage: true,
  version: 2
}

const dials: Array<{ protocols?: string | string[]; url: string }> = []

class RecordingSocket {
  static OPEN = 1
  readyState = 0
  binaryType = 'blob'
  onclose: unknown = null
  onerror: unknown = null
  onmessage: unknown = null

  constructor(url: string | URL, protocols?: string | string[]) {
    dials.push({ protocols, url: String(url) })
  }

  close() {}
  send() {}
}

afterEach(() => {
  dials.length = 0
  vi.unstubAllGlobals()
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
  $connection.set(null)
})

it('a terminal on a URL gateway runs on that gateway: the tab records it and dials its host terminal with the ticket outside the URL', async () => {
  const api = vi.fn(async () => ({ ticket: 'one-use-ticket' }))
  const nativeStart = vi.fn()

  ;(window as { hermesDesktop?: unknown }).hermesDesktop = {
    api,
    getConnectionFor: async () => ({ baseUrl: 'https://homelab.example' }),
    terminal: { start: nativeStart }
  }
  vi.stubGlobal('WebSocket', RecordingSocket)
  $connectionsRegistry.set(registry)
  $connection.set({ baseUrl: 'https://homelab.example', connectionId: 'homelab' } as HermesConnection)

  const { defaultTerminalGateway } = await import('./terminal-gateway')
  const gateway = defaultTerminalGateway()

  // The default is the active connection's machine, never This device under the remote's name.
  expect(gateway).toEqual({ connectionId: 'homelab' })

  const { terminalApiFor } = await import('./remote-terminal-api')
  void terminalApiFor(gateway, registry)!
    .start({ cols: 80, connectionId: 'homelab', rows: 24 })
    .catch(() => undefined)
  await vi.waitFor(() => expect(dials).toHaveLength(1))

  expect(nativeStart).not.toHaveBeenCalled()
  expect(api).toHaveBeenCalledWith(
    expect.objectContaining({
      connectionId: 'homelab',
      method: 'POST',
      path: '/api/webapp/socket-ticket?socket=host-terminal'
    })
  )
  const [{ protocols, url }] = dials
  expect(new URL(url).origin + new URL(url).pathname).toBe('wss://homelab.example/api/host-terminal')
  expect(url).not.toContain('one-use-ticket')
  expect(protocols).toEqual(['hermes-gateway-v1', 'hermes-gateway-ticket.one-use-ticket'])
})
