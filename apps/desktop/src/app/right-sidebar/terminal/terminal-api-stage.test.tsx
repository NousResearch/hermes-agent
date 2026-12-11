// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $connectionsRegistry } from '@/store/connections'

import { CONNECTION_LIST_WAIT_MS, useTerminalApiStage } from './terminal-api-stage'
import { $terminals } from './terminals'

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

afterEach(() => {
  vi.useRealTimers()
  $terminals.set([])
  $connectionsRegistry.set(null)
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

it('a remote tab restored before the connection list loads waits for it, says so if it never comes, and binds once it does', () => {
  vi.useFakeTimers()
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { terminal: {} }
  $connectionsRegistry.set(null)
  $terminals.set([{ auto: true, connectionId: 'homelab', cwd: '', id: 'restored', kind: 'user', title: 'bash' }])

  const { result } = renderHook(() => useTerminalApiStage('restored'))

  expect(result.current).toBe('pending')

  act(() => {
    vi.advanceTimersByTime(CONNECTION_LIST_WAIT_MS)
  })
  expect(result.current).toBe('unresolved')

  act(() => {
    $connectionsRegistry.set(registry)
  })
  expect(result.current).toBe('ready')

  act(() => {
    $connectionsRegistry.set({ ...registry, connections: registry.connections.filter(c => c.id !== 'homelab') })
  })
  expect(result.current).toBe('removed')
})
