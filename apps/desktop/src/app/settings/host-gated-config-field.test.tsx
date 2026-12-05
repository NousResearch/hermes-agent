// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope, setApiRequestConnection } from '@/api/client'
import type * as Hermes from '@/hermes'
import { queryClient as sharedQueryClient } from '@/lib/query-client'
import { $connection } from '@/store/session'
import type { StatusResponse, TerminalBackendInfo, TerminalBackendsResponse } from '@/types/hermes'

const DETAIL = 'Hermes runs inside a container with no Docker engine attached.'

const row = (name: string, label: string, status: TerminalBackendInfo['status'], detail = ''): TerminalBackendInfo => ({
  active: name === 'local',
  description: '',
  detail,
  label,
  name,
  status
})

const BACKENDS = [row('local', 'Local', 'ready'), row('docker', 'Docker / Podman', 'unavailable', DETAIL)]
const LOCAL_BACKENDS = [row('local', 'Local', 'ready'), row('docker', 'Docker / Podman', 'ready')]

const mocks = vi.hoisted(() => ({
  getStatus: vi.fn<(...args: unknown[]) => Promise<StatusResponse>>(),
  getTerminalBackends: vi.fn<(...args: unknown[]) => Promise<TerminalBackendsResponse>>()
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getStatus: (...args: unknown[]) => mocks.getStatus(...args),
  getTerminalBackends: (...args: unknown[]) => mocks.getTerminalBackends(...args)
}))

const { useHostSupport } = await import('../hooks/use-host-support')
const { blockedTerminalBackends, HostGatedConfigField } = await import('./host-gated-config-field')

afterEach(() => {
  cleanup()
  sharedQueryClient.clear()
  $connection.set(null)
  setApiRequestConnection(null)
  mocks.getStatus.mockReset()
  mocks.getTerminalBackends.mockReset()
})

const backendRow = (
  <HostGatedConfigField
    onChange={vi.fn()}
    schema={{ options: ['local', 'docker', 'ssh'], type: 'select' }}
    schemaKey="terminal.backend"
    value="local"
  />
)

describe('terminal.backend config row', () => {
  it('names each backend that cannot run on the machine, and why', async () => {
    mocks.getTerminalBackends.mockResolvedValue({ active: 'local', backends: BACKENDS })
    render(<QueryClientProvider client={new QueryClient()}>{backendRow}</QueryClientProvider>)

    expect(await screen.findByText(`Docker / Podman: ${DETAIL}`)).toBeTruthy()
  })

  it('never blocks the backend already in use, so its row can still be changed', () => {
    expect(blockedTerminalBackends(BACKENDS, 'local').map(b => b.name)).toEqual(['docker'])
    expect(blockedTerminalBackends(BACKENDS, 'docker')).toEqual([])
  })
})

describe('switching gateways', () => {
  it('keeps each gateway its own host-support and terminal-backends answer', async () => {
    const localStatus = { config_file_tooling: true, real_browser_profile: true } as StatusResponse
    const cloudStatus = { config_file_tooling: false, real_browser_profile: false } as StatusResponse
    const localBackends = { active: 'local', backends: LOCAL_BACKENDS }
    const cloudBackends = { active: 'local', backends: BACKENDS }

    // Answer as the gateway the request actually goes to: a pinned connection, else the ambient one.
    const target = (scope: unknown) =>
      (scope && typeof scope === 'object' && 'connectionId' in scope && typeof scope.connectionId === 'string'
        ? scope.connectionId
        : $apiRequestScope.get().connectionId) ?? 'local'

    mocks.getStatus.mockImplementation(async scope => (target(scope) === 'cloud-1' ? cloudStatus : localStatus))
    mocks.getTerminalBackends.mockImplementation(async scope =>
      target(scope) === 'cloud-1' ? cloudBackends : localBackends
    )

    // The app's order: the request scope moves first, then the connection id publishes.
    const switchGateway = (connectionId: string, mode: 'local' | 'remote') => {
      setApiRequestConnection(connectionId)
      $connection.set({ connectionId, mode } as never)
    }

    switchGateway('local', 'local')

    const wrapper = ({ children }: { children: ReactNode }) =>
      createElement(QueryClientProvider, { client: sharedQueryClient }, children)

    const { result } = renderHook(() => useHostSupport(), { wrapper })
    render(<QueryClientProvider client={sharedQueryClient}>{backendRow}</QueryClientProvider>)

    const slot = (root: string, connectionId: string) => sharedQueryClient.getQueryData([root, connectionId, 'default'])

    await waitFor(() => {
      expect(slot('host-support', 'local')).toEqual(localStatus)
      expect(slot('terminal-backends', 'local')).toEqual(localBackends)
    })

    await act(async () => switchGateway('cloud-1', 'remote'))

    await waitFor(() => {
      expect(result.current).toMatchObject({ configFile: false, realBrowserProfile: false })
      expect(screen.getByText(`Docker / Podman: ${DETAIL}`)).toBeTruthy()
    })

    expect(slot('host-support', 'cloud-1')).toEqual(cloudStatus)
    expect(slot('terminal-backends', 'cloud-1')).toEqual(cloudBackends)
    expect(slot('host-support', 'local')).toEqual(localStatus)
    expect(slot('terminal-backends', 'local')).toEqual(localBackends)

    await act(async () => switchGateway('local', 'local'))

    await waitFor(() => expect(result.current).toMatchObject({ configFile: true, realBrowserProfile: true }))
    expect(screen.queryByText(`Docker / Podman: ${DETAIL}`)).toBeNull()
    expect(slot('host-support', 'cloud-1')).toEqual(cloudStatus)
    expect(slot('terminal-backends', 'cloud-1')).toEqual(cloudBackends)
  })
})
