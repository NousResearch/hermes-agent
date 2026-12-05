// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'
import type { TerminalBackendInfo } from '@/types/hermes'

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

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof Hermes>()),
  getTerminalBackends: async () => ({ active: 'local', backends: BACKENDS })
}))

const { blockedTerminalBackends, HostGatedConfigField } = await import('./host-gated-config-field')

afterEach(cleanup)

describe('terminal.backend config row', () => {
  it('names each backend that cannot run on the machine, and why', async () => {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <HostGatedConfigField
          onChange={vi.fn()}
          schema={{ options: ['local', 'docker', 'ssh'], type: 'select' }}
          schemaKey="terminal.backend"
          value="local"
        />
      </QueryClientProvider>
    )

    expect(await screen.findByText(`Docker / Podman: ${DETAIL}`)).toBeTruthy()
  })

  it('never blocks the backend already in use, so its row can still be changed', () => {
    expect(blockedTerminalBackends(BACKENDS, 'local').map(b => b.name)).toEqual(['docker'])
    expect(blockedTerminalBackends(BACKENDS, 'docker')).toEqual([])
  })
})
