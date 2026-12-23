// @vitest-environment jsdom
import { renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

const loadMcpUsage = vi.fn(async (..._args: unknown[]) => ({}))

vi.mock('./mcp-status', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  loadMcpUsage: (...args: unknown[]) => loadMcpUsage(...args)
}))

import { useMcpProbes } from './use-mcp-probes'

describe('useMcpProbes usage fetch', () => {
  it('skips loadMcpUsage when neither config nor plugin MCP servers are present', async () => {
    loadMcpUsage.mockClear()
    const profileEpoch = { current: 1 }

    const { rerender } = renderHook(
      ({ servers }) =>
        useMcpProbes({
          appProfile: 'default',
          pluginServers: [],
          profileEpoch,
          scopeProfileKey: 'default',
          servers
        }),
      { initialProps: { servers: {} as Record<string, { command?: string; enabled?: boolean }> } }
    )

    await new Promise(resolve => setTimeout(resolve, 20))
    expect(loadMcpUsage).not.toHaveBeenCalled()

    rerender({ servers: { github: { command: 'npx', enabled: true } } })
    await waitFor(() => expect(loadMcpUsage).toHaveBeenCalledTimes(1))
  })
})
