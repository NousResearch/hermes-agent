import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type * as AgentPlugins from '@/store/agent-plugins'
import { $agentPlugins, $agentPluginsOwnerKey, $agentPluginsProfile, $agentPluginsStatus } from '@/store/agent-plugins'
import type * as Notifications from '@/store/notifications'
import type { NotificationInput } from '@/store/notifications'

import { AgentCollectionPage } from './collection-page'

const { notices, toggle } = vi.hoisted(() => ({
  notices: vi.fn<(input: NotificationInput) => void>(),
  toggle: vi.fn<(...args: unknown[]) => Promise<void>>()
}))

vi.mock('@/store/notifications', async original => ({
  ...(await original<typeof Notifications>()),
  notify: notices
}))
vi.mock('@/hermes', async original => ({
  ...(await original<typeof HermesApi>()),
  setSkillEnabled: toggle,
  setToolsetEnabled: toggle
}))
vi.mock('../capabilities/skills/skills-data', () => ({
  skillsQueryKey: () => ['undo-skills'],
  useSkillsQuery: () => ({ data: [{ name: 'alpha', enabled: true }], isPending: false, isError: false })
}))
vi.mock('../capabilities/toolsets/toolsets-data', () => ({
  toolsetsQueryKey: () => ['undo-tools'],
  useToolsetsQuery: () => ({
    data: [{ name: 'alpha', enabled: true, configured: true, tools: [] }],
    isPending: false,
    isError: false
  })
}))
vi.mock('./settings-editor', () => ({ AgentToolKeys: () => null }))
vi.mock('../settings/config-settings', () => ({ ConfigSettings: () => null }))
vi.mock('../settings/settings-owner-request', () => ({
  useSettingsGatewayRequest: () => Object.assign(vi.fn(), { ownerKey: 'undo-owner' })
}))
vi.mock('@/store/agent-plugins', async original => ({
  ...(await original<typeof AgentPlugins>()),
  loadAgentPlugins: vi.fn(async () => undefined),
  toggleAgentPlugin: (_request: unknown, name: string, enabled: boolean, _error: string, profile: string) =>
    toggle(name, enabled, { connectionId: 'local', profile })
}))

beforeEach(() => {
  notices.mockClear()
  toggle.mockReset().mockResolvedValue(undefined)
  $agentPlugins.set([{ name: 'alpha', description: '', source: 'user', status: 'enabled', version: '1' }])
  $agentPluginsOwnerKey.set('undo-owner')
  $agentPluginsProfile.set('workbot')
  $agentPluginsStatus.set('ready')
})
afterEach(() => {
  cleanup()
  queryClient.clear()
  $agentPlugins.set([])
  $agentPluginsOwnerKey.set(undefined)
  $agentPluginsProfile.set(null)
  $agentPluginsStatus.set('idle')
})

it.each(['skills', 'actions', 'plugins'] as const)(
  'reports a failed %s Undo and lets its retry fail and recover',
  async collection => {
    const owner = { connectionId: 'local', profile: 'workbot' }
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <AgentCollectionPage collection={collection} owner={owner} />
        </MemoryRouter>
      </QueryClientProvider>
    )
    fireEvent.click(screen.getByRole('button', { name: 'Turn all off' }))
    await waitFor(() => expect(notices).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' })))
    expect(toggle).toHaveBeenLastCalledWith('alpha', false, owner)
    const undo = notices.mock.calls.at(-1)?.[0].action
    expect(undo?.label).toBe('Undo')
    toggle.mockRejectedValueOnce(new Error('gateway disconnected'))
    await act(async () => {
      undo?.onClick()
    })
    await waitFor(() => expect(notices.mock.calls.at(-1)?.[0].kind).toBe('error'))
    expect(toggle).toHaveBeenLastCalledWith('alpha', true, owner)
    expect(notices.mock.calls.at(-1)?.[0].message).toContain('Couldn’t save')

    const retry = notices.mock.calls.at(-1)?.[0].action
    expect(retry?.label).toBe('Retry')
    toggle.mockRejectedValueOnce(new Error('still disconnected'))
    await act(async () => {
      retry?.onClick()
    })
    expect(notices.mock.calls.filter(([notice]) => notice.kind === 'error')).toHaveLength(2)
    await act(async () => {
      notices.mock.calls.at(-1)?.[0].action?.onClick()
    })
    expect(toggle).toHaveBeenCalledTimes(4)
    expect(toggle).toHaveBeenLastCalledWith('alpha', true, owner)
    expect(notices.mock.calls.filter(([notice]) => notice.kind === 'error')).toHaveLength(2)
  }
)
