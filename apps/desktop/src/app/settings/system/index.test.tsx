import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { SystemSettings } from './index'

const mocks = vi.hoisted(() => ({
  getCuratorStatus: vi.fn(async () => null),
  getLogs: vi.fn<(...args: [{ file?: string; lines?: number }]) => Promise<{ lines: string[] }>>(async () => ({
    lines: []
  })),
  getMemoryStatus: vi.fn(async () => null),
  getStatus: vi.fn(async () => ({
    active_sessions: 1,
    config_path: '',
    config_version: 1,
    env_path: '',
    gateway_exit_reason: null,
    gateway_health_url: null,
    gateway_platforms: {},
    gateway_running: true,
    gateway_state: 'open',
    gateway_updated_at: null,
    hermes_home: '',
    latest_config_version: 1,
    release_date: '',
    version: '1.2.3'
  }))
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesModule>()),
  getActionStatus: vi.fn(async () => ({ exit_code: 0, lines: [], name: '', pid: null, running: false })),
  getCuratorStatus: mocks.getCuratorStatus,
  getLogs: mocks.getLogs,
  getMemoryStatus: mocks.getMemoryStatus,
  getStatus: mocks.getStatus,
  getUsageAnalytics: vi.fn(),
  resetMemory: vi.fn(),
  resolveOwnerNow: () => ({ connectionId: 'local', profile: 'default' }),
  runBackup: vi.fn(),
  runCurator: vi.fn(),
  runDebugShare: vi.fn(),
  runDoctor: vi.fn(),
  runSecurityAudit: vi.fn(),
  setCuratorPaused: vi.fn()
}))

// MaintenancePanel gates Backup on the backend's capabilities; that status query is not under test.
vi.mock('../../hooks/use-host-support', () => ({
  useHostSupport: () => ({ configFile: true, realBrowserProfile: true })
}))

vi.mock('../../chat/sidebar/use-simplified-agents', () => ({
  useSimplifiedAgents: () => ({
    agents: [
      {
        connectionId: 'local',
        gateway: 'Workstation',
        id: '["local","default"]',
        label: 'Alpha',
        profile: 'default'
      }
    ]
  }),
  useSimplifiedOwner: () => 'local'
}))

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  mocks.getLogs.mockReset()
  mocks.getLogs.mockImplementation(async () => ({ lines: [] }))
  $shellChoice.set(null)
})

const renderPage = (route = '/settings?tab=system') =>
  render(
    <MemoryRouter initialEntries={[route]}>
      <SystemSettings />
    </MemoryRouter>
  )

it('keeps Logs collapsed and reads only the recent-activity log until it opens', () => {
  renderPage()

  expect(screen.getByText('Logs').closest('details')?.hasAttribute('open')).toBe(false)
  const askedFiles = mocks.getLogs.mock.calls.map(([query]) => query.file)

  expect(askedFiles).toEqual(['gui'])
})

it('opens the Logs section from a #logs link', () => {
  renderPage('/settings?tab=system#logs')

  expect(screen.getByText('Logs').closest('details')?.hasAttribute('open')).toBe(true)
  expect(mocks.getLogs).toHaveBeenCalled()
})

it('caps the Logs pane height so the inner scroller scrolls instead of stretching the page', async () => {
  mocks.getLogs.mockImplementation(async query => ({
    lines: query.file === 'agent' ? Array.from({ length: 200 }, (_, i) => `line ${i}`) : []
  }))
  renderPage('/settings?tab=system#logs')

  const logs = screen.getByText('Logs').closest('details')!
  const scroller = await waitFor(() => {
    const el = logs.querySelector<HTMLElement>('[data-selectable-text]')
    expect(el?.textContent).toContain('line 199')
    return el!
  })
  const pane = scroller.parentElement!

  expect(pane.className).toMatch(/\bmax-h-/)
  expect(pane.className.split(/\s+/)).toEqual(expect.arrayContaining(['flex', 'flex-col']))
  expect(scroller.className.split(/\s+/)).toEqual(expect.arrayContaining(['flex-1', 'min-h-0', 'overflow-y-auto']))
  expect(scroller.className.split(/\s+/)).not.toContain('h-full')
})

it('renders Startup on local native installs', () => {
  const originalDesktop = window.hermesDesktop
  window.hermesDesktop = {
    ...originalDesktop,
    gatewayService: {
      get: vi.fn(async () => ({
        available: true,
        backend: 'launchd' as const,
        installed: true,
        enabled: true,
        choice: 'install' as const,
        managed: false,
        reason: null
      })),
      set: vi.fn(),
      onChanged: vi.fn(() => () => undefined)
    }
  }
  $connection.set({ connectionId: 'local', mode: 'local' } as never)

  try {
    renderPage()

    expect(screen.getByRole('heading', { name: 'Startup' })).toBeTruthy()
  } finally {
    window.hermesDesktop = originalDesktop
    $connection.set(null)
  }
})
