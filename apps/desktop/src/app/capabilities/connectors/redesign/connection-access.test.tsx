// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import type { ConnectorToolsView, HostedConnectorsView } from '../data/queries'
import type { AccountRow, ConnectorCardModel } from '../types'

import { ConnectionSheet } from './connection-sheet'

const { TOOLS_VIEW } = vi.hoisted(() => ({
  TOOLS_VIEW: { current: null as null | ConnectorToolsView }
}))

vi.mock('../data/queries', () => ({ useConnectorTools: () => TOOLS_VIEW.current }))

const READ_TOOL = {
  categories: ['Files'],
  deprecated: false,
  description: 'Find files.',
  facet: 'read',
  hints: [],
  name: 'find_files',
  slug: 'find_files'
}

const WORK: AccountRow = {
  active: true,
  alias: 'Work',
  connection_id: 'ca_work',
  connector: 'googledrive',
  created_at: '2026-10-05T00:00:00Z',
  label: 'Google Drive account',
  status: 'active',
  updated_at: '2026-10-05T00:00:00Z'
}

const DRIVE: ConnectorCardModel = {
  inCatalog: true,
  name: 'Google Drive',
  residency: 'hosted',
  slug: 'googledrive',
  state: 'connected',
  stateWord: 'connected',
  ways: {
    hosted: { accounts: [WORK], connected: true, retiredAccounts: [], state: 'connected' },
    local: null
  }
}

const HOSTED = {
  accounts: [WORK],
  accountsLoaded: true,
  listSlugs: new Set(['googledrive']),
  phase: 'ready',
  policy: {
    member: { allowed: null, denied: new Set(), revision: 'rev-1', tags: { disable: [], enable: [] }, tools: {} },
    others: []
  },
  refetch: vi.fn(),
  retryRules: vi.fn(),
  rows: [],
  rulesFailed: false,
  rulesSignedOut: false,
  titles: {}
} as unknown as HostedConnectorsView

function tools(overrides: Partial<ConnectorToolsView>): ConnectorToolsView {
  return { refresh: vi.fn(), retry: vi.fn(), signedOut: false, status: null, tools: [], ...overrides }
}

function renderDrive(view: ConnectorToolsView) {
  TOOLS_VIEW.current = view

  return render(
    <I18nProvider>
      <ConnectionSheet
        agentControls
        card={DRIVE}
        controller={{ probes: {}, servers: {} } as unknown as McpServersController}
        hosted={HOSTED}
        onClose={vi.fn()}
        onConnect={vi.fn()}
        onDisconnectApp={vi.fn()}
        onGiveUp={vi.fn()}
        onOpenToolsPage={vi.fn()}
        onReconnect={vi.fn()}
        onRemoveAccount={vi.fn()}
        onRemoveLocalServer={vi.fn()}
        onRenameAccount={vi.fn()}
        onToggleForMe={vi.fn()}
        profile="default"
        togglePending={false}
      />
    </I18nProvider>
  )
}

function accessCard(): HTMLElement {
  return screen.getByRole('heading', { level: 3, name: 'Access' }).closest('section') as HTMLElement
}

afterEach(cleanup)

describe('ConnectionSheet access summary', () => {
  it('reports a working sign-in with tools as connected', () => {
    renderDrive(tools({ tools: [READ_TOOL] }))

    expect(screen.getByText('Connected')).toBeTruthy()
    expect(within(accessCard()).getByText('Signed in as Work')).toBeTruthy()
    expect(within(accessCard()).getByText('1 tool found')).toBeTruthy()
  })

  it('never calls a valid sign-in with an empty tool list healthy or expired', () => {
    const view = tools({ tools: [] })
    renderDrive(view)

    expect(screen.queryByText('Connected')).toBeNull()
    expect(screen.getByText('Signed in')).toBeTruthy()
    const card = accessCard()
    expect(within(card).getByText('Signed in as Work')).toBeTruthy()
    expect(within(card).getByText('No tools found')).toBeTruthy()
    expect(card.textContent).not.toMatch(/expired|revoked|reconnect/i)

    fireEvent.click(within(card).getByRole('button', { name: 'Look again' }))
    expect(view.refresh).toHaveBeenCalledTimes(1)
  })

  it('keeps the sign-in apart from a tool list that failed to load', () => {
    const view = tools({ status: 'unavailable' })
    renderDrive(view)

    expect(screen.queryByText('Connected')).toBeNull()
    const card = accessCard()
    expect(within(card).getByText('Signed in as Work')).toBeTruthy()
    expect(within(card).getByText('Couldn’t load tools')).toBeTruthy()
    expect(card.textContent).not.toMatch(/expired|revoked/i)

    fireEvent.click(within(card).getByRole('button', { name: 'Try again' }))
    expect(view.retry).toHaveBeenCalledTimes(1)
  })
})
