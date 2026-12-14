// @vitest-environment jsdom
import type { ConnectorCheckResult, ConnectorChecksResult, ConnectorDraftResult } from '@hermes/shared'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import type { ConnectorToolsView, HostedConnectorsView } from '../data/queries'
import type * as ConnectorRpc from '../data/rpc'
import type { AccountRow, ConnectorCardModel } from '../types'

import { ConnectionSheet } from './connection-sheet'

const { TOOLS_VIEW } = vi.hoisted(() => ({
  TOOLS_VIEW: { current: null as null | ConnectorToolsView }
}))

vi.mock('../data/queries', () => ({ useConnectorTools: () => TOOLS_VIEW.current }))

const ITEM_TOOLS = [{ argument: 'file_id', tool: 'find_files' }]

const { CHECKS, DRAFT, RUN } = vi.hoisted(() => ({
  CHECKS: {
    current: { item_tools: [{ argument: 'file_id', tool: 'find_files' }], records: [] } as ConnectorChecksResult,
    fail: false
  },
  DRAFT: vi.fn(async (..._args: unknown[]): Promise<ConnectorDraftResult> => {
    throw new Error('unset')
  }),
  RUN: vi.fn(async (..._args: unknown[]): Promise<ConnectorCheckResult> => {
    throw new Error('unset')
  })
}))

vi.mock('../data/rpc', async importOriginal => ({
  ...(await importOriginal<typeof ConnectorRpc>()),
  connectorChecks: async () => {
    if (CHECKS.fail) {
      throw new Error('checks unavailable')
    }

    return CHECKS.current
  },
  runConnectorCheck: (...args: unknown[]) => RUN(...args),
  runConnectorDraft: (...args: unknown[]) => DRAFT(...args)
}))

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
  return { refresh: vi.fn(), retry: vi.fn(), signedOut: false, stale: false, status: null, tools: [], ...overrides }
}

function renderDrive(view: ConnectorToolsView, accounts: AccountRow[] = [WORK], onReconnect = vi.fn()) {
  TOOLS_VIEW.current = view
  const card = { ...DRIVE, ways: { hosted: { ...DRIVE.ways.hosted!, accounts }, local: null } } as ConnectorCardModel

  return render(
    <QueryClientProvider client={queryClient}>
      <I18nProvider>
        <ConnectionSheet
          agentControls
          card={card}
          controller={{ probes: {}, servers: {} } as unknown as McpServersController}
          hosted={HOSTED}
          onClose={vi.fn()}
          onConnect={vi.fn()}
          onDisconnectApp={vi.fn()}
          onGiveUp={vi.fn()}
          onOpenToolsPage={vi.fn()}
          onReconnect={onReconnect}
          onRemoveAccount={vi.fn()}
          onRemoveLocalServer={vi.fn()}
          onRenameAccount={vi.fn()}
          onToggleForMe={vi.fn()}
          profile="default"
          togglePending={false}
        />
      </I18nProvider>
    </QueryClientProvider>
  )
}

function accessCard(): HTMLElement {
  return screen.getByRole('heading', { level: 3, name: 'Access' }).closest('section') as HTMLElement
}

afterEach(() => {
  cleanup()
  queryClient.clear()
  RUN.mockReset()
  DRAFT.mockReset()
  CHECKS.current = { item_tools: ITEM_TOOLS, records: [] }
  CHECKS.fail = false
})

describe('ConnectionSheet access summary', () => {
  it('reports a working sign-in with tools as connected', () => {
    renderDrive(tools({ tools: [READ_TOOL] }))

    expect(screen.getByText('Connected')).toBeTruthy()
    expect(within(accessCard()).getByText('Signed in as Work')).toBeTruthy()
    expect(within(accessCard()).getByText('1 tool found')).toBeTruthy()
  })

  it('never calls a valid sign-in with an empty tool list healthy or expired', async () => {
    const view = tools({ tools: [] })
    renderDrive(view)

    expect(screen.queryByText('Connected')).toBeNull()
    expect(screen.getByText('Signed in')).toBeTruthy()
    const card = accessCard()
    expect(within(card).getByText('Signed in as Work')).toBeTruthy()
    expect(within(card).getByText('No tools found')).toBeTruthy()
    expect(card.textContent).not.toMatch(/expired|revoked|reconnect/i)
    // An app Hermes can test, whose listing is merely empty, is not called untestable.
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(card.querySelector('[data-access-check]')?.getAttribute('data-access-check')).toBe('idle')
    expect(card.textContent).not.toMatch(/no read-only test/)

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

const HOME: AccountRow = { ...WORK, alias: 'home', connection_id: 'ca_home' }

const result = (status: ConnectorCheckResult['status'], answeredBy: null | string = null): ConnectorCheckResult => ({
  account: 'home',
  answered_by: answeredBy,
  message: '',
  record: { account: 'home', connection_id: 'ca_home', last_checked_at: 1, last_status: status },
  status
})

describe('ConnectionSheet access summary, sign-in states', () => {
  it('names only active accounts as signed in, and shows no Access card for a sign-in that never finished', () => {
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, { ...HOME, status: 'expired' }])
    expect(within(accessCard()).getByText('Signed in as Work')).toBeTruthy()
    expect(within(accessCard()).getByText('Not signed in: home')).toBeTruthy()
    cleanup()

    renderDrive(tools({ tools: [READ_TOOL] }), [{ ...WORK, status: 'failed' }])
    expect(screen.queryByRole('heading', { level: 3, name: 'Access' })).toBeNull()
    expect(screen.queryByText(/Signed in as/)).toBeNull()
  })

  it('says a failed refresh is showing an earlier listing instead of passing it off as fresh', () => {
    const view = tools({ stale: true, tools: [READ_TOOL] })
    renderDrive(view)

    expect(screen.queryByText('Connected')).toBeNull()
    const card = accessCard()
    expect(within(card).getByText('Couldn’t refresh tools; showing the 1 found earlier')).toBeTruthy()
    fireEvent.click(within(card).getByRole('button', { name: 'Try again' }))
    expect(view.retry).toHaveBeenCalledTimes(1)
  })
})

describe('ConnectionSheet access check', () => {
  it('refuses to test an app with no single-item read before anything is sent', async () => {
    CHECKS.current = { item_tools: [], records: [] }
    renderDrive(tools({ tools: [{ ...READ_TOOL, facet: 'write', slug: 'upload_file' }] }))

    expect(await within(accessCard()).findByText(/has no read-only test for Google Drive/)).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: 'Test access…' })).toBeNull()
    expect(RUN).not.toHaveBeenCalled()
  })

  it('shows an old success as expired, and never lends one account’s proof to another with the same name', async () => {
    const at = Date.now() / 1000 - 2 * 86400
    const fresh = Date.now() / 1000 - 60
    CHECKS.current = {
      item_tools: ITEM_TOOLS,
      records: [
        {
          account: 'Work',
          connection_id: 'ca_work',
          expires_at: at + 86400,
          last_checked_at: at,
          last_status: 'ok',
          last_success_at: at
        },
        // A removed account that used the name "home": its proof stays with its own id.
        {
          account: 'home',
          connection_id: 'ca_old_home',
          expires_at: fresh + 86400,
          last_checked_at: fresh,
          last_status: 'ok',
          last_success_at: fresh
        }
      ]
    }
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])

    expect(await within(accessCard()).findByText(/no longer current/)).toBeTruthy()
    const home = accessCard().querySelector('[data-check-account="ca_home"]') as HTMLElement
    expect(home.textContent).toMatch(/not tested yet/)
  })

  async function runAsHome() {
    fireEvent.click(await within(accessCard()).findByRole('button', { name: 'Test access…' }))
    const run = within(accessCard()).getByRole('button', { name: 'Run test' })
    fireEvent.click(within(accessCard()).getByRole('checkbox'))
    expect(run).toHaveProperty('disabled', true)

    fireEvent.click(within(accessCard()).getByRole('button', { name: 'home' }))
    fireEvent.change(within(accessCard()).getByLabelText('Item ID (file_id)'), { target: { value: 'f1' } })
    // Naming the account or item asks for consent again.
    expect(run).toHaveProperty('disabled', true)
    fireEvent.click(within(accessCard()).getByRole('checkbox'))
    fireEvent.click(run)
    await waitFor(() => expect(RUN).toHaveBeenCalledTimes(1))
  }

  it('reads one item only as the account the user names, and drafts an unsent reply from exactly that read', async () => {
    RUN.mockResolvedValue(result('ok', 'home'))
    DRAFT.mockResolvedValue({
      check: result('ok', 'home'),
      draft: 'Thanks, I will review it today.',
      draft_failed: false
    })
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()

    expect(RUN.mock.calls[0][1]).toEqual({
      connection_id: 'ca_home',
      item: 'f1',
      slug: 'googledrive',
      tool: 'find_files'
    })
    expect(await within(accessCard()).findByText('home read the item.')).toBeTruthy()
    fireEvent.click(within(accessCard()).getByRole('button', { name: 'Draft a reply as home' }))

    expect(await within(accessCard()).findByText('Unsent draft')).toBeTruthy()
    expect(DRAFT.mock.calls[0][1]).toEqual({
      connection_id: 'ca_home',
      item: 'f1',
      slug: 'googledrive',
      tool: 'find_files'
    })
    expect(within(accessCard()).getByDisplayValue('Thanks, I will review it today.')).toBeTruthy()
    expect(within(accessCard()).getByText('Drafted as home from Google Drive file_id f1. Not sent.')).toBeTruthy()
    // No write tool is on: the draft says so and offers no send.
    expect(within(accessCard()).getByText(/so this stays a draft/)).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: /^Send/ })).toBeNull()
  })

  it('drops a result once the item is edited, even one that was still in flight', async () => {
    let answer: (value: ConnectorCheckResult) => void = () => {}
    RUN.mockReturnValue(new Promise(resolve => (answer = resolve)))
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()

    fireEvent.change(within(accessCard()).getByLabelText('Item ID (file_id)'), { target: { value: 'f2' } })
    answer(result('ok', 'home'))
    await waitFor(() => expect(within(accessCard()).getByRole('button', { name: 'Run test' })).toBeTruthy())
    expect(within(accessCard()).queryByText('home read the item.')).toBeNull()
    expect(within(accessCard()).queryByRole('button', { name: /Draft a reply/ })).toBeNull()
  })

  it('never counts or switches to another account that answered, and offers only to reconnect the chosen one', async () => {
    RUN.mockResolvedValue(result('wrong_account', 'Work'))
    const onReconnect = vi.fn()
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME], onReconnect)
    await runAsHome()

    expect(
      await within(accessCard()).findByText('A different account (Work) answered, so home is not confirmed.')
    ).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: /Draft a reply/ })).toBeNull()
    fireEvent.click(within(accessCard()).getByRole('button', { name: 'Reconnect home' }))
    expect(onReconnect).toHaveBeenCalledWith(HOME)
  })

  it('shows a read that came back empty as not confirmed, never as working', async () => {
    RUN.mockResolvedValue(result('empty', 'home'))
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()

    expect(await within(accessCard()).findByText('The read returned no item, so home is not confirmed.')).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: /Draft a reply/ })).toBeNull()
  })

  it('replaces the earlier success when the draft read fails, so the two never show together', async () => {
    RUN.mockResolvedValue(result('ok', 'home'))
    DRAFT.mockResolvedValue({ check: result('not_signed_in'), draft: null, draft_failed: false })
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()
    fireEvent.click(await within(accessCard()).findByRole('button', { name: 'Draft a reply as home' }))

    expect(await within(accessCard()).findByText('home needs to sign in again; nothing was read.')).toBeTruthy()
    expect(within(accessCard()).queryByText('home read the item.')).toBeNull()
    expect(within(accessCard()).queryByText('Unsent draft')).toBeNull()
    expect(within(accessCard()).getByRole('button', { name: 'Reconnect home' })).toBeTruthy()
  })

  it('names another item and an untraceable unnamed account as not confirmed', async () => {
    RUN.mockResolvedValue(result('wrong_item'))
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()
    expect(
      await within(accessCard()).findByText(
        'The read returned a different item than the one you named, so home is not confirmed.'
      )
    ).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: /Draft a reply/ })).toBeNull()

    RUN.mockResolvedValue(result('ambiguous_account'))
    fireEvent.click(within(accessCard()).getByRole('button', { name: 'Run test' }))
    expect(await within(accessCard()).findByText(/can’t tell which one answers/)).toBeTruthy()
    expect(within(accessCard()).queryByRole('button', { name: /Draft a reply/ })).toBeNull()
  })

  it('keeps the draft one click away when the model wrote nothing', async () => {
    RUN.mockResolvedValue(result('ok', 'home'))
    DRAFT.mockResolvedValueOnce({ check: result('ok', 'home'), draft: null, draft_failed: true })
    DRAFT.mockResolvedValueOnce({ check: result('ok', 'home'), draft: 'Second try.', draft_failed: false })
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])
    await runAsHome()
    fireEvent.click(await within(accessCard()).findByRole('button', { name: 'Draft a reply as home' }))

    expect(await within(accessCard()).findByText(/could not write a draft/)).toBeTruthy()
    fireEvent.click(within(accessCard()).getByRole('button', { name: 'Draft a reply as home' }))
    expect(await within(accessCard()).findByDisplayValue('Second try.')).toBeTruthy()
    expect(DRAFT).toHaveBeenCalledTimes(2)
  })

  it('never shows accounts as untested when their test history failed to load, and offers a retry', async () => {
    CHECKS.fail = true
    renderDrive(tools({ tools: [READ_TOOL] }), [WORK, HOME])

    expect(await within(accessCard()).findByText(/Couldn’t load earlier test results/, {}, { timeout: 10_000 })).toBeTruthy()
    expect(within(accessCard()).queryByText(/not tested yet/)).toBeNull()
    CHECKS.fail = false
    fireEvent.click(within(accessCard()).getByRole('button', { name: 'Try again' }))
    expect(await within(accessCard()).findByText('Work: not tested yet')).toBeTruthy()
  })
})
