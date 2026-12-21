// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { NotificationStack } from '@/components/notifications'
import { I18nProvider } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $notifications, clearNotifications } from '@/store/notifications'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import type { HostedConnectorsView } from '../data/queries'
import { ConnectorRpcError } from '../data/rpc'
import type * as ConnectorRpcModule from '../data/rpc'
import type { AccountRow, ConnectorCardModel } from '../types'

import { ConnectionToolsPage, type ConnectionToolsPageProps } from './connection-tools-page'

const { TOOLS, connectorPolicy, setConnectorPolicy } = vi.hoisted(() => ({
  TOOLS: [
    {
      categories: ['Issues'],
      deprecated: false,
      description: 'List every issue.',
      facet: 'read',
      hints: [],
      name: 'list_issues',
      slug: 'list_issues'
    },
    {
      categories: ['Issues'],
      deprecated: false,
      description: 'Create an issue.',
      facet: 'write',
      hints: [],
      name: 'create_issue',
      slug: 'create_issue'
    },
    {
      categories: ['Issues'],
      deprecated: false,
      description: 'Delete an issue.',
      facet: 'destructive',
      hints: [],
      name: 'delete_issue',
      slug: 'delete_issue'
    },
    {
      categories: ['Admin'],
      deprecated: false,
      description: 'Old admin tool.',
      facet: 'read',
      hints: [],
      name: 'old_tool',
      slug: 'old_tool'
    }
  ],
  connectorPolicy: vi.fn(),
  setConnectorPolicy: vi.fn()
}))

vi.mock('../data/queries', () => ({
  useConnectorTools: () => ({
    refresh: () => undefined,
    retry: () => undefined,
    signedOut: false,
    status: null,
    tools: TOOLS
  })
}))

vi.mock('../data/rpc', async importOriginal => {
  const actual = await importOriginal<typeof ConnectorRpcModule>()

  return {
    ...actual,
    connectorPolicy: (...args: unknown[]) => connectorPolicy(...args),
    setConnectorPolicy: (...args: unknown[]) => setConnectorPolicy(...args)
  }
})

const okSave = { revision: 'rev-2' }

const WORK: AccountRow = {
  active: true,
  alias: 'Work',
  connection_id: 'ca_work',
  connector: 'gmail',
  created_at: '2026-10-05T00:00:00Z',
  label: 'Gmail account',
  status: 'active',
  updated_at: '2026-10-05T00:00:00Z'
}

function hostedView({
  disabled = ['old_tool'],
  revision = 'rev-1'
}: { disabled?: string[]; revision?: string } = {}): HostedConnectorsView {
  return {
    accounts: [WORK],
    accountsLoaded: true,
    accountsStatus: 'ready',
    listSlugs: new Set(['gmail']),
    phase: 'ready',
    policy: {
      member: {
        allowed: null,
        denied: new Set(),
        revision,
        tags: { disable: [], enable: [] },
        tools: { gmail: disabled }
      },
      others: []
    },
    refetch: vi.fn(),
    retryRules: vi.fn(),
    rows: [],
    rulesFailed: false,
    rulesSignedOut: false,
    titles: {}
  }
}

const CARD: ConnectorCardModel = {
  inCatalog: true,
  name: 'Gmail',
  residency: 'hosted',
  slug: 'gmail',
  state: 'connected',
  stateWord: 'connected',
  ways: {
    hosted: {
      accounts: [WORK],
      connected: true,
      retiredAccounts: [],
      state: 'connected'
    },
    local: null
  }
}

const CONTROLLER = {
  authenticate: vi.fn(async () => undefined),
  probes: {},
  runProbe: vi.fn(async () => undefined),
  servers: {},
  setServerEnabled: vi.fn(async () => undefined),
  setServerTools: vi.fn(async () => true)
} as unknown as McpServersController

function pageProps(overrides: Partial<ConnectionToolsPageProps> = {}): ConnectionToolsPageProps {
  return {
    agentControls: true,
    card: CARD,
    controller: CONTROLLER,
    hosted: hostedView(),
    onBack: vi.fn(),
    onDisconnect: vi.fn(),
    onOpenApp: vi.fn(),
    onReconnect: vi.fn(),
    profile: 'default',
    ...overrides
  }
}

function elements(overrides: Partial<ConnectionToolsPageProps> = {}, toasts = false) {
  return (
    <I18nProvider>
      <ConnectionToolsPage {...pageProps(overrides)} />
      {toasts ? <NotificationStack /> : null}
    </I18nProvider>
  )
}

function renderTools(overrides: Partial<ConnectionToolsPageProps> = {}, toasts = false) {
  return render(elements(overrides, toasts))
}

function policyCall(index: number): { change: { disabled_tools?: string[]; type?: string }; expected: string } {
  const call = setConnectorPolicy.mock.calls[index] ?? []

  return { change: call[1] as { disabled_tools?: string[]; type?: string }, expected: call[2] as string }
}

function deferSave() {
  const gate = Promise.withResolvers<typeof okSave>()

  setConnectorPolicy.mockImplementationOnce(() => gate.promise)

  return gate
}

beforeAll(stubResizeObserver)

beforeEach(() => {
  stubMenuDomApis()
  previewInterfaceMode('simple')
  clearNotifications()
  setConnectorPolicy.mockReset()
  setConnectorPolicy.mockResolvedValue(okSave)
  connectorPolicy.mockReset()
})

afterEach(() => {
  cleanup()
  clearNotifications()
  previewInterfaceMode(null)
  vi.restoreAllMocks()
})

describe('ConnectionToolsPage immediate saving', () => {
  it('writes a flipped switch at once, disables every switch while the write is in flight, and keeps no save bar', async () => {
    let finish: ((value: typeof okSave) => void) | undefined

    setConnectorPolicy.mockImplementationOnce(() => {
      const gate = Promise.withResolvers<typeof okSave>()

      finish = gate.resolve

      return gate.promise
    })

    renderTools()

    const toggle = screen.getByRole('switch', { name: 'Turn list_issues off' })
    const other = screen.getByRole('switch', { name: 'Turn create_issue off' })

    fireEvent.click(toggle)

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    expect(policyCall(0).change).toMatchObject({
      connector: 'gmail',
      disabled_tools: ['old_tool', 'list_issues'],
      type: 'tools'
    })
    expect(toggle.getAttribute('aria-disabled')).toBe('true')
    expect(toggle.hasAttribute('disabled')).toBe(false)
    expect(other.getAttribute('aria-disabled')).toBe('true')
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    expect(screen.queryByText(/unsaved changes/i)).toBeNull()

    await act(async () => finish?.(okSave))

    await waitFor(() => expect(toggle.getAttribute('aria-disabled')).toBeNull())
    expect(toggle.getAttribute('aria-checked')).toBe('false')
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('turns an area off in one write and offers a keyboard-reachable Undo in a polite live region', async () => {
    const view = renderTools({}, true)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    expect(policyCall(0).change).toMatchObject({
      connector: 'gmail',
      disabled_tools: ['old_tool', 'list_issues', 'create_issue', 'delete_issue'],
      type: 'tools'
    })
    expect(policyCall(0).expected).toBe('rev-1')

    await screen.findByRole('button', { name: 'Undo' })

    // The write's own policy refetch echoes the same set under a new revision: the offer stays.
    view.rerender(
      elements(
        {
          hosted: hostedView({
            disabled: ['old_tool', 'list_issues', 'create_issue', 'delete_issue'],
            revision: 'rev-2'
          })
        },
        true
      )
    )

    const undo = screen.getByRole('button', { name: 'Undo' })
    const live = undo.closest('[role="status"]')

    expect(live?.getAttribute('aria-live')).toBe('polite')
    expect(live?.textContent).toContain('3 tools turned off.')

    undo.focus()
    expect(undo.ownerDocument.activeElement).toBe(undo)

    fireEvent.click(undo)

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))
    expect(policyCall(1).change.disabled_tools).toEqual(['old_tool'])
    expect(policyCall(1).expected).toBe('rev-2')
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull())
  })

  it('shows and runs the bulk Undo toast under StrictMode', async () => {
    render(
      <StrictMode>
        {elements({}, true)}
      </StrictMode>
    )

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))

    const undo = await screen.findByRole('button', { name: 'Undo' })

    fireEvent.click(undo)

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))
    expect(policyCall(1).change.disabled_tools).toEqual(['old_tool'])
  })

  it('retires the earlier Undo offer when a newer edit starts', async () => {
    renderTools({}, true)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))
    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    await screen.findByRole('button', { name: 'Undo' })

    const staleUndo = $notifications.get().find(entry => entry.action?.label === 'Undo')?.action

    expect(staleUndo).toBeTruthy()

    fireEvent.click(screen.getByRole('switch', { name: 'Turn list_issues on' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull())

    act(() => {
      staleUndo?.onClick()
    })

    expect(setConnectorPolicy).toHaveBeenCalledTimes(2)
    expect(policyCall(1).change.disabled_tools).toEqual(['old_tool', 'create_issue', 'delete_issue'])
  })

  it('dismisses the Undo offer when an outside policy change arrives', async () => {
    const view = renderTools({}, true)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))
    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    await screen.findByRole('button', { name: 'Undo' })

    view.rerender(
      elements({ hosted: hostedView({ disabled: ['old_tool', 'create_issue'], revision: 'rev-2' }) }, true)
    )

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull())
  })

  it('dismisses the Undo offer on unmount and ignores its stale action', async () => {
    const view = renderTools({}, true)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))
    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    await screen.findByRole('button', { name: 'Undo' })

    const staleUndo = $notifications.get().find(entry => entry.action?.label === 'Undo')?.action

    expect(staleUndo).toBeTruthy()

    view.unmount()

    expect($notifications.get().some(entry => entry.action?.label === 'Undo')).toBe(false)

    act(() => {
      staleUndo?.onClick()
    })

    expect(setConnectorPolicy).toHaveBeenCalledTimes(1)
  })

  it('turns an area on in one write with the real changed count', async () => {
    renderTools(
      {
        hosted: hostedView({ disabled: ['list_issues', 'create_issue', 'delete_issue', 'old_tool'] })
      },
      true
    )

    fireEvent.click(screen.getByRole('button', { name: 'Turn all on: Issues' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))
    expect(policyCall(0).change.disabled_tools).toEqual(['old_tool'])

    expect(await screen.findByText('3 tools turned on.')).toBeTruthy()
  })

  it('keeps the bulk result when a back-to-back Undo fails, then retries the undo', async () => {
    renderTools({}, true)

    fireEvent.click(screen.getByRole('button', { name: 'Turn all off: Issues' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))

    const undo = await screen.findByRole('button', { name: 'Undo' })
    const list = screen.getByRole('switch', { name: 'Turn list_issues on' })

    setConnectorPolicy.mockRejectedValueOnce(new Error('undo failed'))
    fireEvent.click(undo)

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))

    const alerts = await screen.findAllByRole('alert')
    const failed = alerts.find(alert => alert.querySelector('.conn-conflict-title')) as HTMLElement

    expect(failed).toBeTruthy()
    expect(list.getAttribute('aria-checked')).toBe('false')
    expect(policyCall(1).change.disabled_tools).toEqual(['old_tool'])

    setConnectorPolicy.mockResolvedValueOnce(okSave)
    fireEvent.click(within(failed).getByRole('button', { name: 'Try again' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(3))
    expect(policyCall(2).change.disabled_tools).toEqual(['old_tool'])
    expect(policyCall(2).expected).toBe('rev-2')

    await waitFor(() => expect(list.getAttribute('aria-checked')).toBe('true'))
    expect(failed.isConnected).toBe(false)
  })

  it('reconciles local and baseline to an authoritative refetch that landed mid-write', async () => {
    const gate = deferSave()
    const view = renderTools()

    fireEvent.click(screen.getByRole('switch', { name: 'Turn list_issues off' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(1))

    // The policy refetch lands while the write is in flight; its key differs from the optimistic one.
    view.rerender(elements({ hosted: hostedView({ disabled: ['old_tool', 'create_issue'], revision: 'rev-2' }) }))

    await act(async () => gate.reject(new Error('write failed')))

    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Those tool rules were not saved.'))
    expect(screen.getByRole('switch', { name: 'Turn list_issues off' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('switch', { name: 'Turn create_issue on' }).getAttribute('aria-checked')).toBe('false')

    // Baseline is authoritative too: the next failure reverts here, not to the pre-refetch list.
    const second = deferSave()

    fireEvent.click(screen.getByRole('switch', { name: 'Turn list_issues off' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))
    expect(screen.queryByRole('alert')).toBeNull()

    await act(async () => second.reject(new Error('write failed again')))

    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Those tool rules were not saved.'))
    expect(screen.getByRole('switch', { name: 'Turn list_issues off' }).getAttribute('aria-checked')).toBe('true')
    expect(screen.getByRole('switch', { name: 'Turn create_issue on' }).getAttribute('aria-checked')).toBe('false')
  })

  it('keeps focus on a switch marked aria-disabled while its write is serialized', async () => {
    const gate = deferSave()

    renderTools()

    const toggle = screen.getByRole('switch', { name: 'Turn list_issues off' })

    toggle.focus()
    expect(toggle.ownerDocument.activeElement).toBe(toggle)

    fireEvent.click(toggle)

    await waitFor(() => expect(toggle.getAttribute('aria-disabled')).toBe('true'))
    expect(toggle.hasAttribute('disabled')).toBe(false)
    expect(toggle.ownerDocument.activeElement).toBe(toggle)

    // A second activation while pending is ignored, and focus is still on the switch.
    fireEvent.click(toggle)
    expect(setConnectorPolicy).toHaveBeenCalledTimes(1)
    expect(toggle.ownerDocument.activeElement).toBe(toggle)

    await act(async () => gate.resolve(okSave))

    await waitFor(() => expect(toggle.getAttribute('aria-disabled')).toBeNull())
  })

  it('reverts a failed switch and retries the same write from Try again', async () => {
    setConnectorPolicy.mockRejectedValueOnce(new Error('gateway down'))

    renderTools()

    const toggle = screen.getByRole('switch', { name: 'Turn list_issues off' })

    fireEvent.click(toggle)

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain('Those tool rules were not saved.')
    expect(toggle.getAttribute('aria-checked')).toBe('true')

    setConnectorPolicy.mockResolvedValueOnce(okSave)
    fireEvent.click(within(alert).getByRole('button', { name: 'Try again' }))

    await waitFor(() => expect(setConnectorPolicy).toHaveBeenCalledTimes(2))
    expect(policyCall(1).change.disabled_tools).toEqual(['old_tool', 'list_issues'])

    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect(toggle.getAttribute('aria-checked')).toBe('false')
  })

  it('reloads a conflicting list and shows the conflict notice', async () => {
    const invalidate = vi.spyOn(queryClient, 'invalidateQueries').mockResolvedValue()

    setConnectorPolicy.mockRejectedValueOnce(new ConnectorRpcError('conflict', undefined, 'POLICY_CONFLICT'))
    connectorPolicy.mockResolvedValueOnce({
      layers: [
        {
          body: { mode: 'unrestricted', tools: { gmail: ['list_issues'] } },
          kind: 'member',
          revision: 'rev-2'
        }
      ]
    })

    const view = renderTools()
    const toggle = screen.getByRole('switch', { name: 'Turn list_issues off' })

    fireEvent.click(toggle)

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain('Someone changed this rule while you were editing.')
    expect(toggle.getAttribute('aria-checked')).toBe('true')
    expect(invalidate).toHaveBeenCalled()

    view.rerender(elements({ hosted: hostedView({ disabled: ['list_issues'], revision: 'rev-2' }) }))

    await waitFor(() => expect(toggle.getAttribute('aria-checked')).toBe('false'))
  })

  it('keeps the count sentence and drops the save-together wording', () => {
    renderTools()

    expect(screen.getByText('3 of 4 tools on. Changes apply to every agent that uses Gmail.')).toBeTruthy()
    expect(screen.queryByText(/Changes save together/i)).toBeNull()
    expect(screen.queryByText(/unsaved changes/i)).toBeNull()
    expect(screen.queryByRole('region', { name: /unsaved/i })).toBeNull()
  })
})
