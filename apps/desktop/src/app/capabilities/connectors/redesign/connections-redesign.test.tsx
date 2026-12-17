// @vitest-environment jsdom
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { act, cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { previewInterfaceMode } from '@/store/interface-mode'
import { stubMenuDomApis } from '@/test/jsdom'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import { $accountOperations, type AccountOperation } from '../data/account-operations'
import { EMPTY_POLICY, joinHostedConnectors } from '../data/join'
import { useConnectConnector, type WriteOutcome } from '../data/mutations'
import type { HostedConnectorsView } from '../data/queries'
import type * as ConnectorRpcModule from '../data/rpc'
import { asConnectorError, removeConnectorAccount } from '../data/rpc'
import { cardKey, deriveCards, localWay, mergeCard } from '../derive'
import type {
  AccountRow,
  ConnectorCardModel,
  ConnectorState,
  ConnectorStateWord,
  LocalServerStatus
} from '../types'

import { ConnectionSheet, type ConnectionSheetProps } from './connection-sheet'
import { ConnectionToolsPage, type ConnectionToolsPageProps } from './connection-tools-page'
import { ConnectorAppRow } from './connections-directory'
import { ConnectionsView, type ConnectionsViewProps } from './connections-view'

const { TOOLS } = vi.hoisted(() => ({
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
  ]
}))

const { SAVE_POLICY } = vi.hoisted(() => ({
  SAVE_POLICY: vi.fn(async (..._args: unknown[]) => ({ revision: 'rev-2' }))
}))

vi.mock('../data/rpc', async importOriginal => {
  const actual = await importOriginal<typeof ConnectorRpcModule>()

  return {
    ...actual,
    removeConnectorAccount: vi.fn(async () => ({})),
    respondToAccountOperation: vi.fn(async () => ({})),
    setConnectorPolicy: (scope: unknown, change: unknown, expected: unknown) => SAVE_POLICY(scope, change, expected)
  }
})

vi.mock('../data/queries', () => ({
  useConnectorTools: () => ({
    refresh: () => undefined,
    retry: () => undefined,
    signedOut: false,
    status: null,
    tools: TOOLS
  })
}))

const ok = (): Promise<WriteOutcome> => Promise.resolve({ ok: true })
const fail = (): Promise<WriteOutcome> => Promise.resolve({ ok: false, error: asConnectorError(new Error('nope')) })

const CONTROLLER = {
  authenticate: vi.fn(async () => undefined),
  probes: {},
  runProbe: vi.fn(async () => undefined),
  servers: {},
  setServerEnabled: vi.fn(async () => undefined),
  setServerTools: vi.fn(async () => true)
} as unknown as McpServersController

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

function hostedView(overrides: Partial<HostedConnectorsView> = {}): HostedConnectorsView {
  return {
    accounts: [],
    accountsLoaded: true,
    accountsStatus: 'ready',
    listSlugs: new Set(),
    phase: 'ready',
    policy: {
      member: {
        allowed: null,
        denied: new Set(),
        revision: 'rev-1',
        tags: { disable: [], enable: [] },
        tools: {}
      },
      others: []
    },
    refetch: vi.fn(),
    retryRules: vi.fn(),
    rows: [],
    rulesFailed: false,
    rulesSignedOut: false,
    titles: {},
    ...overrides
  }
}

function hostedCard(
  name: string,
  slug: string,
  { accounts = [], connected = false }: { accounts?: AccountRow[]; connected?: boolean } = {}
): ConnectorCardModel {
  return {
    inCatalog: true,
    name,
    residency: 'hosted',
    slug,
    state: connected ? 'connected' : 'available',
    stateWord: connected ? 'connected' : 'available',
    verb: connected ? undefined : 'connect',
    ways: {
      hosted: {
        accounts,
        connected,
        retiredAccounts: [],
        state: connected ? 'connected' : 'available',
        verb: connected ? undefined : 'connect'
      },
      local: null
    }
  }
}

const SLACK = hostedCard('Slack', 'slack', { connected: true, accounts: [WORK] })
const NOTION = hostedCard('Notion', 'notion')
const LINEAR = hostedCard('Linear', 'linear')
const CANVA = hostedCard('Canva', 'canva')
const HIGGSFIELD = hostedCard('Higgsfield', 'higgsfield')
const FIGMA = hostedCard('Figma', 'figma')
const CLOUDFLARE = hostedCard('Cloudflare', 'cloudflare')
const CONTEXT7 = hostedCard('Context7', 'context7')

const DIRECTORY_CARDS = [SLACK, NOTION, LINEAR, CANVA, HIGGSFIELD, FIGMA, CLOUDFLARE, CONTEXT7]

function baseViewProps(overrides: Partial<ConnectionsViewProps> = {}): ConnectionsViewProps {
  return {
    agentControls: true,
    cards: DIRECTORY_CARDS,
    controller: CONTROLLER,
    hosted: hostedView(),
    onCloseCard: vi.fn(),
    onConnect: vi.fn(ok),
    onDisconnectApp: vi.fn(ok),
    onGiveUp: vi.fn(),
    onOpenCard: vi.fn(),
    onReconnect: vi.fn(),
    onRemoveAccount: vi.fn(ok),
    onRemoveLocalServer: vi.fn(),
    onRenameAccount: vi.fn(ok),
    onVerb: vi.fn(),
    openCard: null,
    profile: 'default',
    ...overrides
  }
}

function DirectoryHarness({
  cards = DIRECTORY_CARDS,
  onSubviewChange,
  hosted = hostedView()
}: {
  cards?: readonly ConnectorCardModel[]
  hosted?: HostedConnectorsView
  onSubviewChange?: (inSubview: boolean) => void
}) {
  const [open, setOpen] = useState<ConnectorCardModel | null>(null)

  return (
    <ConnectionsView
      {...baseViewProps({ cards, hosted, onSubviewChange })}
      onCloseCard={() => setOpen(null)}
      onOpenCard={setOpen}
      openCard={open}
    />
  )
}

function renderDirectory(props: Parameters<typeof DirectoryHarness>[0] = {}) {
  return render(
    <I18nProvider>
      <DirectoryHarness {...props} />
    </I18nProvider>
  )
}

function sectionFor(title: string): HTMLElement {
  const heading = screen.getByRole('heading', { level: 2, name: title })

  return heading.closest('section') as HTMLElement
}

beforeEach(() => {
  stubMenuDomApis()
  previewInterfaceMode('simple')
  SAVE_POLICY.mockClear()
  SAVE_POLICY.mockResolvedValue({ revision: 'rev-2' })
})

afterEach(() => {
  cleanup()
  previewInterfaceMode(null)
  vi.clearAllMocks()
})

describe('ConnectionsView directory', () => {
  it('distinguishes an empty directory from an unmatched search', () => {
    renderDirectory({ cards: [] })

    expect(screen.queryByRole('button', { name: 'Clear all' })).toBeNull()
    expect(screen.getByText('No apps available yet')).toBeTruthy()

    const search = screen.getByRole('textbox', { name: 'Search for apps and keywords' })
    fireEvent.change(search, { target: { value: 'slack' } })

    expect(screen.queryByText('No apps available yet')).toBeNull()
    expect(screen.getByText(/Nothing matches “slack”/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Clear all' }))

    expect(screen.getByText('No apps available yet')).toBeTruthy()
    expect(screen.queryByText('No connections match')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Clear all' })).toBeNull()
  })

  it('does not blame filters when the last app leaves an open category', () => {
    const view = renderDirectory()
    fireEvent.click(within(sectionFor('Work & productivity')).getByRole('button', { name: 'See all 3' }))

    view.rerender(
      <I18nProvider>
        <DirectoryHarness cards={[FIGMA]} />
      </I18nProvider>
    )

    expect(screen.getByRole('heading', { level: 1, name: 'Work & productivity' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Clear all' })).toBeNull()
    expect(screen.getByText('No apps available yet')).toBeTruthy()
  })

  it('leads with Connected then Suggested, and previews categories in Simple order', () => {
    renderDirectory()

    expect(screen.getByRole('heading', { level: 2, name: 'Connected' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Suggested for you' })).toBeTruthy()

    const order = screen.getAllByRole('heading', { level: 2 }).map(heading => heading.textContent ?? '')
    const work = order.indexOf('Work & productivity')
    const design = order.indexOf('Design & content')
    const engineering = order.indexOf('Engineering')

    expect(work).toBeGreaterThan(-1)
    expect(work).toBeLessThan(design)
    expect(design).toBeLessThan(engineering)
  })

  it('puts Engineering first in Advanced', () => {
    previewInterfaceMode('advanced')
    renderDirectory()

    const order = screen.getAllByRole('heading', { level: 2 }).map(heading => heading.textContent ?? '')

    expect(order.indexOf('Engineering')).toBeLessThan(order.indexOf('Work & productivity'))
    expect(order.indexOf('Work & productivity')).toBeLessThan(order.indexOf('Design & content'))
  })

  it('offers Manage, Connect and Add on the rows they belong to', () => {
    renderDirectory()

    expect(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' })).toBeTruthy()
    expect(within(sectionFor('Work & productivity')).getByRole('button', { name: 'Connect' })).toBeTruthy()
    expect(within(sectionFor('Reference')).getByRole('button', { name: 'Add' })).toBeTruthy()
  })

  it('says a category whose apps all sit in Connected or Suggested is listed above', () => {
    renderDirectory({ cards: [SLACK, NOTION] })

    const work = sectionFor('Work & productivity')

    expect(within(work).getByText('Already listed above')).toBeTruthy()
    expect(within(work).getByRole('button', { name: 'See all 2' })).toBeTruthy()
  })

  it('opens a category See-All page and returns to the directory', async () => {
    const onSubviewChange = vi.fn()
    renderDirectory({ onSubviewChange })

    fireEvent.click(within(sectionFor('Work & productivity')).getByRole('button', { name: 'See all 3' }))

    expect(screen.getByRole('heading', { level: 1, name: 'Work & productivity' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Docs & files' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Communication' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Projects & tasks' })).toBeTruthy()
    await waitFor(() => expect(onSubviewChange).toHaveBeenLastCalledWith(true))

    fireEvent.click(screen.getByRole('button', { name: 'Connections' }))

    expect(screen.queryByRole('heading', { level: 1, name: 'Work & productivity' })).toBeNull()
    expect(screen.getByRole('heading', { level: 2, name: 'Connected' })).toBeTruthy()
    await waitFor(() => expect(onSubviewChange).toHaveBeenLastCalledWith(false))
  })

  it('opens the app drawer on Manage', () => {
    renderDirectory()

    fireEvent.click(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' }))

    expect(screen.getByRole('dialog', { name: 'Slack' })).toBeTruthy()
  })

  it('stays on the tools page when its Disconnect confirmation is canceled', async () => {
    renderDirectory()

    fireEvent.click(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' }))
    fireEvent.click(screen.getByRole('button', { name: 'Review all 4' }))
    expect(screen.getByRole('heading', { level: 1, name: 'Slack Tools' })).toBeTruthy()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'More options' }), {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Disconnect/ }))

    const confirm = await screen.findByRole('alertdialog', { name: 'Disconnect Slack?' })
    fireEvent.click(within(confirm).getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('heading', { level: 1, name: 'Slack Tools' })).toBeTruthy()
    expect(screen.queryByRole('dialog', { name: 'Slack' })).toBeNull()
  })

  it('keeps the app drawer open on its accounts when a tools page Disconnect turns into removing one', async () => {
    const personal: AccountRow = { ...WORK, active: false, alias: 'Personal', connection_id: 'ca_personal' }
    const gmail = hostedCard('Gmail', 'gmail', { accounts: [WORK, personal], connected: true })
    renderDirectory({
      cards: [gmail],
      hosted: hostedView({ accounts: [WORK, personal], listSlugs: new Set(['gmail']) })
    })

    fireEvent.click(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' }))
    fireEvent.click(screen.getByRole('button', { name: /^Review all/ }))
    expect(screen.getByRole('heading', { level: 1, name: 'Gmail Tools' })).toBeTruthy()

    fireEvent.pointerDown(screen.getByRole('button', { name: 'More options' }), {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Disconnect/ }))

    const confirm = await screen.findByRole('alertdialog', { name: 'Disconnect Gmail?' })
    fireEvent.click(within(confirm).getByRole('button', { name: 'Remove one account instead' }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    const drawer = screen.getByRole('dialog', { name: 'Gmail' })
    expect(screen.queryByRole('heading', { level: 1, name: 'Gmail Tools' })).toBeNull()
    expect(drawer.querySelector('.conn-card-accounts')?.textContent).toContain('Personal')
  })

  it('reopens the app sheet from the app crumb and closes the tools page', () => {
    renderDirectory()

    fireEvent.click(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' }))
    fireEvent.click(screen.getByRole('button', { name: 'Review all 4' }))
    expect(screen.getByRole('heading', { level: 1, name: 'Slack Tools' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Slack' }))

    expect(screen.getByRole('dialog', { name: 'Slack' })).toBeTruthy()
    expect(screen.queryByRole('heading', { level: 1, name: 'Slack Tools' })).toBeNull()
  })

  it('returns to Connections from the tools root without reopening the app drawer', () => {
    renderDirectory()

    fireEvent.click(within(sectionFor('Connected')).getByRole('button', { name: 'Manage' }))
    fireEvent.click(screen.getByRole('button', { name: 'Review all 4' }))
    fireEvent.click(screen.getByRole('button', { name: 'Connections' }))

    expect(screen.getByRole('heading', { level: 2, name: 'Connected' })).toBeTruthy()
    expect(screen.queryByRole('dialog', { name: 'Slack' })).toBeNull()
  })

  it('filters by status and category, shows the matching count, and clears chips', async () => {
    renderDirectory()

    fireEvent.click(screen.getByRole('button', { name: /^Filters/ }))
    fireEvent.click(await screen.findByRole('radio', { name: /Connected/ }))
    fireEvent.click(screen.getByRole('button', { name: /All categories/ }))

    const list = screen.getByRole('listbox', { name: 'Categories' })
    fireEvent.click(within(list).getByRole('option', { name: /Work & productivity/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Show 1 connections' }))

    expect(screen.getByText('Slack')).toBeTruthy()
    expect(screen.queryAllByText('Figma')).toHaveLength(0)
    expect(screen.getByRole('button', { name: 'Clear all: Connected' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Clear all: Work & productivity' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Clear all: Work & productivity' }))
    expect(screen.queryByRole('button', { name: 'Clear all: Work & productivity' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Clear all' }))
    expect(screen.getAllByText('Figma').length).toBeGreaterThan(0)
    expect(screen.queryByRole('button', { name: 'Clear all: Connected' })).toBeNull()
  })

  it('narrows the rows with search', async () => {
    renderDirectory()
    const search = screen.getByRole('textbox', { name: 'Search for apps and keywords' })

    fireEvent.change(search, { target: { value: 'figma' } })

    expect(screen.getAllByText('Figma').length).toBeGreaterThan(0)
    expect(screen.queryByText('Slack')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Clear search' }))
    expect(screen.getByText('Slack')).toBeTruthy()
  })
})

// The drawer's shipped stylesheet text (vitest hands CSS imports over empty). jsdom applies no
// cascade, so the stacking contract the drawer depends on is asserted against the source itself.
const SHEET_CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'connections-sheet.css'), 'utf8')

function baseSheetProps(overrides: Partial<ConnectionSheetProps> = {}): ConnectionSheetProps {
  return {
    agentControls: true,
    card: hostedCard('Gmail', 'gmail', { accounts: [WORK], connected: true }),
    controller: CONTROLLER,
    hosted: hostedView({ accounts: [WORK], listSlugs: new Set(['gmail']) }),
    onClose: vi.fn(),
    onConnect: vi.fn(ok),
    onDisconnectApp: vi.fn(ok),
    onGiveUp: vi.fn(),
    onOpenToolsPage: vi.fn(),
    onReconnect: vi.fn(),
    onRemoveAccount: vi.fn(ok),
    onRemoveLocalServer: vi.fn(),
    onRenameAccount: vi.fn(ok),
    onToggleForMe: vi.fn(),
    profile: 'default',
    togglePending: false,
    ...overrides
  }
}

function renderSheet(overrides: Partial<ConnectionSheetProps> = {}) {
  return render(
    <I18nProvider>
      <ConnectionSheet {...baseSheetProps(overrides)} />
    </I18nProvider>
  )
}

async function openAccountMenu(): Promise<void> {
  const heading = screen.getByRole('heading', { level: 3, name: 'Account' })
  const accountCard = heading.closest('section') as HTMLElement
  const trigger = within(accountCard).getByRole('button', { name: 'More options' })
  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false, pointerType: 'mouse' })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))
}

describe('ConnectionSheet', () => {
  it('shows the connected state, its availability switch and the account row', () => {
    const onToggleForMe = vi.fn()
    renderSheet({ onToggleForMe })

    expect(screen.getByRole('heading', { level: 2, name: 'Gmail' })).toBeTruthy()
    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByRole('heading', { level: 3, name: 'Available to this agent' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 3, name: 'Account' })).toBeTruthy()
    expect(screen.getByText('Work')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Review all 4' })).toBeTruthy()

    fireEvent.click(screen.getByRole('switch', { name: 'Available to this agent' }))
    expect(onToggleForMe).toHaveBeenCalledWith(false)
  })

  it('counts a single tool in the singular on the tool permissions card', async () => {
    renderSheet()

    expect(await screen.findByText('1 tool · Permanent deletion')).toBeTruthy()
    expect(screen.getByText(/^2 tools · /)).toBeTruthy()
  })

  it('describes a local server switch as this agent only, with no sign-in claim', () => {
    const local: ConnectorCardModel = {
      inCatalog: false,
      name: 'everything',
      residency: 'local',
      slug: 'everything',
      state: 'connected',
      stateWord: 'connected',
      ways: {
        hosted: null,
        local: { serverEnabled: true, serverName: 'everything', state: 'connected', target: 'npx -y server' }
      }
    }
    renderSheet({ card: local, hosted: hostedView() })

    const toggle = screen.getByRole('switch', { name: 'Available to this agent' })
    const card = toggle.closest('section') as HTMLElement

    expect(within(card).getByRole('heading', { level: 3, name: 'Available to this agent' })).toBeTruthy()
    expect(card.textContent).not.toMatch(/all agents|signed in/i)

    fireEvent.click(toggle)
    expect(CONTROLLER.setServerEnabled).toHaveBeenCalledWith('everything', false)
  })

  it('portals out of the covered layout, holding only its own header actions', () => {
    const { container, unmount } = render(
      <I18nProvider>
        <div data-slot="layout-cover">
          <ConnectionSheet {...baseSheetProps()} />
        </div>
      </I18nProvider>
    )

    const drawer = screen.getByRole('dialog', { name: 'Gmail' })
    const cover = document.querySelector('[data-slot="layout-cover"]') as HTMLElement

    // A body portal: the layout tree's `isolation: isolate` cannot trap the drawer under the
    // root-level, fixed z-70 band, and the band is stood down for the drawer's lifetime
    // (connections-sheet.css reads this marker) so its top-right corner is the drawer's own.
    expect(cover.contains(drawer)).toBe(false)
    expect(container.contains(drawer)).toBe(false)
    expect(drawer.closest('[data-slot="layout-cover"]')).toBeNull()
    expect(document.body.contains(drawer)).toBe(true)
    expect(document.documentElement.hasAttribute('data-connection-sheet')).toBe(true)

    const header = drawer.querySelector('.conn-sheet-header') as HTMLElement

    expect(within(header).getByRole('button', { name: 'Close' })).toBeTruthy()
    expect(within(header).getByRole('button', { name: 'More options' })).toBeTruthy()
    expect(within(header).queryByLabelText('Layout editor')).toBeNull()
    expect(within(drawer).queryByLabelText('Layout editor')).toBeNull()

    unmount()
    expect(document.documentElement.hasAttribute('data-connection-sheet')).toBe(false)
  })

  it('keeps its modal behaviour portalled: Escape and a backdrop press close it', async () => {
    // Radix DismissableLayer registers its document pointerdown listener in a setTimeout(0), and
    // the deferred outside-press path resolves through another.
    const flushTimers = async () => {
      const tick = Promise.withResolvers<void>()
      setTimeout(tick.resolve, 10)
      await tick.promise
    }
    const onClose = vi.fn()
    renderSheet({ onClose })

    fireEvent.keyDown(document.activeElement ?? document.body, { key: 'Escape' })
    expect(onClose).toHaveBeenCalledTimes(1)

    onClose.mockClear()
    await flushTimers()
    const overlay = document.querySelector('[data-slot="sheet-overlay"]') as HTMLElement
    expect(overlay).toBeTruthy()
    fireEvent.pointerDown(overlay, { button: 0 })
    fireEvent.pointerUp(overlay, { button: 0 })
    fireEvent.click(overlay, { button: 0 })
    await flushTimers()
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('keeps the drawer and its scrim above the z-70 band, with the band stood down', () => {
    // Above the band's clusters (z-70)…
    expect(SHEET_CSS).toMatch(/\.conn-sheet \{[^}]*z-index: var\(--z-modal\);/)
    // …with the generic sheet scrim lifted from z-50 to the modal backdrop…
    expect(SHEET_CSS).toMatch(
      /\[data-connection-sheet\][^{]*\[data-slot='sheet-overlay'\][^{]*\{[^}]*z-index: var\(--z-modal-backdrop\);/
    )
    // …and the band's clusters hidden while the drawer is open, so no tool can sit over it.
    expect(SHEET_CSS).toMatch(
      /\[data-connection-sheet\][^{]*\[data-titlebar-cluster\][^{]*\{[^}]*visibility: hidden;/
    )
  })

  it('removes an account inline and reports success in a banner', async () => {
    const onRemoveAccount = vi.fn(ok)
    renderSheet({ onRemoveAccount })

    await openAccountMenu()
    const confirm = screen.getByRole('alertdialog', { name: 'Remove “Work”?' })
    expect(confirm.textContent).toContain('Disconnecting deletes nothing in Hermes')
    fireEvent.click(within(confirm).getByRole('button', { name: 'Remove' }))

    expect(onRemoveAccount).toHaveBeenCalledWith(WORK)
    expect((await screen.findByRole('status')).textContent).toContain('Removed “Work” successfully')
  })

  it('reports a failed account removal with a retry action', async () => {
    renderSheet({ onRemoveAccount: vi.fn(fail) })

    await openAccountMenu()
    fireEvent.click(
      within(screen.getByRole('alertdialog', { name: 'Remove “Work”?' })).getByRole('button', {
        name: 'Remove'
      })
    )

    const alert = await screen.findByRole('alert')
    expect(alert.textContent).toContain('Couldn’t remove “Work”. Check your connection and')
    expect(within(alert).getByRole('button', { name: 'Try again' })).toBeTruthy()
  })

  it('opens the disconnect confirmation from the header menu', async () => {
    const onDisconnectApp = vi.fn(ok)
    renderSheet({ onDisconnectApp })

    const dialog = screen.getByRole('dialog', { name: 'Gmail' })
    fireEvent.pointerDown(within(dialog).getAllByRole('button', { name: 'More options' })[0], {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Disconnect/ }))

    const confirm = screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })
    expect(confirm).toBeTruthy()
    fireEvent.click(within(confirm).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(onDisconnectApp).toHaveBeenCalledTimes(1))
  })

  it('names every account a disconnect signs out, says Hermes deletes nothing, and offers removing just one', () => {
    const personal: AccountRow = { ...WORK, active: false, alias: 'Personal', connection_id: 'ca_personal' }
    const onDisconnectApp = vi.fn(ok)
    renderSheet({
      card: hostedCard('Gmail', 'gmail', { accounts: [WORK, personal], connected: true }),
      hosted: hostedView({ accounts: [WORK, personal], listSlugs: new Set(['gmail']) }),
      initialDisconnect: true,
      onDisconnectApp
    })

    const confirm = screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })
    expect(confirm.textContent).toContain('Accounts that stop working: “Work” and “Personal”.')
    expect(confirm.textContent).toContain('Disconnecting deletes nothing in Hermes')
    expect(confirm.textContent).not.toMatch(/erased|wiped|history (is|was) deleted/i)

    fireEvent.click(within(confirm).getByRole('button', { name: 'Remove one account instead' }))
    expect(screen.queryByRole('alertdialog', { name: 'Disconnect Gmail?' })).toBeNull()
    expect(onDisconnectApp).not.toHaveBeenCalled()
  })

  it('drops a failed app-wide disconnect once the user chooses to remove one account instead', async () => {
    const personal: AccountRow = { ...WORK, active: false, alias: 'Personal', connection_id: 'ca_personal' }
    const onDisconnectApp = vi.fn(fail)
    renderSheet({
      card: hostedCard('Gmail', 'gmail', { accounts: [WORK, personal], connected: true }),
      hosted: hostedView({ accounts: [WORK, personal], listSlugs: new Set(['gmail']) }),
      initialDisconnect: true,
      onDisconnectApp
    })

    fireEvent.click(
      within(screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })).getByRole('button', { name: 'Disconnect' })
    )
    expect((await screen.findByRole('alert')).textContent).toContain('Couldn’t disconnect Gmail')
    // The confirmation names exactly the accounts it showed; a retry may never widen that set.
    expect(onDisconnectApp).toHaveBeenCalledWith(['ca_work', 'ca_personal'])

    fireEvent.pointerDown(
      within(screen.getByRole('dialog', { name: 'Gmail' })).getAllByRole('button', { name: 'More options' })[0],
      {
        button: 0,
        ctrlKey: false,
        pointerType: 'mouse'
      }
    )
    fireEvent.click(await screen.findByRole('menuitem', { name: /^Disconnect/ }))
    fireEvent.click(
      within(screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })).getByRole('button', {
        name: 'Remove one account instead'
      })
    )

    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(onDisconnectApp).toHaveBeenCalledTimes(1)
  })

  it('ignores a disconnect answer that lands after the drawer went away', async () => {
    let settle: (outcome: WriteOutcome) => void = () => undefined
    const onClose = vi.fn()
    const view = renderSheet({
      initialDisconnect: true,
      onClose,
      onDisconnectApp: () => new Promise<WriteOutcome>(resolve => (settle = resolve))
    })

    fireEvent.click(
      within(screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })).getByRole('button', { name: 'Disconnect' })
    )
    view.unmount()
    await act(async () => settle({ ok: true }))

    expect(onClose).not.toHaveBeenCalled()
  })

  it('tells apart accounts that share an unnamed label', () => {
    const first: AccountRow = { ...WORK, alias: null, connection_id: 'ca_a', label: 'Gmail' }
    const second: AccountRow = { ...first, active: false, connection_id: 'ca_b' }
    renderSheet({
      card: hostedCard('Gmail', 'gmail', { accounts: [first, second], connected: true }),
      hosted: hostedView({ accounts: [first, second], listSlugs: new Set(['gmail']) }),
      initialDisconnect: true
    })

    const confirm = screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })
    expect(confirm.textContent).toContain('Accounts that stop working: “Gmail (1)” and “Gmail (2)”.')
  })

  it('keeps the numbered name of the account picked for removal through its confirmation and result', async () => {
    const first: AccountRow = { ...WORK, alias: null, connection_id: 'ca_a', label: 'Gmail' }
    const second: AccountRow = { ...first, active: false, connection_id: 'ca_b' }
    const onRemoveAccount = vi.fn(fail)
    renderSheet({
      card: hostedCard('Gmail', 'gmail', { accounts: [first, second], connected: true }),
      hosted: hostedView({ accounts: [first, second], listSlugs: new Set(['gmail']) }),
      onRemoveAccount
    })

    const accountCard = screen.getByRole('heading', { level: 3, name: 'Accounts' }).closest('section') as HTMLElement
    fireEvent.pointerDown(within(accountCard).getAllByRole('button', { name: 'More options' })[1], {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))

    const confirm = screen.getByRole('alertdialog', { name: 'Remove “Gmail (2)”?' })
    fireEvent.click(within(confirm).getByRole('button', { name: 'Remove' }))

    expect(onRemoveAccount).toHaveBeenCalledWith(second)
    expect((await screen.findByRole('alert')).textContent).toContain('Couldn’t remove “Gmail (2)”.')
  })

  it('asks to confirm again, never widening, when the accounts change under an open confirmation', async () => {
    const personal: AccountRow = { ...WORK, active: false, alias: 'Personal', connection_id: 'ca_personal' }
    const late: AccountRow = { ...WORK, connection_id: 'ca_late' }
    const onDisconnectApp = vi.fn(ok)
    const props = (accounts: AccountRow[]) =>
      baseSheetProps({
        card: hostedCard('Gmail', 'gmail', { accounts, connected: true }),
        hosted: hostedView({ accounts, listSlugs: new Set(['gmail']) }),
        initialDisconnect: true,
        onDisconnectApp
      })
    const view = render(
      <I18nProvider>
        <ConnectionSheet {...props([WORK, personal])} />
      </I18nProvider>
    )

    // Work is replaced by a new account under the same name while the button is held down.
    const button = within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' })
    view.rerender(
      <I18nProvider>
        <ConnectionSheet {...props([late, personal])} />
      </I18nProvider>
    )
    fireEvent.click(button)

    expect(onDisconnectApp).not.toHaveBeenCalled()
    expect(screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })).toBeTruthy()
    // Same words, different account: the change is said out loud before the second confirmation.
    expect(screen.getByRole('status').textContent).toContain('The accounts changed')

    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' }))
    await waitFor(() => expect(onDisconnectApp).toHaveBeenCalledWith(['ca_late', 'ca_personal']))
  })

  it('never closes as done before the accounts it would disconnect are known', async () => {
    const onDisconnectApp = vi.fn(ok)
    const onClose = vi.fn()
    const refetch = vi.fn()
    const props = (accounts: AccountRow[], accountsLoaded: boolean) =>
      baseSheetProps({
        card: hostedCard('Gmail', 'gmail', { accounts, connected: true }),
        hosted: hostedView({
          accounts,
          accountsLoaded,
          accountsStatus: accountsLoaded ? 'ready' : 'pending',
          listSlugs: new Set(['gmail']),
          refetch
        }),
        initialDisconnect: true,
        onClose,
        onDisconnectApp
      })
    const view = render(
      <I18nProvider>
        <ConnectionSheet {...props([], false)} />
      </I18nProvider>
    )

    const confirm = () => within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' })
    expect(screen.getByRole('alertdialog').textContent).toContain('Loading the accounts')
    expect((confirm() as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(confirm())

    // Loaded, but the connected app lists no account: say so and offer a fresh read, never a success.
    view.rerender(
      <I18nProvider>
        <ConnectionSheet {...props([], true)} />
      </I18nProvider>
    )
    expect(screen.getByRole('alertdialog').textContent).toContain('Couldn’t load the Gmail accounts')
    expect((confirm() as HTMLButtonElement).disabled).toBe(true)
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Try again' }))
    expect(refetch).toHaveBeenCalledTimes(1)

    view.rerender(
      <I18nProvider>
        <ConnectionSheet {...props([WORK], true)} />
      </I18nProvider>
    )
    expect(screen.getByRole('alertdialog').textContent).toContain('Accounts that stop working: “Work”.')
    fireEvent.click(confirm())

    await waitFor(() => expect(onDisconnectApp).toHaveBeenCalledWith(['ca_work']))
    expect(onDisconnectApp).toHaveBeenCalledTimes(1)
  })

  it('names a failed removal by the label its account shows now, not one another account took', async () => {
    const work: AccountRow = { ...WORK, alias: null, label: 'Work' }
    const dup: AccountRow = { ...work, active: false, connection_id: 'ca_dup' }
    const literal: AccountRow = { ...work, connection_id: 'ca_late', label: 'Work (1)' }
    const props = (accounts: AccountRow[]) =>
      baseSheetProps({
        card: hostedCard('Gmail', 'gmail', { accounts, connected: true }),
        hosted: hostedView({ accounts, listSlugs: new Set(['gmail']) }),
        onRemoveAccount: vi.fn(fail)
      })
    const view = render(
      <I18nProvider>
        <ConnectionSheet {...props([work, dup])} />
      </I18nProvider>
    )
    const accountCard = screen.getByRole('heading', { level: 3, name: 'Accounts' }).closest('section') as HTMLElement
    fireEvent.pointerDown(within(accountCard).getAllByRole('button', { name: 'More options' })[0], {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))
    // A vendor account literally called "Work (1)" arrives: ca_work's number has to move.
    view.rerender(
      <I18nProvider>
        <ConnectionSheet {...props([literal, work, dup])} />
      </I18nProvider>
    )
    const rows = () =>
      [
        ...(screen.getByRole('heading', { level: 3, name: 'Accounts' }).closest('section') as HTMLElement).querySelectorAll(
          '.conn-account-row'
        )
      ].map(row => row.querySelector('p')?.textContent)
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Remove' }))

    const alert = await screen.findByRole('alert')
    const workLabel = rows()[1]
    expect(rows()[0]).toBe('Work (1)')
    expect(workLabel).not.toBe('Work (1)')
    expect(alert.textContent).toContain(`Couldn’t remove “${workLabel}”`)
  })

  it('drops a failed bulk retry once a single account is picked from its row', async () => {
    const personal: AccountRow = { ...WORK, active: false, alias: 'Personal', connection_id: 'ca_personal' }
    const onDisconnectApp = vi.fn(fail)
    renderSheet({
      card: hostedCard('Gmail', 'gmail', { accounts: [WORK, personal], connected: true }),
      hosted: hostedView({ accounts: [WORK, personal], listSlugs: new Set(['gmail']) }),
      initialDisconnect: true,
      onDisconnectApp
    })
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' }))
    await screen.findByRole('button', { name: 'Try again' })

    const accountCard = screen.getByRole('heading', { level: 3, name: 'Accounts' }).closest('section') as HTMLElement
    fireEvent.pointerDown(within(accountCard).getAllByRole('button', { name: 'More options' })[0], {
      button: 0,
      ctrlKey: false,
      pointerType: 'mouse'
    })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))

    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(onDisconnectApp).toHaveBeenCalledTimes(1)
  })

  it('does not send a removed account again when its lost receipt is retried', async () => {
    const onRemoveAccount = vi.fn(fail)
    const props = (accounts: AccountRow[]) =>
      baseSheetProps({
        card: hostedCard('Gmail', 'gmail', { accounts, connected: true }),
        hosted: hostedView({ accounts, listSlugs: new Set(['gmail']) }),
        onRemoveAccount
      })
    const view = render(
      <I18nProvider>
        <ConnectionSheet {...props([WORK])} />
      </I18nProvider>
    )
    await openAccountMenu()
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Remove' }))
    const late: AccountRow = { ...WORK, connection_id: 'ca_late' }
    // The fresh read after the failure no longer lists Work.
    view.rerender(
      <I18nProvider>
        <ConnectionSheet {...props([late])} />
      </I18nProvider>
    )
    fireEvent.click(await screen.findByRole('button', { name: 'Try again' }))

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull())
    expect(onRemoveAccount).toHaveBeenCalledTimes(1)
  })

  it('asks the parent to clear its disconnect state when the confirmation is canceled', () => {
    const onDisconnectDismiss = vi.fn()
    renderSheet({ initialDisconnect: true, onDisconnectDismiss })

    const confirm = screen.getByRole('alertdialog', { name: 'Disconnect Gmail?' })
    fireEvent.click(within(confirm).getByRole('button', { name: 'Cancel' }))

    expect(onDisconnectDismiss).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('alertdialog', { name: 'Disconnect Gmail?' })).toBeNull()
  })

  it('shows the not-connected offer, its preview count, and the starting permissions', () => {
    renderSheet({
      card: hostedCard('Gmail', 'gmail'),
      hosted: hostedView({ listSlugs: new Set(['gmail']) })
    })

    expect(screen.getByRole('heading', { level: 3, name: 'Sign in with Gmail' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Preview all 4' })).toBeTruthy()
    expect(screen.getByText('Starts off')).toBeTruthy()
    expect(screen.getAllByText('Starts on').length).toBeGreaterThan(0)
    expect(screen.getByRole('button', { name: 'Connect' })).toBeTruthy()
  })
})

function shopifyOperation(
  state: 'expired' | 'failed' | 'pending',
  { connectUrl = null, detail = '' }: { connectUrl?: null | string; detail?: string } = {}
): AccountOperation {
  return {
    connectors: ['shopify'],
    deadlineAt: Date.now() / 1000 + 600,
    opId: 'op_shop',
    request: { reconnect: false },
    scope: 'default',
    seq: 2,
    settled: false,
    settledBy: null,
    targets: [
      {
        action: 'connect',
        connectUrl,
        connectionId: '',
        detail,
        discoveryError: null,
        instructions: null,
        kind: 'connector',
        name: 'shopify',
        requiredEnv: [],
        state,
        tools: []
      }
    ]
  }
}

describe('ConnectionSheet sign-in that could not start', () => {
  const SHOPIFY = hostedCard('Shopify', 'shopify')

  afterEach(() => {
    $accountOperations.set({})
  })

  function renderShopify(operation: AccountOperation, overrides: Partial<ConnectionSheetProps> = {}) {
    $accountOperations.set({ [operation.opId]: operation })

    return renderSheet({ card: SHOPIFY, hosted: hostedView({ listSlugs: new Set(['shopify']) }), ...overrides })
  }

  it('shows the failure and its reason at once, with no waiting state and no reopen link', () => {
    const onRetry = vi.fn()
    const onGiveUp = vi.fn()
    const operation = shopifyOperation('failed', { detail: 'Shop domain is required' })
    renderShopify(operation, { onGiveUp, onRetry })

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('Shop domain is required')).toBeTruthy()
    expect(screen.queryByText('Waiting for Shopify…')).toBeNull()
    expect(screen.queryByRole('button', { name: 'Reopen sign-in page' })).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(onRetry).toHaveBeenCalledWith(operation)

    fireEvent.click(screen.getByRole('button', { name: 'Cancel connection' }))
    expect(onGiveUp).toHaveBeenCalledWith('op_shop')
  })

  it('says the sign-in did not finish when the vendor gave no reason', () => {
    renderShopify(shopifyOperation('failed'))

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('The sign-in did not finish.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
  })

  it('shows the reason an expired sign-in gave instead of the generic text', () => {
    renderShopify(shopifyOperation('expired', { detail: 'The authorization window expired' }))

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('The authorization window expired')).toBeTruthy()
    expect(screen.queryByText('The sign-in did not finish.')).toBeNull()
    expect(screen.queryByText('Waiting for Shopify…')).toBeNull()
  })

  it('offers reopen only once a pending sign-in has a link to reopen', () => {
    const open = vi.fn(async () => undefined)
    window.hermesDesktop = { ...window.hermesDesktop, openExternal: open } as typeof window.hermesDesktop

    renderShopify(shopifyOperation('pending'))
    expect(screen.getByText('Waiting for Shopify…')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Reopen sign-in page' })).toBeNull()
    cleanup()

    renderShopify(shopifyOperation('pending', { connectUrl: 'https://vendor.test/oauth' }))
    fireEvent.click(screen.getByRole('button', { name: 'Reopen sign-in page' }))
    expect(open).toHaveBeenCalledWith('https://vendor.test/oauth')
  })

  function joinedShopify(accounts: AccountRow[]): ConnectorCardModel {
    const [card] = deriveCards({
      hosted: joinHostedConnectors({
        accounts,
        catalog: [{ category: 'sales', description: 'Store', name: 'Shopify', slug: 'shopify' }],
        list: [],
        policy: EMPTY_POLICY
      }),
      local: [],
      titles: { shopify: 'Shopify' }
    })

    return card
  }

  const shopifyAccount = (overrides: Partial<AccountRow>): AccountRow => ({
    ...WORK,
    connection_id: 'ca_shop_1',
    connector: 'shopify',
    label: 'Shopify',
    ...overrides
  })

  it('shows an expired first sign-in even though its pending account row marks the app connected', () => {
    const expired = shopifyAccount({
      active: false,
      alias: null,
      connection_id: 'ca_shop_expired',
      status: 'expired',
      status_reason: 'The authorization window expired'
    })
    const card = joinedShopify([expired])
    expect(card.ways.hosted?.connected).toBe(true)

    renderShopify(shopifyOperation('expired', { detail: 'The authorization window expired' }), {
      card,
      hosted: hostedView({ accounts: [expired], listSlugs: new Set(['shopify']) })
    })

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('The authorization window expired')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Cancel connection' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Add another account' })).toBeNull()
  })

  it('shows a failed Add another account above the accounts an already-connected app keeps', () => {
    const work = shopifyAccount({})
    const operation = shopifyOperation('failed', { detail: 'Shop domain is required' })
    const onRetry = vi.fn()
    renderShopify(
      { ...operation, request: { alias: 'Second shop', reconnect: false } },
      {
        card: joinedShopify([work]),
        hosted: hostedView({ accounts: [work], listSlugs: new Set(['shopify']) }),
        onRetry
      }
    )

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('Shop domain is required')).toBeTruthy()
    expect(screen.getByText('Work')).toBeTruthy()
    expect(screen.getByRole('button', { name: /Add another account/ })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('shows a failed Reconnect alongside the app\'s other working account', () => {
    const work = shopifyAccount({})
    const stale = shopifyAccount({ active: false, alias: 'Old shop', connection_id: 'ca_shop_old', status: 'expired' })
    const operation = shopifyOperation('failed', { detail: 'The shop revoked access' })
    renderShopify(
      { ...operation, request: { connectionId: 'ca_shop_old', reconnect: true } },
      {
        card: joinedShopify([work, stale]),
        hosted: hostedView({ accounts: [work, stale], listSlugs: new Set(['shopify']) })
      }
    )

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByText('The shop revoked access')).toBeTruthy()
    expect(screen.getByText('Work')).toBeTruthy()
    expect(screen.getByText('Old shop')).toBeTruthy()
  })

  it('keeps a named expired account and its controls under a failed Reconnect of that account', () => {
    const stale = shopifyAccount({ active: false, alias: 'Original', status: 'expired' })
    const operation = shopifyOperation('expired', { detail: 'The authorization window expired' })
    operation.targets[0].connectionId = stale.connection_id
    renderShopify(
      { ...operation, request: { connectionId: stale.connection_id, reconnect: true } },
      {
        card: joinedShopify([stale]),
        hosted: hostedView({ accounts: [stale], listSlugs: new Set(['shopify']) })
      }
    )

    expect(screen.getByRole('heading', { level: 3, name: 'Could not connect Shopify' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Cancel connection' })).toBeTruthy()
    expect(screen.getByText('Original')).toBeTruthy()
    expect(screen.getByRole('heading', { level: 3, name: 'Account' })).toBeTruthy()
    expect(screen.getByRole('button', { name: /Add another account/ })).toBeTruthy()
  })

  it.each(['expired', 'failed'] as const)(
    'cancels a Reconnect whose sign-in %s without removing the account it was repairing',
    async state => {
      const operation = shopifyOperation(state)
      operation.targets[0].connectionId = 'ca_shop_1'
      $accountOperations.set({ op_shop: { ...operation, request: { connectionId: 'ca_shop_1', reconnect: true } } })
      const { result } = renderHook(() => useConnectConnector('default'))

      await act(async () => {
        await result.current.giveUp('op_shop')
      })

      expect(vi.mocked(removeConnectorAccount)).not.toHaveBeenCalled()
      expect($accountOperations.get().op_shop).toBeUndefined()
    }
  )

  it('cancels a failed new sign-in by removing its provisional pending account', async () => {
    const operation = shopifyOperation('expired')
    operation.targets[0].connectionId = 'ca_shop_new'
    $accountOperations.set({ op_shop: operation })
    const { result } = renderHook(() => useConnectConnector('default'))

    await act(async () => {
      await result.current.giveUp('op_shop')
    })

    expect(vi.mocked(removeConnectorAccount)).toHaveBeenCalledTimes(1)
    expect(vi.mocked(removeConnectorAccount)).toHaveBeenCalledWith('default', 'ca_shop_new')
  })

  it('keeps Try again disabled while its retry is in flight, so a second click sends nothing', async () => {
    let settle = () => {}
    const retried = vi.fn()

    function RetryHarness() {
      const [busyKey, setBusyKey] = useState<null | string>(null)

      return (
        <ConnectionsView
          {...baseViewProps({ cards: [SHOPIFY], hosted: hostedView({ listSlugs: new Set(['shopify']) }) })}
          busyKey={busyKey}
          onRetrySignIn={card => {
            retried()
            setBusyKey(cardKey(card))
            void new Promise<void>(resolve => {
              settle = resolve
            }).then(() => setBusyKey(null))
          }}
          openCard={SHOPIFY}
        />
      )
    }

    $accountOperations.set({ op_shop: shopifyOperation('failed', { detail: 'Shop domain is required' }) })
    render(
      <I18nProvider>
        <RetryHarness />
      </I18nProvider>
    )

    await screen.findByRole('heading', { level: 3, name: 'Could not connect Shopify' })
    // A loading button hides its label from the accessibility tree, so hold the element across the click.
    const tryAgain = screen.getByRole('button', { name: 'Try again' }) as HTMLButtonElement
    expect(tryAgain.disabled).toBe(false)

    fireEvent.click(tryAgain)
    expect(tryAgain.disabled).toBe(true)
    expect(tryAgain.getAttribute('aria-busy')).toBe('true')
    fireEvent.click(tryAgain)
    expect(retried).toHaveBeenCalledTimes(1)

    settle()
    await waitFor(() => expect(tryAgain.disabled).toBe(false))
    expect(screen.getByRole('button', { name: 'Try again' })).toBe(tryAgain)
  })
})

function baseToolsProps(overrides: Partial<ConnectionToolsPageProps> = {}): ConnectionToolsPageProps {
  const member = hostedView().policy.member

  return {
    agentControls: true,
    card: hostedCard('Gmail', 'gmail', { accounts: [WORK], connected: true }),
    controller: CONTROLLER,
    hosted: {
      ...hostedView({ accounts: [WORK], listSlugs: new Set(['gmail']) }),
      policy: {
        member: member === null ? null : { ...member, tools: { gmail: ['old_tool'] } },
        others: []
      }
    },
    onBack: vi.fn(),
    onDisconnect: vi.fn(),
    onOpenApp: vi.fn(),
    onReconnect: vi.fn(),
    profile: 'default',
    ...overrides
  }
}

function renderTools(overrides: Partial<ConnectionToolsPageProps> = {}) {
  return render(
    <I18nProvider>
      <ConnectionToolsPage {...baseToolsProps(overrides)} />
    </I18nProvider>
  )
}

describe('ConnectionToolsPage', () => {
  it('lists areas, tool names, facets and the Off state, and expands a tool', () => {
    renderTools()

    expect(screen.getByRole('heading', { level: 1, name: 'Gmail Tools' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Issues (3)' })).toBeTruthy()
    expect(screen.getByRole('heading', { level: 2, name: 'Admin (1)' })).toBeTruthy()
    expect(screen.getAllByText(/Read/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Write/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Destructive/).length).toBeGreaterThan(0)
    expect(screen.getByText('Off')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Show what List issues does' }))

    expect(screen.getByText('Tool name: list_issues')).toBeTruthy()
    expect(screen.getByText('List every issue.')).toBeTruthy()
  })

  it('filters tools from the Tool Filter popover and shows the active chips', async () => {
    renderTools()

    fireEvent.click(screen.getByRole('button', { name: 'Filters' }))
    expect(await screen.findByText('Filters', { selector: '.conn-filter-title' })).toBeTruthy()
    expect(screen.getByText('What it does')).toBeTruthy()

    fireEvent.click(screen.getByRole('checkbox', { name: /^Read/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Show 2 tools' }))

    expect(screen.getByRole('button', { name: 'Clear search: Read' })).toBeTruthy()
    expect(screen.getByText('List issues')).toBeTruthy()
    expect(screen.queryByText('Create issue')).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Clear search: Read' }))
    expect(screen.getByText('Create issue')).toBeTruthy()
  })

  it('saves a flipped switch immediately and renders no save bar', async () => {
    renderTools()

    fireEvent.click(screen.getByRole('switch', { name: 'Turn list_issues off' }))

    await waitFor(() => expect(SAVE_POLICY).toHaveBeenCalledTimes(1))
    expect(SAVE_POLICY.mock.calls[0]?.[1]).toMatchObject({
      connector: 'gmail',
      disabled_tools: ['old_tool', 'list_issues'],
      type: 'tools'
    })

    expect(screen.queryByRole('region', { name: '1 unsaved changes' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Discard' })).toBeNull()
  })

  it('keeps a paused connected app editable on the tools page', () => {
    const connected = hostedCard('Gmail', 'gmail', { accounts: [WORK], connected: true })

    renderTools({
      card: {
        ...connected,
        state: 'off',
        stateWord: 'offForYou',
        ways: {
          hosted: {
            accounts: [WORK],
            connected: true,
            offBy: 'me',
            retiredAccounts: [],
            state: 'off'
          },
          local: null
        }
      }
    })

    expect(screen.getByText('Connected')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'More options' })).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Turn list_issues off' }).hasAttribute('disabled')).toBe(false)
  })

  it('opens the app from the trail, and goes back to Connections from its root', () => {
    const onBack = vi.fn()
    const onOpenApp = vi.fn()
    renderTools({ onBack, onOpenApp })

    fireEvent.click(screen.getByRole('button', { name: 'Gmail' }))
    expect(onOpenApp).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('button', { name: 'Connections' }))
    expect(onBack).toHaveBeenCalledTimes(1)
  })
})

describe('ConnectorAppRow MCP connection state', () => {
  /** One local server through the real join → derive path, so the test sees what the tab sees. */
  function localCard(name: string, status: LocalServerStatus): ConnectorCardModel {
    return mergeCard({
      inCatalog: false,
      name,
      slug: name,
      ways: {
        hosted: null,
        local: localWay({ enabled: true, name, status, target: `npx -y ${name}` })
      }
    })
  }

  /** A state no local status produces today (expired), drawn straight onto a card model. */
  function rawStatusCard(state: ConnectorState, stateWord: ConnectorStateWord): ConnectorCardModel {
    return {
      inCatalog: false,
      name: `server-${state}`,
      residency: 'local',
      slug: `server-${state}`,
      state,
      stateWord,
      ways: { hosted: null, local: { state } }
    }
  }

  function renderRows(cards: readonly ConnectorCardModel[]) {
    return render(
      <I18nProvider>
        {cards.map(card => (
          <ConnectorAppRow busy={false} card={card} key={card.slug} onCta={vi.fn()} onOpen={vi.fn()} />
        ))}
      </I18nProvider>
    )
  }

  function statuses(container: HTMLElement): HTMLElement[] {
    return Array.from(container.querySelectorAll<HTMLElement>('[data-slot="connection-status"]'))
  }

  it('draws connected, connecting, broken and needs-auth as distinct dots and words', () => {
    const { container } = renderRows([
      localCard('ok-server', 'ok'),
      localCard('probing-server', 'probing'),
      localCard('error-server', 'error'),
      localCard('auth-server', 'needs-auth')
    ])

    const dots = statuses(container)

    expect(dots.map(dot => dot.dataset.state)).toEqual(['connected', 'connecting', 'broken', 'broken'])
    expect(dots.map(dot => dot.dataset.tone)).toEqual(['online', 'waiting', 'error', 'error'])
    expect(dots.map(dot => dot.textContent)).toEqual(['On', 'Connecting…', 'Error', 'Needs authentication'])
    expect(dots.every(dot => dot.querySelector('.conn-app-status-dot') !== null)).toBe(true)
  })

  it('puts a broken or unauthenticated server reason on its row', () => {
    renderRows([localCard('error-server', 'error'), localCard('auth-server', 'needs-auth')])

    expect(screen.getByText('The server refused the connection.')).toBeTruthy()
    expect(screen.getByText('Sign in to let this server answer.')).toBeTruthy()
  })

  it('gives an expired server a dot of its own, apart from broken and connecting', () => {
    const { container } = renderRows([
      localCard('error-server', 'error'),
      localCard('probing-server', 'probing'),
      rawStatusCard('expired', 'serverError')
    ])

    const tones = statuses(container).map(dot => dot.dataset.tone)

    expect(tones[2]).toBe('expired')
    expect(new Set(tones).size).toBe(3)
  })

  it('leaves hosted app rows untouched: no probe status beside a hosted name', () => {
    const { container } = renderRows([SLACK])

    expect(statuses(container)).toHaveLength(0)
  })

  it('carries a local server state onto the redesigned directory row', () => {
    const { container } = render(
      <I18nProvider>
        <DirectoryHarness cards={[localCard('filesystem', 'ok')]} />
      </I18nProvider>
    )

    const [dot] = statuses(container)

    expect(dot).toBeTruthy()
    expect(dot.dataset.state).toBe('connected')
    expect(dot.textContent).toBe('On')
  })
})
