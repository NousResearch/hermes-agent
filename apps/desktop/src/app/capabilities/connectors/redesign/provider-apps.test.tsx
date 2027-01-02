// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { I18nProvider } from '@/i18n'
import { previewInterfaceMode } from '@/store/interface-mode'
import { stubMenuDomApis } from '@/test/jsdom'
import type { OAuthProvider } from '@/types/hermes'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import { providerAppCard } from '../data/provider-apps'
import type { HostedConnectorsView } from '../data/queries'
import type { ConnectorCardModel } from '../types'

import { ConnectionsView } from './connections-view'

const { DISCONNECT } = vi.hoisted(() => ({
  DISCONNECT: vi.fn(async (..._args: unknown[]) => ({ ok: true, provider: 'openai-codex' }))
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesModule>()),
  disconnectOAuthProvider: (...args: unknown[]) => DISCONNECT(...args)
}))

const CHATGPT = { name: 'ChatGPT', provider: 'openai-codex', slug: 'chatgpt' }
const OWNER = { connectionId: 'machine-a', profile: 'work' }

function codexRow(loggedIn: boolean): OAuthProvider {
  return {
    cli_command: 'hermes auth add openai-codex',
    docs_url: 'https://platform.openai.com/docs',
    flow: 'device_code',
    id: 'openai-codex',
    name: 'ChatGPT or Codex Subscription',
    status: { last_refresh: loggedIn ? '2026-12-08T10:00:00Z' : null, logged_in: loggedIn, source: 'openai_codex' }
  }
}

const HOSTED = {
  accounts: [],
  accountsLoaded: true,
  accountsStatus: 'ready',
  listSlugs: new Set(),
  listPhase: 'ready',
  phase: 'ready',
  policy: { member: undefined, others: [] },
  refetch: vi.fn(),
  retryRules: vi.fn(),
  rows: [],
  rulesFailed: false,
  rulesSignedOut: false,
  titles: {}
} as unknown as HostedConnectorsView

interface HarnessProps {
  agentControls: boolean
  card: ConnectorCardModel
  onVerb: (card: ConnectorCardModel) => void
  row: OAuthProvider
}

function Harness({ agentControls, card, onVerb, row }: HarnessProps) {
  const [open, setOpen] = useState<ConnectorCardModel | null>(null)

  return (
    <ConnectionsView
      agentControls={agentControls}
      cards={[card]}
      controller={{} as McpServersController}
      hosted={HOSTED}
      onCloseCard={() => setOpen(null)}
      onConnect={vi.fn()}
      onDisconnectApp={vi.fn()}
      onGiveUp={vi.fn()}
      onOpenCard={setOpen}
      onReconnect={vi.fn()}
      onRemoveAccount={vi.fn()}
      onRemoveLocalServer={vi.fn()}
      onRenameAccount={vi.fn()}
      onVerb={onVerb}
      openCard={open}
      profile="work"
      providerApps={{ failed: false, owner: OWNER, providers: new Map([[row.id, row]]) }}
    />
  )
}

function LocationProbe() {
  const { pathname, search } = useLocation()

  return <output data-testid="location">{`${pathname}${search}`}</output>
}

function renderApp(loggedIn: boolean, onVerb = vi.fn(), agentControls = true) {
  const row = codexRow(loggedIn)
  render(
    <MemoryRouter>
      <I18nProvider>
        <Harness agentControls={agentControls} card={providerAppCard(CHATGPT, row)} onVerb={onVerb} row={row} />
        <LocationProbe />
      </I18nProvider>
    </MemoryRouter>
  )

  return onVerb
}

beforeEach(() => {
  stubMenuDomApis()
  previewInterfaceMode('simple')
})

afterEach(() => {
  cleanup()
  previewInterfaceMode(null)
  vi.clearAllMocks()
})

describe('a model provider listed as an app', () => {
  it('sits under Model providers and hands Connect to the provider sign-in', () => {
    const onVerb = renderApp(false)
    const section = screen.getByRole('heading', { level: 2, name: 'Model providers' }).closest('section') as HTMLElement

    fireEvent.click(within(section).getByRole('button', { name: 'Connect' }))

    expect(onVerb).toHaveBeenCalledWith(expect.objectContaining({ provider: 'openai-codex', verb: 'connect' }))
  })

  it('opens the app drawer on Manage, with models instead of tools, linked to this agent', async () => {
    renderApp(true)
    const connected = screen.getByRole('heading', { level: 2, name: 'Connected' }).closest('section') as HTMLElement

    fireEvent.click(within(connected).getByRole('button', { name: 'Manage' }))

    const drawer = await screen.findByRole('dialog', { name: 'ChatGPT' })
    expect(within(drawer).getByText('ChatGPT account')).toBeTruthy()
    expect(within(drawer).getByText('Models')).toBeTruthy()
    expect(within(drawer).queryByText('Tool permissions')).toBeNull()

    // The Models link opens the Models settings of the agent this drawer is for, not the active one.
    fireEvent.click(within(drawer).getByRole('button', { name: 'Choose main model' }))
    expect(screen.getByTestId('location').textContent).toContain('agentProfile=work')
    expect(screen.getByTestId('location').textContent).toContain('tab=config%3Amodel')
  })

  it('disconnects the provider login from the drawer menu', async () => {
    renderApp(true)
    const connected = screen.getByRole('heading', { level: 2, name: 'Connected' }).closest('section') as HTMLElement

    fireEvent.click(within(connected).getByRole('button', { name: 'Manage' }))

    const drawer = await screen.findByRole('dialog', { name: 'ChatGPT' })
    fireEvent.pointerDown(within(drawer).getByRole('button', { name: 'More options' }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Disconnect' }))

    // The confirmation says what the provider-wide sign-out removes, and it acts on the pinned owner.
    expect(within(screen.getByRole('alertdialog')).getByText(/every ChatGPT account saved for this agent/)).toBeTruthy()
    fireEvent.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(DISCONNECT).toHaveBeenCalledWith('openai-codex', OWNER))
  })

  it('offers no sign-out while the page is still resolving its agent', async () => {
    renderApp(true, vi.fn(), false)
    const connected = screen.getByRole('heading', { level: 2, name: 'Connected' }).closest('section') as HTMLElement

    fireEvent.click(within(connected).getByRole('button', { name: 'Manage' }))

    const drawer = await screen.findByRole('dialog', { name: 'ChatGPT' })
    expect(within(drawer).queryByRole('button', { name: 'More options' })).toBeNull()
  })
})
