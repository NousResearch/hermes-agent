// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { stubMenuDomApis } from '@/test/jsdom'

import type { McpServersController } from '../../mcp/use-mcp-servers'
import { type WriteOutcome } from '../data/mutations'
import type { HostedConnectorsView } from '../data/queries'
import { asConnectorError } from '../data/rpc'
import type { ConnectorCardModel } from '../types'

import { ConnectionSheet, type ConnectionSheetProps } from './connection-sheet'
import { ConnectionToolsPage } from './connection-tools-page'

vi.mock('../data/queries', () => ({
  useConnectorTools: () => ({
    refresh: () => undefined,
    retry: () => undefined,
    signedOut: false,
    status: null,
    tools: []
  })
}))

const ok = (): Promise<WriteOutcome> => Promise.resolve({ ok: true })
const fail = (): Promise<WriteOutcome> => Promise.resolve({ ok: false, error: asConnectorError(new Error('nope')) })

const HOSTED: HostedConnectorsView = {
  accounts: [],
  accountsLoaded: true,
  accountsStatus: 'ready',
  listPhase: 'ready',
  listSlugs: new Set(),
  phase: 'ready',
  policy: { member: null, others: [] },
  refetch: vi.fn(),
  retryRules: vi.fn(),
  rows: [],
  rulesFailed: false,
  rulesSignedOut: false,
  titles: {}
}

function pluginCard(
  localOverrides: Partial<NonNullable<ConnectorCardModel['ways']['local']>> = {}
): ConnectorCardModel {
  return {
    description: 'Generate 3D models via Meshy',
    inCatalog: false,
    name: 'Meshy',
    plugin: 'meshy',
    residency: 'local',
    slug: 'meshy',
    state: 'connected',
    stateWord: 'serverOn',
    ways: {
      hosted: null,
      local: {
        authType: 'none',
        plugin: 'meshy',
        serverEnabled: true,
        serverName: 'meshy',
        state: 'connected',
        target: 'npx -y @meshy/mcp-server',
        ...localOverrides
      }
    }
  }
}

const makeController = (overrides: Partial<McpServersController> = {}) =>
  ({
    authenticate: vi.fn(async () => undefined),
    probes: {},
    runProbe: vi.fn(async () => undefined),
    servers: {},
    setServerEnabled: vi.fn(async () => undefined),
    setServerTools: vi.fn(async () => true),
    ...overrides
  }) as unknown as McpServersController

const sheetElement = (props: Partial<ConnectionSheetProps>) => (
  <MemoryRouter>
    <I18nProvider>
      <ConnectionSheet
        agentControls
        card={pluginCard()}
        controller={makeController()}
        hosted={HOSTED}
        onClose={vi.fn()}
        onConnect={ok}
        onDisconnectApp={ok}
        onGiveUp={vi.fn()}
        onOpenToolsPage={vi.fn()}
        onReconnect={vi.fn()}
        onRemoveAccount={fail}
        onRemoveLocalServer={vi.fn()}
        onRenameAccount={ok}
        profile="default"
        togglePending={false}
        {...props}
      />
    </I18nProvider>
  </MemoryRouter>
)

describe('Desktop Connections sign-off contracts', () => {
  beforeEach(() => stubMenuDomApis())
  afterEach(() => cleanup())

  it('shows loading state instead of Review all 0 while probing, then maps MCP annotations to facets', () => {
    const { rerender } = render(sheetElement({ controller: makeController({ probes: { meshy: 'probing' } }) }))

    expect(screen.queryByText('Review all 0')).toBeNull()
    expect(screen.getByText('Reading the tool list')).toBeTruthy()

    rerender(
      sheetElement({
        controller: makeController({
          probes: {
            meshy: {
              ok: true,
              tools: [
                { name: 'list_models', description: 'List', annotations: { readOnlyHint: true } },
                { name: 'create_model', description: 'Create', annotations: { readOnlyHint: false } },
                { name: 'delete_model', description: 'Delete', annotations: { destructiveHint: true } }
              ]
            }
          }
        })
      })
    )

    expect(screen.getByText('Review all 3')).toBeTruthy()
    expect(screen.getByText('Read')).toBeTruthy()
    expect(screen.getByText('Write')).toBeTruthy()
    expect(screen.getByText('Destructive')).toBeTruthy()
  })

  it('unlocks plugin MCP tool switches and surfaces save errors inline', async () => {
    const setServerTools = vi.fn(async () => false)

    render(
      <MemoryRouter>
        <I18nProvider>
          <ConnectionToolsPage
            agentControls
            card={pluginCard()}
            controller={makeController({
              probes: {
                meshy: {
                  ok: true,
                  tools: [
                    { name: 'list_models', description: 'List', annotations: { readOnlyHint: true } },
                    { name: 'delete_model', description: 'Delete', annotations: { destructiveHint: true } }
                  ]
                }
              },
              setServerTools
            })}
            hosted={HOSTED}
            onBack={vi.fn()}
            onDisconnect={vi.fn()}
            onOpenApp={vi.fn()}
            onReconnect={vi.fn()}
            profile="default"
          />
        </I18nProvider>
      </MemoryRouter>
    )

    const toggle = screen.getByRole('switch', { name: 'Turn Delete model off' })
    expect(toggle.hasAttribute('disabled')).toBe(false)
    fireEvent.click(toggle)

    await waitFor(() => expect(setServerTools).toHaveBeenCalled())
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Those tool rules were not saved.'))
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
  })

  it('shows plugin provenance with Plugins link and exposes Reconnect on connected OAuth HTTP servers', async () => {
    const onOpenPlugins = vi.fn()
    const authenticate = vi.fn(async () => undefined)

    render(
      sheetElement({
        card: pluginCard({ authType: 'oauth', canAuthenticate: true, target: 'https://mcp.meshy.example/mcp' }),
        controller: makeController({
          authenticate,
          probes: { meshy: { ok: true, tools: [{ name: 'list_models', description: 'List' }] } }
        }),
        onOpenPlugins
      })
    )

    expect(screen.getByText('Provided by plugin meshy')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open the Plugins tab' }))
    expect(onOpenPlugins).toHaveBeenCalledWith('meshy')

    fireEvent.pointerDown(screen.getByRole('button', { name: 'More options' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Reconnect' }))
    expect(authenticate).toHaveBeenCalledWith('meshy')
  })

  it('allows pausing a plugin MCP server from the Connections sheet', () => {
    const setServerEnabled = vi.fn(async () => undefined)

    render(sheetElement({ controller: makeController({ setServerEnabled }) }))

    const toggle = screen.getByRole('switch', { name: /Available/i })
    expect(toggle.hasAttribute('disabled')).toBe(false)
    fireEvent.click(toggle)
    expect(setServerEnabled).toHaveBeenCalledWith('meshy', false)
  })
})
