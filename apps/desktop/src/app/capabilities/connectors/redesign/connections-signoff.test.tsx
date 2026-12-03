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

import { ConnectionSheet } from './connection-sheet'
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

function hostedView(): HostedConnectorsView {
  return {
    accounts: [],
    accountsLoaded: true,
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
}

function pluginCard(overrides: Partial<ConnectorCardModel> = {}): ConnectorCardModel {
  return {
    description: 'Generate 3D models via Meshy',
    fact: { count: 3, key: 'tools' },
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
        fact: { count: 3, key: 'tools' },
        installed: true,
        plugin: 'meshy',
        serverEnabled: true,
        serverName: 'meshy',
        state: 'connected',
        target: 'npx -y @meshy/mcp-server'
      }
    },
    ...overrides
  }
}

function makeController(overrides: Partial<McpServersController> = {}): McpServersController {
  return {
    authenticate: vi.fn(async () => undefined),
    probes: {},
    runProbe: vi.fn(async () => undefined),
    servers: {},
    setServerEnabled: vi.fn(async () => undefined),
    setServerTools: vi.fn(async () => true),
    ...overrides
  } as unknown as McpServersController
}

describe('Desktop Connections sign-off contracts', () => {
  beforeEach(() => {
    stubMenuDomApis()
  })

  afterEach(() => {
    cleanup()
  })

  it('shows honest loading state instead of Review all 0 while probing, then renders real MCP annotation facets', () => {
    const loadingController = makeController({ probes: { meshy: 'probing' } })
    const { rerender } = render(
      <MemoryRouter>
        <I18nProvider>
          <ConnectionSheet
            agentControls
            card={pluginCard({ fact: undefined, ways: { hosted: null, local: { installed: true, plugin: 'meshy', serverEnabled: true, serverName: 'meshy', state: 'connected', target: 'npx meshy' } } })}
            controller={loadingController}
            hosted={hostedView()}
            installing={false}
            onClose={vi.fn()}
            onConnect={ok}
            onDisconnectApp={ok}
            onGiveUp={vi.fn()}
            onInstall={vi.fn()}
            onOpenToolsPage={vi.fn()}
            onReconnect={vi.fn()}
            onRemoveAccount={fail}
            onRemoveLocalServer={vi.fn()}
            onRenameAccount={ok}
            profile="default"
            togglePending={false}
          />
        </I18nProvider>
      </MemoryRouter>
    )

    expect(screen.queryByText('Review all 0')).toBeNull()
    expect(screen.getByText('Reading the tool list')).toBeTruthy()

    const loadedController = makeController({
      probes: {
        meshy: {
          ok: true,
          tools: [
            {
              name: 'list_models',
              description: 'List models',
              annotations: { readOnlyHint: true, destructiveHint: false }
            },
            {
              name: 'create_model',
              description: 'Create a 3D model',
              annotations: { readOnlyHint: false, destructiveHint: false }
            },
            {
              name: 'delete_model',
              description: 'Delete a model',
              annotations: { readOnlyHint: false, destructiveHint: true }
            }
          ]
        }
      }
    })

    rerender(
      <MemoryRouter>
        <I18nProvider>
          <ConnectionSheet
            agentControls
            card={pluginCard()}
            controller={loadedController}
            hosted={hostedView()}
            installing={false}
            onClose={vi.fn()}
            onConnect={ok}
            onDisconnectApp={ok}
            onGiveUp={vi.fn()}
            onInstall={vi.fn()}
            onOpenToolsPage={vi.fn()}
            onReconnect={vi.fn()}
            onRemoveAccount={fail}
            onRemoveLocalServer={vi.fn()}
            onRenameAccount={ok}
            profile="default"
            togglePending={false}
          />
        </I18nProvider>
      </MemoryRouter>
    )

    expect(screen.getByText('Review all 3')).toBeTruthy()
    expect(screen.getByText('Read')).toBeTruthy()
    expect(screen.getByText('Write')).toBeTruthy()
    expect(screen.getByText('Destructive')).toBeTruthy()
  })

  it('unlocks plugin MCP tool switches and surfaces save errors in ToolsSaveBar', async () => {
    const setServerTools = vi.fn(async () => false)
    const controller = makeController({
      probes: {
        meshy: {
          ok: true,
          tools: [
            { name: 'list_models', description: 'List models', annotations: { readOnlyHint: true } },
            { name: 'delete_model', description: 'Delete a model', annotations: { destructiveHint: true } }
          ]
        }
      },
      setServerTools
    })

    render(
      <MemoryRouter>
        <I18nProvider>
          <ConnectionToolsPage
            agentControls
            card={pluginCard()}
            controller={controller}
            hosted={hostedView()}
            onBack={vi.fn()}
            onDisconnect={vi.fn()}
            onReconnect={vi.fn()}
            profile="default"
          />
        </I18nProvider>
      </MemoryRouter>
    )

    const toggle = screen.getByRole('switch', { name: 'Turn Delete model off' })
    expect(toggle.hasAttribute('disabled')).toBe(false)
    fireEvent.click(toggle)

    const save = screen.getByRole('button', { name: 'Save' })
    fireEvent.click(save)

    await waitFor(() => expect(setServerTools).toHaveBeenCalled())
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Those tool rules were not saved.'))
  })

  it('shows plugin provenance with Configure in Plugins link and exposes Reconnect for connected OAuth HTTP servers', async () => {
    const onOpenPlugins = vi.fn()
    const authenticate = vi.fn(async () => undefined)
    const runProbe = vi.fn(async () => undefined)
    const oauthPluginCard = pluginCard({
      ways: {
        hosted: null,
        local: {
          authType: 'oauth',
          canAuthenticate: true,
          installed: true,
          plugin: 'meshy',
          serverEnabled: true,
          serverName: 'meshy',
          state: 'connected',
          target: 'https://mcp.meshy.example/mcp'
        }
      }
    })
    const controller = makeController({
      authenticate,
      probes: { meshy: { ok: true, tools: [{ name: 'list_models', description: 'List models' }] } },
      runProbe
    })

    render(
      <MemoryRouter>
        <I18nProvider>
          <ConnectionSheet
            agentControls
            card={oauthPluginCard}
            controller={controller}
            hosted={hostedView()}
            installing={false}
            onClose={vi.fn()}
            onConnect={ok}
            onDisconnectApp={ok}
            onGiveUp={vi.fn()}
            onInstall={vi.fn()}
            onOpenPlugins={onOpenPlugins}
            onOpenToolsPage={vi.fn()}
            onReconnect={vi.fn()}
            onRemoveAccount={fail}
            onRemoveLocalServer={vi.fn()}
            onRenameAccount={ok}
            profile="default"
            togglePending={false}
          />
        </I18nProvider>
      </MemoryRouter>
    )

    expect(screen.getByText('Provided by plugin meshy')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open the Plugins tab' }))
    expect(onOpenPlugins).toHaveBeenCalledWith('meshy')

    // Open header menu -> should show Reconnect for connected OAuth HTTP server + Refresh tool list
    fireEvent.pointerDown(screen.getByRole('button', { name: 'More options' }))
    const reconnect = await screen.findByRole('menuitem', { name: 'Reconnect' })
    fireEvent.click(reconnect)
    expect(authenticate).toHaveBeenCalledWith('meshy')
  })
})
