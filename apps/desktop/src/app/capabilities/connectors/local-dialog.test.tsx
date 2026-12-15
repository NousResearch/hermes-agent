// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { stubMenuDomApis } from '@/test/jsdom'

import type { McpServersController } from '../mcp/use-mcp-servers'

import { LocalConnectorDialog } from './local-dialog'
import type { ConnectorCardModel } from './types'

// One agent's editor (agent settings, Bot Mode) for a plugin-provided MCP server: it edits this
// profile's `plugins.mcp_tools.<server>` override, and an administrator's exclusion stays locked.
const pluginCard: ConnectorCardModel = {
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
      managedExclude: ['delete_model'],
      plugin: 'meshy',
      serverEnabled: true,
      serverName: 'meshy',
      state: 'connected',
      target: 'npx -y @meshy/mcp-server'
    }
  }
}

const TOOLS = [
  { annotations: { readOnlyHint: true }, description: 'List', name: 'list_models' },
  { annotations: { readOnlyHint: false }, description: 'Create', name: 'create_model' },
  { annotations: { destructiveHint: true }, description: 'Delete', name: 'delete_model' }
]

function renderDialog(setServerTools: McpServersController['setServerTools']) {
  const controller = {
    authenticate: vi.fn(async () => undefined),
    probes: { meshy: { ok: true, tools: TOOLS } },
    runProbe: vi.fn(async () => undefined),
    servers: {},
    setServerEnabled: vi.fn(async () => undefined),
    setServerTools
  } as unknown as McpServersController

  render(
    <MemoryRouter>
      <I18nProvider>
        <LocalConnectorDialog card={pluginCard} controller={controller} onClose={vi.fn()} onRemoveServer={vi.fn()} />
      </I18nProvider>
    </MemoryRouter>
  )
}

// The expanded/summary choice is remembered per list, so a later test may find it already open.
function showAllTools() {
  const expand = screen.queryByRole('button', { name: 'Show all 3 tools' })

  if (expand) {
    fireEvent.click(expand)
  }
}

describe('LocalConnectorDialog for a plugin MCP server', () => {
  beforeEach(() => stubMenuDomApis())
  afterEach(() => cleanup())

  it('saves one tool off to the agent override and keeps the administrator exclusion locked', async () => {
    const setServerTools = vi.fn(async () => true)
    renderDialog(setServerTools)

    showAllTools()
    expect(screen.queryByRole('switch', { name: /Delete model/ })).toBeNull()
    fireEvent.click(screen.getByRole('switch', { name: 'Turn Create model off' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Save changes' }))

    await waitFor(() =>
      expect(setServerTools).toHaveBeenCalledWith(
        'meshy',
        ['create_model'],
        ['list_models', 'create_model', 'delete_model'],
        undefined
      )
    )
  })

  it('rewrites the set just saved as an allowlist, so tools the server adds later stay off', async () => {
    const setServerTools = vi.fn(async () => true)
    renderDialog(setServerTools)

    // The rows still come from the filter read before this save (no refetch in between).
    showAllTools()
    fireEvent.click(screen.getByRole('switch', { name: 'Turn Create model off' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Save changes' }))
    await waitFor(() => expect(setServerTools).toHaveBeenCalledTimes(1))

    fireEvent.click(await screen.findByRole('switch', { name: 'Turn on new tools automatically' }))

    await waitFor(() =>
      expect(setServerTools).toHaveBeenLastCalledWith(
        'meshy',
        ['create_model'],
        ['list_models', 'create_model', 'delete_model'],
        undefined,
        'include'
      )
    )
  })
})
