import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { bindConfigReadOrigin } from '@/api/config'
import type { McpServersController } from '../mcp/use-mcp-servers'

vi.mock('../mcp/mcp-editor', () => ({ McpJsonEditor: () => null }))
const setMcpBearerToken = vi.hoisted(() => vi.fn())
vi.mock('./data/rpc', () => ({ setMcpBearerToken }))

const { AddServerDialog } = await import('./add-dialog')

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

function show(profile = { connectionId: 'local', profile: 'fixture-owner' }) {
  const addServerEntry = vi.fn(async () => true)
  const config = {}
  bindConfigReadOrigin(config, { connectionId: 'local', profile: 'fixture-owner' })
  const controller = {
    config,
    addServerEntry,
    dirty: false,
    profilePending: false,
    servers: {},
    refetchConfig: vi.fn(),
    resetDraft: vi.fn()
  } as unknown as McpServersController

  render(
    <I18nProvider>
      <AddServerDialog controller={controller} onOpenChange={vi.fn()} open profile={profile} />
    </I18nProvider>
  )
  return addServerEntry
}

it('does not discover until clicked; exact local profile/source preview does not save until reviewed', async () => {
  const discoverLocalMcp = vi.fn(async () => ({
    status: 'ok',
    source: 'cursor',
    candidates: [{ name: 'fixture', config: { command: 'uvx', args: ['fixture-package'] } }],
    skipped: 1
  }))
  vi.stubGlobal('hermesDesktop', { discoverLocalMcp })
  const add = show()
  expect(discoverLocalMcp).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Find MCP servers' }))
  expect(discoverLocalMcp).toHaveBeenCalledWith({
    source: 'cursor',
    target: { connectionId: 'local', profile: 'fixture-owner' }
  })
  const select = await screen.findByLabelText('Choose a server to review')
  expect(add).not.toHaveBeenCalled()
  fireEvent.change(select, { target: { value: 'fixture' } })
  expect(screen.getByDisplayValue('fixture-package')).toBeTruthy()
  expect(add).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() =>
    expect(add).toHaveBeenCalledWith(
      'fixture',
      { command: 'uvx', args: ['fixture-package'] },
      { connectionId: 'local', profile: 'fixture-owner' }
    )
  )
  expect(setMcpBearerToken).not.toHaveBeenCalled()
})

it('does not offer local discovery on a remote agent profile', () => {
  const discoverLocalMcp = vi.fn()
  vi.stubGlobal('hermesDesktop', { discoverLocalMcp })
  show({ connectionId: 'remote-fixture', profile: 'fixture-owner' })
  expect(screen.queryByRole('button', { name: 'Find MCP servers' })).toBeNull()
  expect(discoverLocalMcp).not.toHaveBeenCalled()
})

it.each(['claude-desktop', 'claude-code-export', 'codex-export', 'hermes-profile-export', 'advertised-manifest'] as const)(
  'reviews only the selected %s source and preserves normal explicit Save',
  async source => {
    const discoverLocalMcp = vi.fn(async () => ({
      status: 'ok', source,
      candidates: [{ name: 'fixture-http', config: { url: 'http://localhost:1234/mcp' } }],
      skipped: 0
    }))
    vi.stubGlobal('hermesDesktop', { discoverLocalMcp })
    const add = show()
    fireEvent.change(screen.getByLabelText('Local client'), { target: { value: source } })
    expect(discoverLocalMcp).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Find MCP servers' }))
    expect(discoverLocalMcp).toHaveBeenCalledWith({ source, target: { connectionId: 'local', profile: 'fixture-owner' } })
    fireEvent.change(await screen.findByLabelText('Choose a server to review'), { target: { value: 'fixture-http' } })
    expect(screen.getByDisplayValue('http://localhost:1234/mcp')).toBeTruthy()
    expect(add).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(add).toHaveBeenCalledWith('fixture-http', { url: 'http://localhost:1234/mcp' },
      { connectionId: 'local', profile: 'fixture-owner' }))
    expect(setMcpBearerToken).not.toHaveBeenCalled()
  }
)

it('shows and saves a discovered empty allowlist and timeouts verbatim, not a widened draft', async () => {
  const policy = { tools: { include: [], resources: false, prompts: false }, connect_timeout: 1.5, timeout: 2 }
  const discoverLocalMcp = vi.fn(async () => ({
    status: 'ok', source: 'codex-export',
    candidates: [{ name: 'fixture', config: { url: 'http://localhost:1234/mcp', ...policy } }],
    skipped: 0
  }))
  vi.stubGlobal('hermesDesktop', { discoverLocalMcp })
  const add = show()
  fireEvent.change(screen.getByLabelText('Local client'), { target: { value: 'codex-export' } })
  fireEvent.click(screen.getByRole('button', { name: 'Find MCP servers' }))
  fireEvent.change(await screen.findByLabelText('Choose a server to review'), { target: { value: 'fixture' } })
  expect(screen.getByText('Imported tool restrictions and timeouts (retained on Save)')).toBeTruthy()
  expect(add).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(add).toHaveBeenCalledWith(
    'fixture', { url: 'http://localhost:1234/mcp', ...policy },
    { connectionId: 'local', profile: 'fixture-owner' }
  ))
})

it('keeps exact owner, imported empty tool filter and selected SSE in ordinary Save', async () => {
  const config = { url: 'http://localhost:1234/sse', transport: 'sse',
    tools: { include: [], resources: false, prompts: false }, timeout: 2 }
  vi.stubGlobal('hermesDesktop', { discoverLocalMcp: vi.fn(async () => ({
    status: 'ok', source: 'hermes-profile-export', candidates: [{ name: 'fixture-sse', config }], skipped: 0
  })) })
  const add = show()
  fireEvent.change(screen.getByLabelText('Local client'), { target: { value: 'hermes-profile-export' } })
  fireEvent.click(screen.getByRole('button', { name: 'Find MCP servers' }))
  fireEvent.change(await screen.findByLabelText('Choose a server to review'), { target: { value: 'fixture-sse' } })
  expect(add).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(add).toHaveBeenCalledWith(
    'fixture-sse', config, { connectionId: 'local', profile: 'fixture-owner' }
  ))
})
