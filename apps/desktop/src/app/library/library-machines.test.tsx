import { cleanup, fireEvent, render, renderHook, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $connectionsRegistry } from '@/store/connection-registry-state'
import { _resetItemIndexForTests } from '@/store/item-index'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { codeRunResult, declarationStdout } from '../artifacts/code-run-test-utils'

import { openFileItem } from './library-actions'
import { useItemImageSrc } from './library-collections'
import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

// The same briefing series and file name on two machines, each chat with its own real id.
const brief = () => ({
  role: 'tool',
  tool_name: 'execute_code',
  content: codeRunResult(declarationStdout('/r/brief-2.md', { series: 'Morning brief' })),
  timestamp: 1_781_000_000
})

const session = (id: string, connection_id: string) => ({
  id,
  title: 'Morning run',
  profile: 'default',
  connection_id,
  last_active: 1,
  message_count: 1
})

const machines = (connections: string[]) => {
  listAllProfileSessions.mockResolvedValue({ sessions: connections.map(id => session(`run-${id}`, id)) })
}

beforeEach(() => {
  $shellChoice.set(true)
  $connectionsRegistry.set({
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'c9f3e1studio', kind: 'remote', label: 'Studio box' }
    ],
    primary: 'local'
  } as never)
  getSessionMessages.mockImplementation(async (id: string) => ({ session_id: id, messages: [brief()] }))
  vi.stubGlobal('hermesDesktop', {
    readFileText: vi.fn().mockImplementation(async (path: string) => ({ path, text: 'Local copy.' })),
    api: vi.fn().mockImplementation(async (req: { path?: string }) => ({ path: req?.path, text: 'Studio copy.' }))
  })
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  $shellChoice.set(null)
  $connectionsRegistry.set(null)
  vi.clearAllMocks()
  vi.unstubAllGlobals()
  window.localStorage.clear()
  _resetItemIndexForTests()
})

const mount = () =>
  render(
    <MemoryRouter initialEntries={['/']}>
      <LibraryPage />
    </MemoryRouter>
  )

it('names the machine on each same-named briefing card and row when several machines are listed', async () => {
  machines(['local', 'c9f3e1studio', 'b77unregistered'])
  mount()

  const strip = await screen.findByRole('region', { name: 'Briefings' })

  await waitFor(() => expect(within(strip).getAllByRole('article')).toHaveLength(3))
  const studio = within(strip).getByRole('article', { name: 'Morning brief · Studio box' })

  expect(within(strip).getByRole('article', { name: 'Morning brief · This device' })).toBeTruthy()
  expect(within(strip).getByRole('article', { name: 'Morning brief · Another machine' })).toBeTruthy()
  expect(within(studio).getByText('Studio box')).toBeTruthy()

  // Every machine's row stays listed and names its machine, visibly and in its accessible name.
  expect(screen.getByRole('button', { name: 'brief-2.md · Studio box' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'brief-2.md · This device' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'brief-2.md · Another machine' })).toBeTruthy()
  expect(screen.getByRole('region', { name: 'Briefings' }).ownerDocument.body.textContent).not.toMatch(
    /c9f3e1studio|b77unregistered/
  )

  // The Studio box card opens Studio box's file, not this device's.
  fireEvent.click(within(studio).getByRole('button', { name: /brief-2\.md/ }))
  await screen.findByText('Studio copy.')
  expect(screen.queryByText('Local copy.')).toBeNull()
})

it('adds no machine names when every item is on one machine', async () => {
  machines(['c9f3e1studio'])
  mount()

  const strip = await screen.findByRole('region', { name: 'Briefings' })

  expect(within(strip).getByRole('article', { name: 'Morning brief' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'brief-2.md' })).toBeTruthy()
  expect(screen.queryByText('Studio box')).toBeNull()
})

it('pins image reads and file opens even after the owner chat leaves the index', async () => {
  const readFileDataUrl = vi.fn().mockResolvedValue('data:image/png;base64,AAAA')
  const openExternal = vi.fn()
  const saveGatewayFile = vi.fn().mockResolvedValue({ saved: true })
  vi.stubGlobal('hermesDesktop', { readFileDataUrl, openExternal, saveGatewayFile, api: vi.fn() })
  $connection.set({ mode: 'remote', connectionId: 'c9f3e1studio' } as never)
  const { result } = renderHook(() =>
    useItemImageSrc({ connectionId: 'local', value: '/work/shared.png' } as never, undefined)
  )
  await waitFor(() => expect(result.current.src || result.current.failed).toBeTruthy())
  expect.soft(readFileDataUrl).toHaveBeenCalledWith('/work/shared.png')
  $connection.set({ mode: 'local', connectionId: 'local' } as never)
  await openFileItem(
    { connectionId: 'c9f3e1studio', value: '/work/shared.pdf', href: 'file:///work/shared.pdf' } as never,
    undefined
  )
  expect.soft(openExternal).not.toHaveBeenCalled()
  expect(saveGatewayFile).toHaveBeenCalledWith(
    expect.objectContaining({ connectionId: 'c9f3e1studio', path: '/work/shared.pdf' })
  )
})

it('keeps a missing connection identifier out of the Markdown error', async () => {
  machines(['local', 'b77unregistered'])
  vi.mocked(window.hermesDesktop!.api).mockRejectedValue(new Error('Missing connection: b77unregistered'))
  mount()
  fireEvent.click(await screen.findByRole('button', { name: 'brief-2.md · Another machine' }))
  await screen.findByRole('button', { name: 'Retry' })
  expect(document.body.textContent).not.toContain('b77unregistered')
})
