import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { _resetItemIndexForTests } from '@/store/item-index'
import { $shellChoice } from '@/store/shell-variant'

import type { ArtifactRecord } from '../artifacts/artifact-utils'
import { codeRunResult, declarationStdout } from '../artifacts/code-run-test-utils'
import { decodeSnapshot, encodeSnapshot, mergeChatItems } from '../artifacts/item-index-snapshot'

import { LibraryPage } from './library-page'

const listAllProfileSessions = vi.hoisted(() => vi.fn())
const getSessionMessages = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async () => ({
  ...(await vi.importActual('@/hermes')),
  listAllProfileSessions,
  getSessionMessages
}))

const day = (n: number) => 1_781_000_000 + n * 86_400

const tool = (n: number, content: string, tool_name = 'execute_code') => ({
  role: 'tool',
  tool_name,
  content,
  timestamp: day(n)
})

// Two good editions, a later run that raised, a newer unrelated file, and a later chat that only
// names the current edition again (a plain mention the Library collapses into one row). Each run is
// an `execute_code` result as the tool returns it, the script printing its declaration as stdout.
const transcripts: Record<string, unknown[]> = {
  mon: [tool(1, codeRunResult(declarationStdout('/r/brief-1.md', { series: 'Morning brief' })))],
  tue: [
    tool(2, codeRunResult(declarationStdout('/r/brief-2.md', { series: 'Morning brief', supersedes: '/r/brief-1.md' })))
  ],
  wed: [
    tool(
      3,
      codeRunResult(
        declarationStdout('/r/brief-3.md', { series: 'Morning brief', supersedes: '/r/brief-2.md' }),
        'error'
      )
    )
  ],
  thu: [tool(4, JSON.stringify({ output_path: '/r/notes.md', success: true }), 'write_file')],
  fri: [{ role: 'assistant', timestamp: day(5), content: 'Re-read MEDIA:/r/brief-2.md' }]
}

beforeEach(() => {
  $shellChoice.set(true)
  listAllProfileSessions.mockResolvedValue({
    sessions: Object.keys(transcripts).map((id, index) => ({
      id,
      title: `Run ${id}`,
      profile: 'work',
      connection_id: 'studio',
      last_active: index + 1,
      message_count: 1
    }))
  })
  getSessionMessages.mockImplementation(async (id: string) => ({ session_id: id, messages: transcripts[id] ?? [] }))
  vi.stubGlobal('hermesDesktop', {
    readFileText: vi.fn().mockImplementation(async (path: string) => ({ path, text: `# ${path}\n\nToday.` })),
    api: vi.fn().mockImplementation(async (req: { path?: string }) => ({ path: req?.path, text: '# Brief\n\nToday.' }))
  })
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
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

it('shows the last good briefing edition in the Library, opens it there, and keeps it after a restart', async () => {
  mount()

  const strip = await screen.findByRole('region', { name: 'Briefings' })
  const current = within(strip).getByRole('button', { name: /brief-2\.md/ })

  expect(within(strip).getByText('Morning brief')).toBeTruthy()
  expect(within(strip).queryByText(/brief-3\.md|notes\.md/)).toBeNull()
  fireEvent.click(within(strip).getByText(/Previous/))
  expect(within(strip).getByRole('button', { name: /brief-1\.md/ })).toBeTruthy()

  // Opening goes through the Library's own open: a markdown edition previews on the stage.
  fireEvent.click(current)
  await screen.findByText('Today.')

  // The series survives the stored index: a restart that cannot read any transcript still shows it.
  const stored = () =>
    Array.from({ length: window.localStorage.length }, (_, index) =>
      window.localStorage.getItem(window.localStorage.key(index)!)
    ).join('\n')

  await waitFor(() => expect(stored()).toContain('"r":{"s":"Morning brief"'), { timeout: 4_000 })
  cleanup()
  _resetItemIndexForTests()
  getSessionMessages.mockRejectedValue(new Error('offline'))
  mount()

  const again = await screen.findByRole('region', { name: 'Briefings' })

  expect(within(again).getByRole('button', { name: /brief-2\.md/ })).toBeTruthy()
})

it('stores a declaration with its item and takes a later one for a held file', () => {
  const record = (report?: ArtifactRecord['report']): ArtifactRecord => ({
    id: 's:/r/a.md',
    kind: 'file',
    value: '/r/a.md',
    href: 'file:///r/a.md',
    label: 'a.md',
    sessionId: 's',
    profile: 'work',
    sessionTitle: 'S',
    timestamp: 1,
    origin: 'generated',
    ...(report ? { report } : {})
  })

  const held = [record({ series: 'Daily', supersedes: '/r/z.md' })]
  const merged = mergeChatItems(held, [record({ series: 'Daily', failed: true })])

  expect(merged[0]!.report).toEqual({ series: 'Daily', failed: true })

  const chat = {
    key: 'k',
    sessionId: 's',
    profile: 'work',
    connectionId: 'local',
    title: 'S',
    lastActive: 1,
    marker: '1:1',
    updatedAt: 1,
    items: held
  }

  const decoded = decodeSnapshot(encodeSnapshot({ checkedAt: 1, chats: { k: chat }, removed: {} }))

  expect(Object.values(decoded.chats)[0]!.items[0]!.report).toEqual({ series: 'Daily', supersedes: '/r/z.md' })
})
