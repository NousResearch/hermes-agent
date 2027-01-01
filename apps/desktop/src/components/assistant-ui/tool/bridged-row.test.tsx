// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { summarizeToolRun } from './run-summary'

let running = false

Element.prototype.animate ??= vi.fn(() => ({ cancel: vi.fn() }) as unknown as Animation)

vi.mock('@assistant-ui/react', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useAuiState: (select: (state: unknown) => unknown) =>
    select({
      message: { id: 'msg-1', status: { type: running ? 'running' : 'complete' } },
      thread: { isRunning: running }
    })
}))

const { ConnectorExecution } = await import('../connector-tool')

afterEach(() => {
  cleanup()
  running = false
})

/** A `tool_call` part as the app stores it: the calls, and the gateway's label for each. */
const bridged = (name: string, args: object, label: object, result?: unknown) => ({
  args: { calls: [{ arguments: args, name }], hermes_tool_labels: [{ app: '', kind: 'tool', name, ...label }] },
  result: result === undefined ? undefined : { results: [result] },
  toolCallId: `call-${Math.random()}`,
  toolName: 'tool_call'
})

function rowText(part: object): string {
  const { container } = render(
    <ConnectorExecution {...(part as unknown as ComponentProps<typeof ConnectorExecution>)} />
  )

  const parts = container.querySelectorAll('[data-slot="tool-title"], [data-slot="tool-target"]')

  return [...parts].map(part => part.textContent).join(' | ')
}

const MEMORY = ['memory', { action: 'add', content: 'Prefers tea', target: 'user' }] as const
const MEMORY_LABEL = { preview: '+user: "Prefers tea"', text: 'Updating memory' }

it.each([
  [...MEMORY, MEMORY_LABEL, 'Saved to memory  +user: "Prefers tea"'],
  ['search_files', { pattern: 'TODO' }, { preview: 'TODO', text: 'Searching files' }, 'Searched files  TODO'],
  [
    'text_to_speech',
    { text: 'Good morning' },
    { preview: 'Good morning', text: 'Generating speech' },
    'Generated speech  Good morning'
  ],
  // The row names these beside the title already: once is enough.
  [
    'session_search',
    { query: 'tea' },
    { preview: 'recall: "tea"', text: 'Searching past sessions' },
    'Searched past chats | tea'
  ],
  [
    'skill_manage',
    { action: 'edit', name: 'brew' },
    { preview: 'brew', text: 'Updating skill' },
    'Updated a skill | brew'
  ],
  // A title that is about its target needs nothing added.
  ['read_file', { path: 'src/demo.txt' }, { preview: 'src/demo.txt', text: 'Reading' }, 'Read demo.txt']
])('a finished %s says what it did and to what', (name, args, label, shown) => {
  expect(rowText(bridged(name, args, label, { success: true }))).toBe(shown)
})

it('says it while the call runs, and when it failed', () => {
  running = true
  expect(rowText(bridged(...MEMORY, MEMORY_LABEL))).toContain('+user: "Prefers tea"')
  cleanup()
  running = false
  expect(rowText(bridged(...MEMORY, MEMORY_LABEL, { error: 'disk full', success: false }))).toContain(
    '+user: "Prefers tea"'
  )
})

it('keeps a long search query whole enough to read, and names the search by nothing when it had none', () => {
  const query = `tea ${'and biscuits '.repeat(8)}`.trim()
  const label = { preview: 'recall: "tea and biscuits and bis..."', text: 'Searching past sessions' }

  expect(rowText(bridged('session_search', { query }, label, {}))).toContain(
    'Searched past chats  tea and biscuits and biscuits'
  )
  cleanup()
  expect(rowText(bridged('session_search', { session_id: 's1' }, { ...label, preview: 'recall: ""' }, {}))).toBe(
    'Searched past chats'
  )
})

it('leaves a row whose label came without a preview field as it was stored', () => {
  expect(rowText(bridged(...MEMORY, { text: 'Updating memory +user: "Prefers tea"' }, { success: true }))).toBe(
    'Updating memory +user: "Prefers tea"'
  )
})

it('counts one bridged call in the folded summary by what it ran', () => {
  const search = bridged(
    'session_search',
    { query: 'tea' },
    { preview: 'recall: "tea"', text: 'Searching past sessions' },
    {}
  )
  const memory = bridged(...MEMORY, MEMORY_LABEL, { success: true })

  expect(summarizeToolRun([search], false)).toBe('Searched “tea”')
  expect(summarizeToolRun([search, search, memory], false)).toBe('Searched 2 queries, used 1 tool')
})
