import type { PluginRestOptions } from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import { bindApi } from './api'
import { TaskDrawer } from './drawer'
import { KANBAN_LOCALES } from './i18n'
import { ago } from './ui'

vi.mock('@/hermes', () => ({ setApiRequestProfile: vi.fn() }))

const now = Math.floor(Date.now() / 1000)
let events: object[] = []
let client: QueryClient
let disposers: (() => void)[]

const rest = async (path: string): Promise<unknown> =>
  path === '/tasks/t_example'
    ? {
        task: { id: 't_example', title: 'Summarise the survey', status: 'running' },
        comments: [],
        events,
        links: { parents: [], children: [] },
        link_tasks: [{ id: 't_parent', title: 'Collect the photos', status: 'done' }],
        runs: []
      }
    : path.startsWith('/tasks/t_example/log')
      ? { exists: false, content: '', size_bytes: 0, truncated: false }
      : { profiles: [], default_assignee: '' }

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposers = [
    registerPluginLocales('kanban', KANBAN_LOCALES),
    bindApi(
      async <T,>(path: string, _options?: PluginRestOptions) => (await rest(path)) as T,
      { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
      () => vi.fn()
    )
  ]
})

afterEach(() => {
  cleanup()
  client.clear()
  disposers.forEach(dispose => dispose())
})

/** Open the card's Activity tab; each row's text without its age. */
async function openActivity(...rows: [kind: string, payload: unknown][]) {
  events = rows.map(([kind, payload], id) => ({ id, kind, payload, created_at: now - 120 }))
  render(
    <QueryClientProvider client={client}>
      <TaskDrawer columns={['todo']} id="t_example" onClose={vi.fn()} onOpen={vi.fn()} />
    </QueryClientProvider>
  )
  fireEvent.click(await screen.findByRole('button', { name: /^Activity/ }))

  return screen.getAllByRole('listitem').map(row => row.textContent?.replace(String(ago(now - 120)), '|'))
}

it('lists what the worker reported and leaves the silent ticks out', async () => {
  expect(
    await openActivity(
      ['claimed', { run_id: 1 }],
      ['heartbeat', null],
      ['heartbeat', { note: 'Read 15 of 42 replies' }],
      ['heartbeat', { note: '' }],
      ['heartbeat', '{"note": "Read all 42 replies"}'],
      ['heartbeat', { note: ' \n ' }],
      ['heartbeat', '{}'],
      ['heartbeat', 'null'],
      ['completed', null]
    )
  ).toEqual(['claimed by a worker|', 'progress|Read 15 of 42 replies', 'progress|Read all 42 replies', 'completed|'])
  expect(screen.getByRole('button', { name: 'Activity · 4' })).toBeTruthy()
})

it('shows a long note whole, and its markup as the characters the worker wrote', async () => {
  const note = `# Status\n**bold** <img src=x onerror="alert(1)"> [link](https://example.com)\n${'price checked '.repeat(400)}end`

  expect(await openActivity(['heartbeat', { note }])).toEqual([`progress|${note}`])
  expect(screen.getByRole('listitem').querySelector('img, a, strong, h1')).toBeNull()
})

it('says what happened on an ordinary run without internal fields, and still shows an unknown kind', async () => {
  expect(
    await openActivity(
      ['owner_admitted', { db: '/srv/hermes/state.db', session_id: 'local-1', pid: 4 }],
      ['worker_bound', { pid: 5, claim_lock: 'host:4' }],
      ['worker_result', { exit_code: 0, last_output: 'All replies read.', pid: 5 }],
      ['dependency_wait', { reason: 'parent_not_done', parent: 't_parent' }],
      ['changes_requested', { reason: 'Add the island times.', implementer: 'default' }],
      ['brand_new_kind', { size: 3 }]
    )
  ).toEqual([
    'worker session opened|',
    'worker ready|',
    'worker session endedAll replies read.|',
    'waiting on Collect the photos|',
    'changes requestedAdd the island times.|',
    'brand new kindsize=3|'
  ])
})

it('keeps the recorded cause when a worker fails or times out', async () => {
  expect(
    await openActivity(
      ['crashed', { pid: 5, exit_kind: 'nonzero_exit', exit_code: 1, worker_output: 'No space left on device' }],
      ['crashed', { pid: 5, attempt_note: 'The machine restarted.' }],
      ['crashed', { pid: 5, exit_kind: 'signaled', exit_code: 9 }],
      ['protocol_violation', { pid: 5, exit_code: 0, worker_output: 'All done!' }],
      ['timed_out', { error: 'Iteration budget exhausted (20/20)' }],
      ['timed_out', { pid: 5, elapsed_seconds: 1810, limit_seconds: 1800 }],
      ['worker_result', { exit_code: 75, failure_reason: 'billing', last_output: 'Usage limit reached.' }],
      ['worker_result', { exit_code: 130, last_output: '' }]
    )
  ).toEqual([
    'worker crashedNo space left on device|',
    'worker crashedThe machine restarted.|',
    'worker crashedkilled by signal 9|',
    'worker stopped without finishing the cardAll done!|',
    'worker ran out of timeIteration budget exhausted (20/20)|',
    'worker ran out of timeran 1810 s, limit 1800 s|',
    'worker session endedbilling · Usage limit reached.|',
    'worker session endedexit code 130|'
  ])
})

it('says why a card waits without claiming more than the board recorded', async () => {
  expect(
    await openActivity(
      ['block_loop_detected', { reason: 'What budget?', kind: 'needs_input', recurrences: 2 }],
      ['claim_rejected', { reason: 'parents_not_done' }],
      ['dependency_wait', { reason: 'parent_reopened', source_status: 'review' }],
      ['dependency_wait', { reason: 'I need the photos first', kind: 'dependency' }],
      ['status', { status: 'todo', reason: 'ancestor_reopened', parent: 't_parent' }],
      ['review_reopened', { status: 'todo', implementer: 'writer' }]
    )
  ).toEqual([
    'blocked again — moved to TriageWhat budget?|',
    'could not start yetwaiting on another card|',
    'review paused — a card it depends on was reopened|',
    'waiting on another cardI need the photos first|',
    'moved to TodoCollect the photos reopened|',
    'sent back from reviewmoved to Todo · assigned to writer|'
  ])
})
