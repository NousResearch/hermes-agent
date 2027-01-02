import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import { $boardSlug, bindApi } from './api'
import { KanbanBoardPage } from './board'
import { KANBAN_LOCALES } from './i18n'

vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const storage: PluginStorage = {
  get: <T,>(key: string, fallback: T) => (key === 'boardSlug' ? ('ops' as T) : fallback),
  remove: vi.fn(),
  set: vi.fn()
}

const CARDS = 600

// Short columns, so the board itself draws every card and only the dialog's work is counted.
const columns = Array.from({ length: CARDS / 20 }, (_, col) => ({
  name: `column ${col}`,
  tasks: Array.from({ length: 20 }, (_, row) => {
    const n = col * 20 + row

    return { id: `t_${n}`, status: `column ${col}`, title: `card ${n} end` }
  })
}))

const rest = async <T,>(path: string, _opts?: PluginRestOptions): Promise<T> =>
  (path.startsWith('/board?')
    ? { assignees: [], columns, latest_event_id: 1, now: 0, tenants: [] }
    : path === '/boards'
      ? { boards: [{ name: 'Ops', slug: 'ops' }], current: 'ops' }
      : { default_assignee: '', profiles: [] }) as T

const disposers: Array<() => void> = []

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  vi.restoreAllMocks()
  $boardSlug.set('')
  queryClient.clear()
})

it('opens New task without building an entry per card, and still picks a parent from the keyboard', async () => {
  disposers.push(
    registerPluginLocales('kanban', KANBAN_LOCALES),
    bindApi(rest, storage, () => () => undefined)
  )
  render(
    <QueryClientProvider client={queryClient}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
  await screen.findByText('card 0 end')

  const created = vi.spyOn(window.document, 'createElement')

  fireEvent.click(screen.getByRole('button', { name: 'New task' }))

  const dialog = await screen.findByRole('dialog')

  expect(created.mock.calls.length).toBeLessThan(CARDS)

  // The closed field answers type-ahead over every card, as a native select does.
  const parent = within(dialog).getAllByRole('combobox').at(-1)!

  fireEvent.focus(parent)

  for (const key of 'card 57 ') {
    fireEvent.keyDown(parent, { key })
  }

  expect(parent.textContent).toContain('card 57 end')
  // The choice stays shown once the list is put away again.
  fireEvent.blur(parent)
  expect(parent.textContent).toContain('card 57 end')
})

it.each(['success', 'older gateway', 'lost response'] as const)(
  'uses only the blocked create route (%s)',
  async outcome => {
    const writes: Array<{ path: string; options: PluginRestOptions }> = []
    let boardReads = 0
    let attempts = 0
    const boardRest = async <T,>(path: string, options?: PluginRestOptions): Promise<T> => {
      if (path.startsWith('/board?')) {
        boardReads++

        return {
          assignees: [],
          columns: [{ name: 'blocked', tasks: [{ id: 't_hold', status: 'blocked', title: 'Existing hold' }] }],
          latest_event_id: 1,
          now: 0,
          tenants: []
        } as T
      }

      if (options && (options.method === 'POST' || options.method === 'PATCH')) {
        writes.push({ path, options })

        if (path.startsWith('/tasks/blocked?')) {
          attempts++

          if (outcome === 'older gateway') {
            throw new Error('Blocked create route not found')
          }

          if (outcome === 'lost response' && attempts === 1) {
            throw new Error('Blocked create response lost')
          }

          return { task: { id: 't_new', status: 'blocked' } } as T
        }
      }

      return rest<T>(path, options)
    }

    disposers.push(
      registerPluginLocales('kanban', KANBAN_LOCALES),
      bindApi(boardRest, storage, () => () => undefined)
    )
    render(
      <QueryClientProvider client={queryClient}>
        <KanbanBoardPage />
      </QueryClientProvider>
    )

    fireEvent.click(await screen.findByRole('button', { name: 'New task in Blocked' }))
    const dialog = await screen.findByRole('dialog')

    fireEvent.change(within(dialog).getByPlaceholderText('Title'), { target: { value: 'Wait for approval' } })
    const readsBeforeSubmit = boardReads

    fireEvent.click(within(dialog).getByRole('button', { name: 'Create task' }))

    if (outcome === 'older gateway') {
      await within(dialog).findByText('Blocked create route not found')
    } else {
      if (outcome === 'lost response') {
        await within(dialog).findByText('Blocked create response lost')
        await waitFor(() => expect(boardReads).toBeGreaterThan(readsBeforeSubmit))
        fireEvent.click(within(dialog).getByRole('button', { name: 'Create task' }))
      }

      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    }

    expect(writes).toHaveLength(outcome === 'lost response' ? 2 : 1)
    expect(writes[0]).toEqual({
      path: '/tasks/blocked?board=ops',
      options: { method: 'POST', body: expect.objectContaining({ idempotency_key: expect.any(String) }) }
    })

    if (outcome === 'lost response') {
      expect(writes[1]).toEqual(writes[0])
    }
  }
)
