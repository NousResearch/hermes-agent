import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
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
