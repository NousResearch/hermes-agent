import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// The real namespaced plugin storage and connection store, so persistence and
// per-connection scoping run their production path.
import { createPluginContext } from '@/contrib/plugin'
// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { setConnection } from '@/store/session'

import type * as KanbanApi from './api'
import { $boardSlug, bindApi, fetchProjects } from './api'
import { BoardSwitcher } from './board-switcher'
import { KANBAN_LOCALES } from './i18n'

vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchProjects: vi.fn(async () => ({ projects: [] })),
  fetchBoards: vi.fn(async () => ({
    boards: [
      { name: 'Shipping', project_id: null, slug: 'shipping', total: 3 },
      { name: 'Research', project_id: null, slug: 'research', total: 1 }
    ],
    current: 'shipping'
  }))
}))

const originalScrollIntoView = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollIntoView')

let disposeLocales: () => void = () => undefined
let disposeApi: () => void = () => undefined

beforeEach(() => {
  Element.prototype.scrollIntoView = vi.fn()
  vi.mocked(fetchProjects).mockReset().mockResolvedValue({ projects: [] })
  localStorage.clear()
  setConnection(null)
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  if (originalScrollIntoView) {
    Object.defineProperty(Element.prototype, 'scrollIntoView', originalScrollIntoView)
  } else {
    Reflect.deleteProperty(Element.prototype, 'scrollIntoView')
  }
  disposeApi()
  disposeApi = () => undefined
  disposeLocales()
  setConnection(null)
  $boardSlug.set('')
})

const mount = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <BoardSwitcher />
    </QueryClientProvider>
  )

function bindPersistence() {
  const ctx = createPluginContext('kanban')

  disposeApi = bindApi(
    async () => ({ current: 'shipping', latest_event_id: 0 }) as never,
    ctx.storage,
    () => () => {}
  )

  return ctx.storage
}

async function chooseFromMenu(name: RegExp | string) {
  fireEvent.pointerDown(await screen.findByRole('button', { name: /^Board:/ }), { button: 0, ctrlKey: false })
  fireEvent.click(await screen.findByRole('menuitem', { name }))
}

const tabNames = () =>
  within(screen.getByRole('group', { name: 'Pinned boards' }))
    .getAllByRole('button')
    .map(button => button.textContent)

const tab = (name: string) => within(screen.getByRole('group', { name: 'Pinned boards' })).getByRole('button', { name })

describe('board switcher', () => {
  // The rename and settings dialogs stay mounted while closed, so they render
  // with a null board on every pass. Reading the slug inside their mutation
  // callback used to crash the whole contribution, because the React Compiler
  // lifts a callback's property reads into its render-time dependency check.
  it('renders while its dialogs are closed', async () => {
    mount()

    expect(await screen.findByText('Shipping')).toBeTruthy()
  })

  it('distinguishes a failed project lookup from an empty list and retries in the same dialog', async () => {
    vi.mocked(fetchProjects)
      .mockRejectedValueOnce(new Error('request failed'))
      .mockResolvedValueOnce({
        projects: [{ id: 'release-id', name: 'Release project', primary_path: '', slug: 'release' }]
      })
    mount()

    await chooseFromMenu('New board…')
    const dialog = within(await screen.findByRole('dialog', { name: 'New board' }))
    expect((await dialog.findByRole('alert')).textContent).toBe('Could not load projects.')
    expect(dialog.queryByText('No Hermes projects found.')).toBeNull()

    fireEvent.click(dialog.getByRole('button', { name: 'Retry' }))
    fireEvent.keyDown(dialog.getByRole('combobox'), { key: 'ArrowDown' })
    expect(await screen.findByRole('option', { name: 'Release project' })).toBeTruthy()
    expect(dialog.queryByRole('alert')).toBeNull()
  })

  it('leaves scratch sandboxes available when the project lookup succeeds with no projects', async () => {
    mount()

    await chooseFromMenu('New board…')
    const dialog = within(await screen.findByRole('dialog', { name: 'New board' }))
    expect(await dialog.findByText('No Hermes projects found.')).toBeTruthy()
    expect(dialog.queryByRole('alert')).toBeNull()
    expect(dialog.getByRole('combobox').textContent).toContain('No project (scratch sandboxes)')
  })

  it('pins boards as tabs that switch, reorder without switching, and survive a reload', async () => {
    const storage = bindPersistence()
    const view = mount()

    await chooseFromMenu('Pin board')
    await chooseFromMenu(/^Research/)
    await chooseFromMenu('Pin board')
    expect(tabNames()).toEqual(['Shipping', 'Research'])
    expect($boardSlug.get()).toBe('research')
    expect(tab('Research').getAttribute('aria-pressed')).toBe('true')

    fireEvent.keyDown(tab('Research'), { altKey: true, key: 'ArrowLeft' })
    expect(tabNames()).toEqual(['Research', 'Shipping'])

    const dataTransfer = { dropEffect: '', effectAllowed: '' }
    fireEvent.dragStart(tab('Research'), { dataTransfer })
    fireEvent.dragOver(tab('Shipping'), { dataTransfer })
    fireEvent.drop(tab('Shipping'), { dataTransfer })
    expect(tabNames()).toEqual(['Shipping', 'Research'])
    expect($boardSlug.get()).toBe('research')
    expect(storage.get('pinnedBoards', [])).toEqual(['shipping', 'research'])

    // The server's current board is selected as '' — the same as the dropdown.
    fireEvent.click(tab('Shipping'))
    expect($boardSlug.get()).toBe('')
    await chooseFromMenu('Unpin board')
    expect(tabNames()).toEqual(['Research'])

    view.unmount()
    disposeApi()
    bindPersistence()
    mount()
    expect((await screen.findByRole('group', { name: 'Pinned boards' })).textContent).toBe('Research')
  })

  it('keeps pins per connection and drops a drag that crossed a connection switch', async () => {
    const storage = bindPersistence()
    const remote = () => act(() => setConnection({ connectionId: 'remote-test', mode: 'remote' } as never))
    const local = () => act(() => setConnection({ mode: 'local' } as never))

    const pinBoth = async () => {
      await chooseFromMenu('Pin board')
      await chooseFromMenu(/^Research/)
      await chooseFromMenu('Pin board')
    }

    mount()
    await pinBoth()
    remote()
    expect(screen.queryByRole('group', { name: 'Pinned boards' })).toBeNull()
    await pinBoth()
    expect(storage.get('pinnedBoards.remote-test', [])).toEqual(['shipping', 'research'])

    // Both board lists are cached now, so the tabs stay mounted across the
    // switch and the drag's start survives it.
    local()
    expect(tabNames()).toEqual(['Shipping', 'Research'])
    const dataTransfer = { dropEffect: '', effectAllowed: '' }
    fireEvent.dragStart(tab('Research'), { dataTransfer })
    remote()
    fireEvent.dragOver(tab('Shipping'), { dataTransfer })
    fireEvent.drop(tab('Shipping'), { dataTransfer })
    expect(tabNames()).toEqual(['Shipping', 'Research'])
    expect(storage.get('pinnedBoards.remote-test', [])).toEqual(['shipping', 'research'])
    expect(storage.get('pinnedBoards', [])).toEqual(['shipping', 'research'])
  })
})
