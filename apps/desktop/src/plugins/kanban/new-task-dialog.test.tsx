import type { PluginRestOptions } from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'
// Test harness reads the host's toast stack.
import { $notifications, clearNotifications } from '@/store/notifications'

import { bindApi } from './api'
import { NewTaskDialog } from './board'
import { en, KANBAN_LOCALES } from './i18n'

vi.mock('@/hermes', () => ({ setApiRequestProfile: vi.fn() }))

// The created task the create-and-run flows then act on.
const CREATED = { id: 't_new', title: 'Rough idea', status: 'triage' }

let specifyResult: object
let decomposeResult: object
let createFails: boolean
let client: QueryClient
let disposeApi: () => void
let disposeLocales: () => void

const rest = vi.fn(async (path: string, options?: PluginRestOptions): Promise<unknown> => {
  if (path === '/profiles') {
    return { profiles: [] }
  }

  if (path === '/boards') {
    return { boards: [], current: '' }
  }

  // bindApi's snapshot fetch when opening the (mocked) events socket.
  if (path === '/board') {
    return {}
  }

  if (path === '/orchestration') {
    return { resolved_default_assignee: 'default' }
  }

  // Every board write nudges the dispatcher (debounced); keep the nudge quiet.
  if (path === '/dispatch' && options?.method === 'POST') {
    return { spawned: [] }
  }

  if (path === '/tasks' && options?.method === 'POST') {
    if (createFails) {
      throw new Error('board refused the task')
    }

    return { task: CREATED }
  }

  if (path === '/tasks/t_new/specify' && options?.method === 'POST') {
    return specifyResult
  }

  if (path === '/tasks/t_new/decompose' && options?.method === 'POST') {
    return decomposeResult
  }

  throw new Error(`Unexpected REST request: ${path}`)
})

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  disposeApi = bindApi(
    async <T,>(path: string, options?: PluginRestOptions) => (await rest(path, options)) as T,
    { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
    () => vi.fn()
  )
  specifyResult = { ok: true, task_id: 't_new', new_title: 'Concrete spec' }
  decomposeResult = { ok: true, task_id: 't_new', fanout: true, child_ids: ['t_c1', 't_c2'] }
  createFails = false
})

afterEach(() => {
  clearNotifications()
  cleanup()
  client.clear()
  disposeApi()
  disposeLocales()
  vi.clearAllMocks()
})

function openDialog(target: null | string, onClose = vi.fn()) {
  render(
    <QueryClientProvider client={client}>
      <NewTaskDialog onClose={onClose} parents={[]} target={target} />
    </QueryClientProvider>
  )

  return onClose
}

function typeTitle() {
  fireEvent.change(screen.getByPlaceholderText(en.titlePlaceholderTriage), { target: { value: 'Rough idea' } })
}

describe('new-task dialog triage actions', () => {
  it('offers Create & specify / Create & decompose in the Triage lane', async () => {
    openDialog('triage')

    expect(await screen.findByRole('button', { name: en.createAndSpecify })).toBeTruthy()
    expect(screen.getByRole('button', { name: en.createAndDecompose })).toBeTruthy()
    // The plain create stays available next to them.
    expect(screen.getByRole('button', { name: en.createTask })).toBeTruthy()
  })

  it('hides both actions when creating into another lane', async () => {
    render(
      <QueryClientProvider client={client}>
        <NewTaskDialog onClose={vi.fn()} parents={[]} target="ready" />
      </QueryClientProvider>
    )

    // The ready lane's own placeholder proves the dialog mounted.
    expect(await screen.findByPlaceholderText(en.titlePlaceholder)).toBeTruthy()
    expect(screen.queryByRole('button', { name: en.createAndSpecify })).toBeNull()
    expect(screen.queryByRole('button', { name: en.createAndDecompose })).toBeNull()
  })

  it('keeps both actions disabled until a title is typed', async () => {
    openDialog('triage')

    const specify = await screen.findByRole('button', { name: en.createAndSpecify })
    expect((specify as HTMLButtonElement).disabled).toBe(true)

    typeTitle()
    expect((specify as HTMLButtonElement).disabled).toBe(false)
  })

  it('creates the task in Triage, then runs the specifier on it', async () => {
    const onClose = openDialog('triage')
    typeTitle()

    fireEvent.click(await screen.findByRole('button', { name: en.createAndSpecify }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks',
        expect.objectContaining({ method: 'POST', body: expect.objectContaining({ title: 'Rough idea', triage: true }) })
      )
    )
    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith('/tasks/t_new/specify', expect.objectContaining({ method: 'POST' }))
    )
    await waitFor(() =>
      expect($notifications.get()[0]).toMatchObject({ kind: 'success', message: en.specified('Concrete spec') })
    )
    expect(onClose).toHaveBeenCalledOnce()
  })

  it('creates the task, then runs the decomposer and lists the children', async () => {
    const onClose = openDialog('triage')
    typeTitle()

    fireEvent.click(await screen.findByRole('button', { name: en.createAndDecompose }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks',
        expect.objectContaining({ method: 'POST', body: expect.objectContaining({ triage: true }) })
      )
    )
    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith('/tasks/t_new/decompose', expect.objectContaining({ method: 'POST' }))
    )
    await waitFor(() =>
      expect($notifications.get()[0]).toMatchObject({ kind: 'success', message: en.decomposed(2, 't_c1, t_c2') })
    )
    expect(onClose).toHaveBeenCalledOnce()
  })

  it('keeps the dialog open when creation itself fails', async () => {
    createFails = true
    const onClose = openDialog('triage')
    typeTitle()

    fireEvent.click(await screen.findByRole('button', { name: en.createAndSpecify }))

    expect(await screen.findByText('board refused the task')).toBeTruthy()
    expect(onClose).not.toHaveBeenCalled()
    expect(rest).not.toHaveBeenCalledWith('/tasks/t_new/specify', expect.anything())
    // The form is usable again.
    expect((screen.getByRole('button', { name: en.createAndSpecify }) as HTMLButtonElement).disabled).toBe(false)
  })

  it('closes and reports when the action fails after the task exists', async () => {
    // The card was created; the specifier refused. The task stays in Triage
    // (the drawer can retry), so the dialog must not hold the user hostage.
    specifyResult = { ok: false, task_id: 't_new', reason: 'no auxiliary model configured' }
    const onClose = openDialog('triage')
    typeTitle()

    fireEvent.click(await screen.findByRole('button', { name: en.createAndSpecify }))

    await waitFor(() =>
      expect($notifications.get()[0]).toMatchObject({
        kind: 'warning',
        message: en.actionFailed(en.specify, 'no auxiliary model configured')
      })
    )
    expect(onClose).toHaveBeenCalledOnce()
  })
})