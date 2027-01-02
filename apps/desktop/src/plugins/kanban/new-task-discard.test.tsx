/**
 * R-01 — the Kanban "New task" dialog must not silently lose a draft.
 *
 * Dismissing it (backdrop, Escape, X, Cancel) closes at once while the form is
 * clean; with any non-initial field it asks "Discard changes?" first, keeping
 * "Keep editing" as the focused default. Tests follow the behavior spec
 * AC-1..AC-12.
 */
import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { registerPluginLocales } from '@/i18n/plugin-i18n'
import { deferred } from '@/test/deferred'

import { $boardSlug, bindApi } from './api'
import { KanbanBoardPage } from './board'
import { en, KANBAN_LOCALES } from './i18n'

vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const { getGlobalModelOptions } = vi.hoisted(() => ({
  getGlobalModelOptions: vi.fn(async () => ({
    providers: [{ models: ['gemini-3.1-pro'], name: 'Google', slug: 'google' }]
  }))
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getGlobalModelOptions
}))

beforeAll(() => {
  // Radix Select/ScrollArea call these on open; jsdom doesn't implement them.
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const boardFixture = {
  assignees: [],
  columns: [
    {
      name: 'triage',
      tasks: [{ id: 't_1', status: 'triage', title: 'existing card' }]
    }
  ],
  latest_event_id: 1,
  now: 0,
  tenants: []
}

const storage: PluginStorage = {
  get: <T,>(_key: string, fallback: T) => fallback,
  remove: vi.fn(),
  set: vi.fn()
}

interface RestCall {
  body?: unknown
  method: string
  path: string
}

type Rest = <T>(path: string, opts?: PluginRestOptions) => Promise<T>

let createInFlight: ReturnType<typeof deferred<{ task: unknown }>> | null = null
const disposers: Array<() => void> = []

function makeRest(): { calls: RestCall[]; rest: Rest } {
  const calls: RestCall[] = []

  const rest = async <T,>(path: string, opts?: PluginRestOptions): Promise<T> => {
    calls.push({ body: opts?.body, method: opts?.method ?? 'GET', path })

    if (path.startsWith('/board?')) {
      return boardFixture as T
    }

    if (path === '/boards') {
      return {
        boards: [{ default_workspace_kind: 'scratch', name: 'Main', slug: 'main', total: 1 }],
        current: 'main'
      } as T
    }

    if (path.startsWith('/projects')) {
      return { projects: [] } as T
    }

    if (path === '/profiles') {
      return { profiles: [{ description: '', description_auto: false, is_default: false, name: 'qa' }] } as T
    }

    if (path === '/orchestration') {
      return {
        auto_decompose: false,
        default_assignee: '',
        orchestrator_profile: '',
        resolved_default_assignee: 'default',
        resolved_orchestrator_profile: 'default'
      } as T
    }

    if (path.startsWith('/dispatch')) {
      return {} as T
    }

    if (path.startsWith('/tasks') && opts?.method === 'POST') {
      if (createInFlight) {
        return (await createInFlight.promise) as T
      }

      const body = opts.body as Record<string, unknown>

      return { task: { id: 't_new', status: body.triage ? 'triage' : 'ready', title: body.title } } as T
    }

    throw new Error(`unexpected REST ${opts?.method ?? 'GET'} ${path}`)
  }

  return { calls, rest }
}

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  vi.clearAllMocks()
  $boardSlug.set('')
  queryClient.clear()
  createInFlight = null
})

/** Let Radix's deferred listeners (`setTimeout(0)`) attach and state flush. */
const settle = () =>
  act(async () => {
    await new Promise<void>(resolve => setTimeout(resolve, 10))
  })

async function renderPage() {
  const { calls, rest } = makeRest()

  disposers.push(
    registerPluginLocales('kanban', KANBAN_LOCALES),
    bindApi(rest, storage, () => () => undefined)
  )

  render(
    <QueryClientProvider client={queryClient}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

  await screen.findByText('existing card')
  await settle()

  return calls
}

const overlays = () => [...window.document.querySelectorAll<HTMLElement>('[data-slot="dialog-overlay"]')]
const lastOverlay = () => overlays().at(-1)!

type Trigger = 'backdrop' | 'cancel' | 'escape' | 'x'

async function openNewTask() {
  fireEvent.click(screen.getByRole('button', { name: en.newTask }))
  const dialog = await screen.findByRole('dialog', { name: en.newTaskIn('Triage') })

  await settle()

  return dialog
}

async function dismiss(trigger: Trigger) {
  if (trigger === 'backdrop') {
    await settle()
    const overlay = lastOverlay()
    fireEvent.pointerDown(overlay, { button: 0, pointerType: 'mouse' })
    fireEvent.pointerUp(overlay, { button: 0, pointerType: 'mouse' })
    fireEvent.click(overlay, { button: 0 })
    await settle()

    return
  }

  if (trigger === 'escape') {
    fireEvent.keyDown(window.document, { key: 'Escape' })

    return
  }

  if (trigger === 'cancel') {
    fireEvent.click(screen.getByRole('button', { name: en.cancel }))

    return
  }

  fireEvent.click(screen.getByRole('button', { name: /^close$/i }))
}

const titleField = (dialog: HTMLElement) =>
  within(dialog).getByPlaceholderText(en.titlePlaceholderTriage) as HTMLInputElement
const descField = (dialog: HTMLElement) =>
  within(dialog).getByPlaceholderText(en.descPlaceholder) as HTMLTextAreaElement
const priorityField = (dialog: HTMLElement) =>
  within(dialog).getByRole('spinbutton', { name: en.priority }) as HTMLInputElement
const skillsField = (dialog: HTMLElement) =>
  within(dialog).getByRole('textbox', { name: en.skills }) as HTMLInputElement
const workspacePathField = (dialog: HTMLElement) =>
  within(dialog).getByRole('textbox', { name: /workspace path/i }) as HTMLInputElement
const goalSwitch = (dialog: HTMLElement) => within(dialog).getByRole('switch', { name: en.goalMode })
const combo = (dialog: HTMLElement, label: string) => within(dialog).getByRole('combobox', { name: label })

async function pick(trigger: HTMLElement, option: string) {
  fireEvent.click(trigger)
  fireEvent.click(await screen.findByRole('option', { name: option }))
  await settle()
}

async function pickModel(dialog: HTMLElement) {
  const trigger = within(dialog).getByText(en.modelInherit).closest('button')!

  fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
  fireEvent.click(await screen.findByText(/^Gemini 3\.1 Pro$/i))
  await settle()
}

async function fillEverything(dialog: HTMLElement) {
  fireEvent.change(titleField(dialog), { target: { value: 'Fix login flow' } })
  fireEvent.change(descField(dialog), { target: { value: 'Reproduce the redirect loop' } })
  fireEvent.change(priorityField(dialog), { target: { value: '5' } })
  fireEvent.change(skillsField(dialog), { target: { value: 'qa, github' } })
  await pick(combo(dialog, en.workspace), 'worktree')
  fireEvent.change(workspacePathField(dialog), { target: { value: '/tmp/project' } })
  await pick(combo(dialog, en.assignee), 'qa')
  await pick(combo(dialog, en.parent), 'existing card')
  fireEvent.click(goalSwitch(dialog))
  await pickModel(dialog)
}

function expectFilled(dialog: HTMLElement) {
  expect(titleField(dialog).value).toBe('Fix login flow')
  expect(descField(dialog).value).toBe('Reproduce the redirect loop')
  expect(priorityField(dialog).value).toBe('5')
  expect(skillsField(dialog).value).toBe('qa, github')
  expect(combo(dialog, en.workspace).textContent).toContain('worktree')
  expect(workspacePathField(dialog).value).toBe('/tmp/project')
  expect(combo(dialog, en.assignee).textContent).toContain('qa')
  expect(combo(dialog, en.parent).textContent).toContain('existing card')
  expect(goalSwitch(dialog).getAttribute('aria-checked')).toBe('true')
  expect(within(dialog).getByText(/gemini-3\.1-pro/)).toBeTruthy()
}

function expectInitial(dialog: HTMLElement) {
  expect(titleField(dialog).value).toBe('')
  expect(descField(dialog).value).toBe('')
  expect(priorityField(dialog).value).toBe('0')
  expect(skillsField(dialog).value).toBe('')
  expect(goalSwitch(dialog).getAttribute('aria-checked')).toBe('false')
  expect(combo(dialog, en.assignee).textContent).toContain(en.defaultOption('default'))
  expect(combo(dialog, en.parent).textContent).toContain(en.noParent)
  expect(combo(dialog, en.workspace).textContent).toContain('scratch')
  expect(within(dialog).getByText(en.modelInherit)).toBeTruthy()
}

describe.each<Trigger>(['backdrop', 'escape', 'x', 'cancel'])('clean dismissal via %s', trigger => {
  // AC-1
  it('closes immediately with no confirmation and reopens with the initial form', async () => {
    await renderPage()
    await openNewTask()

    await dismiss(trigger)

    expect(screen.queryByRole('alertdialog')).toBeNull()
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(screen.queryByRole('alertdialog')).toBeNull()

    expectInitial(await openNewTask())
  })
})

// AC-1 (whitespace-only counts as empty)
it('treats whitespace-only text as empty', async () => {
  await renderPage()
  const dialog = await openNewTask()

  fireEvent.change(titleField(dialog), { target: { value: '   ' } })
  fireEvent.change(descField(dialog), { target: { value: '\n \t' } })
  fireEvent.change(skillsField(dialog), { target: { value: '  ' } })
  fireEvent.change(priorityField(dialog), { target: { value: '0' } })

  await dismiss('cancel')

  expect(screen.queryByRole('alertdialog')).toBeNull()
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

// AC-4
it('closes without a confirmation once a typed-then-cleared draft is clean again', async () => {
  await renderPage()
  const dialog = await openNewTask()

  fireEvent.change(titleField(dialog), { target: { value: 'Fix login flow' } })
  fireEvent.change(titleField(dialog), { target: { value: '   ' } })

  await dismiss('escape')

  expect(screen.queryByRole('alertdialog')).toBeNull()
  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
})

describe.each<Trigger>(['backdrop', 'escape', 'x', 'cancel'])('dirty dismissal via %s', trigger => {
  // AC-2
  it('keeps the form open and asks, focused on Keep editing', async () => {
    await renderPage()
    const dialog = await openNewTask()

    fireEvent.change(titleField(dialog), { target: { value: 'Fix login flow' } })

    await dismiss(trigger)

    const alert = await screen.findByRole('alertdialog', { name: en.discardTitle })
    const keep = within(alert).getByRole('button', { name: en.keepEditing })

    expect(within(alert).getByText(en.discardBody)).toBeTruthy()
    expect(within(alert).getByRole('button', { name: en.discard })).toBeTruthy()
    await waitFor(() => expect(window.document.activeElement).toBe(keep))

    // The New task dialog is still mounted underneath with the title intact.
    expect(screen.getByRole('dialog', { hidden: true })).toBe(dialog)
    expect(titleField(dialog).value).toBe('Fix login flow')
  })
})

const dirtyFields: Array<[string, (dialog: HTMLElement) => Promise<void> | void]> = [
  ['description', dialog => void fireEvent.change(descField(dialog), { target: { value: 'details' } })],
  ['priority', dialog => void fireEvent.change(priorityField(dialog), { target: { value: '5' } })],
  ['skills', dialog => void fireEvent.change(skillsField(dialog), { target: { value: 'qa' } })],
  ['workspace kind', dialog => pick(combo(dialog, en.workspace), 'worktree')],
  [
    'workspace path',
    async dialog => {
      await pick(combo(dialog, en.workspace), 'worktree')
      fireEvent.change(workspacePathField(dialog), { target: { value: '/tmp/project' } })
    }
  ],
  ['assignee', dialog => pick(combo(dialog, en.assignee), 'qa')],
  ['parent', dialog => pick(combo(dialog, en.parent), 'existing card')],
  ['goal mode', dialog => void fireEvent.click(goalSwitch(dialog))],
  ['model override', dialog => pickModel(dialog)]
]

describe('any single non-initial field is dirty', () => {
  // AC-3
  it.each(dirtyFields)('%s alone blocks dismissal and asks to confirm', async (_field, apply) => {
    await renderPage()
    const dialog = await openNewTask()

    await apply(dialog)
    await dismiss('cancel')

    expect(await screen.findByRole('alertdialog')).toBeTruthy()
  })
})

// AC-5
it('Keep editing preserves every value and returns focus to the control that had it', async () => {
  await renderPage()
  const dialog = await openNewTask()

  await fillEverything(dialog)
  const title = titleField(dialog)
  title.focus()
  fireEvent.keyDown(title, { key: 'Escape' })

  const alert = await screen.findByRole('alertdialog')
  fireEvent.click(within(alert).getByRole('button', { name: en.keepEditing }))

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
  expectFilled(dialog)
  await waitFor(() => expect(window.document.activeElement).toBe(title))

  // Whichever control opened the confirmation gets focus back.
  const cancel = within(dialog).getByRole('button', { name: en.cancel })
  cancel.focus()
  fireEvent.keyDown(cancel, { key: 'Escape' })

  const second = await screen.findByRole('alertdialog')
  expect(window.document.activeElement).toBe(within(second).getByRole('button', { name: en.keepEditing }))

  fireEvent.click(within(second).getByRole('button', { name: en.keepEditing }))

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  await waitFor(() => expect(window.document.activeElement).toBe(cancel))
  expectFilled(dialog)
})

it('clicking the confirmation backdrop keeps editing instead of discarding', async () => {
  await renderPage()
  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'Fix login flow' } })
  title.focus()
  fireEvent.keyDown(title, { key: 'Escape' })
  await screen.findByRole('alertdialog')

  await dismiss('backdrop')

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
  expect(title.value).toBe('Fix login flow')
  await waitFor(() => expect(window.document.activeElement).toBe(title))
})

/**
 * QA F-2: in a real browser the mousedown on the dialog's overlay blurs the
 * focused control *before* Radix's deferred `pointerDownOutside` calls
 * `requestDismiss`, so `document.activeElement` is already `<body>` when the
 * opener is captured. jsdom's `fireEvent.pointerDown` does not blur, so blur
 * explicitly to reproduce the real sequence.
 */
async function openConfirmViaBackdropAfterBlur() {
  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'abc' } })
  title.focus()
  expect(window.document.activeElement).toBe(title)

  title.blur()
  expect(window.document.activeElement).toBe(window.document.body)

  await dismiss('backdrop')

  const alert = await screen.findByRole('alertdialog', { name: en.discardTitle })
  const keep = within(alert).getByRole('button', { name: en.keepEditing })

  await waitFor(() => expect(window.document.activeElement).toBe(keep))

  return { alert, dialog, title }
}

describe('backdrop-triggered confirmation falls back to Title when the input already blurred (F-2)', () => {
  it('Keep editing restores focus to the Title input instead of <body>', async () => {
    await renderPage()
    const { alert, dialog, title } = await openConfirmViaBackdropAfterBlur()

    fireEvent.click(within(alert).getByRole('button', { name: en.keepEditing }))

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
    expect(title.value).toBe('abc')
    await waitFor(() => expect(window.document.activeElement).toBe(title))
  })

  it('Escape inside the confirmation restores focus to the Title input instead of <body>', async () => {
    await renderPage()
    const { dialog, title } = await openConfirmViaBackdropAfterBlur()

    fireEvent.keyDown(window.document, { key: 'Escape' })

    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
    expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
    expect(title.value).toBe('abc')
    await waitFor(() => expect(window.document.activeElement).toBe(title))
  })
})

// AC-6, AC-12
it('Escape inside the confirmation closes only it and reopens on the next Escape', async () => {
  await renderPage()
  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'Fix login flow' } })
  title.focus()
  fireEvent.keyDown(title, { key: 'Escape' })
  await screen.findByRole('alertdialog')

  fireEvent.keyDown(window.document, { key: 'Escape' })

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  await waitFor(() => expect(window.document.activeElement).toBe(title))
  // No double-close and no leftover overlay.
  expect(screen.getAllByRole('dialog', { hidden: true })).toHaveLength(1)
  expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
  expect(title.value).toBe('Fix login flow')
  await waitFor(() => expect(overlays()).toHaveLength(1))

  // Still dirty: the next Escape asks again.
  await settle()
  fireEvent.keyDown(title, { key: 'Escape' })
  expect(await screen.findByRole('alertdialog')).toBeTruthy()
})

// AC-7, AC-12
it('Discard closes both dialogs at once and clears every field, including hidden ones', async () => {
  await renderPage()
  const dialog = await openNewTask()

  await fillEverything(dialog)
  await dismiss('cancel')

  const alert = await screen.findByRole('alertdialog')
  fireEvent.click(within(alert).getByRole('button', { name: en.discard }))

  // Immediate: no "Done" beat and no delay.
  expect(screen.queryByRole('alertdialog')).toBeNull()
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(screen.queryByText('Done')).toBeNull()
  await waitFor(() => expect(overlays()).toHaveLength(0))

  const reopened = await openNewTask()
  expectInitial(reopened)

  // Hidden draft state is cleared too: switching to worktree shows no path, the model is inherited.
  await pick(combo(reopened, en.workspace), 'worktree')
  expect(workspacePathField(reopened).value).toBe('')
  expect(within(reopened).getByText(en.modelInherit)).toBeTruthy()
})

// AC-8
it('Enter or Space on the fresh confirmation keeps editing and never discards', async () => {
  await renderPage()
  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'Fix login flow' } })
  title.focus()
  fireEvent.keyDown(title, { key: 'Escape' })

  const alert = await screen.findByRole('alertdialog')
  const keep = within(alert).getByRole('button', { name: en.keepEditing })

  await waitFor(() => expect(window.document.activeElement).toBe(keep))

  // Nothing tabbed: the focused default is Keep editing, and no key handler maps a bare
  // Enter/Space to Discard. (jsdom does not synthesize a button's click from a key event.)
  fireEvent.keyDown(keep, { key: 'Enter' })
  fireEvent.keyDown(keep, { key: ' ' })
  expect(screen.getByRole('alertdialog')).toBe(alert)
  expect(screen.getByRole('dialog', { hidden: true })).toBe(dialog)
  expect(title.value).toBe('Fix login flow')

  // What the browser does with Enter/Space on a button: activate the focused button.
  fireEvent.click(window.document.activeElement as HTMLElement)

  await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull())
  expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
  expect(title.value).toBe('Fix login flow')
})

// AC-9
it('the confirmation is an alertdialog that traps focus and hides the form behind', async () => {
  await renderPage()
  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'Fix login flow' } })
  title.focus()
  fireEvent.keyDown(title, { key: 'Escape' })

  const alert = await screen.findByRole('alertdialog', { name: en.discardTitle })
  const keep = within(alert).getByRole('button', { name: en.keepEditing })
  const discard = within(alert).getByRole('button', { name: en.discard })

  expect(alert.getAttribute('aria-modal')).toBe('true')

  const labelledBy = alert.getAttribute('aria-labelledby')
  const describedBy = alert.getAttribute('aria-describedby')

  expect(labelledBy).toBeTruthy()
  expect(describedBy).toBeTruthy()
  expect(window.document.getElementById(labelledBy!)?.textContent).toBe(en.discardTitle)
  expect(window.document.getElementById(describedBy!)?.textContent).toBe(en.discardBody)

  // Exactly two actions, in order, and no corner X.
  expect(
    within(alert)
      .getAllByRole('button')
      .map(button => button.textContent)
  ).toEqual([en.keepEditing, en.discard])

  await waitFor(() => expect(window.document.activeElement).toBe(keep))

  // Tab / Shift+Tab cycle between the two actions and nothing else.
  discard.focus()
  fireEvent.keyDown(discard, { key: 'Tab' })
  expect(window.document.activeElement).toBe(keep)
  fireEvent.keyDown(keep, { key: 'Tab', shiftKey: true })
  expect(window.document.activeElement).toBe(discard)

  // The form behind is hidden from assistive technology and cannot hold focus.
  expect(title.closest('[aria-hidden="true"]')).not.toBeNull()
  title.focus()
  await waitFor(() => expect(alert.contains(window.document.activeElement)).toBe(true))
})

// AC-10
it('Create task is not intercepted: it closes without a confirmation and clears the draft', async () => {
  const calls = await renderPage()
  const dialog = await openNewTask()

  fireEvent.change(titleField(dialog), { target: { value: 'Fix login flow' } })
  fireEvent.click(within(dialog).getByRole('button', { name: en.createTask }))

  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  expect(screen.queryByRole('alertdialog')).toBeNull()

  const post = calls.find(call => call.method === 'POST' && call.path.startsWith('/tasks'))

  expect(post?.body).toMatchObject({ title: 'Fix login flow', triage: true })

  const reopened = await openNewTask()

  expectInitial(reopened)
})

// AC-11
it('ignores dismissal while a create is in flight and keeps values and error on failure', async () => {
  await renderPage()

  createInFlight = deferred<{ task: unknown }>()

  const dialog = await openNewTask()
  const title = titleField(dialog)

  fireEvent.change(title, { target: { value: 'Fix login flow' } })
  fireEvent.click(within(dialog).getByRole('button', { name: en.createTask }))
  await waitFor(() => expect(within(dialog).getByRole('button', { name: en.creating })).toBeTruthy())

  // Dismissal during the request does nothing at all.
  fireEvent.keyDown(window.document, { key: 'Escape' })
  fireEvent.click(within(dialog).getByRole('button', { name: en.cancel }))
  await settle()

  const overlay = lastOverlay()

  fireEvent.pointerDown(overlay, { button: 0, pointerType: 'mouse' })
  fireEvent.pointerUp(overlay, { button: 0, pointerType: 'mouse' })
  fireEvent.click(overlay, { button: 0 })
  await settle()

  expect(screen.queryByRole('alertdialog')).toBeNull()
  expect(screen.getByRole('dialog', { name: en.newTaskIn('Triage') })).toBe(dialog)
  expect(title.value).toBe('Fix login flow')

  createInFlight.reject(new Error('create refused'))

  const message = await screen.findByText('create refused')

  expect(dialog.contains(message)).toBe(true)
  expect(title.value).toBe('Fix login flow')

  // No longer busy: a dismissal asks for confirmation again.
  createInFlight = null
  await settle()
  fireEvent.keyDown(window.document, { key: 'Escape' })
  expect(await screen.findByRole('alertdialog')).toBeTruthy()
})
