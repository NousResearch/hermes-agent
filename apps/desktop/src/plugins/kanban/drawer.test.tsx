import type { PluginRestOptions } from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness drives the host's request scope, as a connection switch does.
import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { pluginRest } from '@/api/plugins'
// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'
// Test harness reads the host's toast stack.
import { $notifications, clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
// Test harness brings chats to the front, as the chat list does.
import { $selectedStoredSessionId, $sessions, setConnection } from '@/store/session'

import { bindApi, fetchTask, taskKey } from './api'
import { TaskDrawer } from './drawer'
import { en, KANBAN_LOCALES } from './i18n'
import type { KanbanTaskDetail } from './types'

vi.mock('@/hermes', () => ({ setApiRequestProfile: vi.fn() }))

const legacyDetail: Omit<KanbanTaskDetail, 'attachments'> = {
  task: { id: 't_example', title: 'Example task', body: 'Keep this description readable.', status: 'todo' },
  comments: [{ id: 1, author: 'test', body: 'Keep this comment readable.', created_at: 0 }],
  events: [],
  links: { parents: [], children: [] },
  runs: []
}

let detail: object
let client: QueryClient
let disposeApi: () => void
let disposeLocales: () => void
// Optional per-test PATCH override: reject with this error, or hold the
// response until the promise settles (to observe the in-flight form).
let patchError: Error | null
let patchHold: null | Promise<void>

const rest = vi.fn(async (path: string, options?: PluginRestOptions): Promise<unknown> => {
  if (path === '/tasks/t_example/attachments' && options?.method === 'POST') {
    detail = { ...legacyDetail, attachments: [{ id: 1, filename: options.upload?.filename }] }

    return { ok: true }
  }

  if (path.startsWith('/tasks/t_example/comments') && options?.method === 'POST') {
    return { ok: true }
  }

  if (path === '/tasks/t_example' && options?.method === 'PATCH' && patchError) {
    throw patchError
  }

  if (path === '/tasks/t_example' && options?.method === 'PATCH' && patchHold) {
    await patchHold
  }

  if (path === '/tasks/t_example') {
    return detail
  }

  if (path.startsWith('/tasks/t_example/log?')) {
    return { exists: false, content: '', size_bytes: 0, truncated: false }
  }

  if (path === '/profiles') {
    return { profiles: [] }
  }

  if (path === '/orchestration') {
    return { default_assignee: '' }
  }

  throw new Error(`Unexpected REST request: ${path}`)
})

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
  patchError = null
  patchHold = null
  disposeApi = bindApi(
    async <T,>(path: string, options?: PluginRestOptions) => (await rest(path, options)) as T,
    { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
    () => vi.fn()
  )
})

/** The window goes to another agent: its own agent and the request scope move together. */
function switchAgent(profile: null | string) {
  $activeGatewayProfile.set(profile ?? 'default')
  setApiRequestProfile(profile)
}

afterEach(() => {
  setApiRequestConnection(null)
  switchAgent(null)
  clearNotifications()
  vi.unstubAllGlobals()
  cleanup()
  client.clear()
  disposeApi()
  disposeLocales()
  vi.clearAllMocks()
})

function openDrawer() {
  return render(
    <QueryClientProvider client={client}>
      <TaskDrawer columns={['todo', 'ready', 'done']} id="t_example" onClose={vi.fn()} onOpen={vi.fn()} />
    </QueryClientProvider>
  )
}

describe('task attachment compatibility', () => {
  it('downloads the persisted attachment through its original remote owner', async () => {
    const save = vi.fn().mockResolvedValue({ saved: true })
    vi.stubGlobal('hermesDesktop', { saveGatewayFile: save })
    setApiRequestConnection('remote-owner')
    switchAgent('research')
    detail = {
      ...legacyDetail,
      attachments: [{ id: 42, filename: 'report.md', stored_path: '/persisted/attachments/report.md' }]
    }
    openDrawer()
    const download = await screen.findByRole('button', { name: 'Download report.md' })
    setApiRequestConnection('other-host')
    switchAgent('other-profile')
    fireEvent.click(download)
    await waitFor(() =>
      expect(save).toHaveBeenCalledWith({
        connectionId: 'remote-owner',
        profile: 'research',
        path: '/persisted/attachments/report.md',
        suggestedName: 'report.md'
      })
    )
    await waitFor(() => expect($notifications.get()[0]).toMatchObject({ kind: 'info', message: 'Saved' }))
  })

  it('keeps a local-backend attachment on this computer after switching to a remote', async () => {
    const save = vi.fn().mockResolvedValue({ saved: true })
    vi.stubGlobal('hermesDesktop', { saveGatewayFile: save })
    setApiRequestConnection('local')
    detail = {
      ...legacyDetail,
      attachments: [{ id: 7, filename: 'notes.txt', stored_path: '/home/me/.hermes/kanban/notes.txt' }]
    }
    openDrawer()
    const download = await screen.findByRole('button', { name: 'Download notes.txt' })
    setApiRequestConnection('remote-host')
    fireEvent.click(download)
    await waitFor(() =>
      expect(save).toHaveBeenCalledWith({
        connectionId: 'local',
        path: '/home/me/.hermes/kanban/notes.txt',
        profile: 'default',
        suggestedName: 'notes.txt'
      })
    )
  })

  // `ctx.rest` reads the task from the machine and agent of the chat in front, not from the window's.
  describe('with a chat of another machine in front', () => {
    const asked: string[] = []
    const save = vi.fn().mockResolvedValue({ saved: true })
    const file = { path: '/studio/report.md', suggestedName: 'report.md' }

    beforeEach(() => {
      asked.length = 0
      setConnection({ connectionId: 'local', mode: 'local' } as never)
      setApiRequestConnection('local')
      $sessions.set([
        { connection_id: 'studio', id: 'studio-work', profile: 'work' },
        { connection_id: 'studio', id: 'studio-default', profile: 'default' },
        { connection_id: 'local', id: 'here', profile: 'default' }
      ] as never)
      $selectedStoredSessionId.set('studio-work')
      detail = { ...legacyDetail, attachments: [{ id: 1, filename: 'report.md', stored_path: file.path }] }
      vi.stubGlobal('hermesDesktop', {
        api: (request: { connectionId?: string; path: string; profile?: string }) => {
          const path = request.path.replace('/api/plugins/kanban', '')

          if (path === '/tasks/t_example') {
            asked.push(`${request.connectionId}/${request.profile}`)
          }

          return rest(path)
        },
        saveGatewayFile: save
      })
      disposeApi()
      disposeApi = bindApi(
        (path, options) => pluginRest('kanban', path, options),
        { get: (_key, fallback) => fallback, set: vi.fn(), remove: vi.fn() },
        () => vi.fn()
      )
    })

    afterEach(() => {
      $selectedStoredSessionId.set(null)
      $sessions.set([])
      setConnection(null)
    })

    it.each(['studio-work', 'studio-default'])('downloads from where the task was read, %s in front', async front => {
      openDrawer()
      const download = await screen.findByRole('button', { name: 'Download report.md' })
      expect(new Set(asked)).toEqual(new Set(['studio/work']))
      act(() => $selectedStoredSessionId.set(front))
      fireEvent.click(download)
      await waitFor(() => expect(save).toHaveBeenCalledWith({ connectionId: 'studio', profile: 'work', ...file }))
    })

    it('keeps the machine of the read when the chat changes while it runs and before Download', async () => {
      const reading = fetchTask('t_example')
      $selectedStoredSessionId.set('here')
      await (await reading).downloadAttachment(file.path, file.suggestedName)
      expect(asked).toEqual(['studio/work'])
      expect(save).toHaveBeenCalledWith({ connectionId: 'studio', profile: 'work', ...file })
    })
  })

  it('disables downloads with no persisted path instead of guessing a workspace path', async () => {
    detail = { ...legacyDetail, attachments: [{ id: 1, filename: 'gone.md' }] }
    openDrawer()
    const button = await screen.findByRole('button', { name: 'Download gone.md' })
    expect((button as HTMLButtonElement).disabled).toBe(true)
  })

  it('reports a failed download and allows retry', async () => {
    const save = vi.fn().mockRejectedValue(new Error('File not found'))
    vi.stubGlobal('hermesDesktop', { saveGatewayFile: save })
    detail = { ...legacyDetail, attachments: [{ id: 1, filename: 'gone.md', stored_path: '/persisted/gone.md' }] }
    openDrawer()
    const button = await screen.findByRole('button', { name: 'Download gone.md' })
    fireEvent.click(button)
    await waitFor(() =>
      expect($notifications.get()[0]).toMatchObject({
        kind: 'error',
        message: 'File not found',
        title: 'Download failed'
      })
    )
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
    save.mockResolvedValueOnce({ saved: true })
    fireEvent.click(button)
    await waitFor(() => expect(save).toHaveBeenCalledTimes(2))
  })

  it('disables a pending download and treats save-dialog cancellation quietly', async () => {
    let finish!: (value: { saved: boolean; canceled: boolean }) => void

    const save = vi.fn(
      () =>
        new Promise(resolve => {
          finish = resolve
        })
    )

    vi.stubGlobal('hermesDesktop', { saveGatewayFile: save })
    detail = { ...legacyDetail, attachments: [{ id: 1, filename: 'report.md', stored_path: '/persisted/report.md' }] }
    openDrawer()
    const button = await screen.findByRole('button', { name: 'Download report.md' })
    fireEvent.click(button)
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(true))
    fireEvent.click(button)
    expect(save).toHaveBeenCalledOnce()
    await act(async () => finish({ saved: false, canceled: true }))
    await waitFor(() => expect((button as HTMLButtonElement).disabled).toBe(false))
    expect($notifications.get()).toEqual([])
  })

  it.each([{}, { attachments: null }])(
    'keeps older task details usable without attachment controls (%j)',
    async extra => {
      detail = { ...legacyDetail, ...extra }
      openDrawer()

      expect(await screen.findByRole('heading', { name: legacyDetail.task.title })).toBeTruthy()
      expect(screen.getByText(legacyDetail.task.body!)).toBeTruthy()
      expect(screen.getByText(legacyDetail.comments[0].body)).toBeTruthy()
      expect(screen.queryByRole('button', { name: en.uploadAttachment })).toBeNull()
      expect(screen.queryByText(en.noAttachments)).toBeNull()

      // A later backend response restores the capability without remounting.
      detail = { ...legacyDetail, attachments: [] }
      await act(() => client.invalidateQueries({ queryKey: taskKey('local', '', legacyDetail.task.id) }))
      expect(await screen.findByRole('button', { name: en.uploadAttachment })).toBeTruthy()
      expect(screen.getByText(en.noAttachments)).toBeTruthy()
    }
  )

  it('keeps upload and attachment rendering working for a supported empty list', async () => {
    detail = { ...legacyDetail, attachments: [] }
    openDrawer()
    const upload = await screen.findByRole('button', { name: en.uploadAttachment })
    expect(screen.getByText(en.noAttachments)).toBeTruthy()

    // The modal portals out of the render container; query inside the dialog.
    const input = screen.getByRole('dialog').querySelector<HTMLInputElement>('input[type="file"]')!
    const click = vi.spyOn(input, 'click')
    fireEvent.click(upload)
    expect(click).toHaveBeenCalledOnce()

    const file = new File(['example'], 'example.txt', { type: 'text/plain' })
    const bytes = new ArrayBuffer(7)
    // jsdom's File lacks arrayBuffer; the upload still uses the real REST adapter.
    Object.defineProperty(file, 'arrayBuffer', { value: async () => bytes })
    fireEvent.change(input, { target: { files: [file] } })

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith('/tasks/t_example/attachments', {
        method: 'POST',
        upload: { filename: file.name, contentType: file.type, bytes }
      })
    )
    expect(await screen.findByText(file.name)).toBeTruthy()
    expect(screen.queryByText(en.noAttachments)).toBeNull()
  })
})

describe('task modal dialog', () => {
  it('is a modal dialog named by the task title that Esc dismisses', async () => {
    detail = { ...legacyDetail, attachments: [] }
    const onClose = vi.fn()
    render(
      <QueryClientProvider client={client}>
        <TaskDrawer columns={['todo', 'ready', 'done']} id="t_example" onClose={onClose} onOpen={vi.fn()} />
      </QueryClientProvider>
    )

    const dialog = await screen.findByRole('dialog', { name: legacyDetail.task.title })
    fireEvent.keyDown(dialog, { key: 'Escape' })
    expect(onClose).toHaveBeenCalledOnce()
  })

  it('posts a comment from the named icon action in the field', async () => {
    detail = { ...legacyDetail, attachments: [] }
    openDrawer()

    const send = await screen.findByRole('button', { name: en.comment })
    expect((send as HTMLButtonElement).disabled).toBe(true)

    fireEvent.change(screen.getByPlaceholderText(en.addComment), { target: { value: 'looks good' } })
    fireEvent.click(send)

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        expect.stringMatching(/^\/tasks\/t_example\/comments/),
        expect.objectContaining({ method: 'POST', body: expect.objectContaining({ body: 'looks good' }) })
      )
    )
  })

  it('shows the workspace path as its own value, not prefixed with the raw kind', async () => {
    const path = '/Users/example/.hermes/kanban/workspaces/a_very_long_directory_name_that_must_wrap'
    detail = {
      ...legacyDetail,
      attachments: [],
      task: { ...legacyDetail.task, workspace_kind: 'dir', workspace_path: path }
    }
    openDrawer()

    expect(await screen.findByText(path)).toBeTruthy()
    expect(screen.queryByText(/dir:/)).toBeNull()
  })

  it('renders description and comments as markdown, not raw source', async () => {
    detail = {
      ...legacyDetail,
      attachments: [],
      task: { ...legacyDetail.task, body: '**Goal:** ship it' },
      comments: [{ id: 1, author: 'test', body: 'run `npm test`', created_at: 0 }]
    }
    openDrawer()

    // Formatted runs become their own nodes; the raw markers are gone.
    expect(await screen.findByText('Goal:')).toBeTruthy()
    expect(screen.getByText('npm test')).toBeTruthy()
    expect(screen.queryByText(/\*\*|`/)).toBeNull()
  })

  it('does not repeat the active feed tab as a heading above the tab strip', async () => {
    detail = {
      ...legacyDetail,
      attachments: [],
      events: [{ id: 1, kind: 'created', payload: null, created_at: 0 }]
    }
    openDrawer()

    const commentsLabel = en.comments(legacyDetail.comments.length)
    expect(await screen.findByRole('button', { name: commentsLabel, pressed: true })).toBeTruthy()
    expect(screen.getAllByText(commentsLabel)).toHaveLength(1)
  })
})

describe('dependency chips resolve titles', () => {
  const linkedDetail = {
    ...legacyDetail,
    attachments: [] as [],
    links: { parents: ['t_parent'], children: ['t_child'] },
    link_tasks: [
      { id: 't_parent', title: 'Parent title', status: 'todo' },
      { id: 't_child', title: 'Child title', status: 'running' }
    ]
  }

  it('renders linked task titles, not raw ids, and opens on click', async () => {
    detail = linkedDetail
    const onOpen = vi.fn()
    render(
      <QueryClientProvider client={client}>
        <TaskDrawer columns={['todo', 'ready', 'done']} id="t_example" onClose={vi.fn()} onOpen={onOpen} />
      </QueryClientProvider>
    )

    expect(await screen.findByRole('heading', { name: legacyDetail.task.title })).toBeTruthy()
    expect(screen.getByText('Parent title')).toBeTruthy()
    expect(screen.getByText('Child title')).toBeTruthy()
    expect(screen.queryByText('parent')).toBeNull()

    fireEvent.click(screen.getByText('Parent title'))
    expect(onOpen).toHaveBeenCalledWith('t_parent')
  })

  it('falls back to short ids when the backend omits link_tasks', async () => {
    const { link_tasks: _omit, ...withoutTitles } = linkedDetail
    detail = withoutTitles
    render(
      <QueryClientProvider client={client}>
        <TaskDrawer columns={['todo', 'ready', 'done']} id="t_example" onClose={vi.fn()} onOpen={vi.fn()} />
      </QueryClientProvider>
    )

    expect(await screen.findByText('parent')).toBeTruthy()
    expect(screen.getByText('child')).toBeTruthy()
  })
})

// #124391: block_kind / block_recurrences / consecutive_failures /
// last_failure_error arrive on every payload — the drawer must show them,
// and a blocked task's diagnostic unblock action must PATCH the task ready.
describe('blocked task detail', () => {
  const blockedDetail = {
    ...legacyDetail,
    attachments: [] as [],
    task: {
      ...legacyDetail.task,
      status: 'blocked',
      block_kind: 'needs_input',
      block_recurrences: 2,
      consecutive_failures: 3,
      last_failure_error: 'RuntimeError: boom',
      diagnostics: [
        {
          kind: 'stuck_in_blocked',
          severity: 'warning',
          title: 'Parked in blocked',
          detail: 'This task has been blocked for a while.',
          actions: [{ kind: 'unblock', label: 'Unblock task' }],
          count: 1,
          last_seen_at: 0,
          data: {}
        }
      ]
    }
  }

  it('renders the block kind, recurrences, failures and last error the API returns', async () => {
    detail = blockedDetail
    openDrawer()

    expect(await screen.findByText('needs_input')).toBeTruthy()
    expect(screen.getByText('×2')).toBeTruthy()
    expect(screen.getByText('3')).toBeTruthy()
    expect(screen.getByText('RuntimeError: boom')).toBeTruthy()
  })

  it('hides block detail on legacy payloads and recovered tasks', async () => {
    // Legacy payload: none of the four fields.
    detail = { ...legacyDetail, attachments: [] }
    openDrawer()
    await screen.findByRole('heading', { name: legacyDetail.task.title })
    expect(screen.queryByText(en.blockReason)).toBeNull()
    expect(screen.queryByText(en.consecutiveFailures)).toBeNull()
    expect(screen.queryByText(en.lastFailureError)).toBeNull()
    cleanup()
  })

  it('does not present a retained block kind as current after recovery', async () => {
    // block_kind is retained across unblock — present but the task is no
    // longer blocked, so it must not read as a current block reason.
    detail = {
      ...blockedDetail,
      task: { ...blockedDetail.task, status: 'todo', consecutive_failures: 0, last_failure_error: null }
    }
    openDrawer()
    await screen.findByRole('heading', { name: blockedDetail.task.title })
    expect(screen.queryByText(en.blockReason)).toBeNull()
    expect(screen.queryByText('needs_input')).toBeNull()
  })

  it('fires the diagnostic unblock action as a PATCH to ready', async () => {
    detail = blockedDetail
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: 'Unblock task' }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks/t_example',
        expect.objectContaining({ method: 'PATCH', body: { status: 'ready' } })
      )
    )
  })
})

describe('scheduling a card from the drawer', () => {
  const schedulableDetail = { ...legacyDetail, attachments: [] as [] }

  it('parks a ready card with the picked wake time', async () => {
    detail = schedulableDetail
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: en.scheduleAction }))

    fireEvent.change(screen.getByLabelText(en.wakeTime), { target: { value: '2030-01-01T09:30' } })
    fireEvent.click(screen.getByRole('button', { name: en.scheduleSubmit }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks/t_example',
        expect.objectContaining({
          method: 'PATCH',
          body: { status: 'scheduled', scheduled_until: new Date('2030-01-01T09:30').toISOString() }
        })
      )
    )
  })

  it('sends a typed reason as the park reason', async () => {
    detail = schedulableDetail
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: en.scheduleAction }))

    fireEvent.change(screen.getByLabelText(en.wakeTime), { target: { value: '2030-01-01T09:30' } })
    fireEvent.change(screen.getByLabelText(en.scheduleReason), { target: { value: 'vendor reopens' } })
    fireEvent.click(screen.getByRole('button', { name: en.scheduleSubmit }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks/t_example',
        expect.objectContaining({
          method: 'PATCH',
          body: {
            status: 'scheduled',
            scheduled_until: new Date('2030-01-01T09:30').toISOString(),
            block_reason: 'vendor reopens'
          }
        })
      )
    )
  })

  it('refuses a past wake time without asking the backend', async () => {
    detail = schedulableDetail
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: en.scheduleAction }))
    fireEvent.change(screen.getByLabelText(en.wakeTime), { target: { value: '2000-01-01T00:00' } })
    fireEvent.click(screen.getByRole('button', { name: en.scheduleSubmit }))

    expect(await screen.findByText(en.scheduleInvalid)).toBeTruthy()
    expect(rest).not.toHaveBeenCalledWith(
      '/tasks/t_example',
      expect.objectContaining({ method: 'PATCH' })
    )
  })

  it('shows a parked card’s wake time and wakes it now', async () => {
    const until = Math.floor(Date.now() / 1000) + 8 * 3600
    detail = {
      ...legacyDetail,
      attachments: [] as [],
      task: { ...legacyDetail.task, status: 'scheduled', scheduled_until: until }
    }
    openDrawer()

    expect(await screen.findByText(en.wakeTime)).toBeTruthy()
    expect(screen.getByText(/Wakes in/)).toBeTruthy()
    expect(screen.getByRole('button', { name: en.rescheduleAction, hidden: false })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: en.wakeNow }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks/t_example',
        expect.objectContaining({ method: 'PATCH', body: { status: 'ready' } })
      )
    )
  })

  it('offers no wake-time control on a done card', async () => {
    detail = { ...legacyDetail, attachments: [] as [], task: { ...legacyDetail.task, status: 'done' } }
    openDrawer()

    await screen.findByRole('heading', { name: legacyDetail.task.title })
    expect(screen.queryByText(en.wakeTime)).toBeNull()
    expect(screen.queryByRole('button', { name: en.scheduleAction })).toBeNull()
  })

  it('keeps the form open when the PATCH rejects', async () => {
    detail = schedulableDetail
    patchError = new Error('scheduled_until is not a valid ISO 8601 timestamp')
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: en.scheduleAction }))
    fireEvent.change(screen.getByLabelText(en.wakeTime), { target: { value: '2030-01-01T09:30' } })
    fireEvent.click(screen.getByRole('button', { name: en.scheduleSubmit }))

    await waitFor(() =>
      expect($notifications.get()[0]).toMatchObject({
        kind: 'error',
        message: 'scheduled_until is not a valid ISO 8601 timestamp'
      })
    )
    // The backend's 400 toast lands with the picker still up, value intact.
    expect((screen.getByLabelText(en.wakeTime) as HTMLInputElement).value).toBe('2030-01-01T09:30')
    expect(screen.getByRole('button', { name: en.scheduleSubmit })).toBeTruthy()
  })

  it('closes the form only once the PATCH resolves', async () => {
    detail = schedulableDetail
    let release: () => void = () => {}
    patchHold = new Promise<void>(resolve => {
      release = resolve
    })
    openDrawer()

    fireEvent.click(await screen.findByRole('button', { name: en.scheduleAction }))
    fireEvent.change(screen.getByLabelText(en.wakeTime), { target: { value: '2030-01-01T09:30' } })
    fireEvent.click(screen.getByRole('button', { name: en.scheduleSubmit }))

    await waitFor(() =>
      expect(rest).toHaveBeenCalledWith(
        '/tasks/t_example',
        expect.objectContaining({ method: 'PATCH' })
      )
    )
    // In flight: the form is still showing the picked deadline.
    expect(screen.getByRole('button', { name: en.scheduleSubmit })).toBeTruthy()

    await act(async () => {
      release()
    })
    await waitFor(() => expect(screen.queryByRole('button', { name: en.scheduleSubmit })).toBeNull())
  })
})
