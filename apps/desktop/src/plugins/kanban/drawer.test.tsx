import type { PluginRestOptions } from '@hermes/plugin-sdk'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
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

import { bindApi, fetchTask, minutesKey, taskKey } from './api'
import { TaskDrawer } from './drawer'
import { en, KANBAN_LOCALES } from './i18n'
import { useWorkerMinutes } from './minutes'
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

const rest = vi.fn(async (path: string, options?: PluginRestOptions): Promise<unknown> => {
  if (path === '/tasks/t_example/attachments' && options?.method === 'POST') {
    detail = { ...legacyDetail, attachments: [{ id: 1, filename: options.upload?.filename }] }

    return { ok: true }
  }

  if (path.startsWith('/tasks/t_example/comments') && options?.method === 'POST') {
    return { ok: true }
  }

  if (path === '/tasks/t_example') {
    return detail
  }

  if (path.startsWith('/tasks/t_example/log?')) {
    return { exists: false, content: '', size_bytes: 0, truncated: false }
  }

  if (path === '/worker-minutes?runs=7') {
    return { 7: [{ at: 180, facts: { passed: 5, read: 1, failed: 1 } }] }
  }

  if (path === '/worker-minutes?runs=7&detail=true') {
    return {
      7: [
        { at: 180, facts: { passed: 5, read: 1, failed: 1 } },
        {
          at: 120,
          facts: { completed: 0, total: 3, changed: 1 },
          files: { changed: ['pricing.ts'], created: ['pricing.test.ts'] }
        },
        { at: 60, facts: { matches: 3 }, files: { matches: ['catalog.ts'] } }
      ]
    }
  }

  if (path === '/worker-minutes?runs=8&detail=true') {
    return { 8: [] }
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

describe('worker progress', () => {
  it('pauses the board behind a drawer and keeps its one-card cache separate from details', async () => {
    const { result, rerender } = renderHook((paused: boolean) => useWorkerMinutes([7], 'board', paused), {
      initialProps: false,
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
    })
    await waitFor(() => expect(result.current?.[7]).toHaveLength(1))
    rerender(true)
    detail = { ...legacyDetail, task: { ...legacyDetail.task, status: 'running', minutes_run_id: 7 } }
    openDrawer()
    await screen.findByText('pricing.test.ts')
    await act(() => client.invalidateQueries({ queryKey: minutesKey('local', '', [7], 'board') }))
    const boardRequests = () => rest.mock.calls.filter(([path]) => path === '/worker-minutes?runs=7')
    expect(boardRequests()).toHaveLength(1)
    expect(result.current?.[7]).toHaveLength(1)
    rerender(false)
    await waitFor(() => expect(boardRequests()).toHaveLength(2))
  })

  it('puts two recent results under the description and keeps comments selected', async () => {
    detail = { ...legacyDetail, task: { ...legacyDetail.task, status: 'running', minutes_run_id: 7 } }
    openDrawer()
    expect(await screen.findByText('1 test failed · 5 tests passed · 1 file read')).toBeTruthy()
    expect(screen.getByText('0 of 3 steps done')).toBeTruthy()
    expect(screen.getByText('pricing.ts').parentElement?.textContent).toBe('Edited pricing.ts')
    expect(screen.getByText('pricing.test.ts').parentElement?.textContent).toBe('Created pricing.test.ts')
    const description = screen.getByText('Keep this description readable.')
    const preview = screen.getByText(en.recentResults)
    expect(description.compareDocumentPosition(preview) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(preview.closest('section')?.querySelectorAll('time')).toHaveLength(2)
    expect(screen.getByRole('button', { name: 'Progress · 3' })).toBeTruthy()
    expect(screen.queryByText('catalog.ts')).toBeNull()
    expect(screen.getByRole('button', { name: en.comments(1) }).getAttribute('aria-pressed')).toBe('true')
    expect(screen.getByText('Keep this comment readable.')).toBeTruthy()
  })

  it('uses the same results for the preview and the full progress tab', async () => {
    detail = { ...legacyDetail, task: { ...legacyDetail.task, status: 'done', minutes_run_id: 7 } }
    openDrawer()
    const progress = await screen.findByRole('button', { name: en.progress(3) })
    fireEvent.change(screen.getByPlaceholderText(en.addComment), { target: { value: 'Check the failing case' } })
    fireEvent.click(progress)
    expect(progress.getAttribute('aria-pressed')).toBe('true')
    expect(screen.queryByText(en.recentResults)).toBeNull()
    expect(screen.getByText('catalog.ts')).toBeTruthy()
    expect(screen.getAllByText('pricing.ts')).toHaveLength(1)
    expect(progress.closest('section')?.querySelectorAll('time')).toHaveLength(3)
    fireEvent.click(screen.getByRole('button', { name: en.comments(1) }))
    expect(screen.queryByText('catalog.ts')).toBeNull()
    expect(screen.getByText('Keep this comment readable.')).toBeTruthy()
    expect(screen.getByDisplayValue('Check the failing case')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: en.showAllResults }))
    expect(screen.getByText('catalog.ts')).toBeTruthy()
    expect(progress.getAttribute('aria-pressed')).toBe('true')
    expect(rest.mock.calls.filter(([path]) => path.startsWith('/worker-minutes'))).toHaveLength(1)
  })

  it('keeps comments available when a retry has no results yet', async () => {
    const task = { ...legacyDetail.task, status: 'running', minutes_run_id: 7 }
    detail = { ...legacyDetail, task }
    openDrawer()
    fireEvent.click(await screen.findByRole('button', { name: en.progress(3) }))
    detail = { ...legacyDetail, task: { ...task, minutes_run_id: 8 } }
    await act(() => client.invalidateQueries({ queryKey: taskKey('local', '', task.id) }))
    await screen.findByText('Keep this comment readable.')
    expect(screen.queryByRole('button', { name: /^Progress/ })).toBeNull()
    expect(screen.queryByText('catalog.ts')).toBeNull()
  })

  it('omits empty progress and keeps the original comment section', async () => {
    detail = { ...legacyDetail, task: { ...legacyDetail.task, minutes_run_id: 8 } }
    openDrawer()
    await screen.findByText('Keep this comment readable.')
    await waitFor(() => expect(client.isFetching()).toBe(0))
    expect(screen.queryByText(en.recentResults)).toBeNull()
    expect(screen.queryByRole('button', { name: /^Progress/ })).toBeNull()
  })

  it('keeps comments available if the progress request fails', async () => {
    detail = { ...legacyDetail, task: { ...legacyDetail.task, minutes_run_id: 9 } }
    openDrawer()
    await screen.findByText('Keep this comment readable.')
    await waitFor(() => expect(client.isFetching()).toBe(0))
    expect(rest.mock.calls.filter(([path]) => path.startsWith('/worker-minutes'))).toHaveLength(1)
    expect(screen.queryByRole('button', { name: /^Progress/ })).toBeNull()
  })

  it('refreshes the last results when a run ends in an open drawer', async () => {
    const task = { ...legacyDetail.task, status: 'running', minutes_run_id: 7 }
    detail = { ...legacyDetail, task }
    openDrawer()
    fireEvent.click(await screen.findByRole('button', { name: en.progress(3) }))
    detail = { ...legacyDetail, task: { ...task, status: 'done' } }
    await act(() => client.invalidateQueries({ queryKey: taskKey('local', '', task.id) }))
    await waitFor(() => expect(rest.mock.calls.filter(([path]) => path.startsWith('/worker-minutes'))).toHaveLength(2))
    expect(await screen.findByText('catalog.ts')).toBeTruthy()
  })

  it('does not request minutes from gateways without the run hint', async () => {
    detail = legacyDetail
    openDrawer()
    await screen.findByText('Keep this comment readable.')
    expect(screen.queryByText(en.recentResults)).toBeNull()
    expect(screen.queryByRole('button', { name: /^Progress/ })).toBeNull()
    expect(rest.mock.calls.some(([path]) => path.startsWith('/worker-minutes'))).toBe(false)
  })
})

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
