import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, expect, it, vi } from 'vitest'

import { $apiRequestScope, setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import { LocalFilePreview } from '@/app/chat/right-rail/preview-file'
import { PreviewPane } from '@/app/chat/right-rail/preview-pane'
import { captureExportOwner, openExported } from '@/app/chat/right-rail/report-export-menu'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from '@/app/chat/session-view'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { toChatMessages, upsertToolPart } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import { setPrimaryGatewayConnection } from '@/store/gateway'
import { $previewTabs, retargetPreviewTabsForRename, setPreviewRenderMode, setPreviewTabPinned } from '@/store/preview'
import { $connection, $sessions } from '@/store/session'
import { recordSessionEventScope } from '@/store/session-states'
import type { SessionInfo, SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime, userMessage } from '../test-utils'

import { Thread } from '.'

vi.mock('@/app/chat/right-rail/real-profile-consent-dialog', () => ({ RealProfileConsentDialog: () => null }))

const path = 'C:/workspace/field notes/architecture.md'
const firstWrite = { bytes_written: 14, files_modified: [path], resolved_path: path }
const secondWrite = { ...firstWrite, bytes_written: 22 }
const call = {
  name: 'write_file',
  tool_id: 'write-1',
  args: { path: 'field notes/architecture.md', content: '# Draft' }
}

stubThreadEnvironment()
stubThreadViewportSize()

afterEach(() => {
  cleanup()
  $previewTabs.set([])
})

function history(): SessionMessage[] {
  return [
    { role: 'user', content: 'Write the report' },
    { role: 'tool', name: 'write_file', args: call.args, content: JSON.stringify(firstWrite), tool_call_id: 'write-1' },
    {
      role: 'tool',
      name: 'write_file',
      args: call.args,
      content: JSON.stringify(secondWrite),
      tool_call_id: 'write-2'
    },
    { role: 'assistant', content: 'First report complete.' },
    { role: 'user', content: 'Check the report' },
    {
      role: 'tool',
      name: 'patch',
      tool_call_id: 'no-change',
      content: JSON.stringify({ success: true, no_change: true, files_modified: [path] })
    },
    {
      role: 'tool',
      name: 'write_file',
      tool_call_id: 'rejected',
      content: JSON.stringify({ error: 'Permission denied', resolved_path: path, bytes_written: 0 })
    },
    {
      role: 'tool',
      name: 'terminal',
      tool_call_id: 'terminal',
      content: JSON.stringify({ exit_code: 0, output: JSON.stringify(firstWrite) })
    },
    {
      role: 'tool',
      name: 'patch',
      args: {
        mode: 'patch',
        path,
        patch: '*** Begin Patch\n*** Add File: C:/workspace/todo.txt\n+todo\n*** End Patch'
      },
      tool_call_id: 'v4a',
      content: JSON.stringify({
        success: true,
        files_created: ['C:/workspace/todo.txt'],
        files_modified: [path, 'C:/workspace/todo.txt']
      })
    },
    { role: 'assistant', content: 'Read without edits.' }
  ]
}

it('offers one clickable document card in its own turn after a second turn and history reload', async () => {
  let parts = upsertToolPart([], call, 'running')
  parts = upsertToolPart(parts, { ...call, result: firstWrite }, 'complete')
  const rewrite = { ...call, tool_id: 'write-2' }
  parts = upsertToolPart(parts, rewrite, 'running')
  parts = upsertToolPart(parts, { ...rewrite, result: secondWrite }, 'complete')
  const first = toRuntimeMessage({
    id: 'run-1',
    role: 'assistant',
    parts: [...parts, { type: 'text', text: 'First report complete.' }]
  })
  const { unmount } = render(
    <ThreadRuntime messages={[userMessage('p1', 'Write the report'), first]}>
      <Thread />
    </ThreadRuntime>
  )
  expect(await screen.findAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
  expect($previewTabs.get()).toEqual([])
  unmount()

  const { container } = render(
    <ThreadRuntime messages={toChatMessages(history()).map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )
  const firstTurn = (await screen.findByText('First report complete.')).closest<HTMLElement>(
    '[data-slot="aui_response-group"]'
  )!
  expect(container.querySelectorAll('[data-slot="aui_response-group"]')).toHaveLength(2)
  expect(screen.getAllByRole('button', { name: 'Open preview' })).toHaveLength(1)
  fireEvent.click(within(firstTurn).getByRole('button', { name: 'Open preview' }))
  await waitFor(() => expect($previewTabs.get()[0]?.target).toMatchObject({ kind: 'file', path }))
})

it('opens a single-file HTML edit from its saved destination', async () => {
  const htmlPath = 'C:/workspace/field notes/report.html'
  const messages = toChatMessages([
    { role: 'user', content: 'Update the report' },
    {
      role: 'tool',
      name: 'patch',
      args: { path: 'report.html', old_string: '<h1>Draft</h1>', new_string: '<h1>Report</h1>' },
      content: JSON.stringify({ success: true, resolved_path: htmlPath, files_modified: [htmlPath] }),
      tool_call_id: 'patch-html'
    },
    { role: 'assistant', content: 'Updated the report.' }
  ])
  render(
    <ThreadRuntime messages={messages.map(toRuntimeMessage)}>
      <Thread />
    </ThreadRuntime>
  )
  fireEvent.click(await screen.findByRole('button', { name: 'Open preview' }))
  await waitFor(() =>
    expect($previewTabs.get()[0]?.target).toMatchObject({ path: htmlPath, previewKind: 'html', renderMode: 'preview' })
  )
})

it('reopens the original HTML document in the same guest after following a link', async () => {
  const card = render(<PreviewAttachment document target="C:/workspace/report.html" />)
  const open = card.getByRole('button', { name: 'Open preview' })
  fireEvent.click(open)
  await waitFor(() => expect($previewTabs.get()).toHaveLength(1))
  const tab = $previewTabs.get()[0]!
  const pane = render(<PreviewPane tabId={tab.id} target={tab.target} />)
  const guest = pane.container.querySelector('webview')!
  const loadURL = vi.fn(async () => undefined)
  Object.assign(guest, { loadURL })
  act(() => {
    guest.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'file:///C:/workspace/other.html' }))
  })

  for (let clicks = 1; clicks <= 2; clicks++) {
    const previous = $previewTabs.get()[0]!.target
    fireEvent.click(open)
    await waitFor(() => expect($previewTabs.get()[0]!.target).not.toBe(previous))
    expect($previewTabs.get()).toHaveLength(1)
    pane.rerender(<PreviewPane tabId={tab.id} target={$previewTabs.get()[0]!.target} />)
    expect(pane.container.querySelector('webview')).toBe(guest)
    expect(loadURL).toHaveBeenCalledTimes(clicks)
    expect(loadURL).toHaveBeenLastCalledWith(tab.target.url)
    act(() => {
      guest.dispatchEvent(Object.assign(new Event('did-navigate'), { url: tab.target.url }))
    })
  }
})

it('returns to the document when a previous address was queued before the guest attached', async () => {
  const target = {
    documentScope: {},
    kind: 'file',
    label: 'report.html',
    previewKind: 'html',
    source: '/work/report.html',
    url: 'file:///work/report.html'
  } as const
  const pane = render(<PreviewPane tabId="early-doc" target={target} />)
  const guest = await waitFor(() => {
    const element = pane.container.querySelector('webview')
    expect(element).toBeTruthy()
    return element!
  })
  const address = pane.getByRole('textbox', { name: 'Address' })
  const early = vi.fn(() => {
    throw new Error('guest not attached')
  })
  Object.assign(guest, { loadURL: early })
  await act(async () => {
    fireEvent.change(address, { target: { value: 'https://example.com/other' } })
    fireEvent.keyDown(address, { key: 'Enter' })
  })
  expect(early).toHaveBeenCalledWith('https://example.com/other')
  pane.rerender(<PreviewPane tabId="early-doc" target={{ ...target, documentScope: {} }} />)
  const attached = vi.fn(async () => undefined)
  Object.assign(guest, { loadURL: attached })
  act(() => void guest.dispatchEvent(new Event('dom-ready')))
  expect(attached.mock.calls).toEqual([[target.url]])
})

it.each([
  ['card', false],
  ['address', false],
  ['card', true],
  ['address', true]
] as const)('lets a later %s win before dom-ready (guest replaced: %s)', async (last, replace) => {
  const target = {
    documentScope: {},
    kind: 'file',
    label: 'report.html',
    previewKind: 'html',
    source: '/work/report.html',
    url: 'file:///work/report.html'
  } as const
  const pane = render(<PreviewPane tabId={replace ? 'original-doc' : 'interleaved-doc'} target={target} />)
  const original = pane.container.querySelector('webview')!
  if (replace) {
    await pane.findByRole('textbox', { name: 'Address' })
    // Changing the pane's tab rebuilds the guest without changing its URL.
    pane.rerender(<PreviewPane tabId="interleaved-doc" target={target} />)
  }
  const guest = pane.container.querySelector('webview')!
  expect(guest !== original).toBe(replace)
  const address = await pane.findByRole('textbox', { name: 'Address' })
  const other = 'https://example.com/other'
  const loaded: string[] = []
  let ready = false
  Object.assign(guest, {
    loadURL: (url: string) => {
      if (!ready) {
        throw new Error('guest not attached')
      }
      loaded.push(url)
      return Promise.resolve()
    }
  })
  const reopen = () => pane.rerender(<PreviewPane tabId="interleaved-doc" target={{ ...target, documentScope: {} }} />)
  const navigate = () => {
    fireEvent.change(address, { target: { value: other } })
    fireEvent.keyDown(address, { key: 'Enter' })
  }
  await act(async () => (last === 'card' ? navigate() : reopen()))
  ready = true
  await act(async () => (last === 'card' ? reopen() : navigate()))
  act(() => void guest.dispatchEvent(new Event('dom-ready')))
  expect(loaded).toEqual([last === 'card' ? target.url : other])
})

it('retains an unsaved HTML draft when another session reads the same path', async () => {
  const html = 'C:/workspace/report.html'
  const desktop = window.hermesDesktop
  const sessions = $sessions.get()
  const dimensions = Object.getOwnPropertyDescriptors(Range.prototype)
  const ids = ['first-doc', 'second-doc']
  const tab = (id: string) => $previewTabs.get().find(item => item.sessionId === id)!
  const view = (id: string) => <PreviewPane sessionId={id} tabId={tab(id).id} target={tab(id).target} />
  const card = (id: string) => (
    <SessionViewProvider
      value={{ ...PRIMARY_SESSION_VIEW, $storedId: atom(id), $transcriptStoredId: atom(id), $runtimeId: atom(null) }}
    >
      <PreviewAttachment document target={html} />
    </SessionViewProvider>
  )
  try {
    Object.defineProperties(Range.prototype, {
      getClientRects: { configurable: true, value: () => [] },
      getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
    })
    window.hermesDesktop = {
      ...desktop,
      readFileText: async () => ({ path: html, language: 'html', text: '<p>Saved</p>', byteSize: 12 })
    } as typeof desktop
    $sessions.set(ids.map(id => ({ id, connection_id: 'local', profile: 'default' }) as SessionInfo))
    const cards = render(card('first-doc'))
    async function openSource(id: string) {
      cards.rerender(card(id))
      fireEvent.click(within(cards.container).getByRole('button', { name: 'Open preview' }))
      await waitFor(() => expect(tab(id)).toBeDefined())
      act(() => setPreviewRenderMode(tab(id).id, 'source'))
      return render(view(id))
    }
    const first = await openSource('first-doc')
    fireEvent.click(await first.findByRole('button', { name: 'Edit' }))
    const editor = EditorView.findFromDOM(first.container.querySelector('.cm-content')!)!
    act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'unsaved' } }))
    act(() => setPreviewTabPinned(tab('first-doc').id, true))
    const second = await openSource('second-doc')
    await within(second.container).findByRole('button', { name: 'Edit' })
    cards.rerender(card('first-doc'))
    const before = tab('first-doc').target
    fireEvent.click(within(cards.container).getByRole('button', { name: 'Open preview' }))
    await waitFor(() => expect(tab('first-doc').target).not.toBe(before))
    first.rerender(view('first-doc'))
    expect(tab('first-doc').target.renderMode).toBe('source')
    expect(EditorView.findFromDOM(first.container.querySelector('.cm-content')!)?.state.doc.toString()).toBe('unsaved')

    act(() => {
      retargetPreviewTabsForRename(html, 'C:/workspace/report.htm', { connectionId: 'local', profile: 'default' })
    })
    first.rerender(view('first-doc'))
    expect(tab('first-doc').target.path).toBe('C:/workspace/report.htm')
    expect(first.container.querySelector('.cm-content')?.textContent).toBe('unsaved')
    expect(tab('second-doc').target.renderMode).toBeUndefined()
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    $sessions.set(sessions)
    for (const key of ['getClientRects', 'getBoundingClientRect']) {
      if (dimensions[key]) {
        Object.defineProperty(Range.prototype, key, dimensions[key])
      } else {
        Reflect.deleteProperty(Range.prototype, key)
      }
    }
  }
})

it('watches and refreshes the full HTML of the owning document when two sessions share a path', async () => {
  const desktop = window.hermesDesktop
  const { dataset } = globalThis.document.documentElement
  const host = dataset.hermesDesktopHost
  const path = '/workspace/report.html'
  const url = `file://${path}`
  const target = { kind: 'file', label: 'report.html', path, previewKind: 'html', source: path, transient: true, url } as const
  const api = vi.fn(async (request: HermesApiRequest) => ({ mimeType: 'text/html', text: `<p>${request.profile}</p>` }))
  const watchPreviewFile = vi.fn(async (_url: string, scope: { sessionId: string }) => ({ id: scope.sessionId, path }))
  let changed!: (event: { id: string; path: string; url: string }) => void
  dataset.hermesDesktopHost = 'browser'
  window.hermesDesktop = {
    ...desktop,
    api,
    watchPreviewFile,
    onPreviewFileChanged: callback => {
      changed = callback
      return vi.fn()
    }
  } as typeof desktop

  try {
    const pane = render(null)
    for (const sessionId of ['first', 'second']) {
      const owner = { connectionId: `gateway-${sessionId}`, profile: `writer-${sessionId}` }
      const documentScope = { owner, sessionId }
      const readPath = `/api/fs/read-text?path=${encodeURIComponent(path)}&session_id=${sessionId}&full_html=true`
      const checkReads = () => {
        const reads = api.mock.calls.filter(([request]) => request.path.startsWith('/api/fs/'))
        expect(reads.length).toBeGreaterThan(0)
        for (const [request] of reads) {
          expect(request).toMatchObject({ ...owner, path: readPath })
        }
      }

      await act(async () => pane.rerender(<PreviewPane sessionId={sessionId} target={{ ...target, documentScope }} />))
      expect(watchPreviewFile).toHaveBeenLastCalledWith(url, { ...owner, sessionId })
      checkReads()
      api.mockClear()
      act(() => changed({ id: sessionId, path, url }))
      await waitFor(checkReads)
      api.mockClear()
    }
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    if (host === undefined) {
      delete dataset.hermesDesktopHost
    } else {
      dataset.hermesDesktopHost = host
    }
  }
})

it.each([
  ['md', 'read-text'],
  ['pdf', 'read-data-url']
])('reads a document card’s exported %s on the gateway that created it', async (extension, endpoint) => {
  const desktop = window.hermesDesktop
  const owner = { connectionId: 'export-gateway', profile: 'writer' }
  const sessionId = 'export-session'
  const path = `/workspace/export/report.${extension}`
  const api = vi.fn(async () => ({ byteSize: 6, dataUrl: 'data:application/pdf;base64,JVBERi0=', text: 'Report' }))
  window.hermesDesktop = { ...desktop, api } as typeof desktop

  try {
    await openExported(path, captureExportOwner({ owner, sessionId }))
    const [tab] = $previewTabs.get()
    expect(tab).toMatchObject({ connectionId: owner.connectionId, sessionId })
    // Resolving the path can read it too. Check the actual pane's read separately.
    api.mockClear()
    await act(async () => {
      render(<LocalFilePreview reloadKey={0} sessionId={tab!.sessionId} target={tab!.target} />)
    })
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ ...owner, path: `/api/fs/${endpoint}?path=${encodeURIComponent(path)}&session_id=${sessionId}` })
    )
  } finally {
    cleanup()
    window.hermesDesktop = desktop
  }
})

it('reads a profile-only history card from its primary even while another gateway is in front', async () => {
  const sid = 'history-only'
  const desktop = window.hermesDesktop
  const sessions = $sessions.get()
  const requestScope = $apiRequestScope.get()
  const api = vi.fn(async (request: HermesApiRequest) => ({ path, text: `# ${request.connectionId}`, language: 'markdown' }))
  window.hermesDesktop = { ...desktop, api } as unknown as typeof desktop
  setPrimaryGatewayConnection({ connectionId: 'tower', mode: 'remote' })
  $apiRequestScope.set({ connectionId: 'spark', profile: 'default' })
  $sessions.set([{ id: sid, profile: 'default' } as SessionInfo])
  try {
    render(
      <SessionViewProvider
        value={{ ...PRIMARY_SESSION_VIEW, $storedId: atom(sid), $transcriptStoredId: atom(sid), $runtimeId: atom(null) }}
      >
        <PreviewAttachment document target={path} />
      </SessionViewProvider>
    )
    fireEvent.click(screen.getByRole('button', { name: 'Open preview' }))
    await waitFor(() => expect($previewTabs.get()).toHaveLength(1))
    const tab = $previewTabs.get()[0]!
    const pane = render(<LocalFilePreview reloadKey={0} sessionId={tab.sessionId} target={tab.target} />)
    expect(await screen.findByRole('heading', { name: 'tower' })).toBeTruthy()
    pane.rerender(<LocalFilePreview reloadKey={1} sessionId={tab.sessionId} target={tab.target} />)
    await waitFor(() => expect(api.mock.calls.filter(([request]) => request.path.startsWith('/api/fs/'))).toHaveLength(3))
    const reads = api.mock.calls.map(([request]) => request).filter(request => request.path.startsWith('/api/fs/'))
    expect(reads).toHaveLength(3)
    for (const request of reads) {
      expect(request).toMatchObject({ connectionId: 'tower', profile: 'default' })
      expect(request.path).toBe(`/api/fs/read-text?path=${encodeURIComponent(path)}&session_id=${sid}`)
    }
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    $sessions.set(sessions)
    setPrimaryGatewayConnection(null)
    $apiRequestScope.set(requestScope)
  }
})

it('keeps rendered Markdown visible when an edited document has a Git diff', async () => {
  const desktop = window.hermesDesktop
  const diff =
    'diff --git a/architecture.md b/architecture.md\n--- a/architecture.md\n+++ b/architecture.md\n@@ -1 +1 @@\n-# Draft\n+# Current report\n'
  window.hermesDesktop = {
    ...desktop,
    git: { ...desktop?.git, fileDiff: async () => diff },
    gitRoot: async () => 'C:/workspace',
    readFileText: async () => ({ path, text: '# Current report', language: 'markdown', byteSize: 16 })
  } as typeof desktop
  try {
    render(
      <LocalFilePreview
        reloadKey={0}
        target={{
          documentScope: {},
          kind: 'file',
          label: 'architecture.md',
          path,
          previewKind: 'text',
          source: path,
          url: path
        }}
      />
    )
    const diffButton = await screen.findByRole('button', { name: 'DIFF' })
    expect(screen.getByRole('heading', { name: 'Current report' })).toBeTruthy()
    fireEvent.click(diffButton)
    expect(screen.queryByRole('heading', { name: 'Current report' })).toBeNull()
  } finally {
    window.hermesDesktop = desktop
  }
})

it('opens a document on the connection and profile that own the displayed turn', async () => {
  const sid = 'document-owner'
  const runtimeId = 'document-runtime'
  const origin = 'gateway-docs'
  const profile = 'writer'
  const desktop = window.hermesDesktop
  const connection = $connection.get()
  const sessions = $sessions.get()
  const normalizePreviewTarget = vi.fn(() => null)
  let text = '# Owned report'
  const api = vi.fn(async (request: HermesApiRequest) => {
    if (request.path.startsWith('/api/fs/read-text?')) {
      return { path, text, language: 'markdown', byteSize: text.length }
    }
    if (request.path.startsWith('/api/fs/export-report/preflight?')) {
      return { formats: {} }
    }
    if (request.path.startsWith('/api/git/file-diff?')) {
      return {
        diff: 'diff --git a/architecture.md b/architecture.md\n--- a/architecture.md\n+++ b/architecture.md\n@@ -1 +1 @@\n-# Draft\n+# Updated owned report\n'
      }
    }
    return { root: 'C:/workspace' }
  })
  window.hermesDesktop = { ...desktop, api, normalizePreviewTarget } as unknown as typeof desktop
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as HermesConnection)
  setApiRequestConnection('local')
  setApiRequestProfile('default')
  $sessions.set([{ id: sid, profile } as SessionInfo])
  recordSessionEventScope({ connectionId: origin, profile, session_id: runtimeId })

  try {
    render(
      <SessionViewProvider
        value={{
          ...PRIMARY_SESSION_VIEW,
          $cwd: atom('C:/workspace'),
          $runtimeId: atom(runtimeId),
          $storedId: atom(sid),
          $transcriptStoredId: atom(sid)
        }}
      >
        <ThreadRuntime messages={toChatMessages(history()).map(toRuntimeMessage)}>
          <Thread />
        </ThreadRuntime>
      </SessionViewProvider>
    )
    const preview = await screen.findByRole('button', { name: 'Open preview' })
    expect(normalizePreviewTarget).not.toHaveBeenCalled()
    fireEvent.click(preview)
    await waitFor(() => expect($previewTabs.get()[0]).toMatchObject({ connectionId: origin, sessionId: sid }))
    const tab = $previewTabs.get()[0]!
    const pane = render(<LocalFilePreview reloadKey={0} sessionId={tab.sessionId} target={tab.target} />)
    expect(await screen.findByRole('heading', { name: 'Owned report' })).toBeTruthy()
    text = '# Updated owned report'
    pane.rerender(<LocalFilePreview reloadKey={1} sessionId={tab.sessionId} target={tab.target} />)
    expect(await screen.findByRole('heading', { name: 'Updated owned report' })).toBeTruthy()
    const reads = api.mock.calls.map(([request]) => request).filter(request => request.path.startsWith('/api/fs/'))
    expect(reads).toHaveLength(3)
    for (const request of reads) {
      expect(request).toMatchObject({ connectionId: origin, profile })
      expect(request.path).toBe(`/api/fs/read-text?path=${encodeURIComponent(path)}&session_id=${sid}`)
    }
    expect(screen.queryByRole('button', { name: 'DIFF' })).toBeNull()
    expect(normalizePreviewTarget).not.toHaveBeenCalled()

    fireEvent.keyDown(screen.getByTestId('report-export-trigger'), { key: 'Enter' })
    await waitFor(() =>
      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({
          connectionId: origin,
          path: `/api/fs/export-report/preflight?path=${encodeURIComponent(path)}&session_id=${sid}`,
          profile
        })
      )
    )
    fireEvent.keyDown(globalThis.document.activeElement!, { key: 'Escape' })

    $sessions.set([{ id: sid, profile, connection_id: origin } as SessionInfo])
    api.mockClear()
    pane.rerender(
      <LocalFilePreview reloadKey={2} sessionId={sid} target={{ ...tab.target, documentScope: undefined }} />
    )
    expect(await screen.findByRole('button', { name: 'DIFF' })).toBeTruthy()
    const attachmentRequests = api.mock.calls
      .map(([request]) => request)
      .filter(request => request.path.startsWith('/api/fs/') || request.path.startsWith('/api/git/'))
    expect(attachmentRequests.map(request => request.path.split('?')[0])).toEqual([
      '/api/fs/read-text',
      '/api/fs/git-root',
      '/api/git/file-diff'
    ])
    for (const request of attachmentRequests) {
      expect(request).toMatchObject({ connectionId: origin, profile })
    }
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    $connection.set(connection)
    $sessions.set(sessions)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  }
})

it('reads a large document in full from its owner only after Preview anyway', async () => {
  const desktop = window.hermesDesktop
  const connection = $connection.get()
  const owner = { connectionId: 'gateway-docs', profile: 'writer' }
  const sessionId = 'document-owner'
  const byteSize = 9_000_000
  const readFileText = vi.fn()
  const api = vi.fn(async (request: HermesApiRequest) => ({
    byteSize,
    language: 'markdown',
    path,
    text: request.path.includes('full=1') ? '# Complete report' : '# Partial report'
  }))
  window.hermesDesktop = { ...desktop, api, readFileText } as unknown as typeof desktop
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as HermesConnection)

  try {
    render(
      <LocalFilePreview
        reloadKey={0}
        target={{
          byteSize,
          documentScope: { owner, sessionId },
          kind: 'file',
          label: 'architecture.md',
          language: 'markdown',
          large: true,
          path,
          previewKind: 'text',
          source: path,
          url: `file:///${path}`
        }}
      />
    )
    const button = await screen.findByRole('button', { name: 'Preview anyway' })
    expect(api).not.toHaveBeenCalled()
    fireEvent.click(button)
    expect(await screen.findByRole('heading', { name: 'Complete report' })).toBeTruthy()
    expect(api).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        ...owner,
        path: `/api/fs/read-text?path=${encodeURIComponent(path)}&session_id=${sessionId}&full=1`
      })
    )
    expect(readFileText).not.toHaveBeenCalled()
  } finally {
    cleanup()
    window.hermesDesktop = desktop
    $connection.set(connection)
  }
})
