import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile, setSessionOwnerResolver } from '@/api/client'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { executeFileRename } from '@/store/file-actions'
import { $previewTabs, openPreview, retargetPreviewTabsForRename, setPreviewScope } from '@/store/preview'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'
import { PreviewPane } from './preview-pane'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

const ORIGIN = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection
const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

interface Deferred {
  promise: Promise<void>
  resolve: () => void
}

function createDeferred(): Deferred {
  let resolve!: () => void
  const promise = new Promise<void>(r => {
    resolve = r
  })

  return { promise, resolve }
}

interface FakeFsOptions {
  files?: Record<string, string>
  onReadDataUrl?: (request: HermesApiRequest) => Promise<{ dataUrl: string }> | { dataUrl: string }
  onReadText?: (request: HermesApiRequest, requestedPath: string, readIndex: number) => Promise<void> | void
  onRename?: (request: HermesApiRequest, body: { name: string; path: string }) => Promise<{ ok: boolean; path: string }>
  onWriteText?: (request: HermesApiRequest, body: { content: string; path: string }) => Promise<void> | void
}

function installFakeFs(options: FakeFsOptions = {}) {
  const files = new Map<string, string>(Object.entries(options.files ?? {}))
  const writes: Array<{ content: string; path: string; profile?: null | string }> = []
  const events: string[] = []
  let readCount = 0

  vi.stubGlobal('hermesDesktop', {
    api: async (request: HermesApiRequest) => {
      if (request.path.startsWith('/api/fs/read-text?')) {
        const requestedPath = new URL(request.path, 'http://localhost').searchParams.get('path') || ''
        readCount += 1
        await options.onReadText?.(request, requestedPath, readCount)
        const text = files.get(requestedPath)

        if (text === undefined) {
          throw new Error(`404: Path not found: ${requestedPath}`)
        }

        return { binary: false, path: requestedPath, text, truncated: false }
      }

      if (request.path === '/api/fs/write-text') {
        const body = request.body as { content: string; path: string }
        await options.onWriteText?.(request, body)
        events.push(`write:${body.path}`)
        writes.push({ ...body, profile: request.profile })
        files.set(body.path, body.content)

        return { path: body.path }
      }

      if (request.path === '/api/fs/rename') {
        const body = request.body as { name: string; path: string }

        if (options.onRename) {
          return options.onRename(request, body)
        }

        const dir = body.path.slice(0, body.path.lastIndexOf('/'))
        const nextPath = `${dir}/${body.name}`
        events.push(`rename:${body.path}->${nextPath}`)
        const existing = files.get(body.path)

        if (existing !== undefined) {
          files.delete(body.path)
          files.set(nextPath, existing)
        }

        return { ok: true, path: nextPath }
      }

      if (request.path.startsWith('/api/fs/read-data-url?') && options.onReadDataUrl) {
        return options.onReadDataUrl(request)
      }

      if (request.path.startsWith('/api/fs/git-root?')) {
        return { root: null }
      }

      throw new Error(`Unexpected request: ${request.path}`)
    }
  })

  return { events, files, writes }
}

function activateConnection(connection: HermesConnection, apiProfile: null | string = connection.profile ?? null) {
  $connection.set(connection)
  setApiRequestConnection(connection.connectionId ?? null)
  setApiRequestProfile(apiProfile)
}

function openFileTab(filePath: string, sessionId?: string, connectionId?: string) {
  const label = filePath.split('/').pop() || filePath
  openPreview(
    {
      kind: 'file',
      label,
      language: 'text',
      path: filePath,
      previewKind: 'text',
      source: filePath,
      url: `file://${filePath}`
    },
    sessionId,
    null,
    undefined,
    connectionId
  )
}

async function renderEditorForTab(tabIndex = 0, sessionId?: string) {
  const tab = $previewTabs.get()[tabIndex]!
  const rendered = render(<LocalFilePreview reloadKey={0} sessionId={sessionId} target={tab.target} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
  const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!

  return { editor, rendered, tab }
}

function replaceEditorText(editor: EditorView, text: string) {
  act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: text } }))
}

describe('preview file rename and save coordination', () => {
  it('only sends full=1 for the large file the user explicitly opted into (HADESK-884)', async () => {
    const fullReads: string[] = []
    installFakeFs({
      files: { '/a.txt': 'first', '/b.txt': 'second' },
      onReadText: request => {
        if (request.path.includes('full=1')) {
          fullReads.push(request.path)
        }
      }
    })
    openFileTab('/a.txt')
    const a = { ...$previewTabs.get()[0]!.target, byteSize: 9_000_000, large: true }
    const b = { ...a, label: 'b.txt', path: '/b.txt', source: '/b.txt', url: 'file:///b.txt' }

    const view = render(<LocalFilePreview reloadKey={0} target={a} />)
    fireEvent.click(screen.getByRole('button', { name: 'Preview anyway' }))
    await screen.findByText('first')
    expect(fullReads[0]).toContain('full=1')

    view.rerender(<LocalFilePreview reloadKey={1} target={b} />)
    expect(fullReads.map(path => new URL(path, 'http://localhost').searchParams.get('path'))).toEqual(['/a.txt'])
  })

  beforeEach(() => {
    Object.defineProperties(Range.prototype, {
      getClientRects: { configurable: true, value: () => [] },
      getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
    })
    activateConnection(ORIGIN)
    setPreviewScope('default')
    $previewTabs.set([])
  })

  afterEach(() => {
    cleanup()
    setSessionOwnerResolver(null)
    for (const scope of ['work', 'personal', 'default']) {
      setPreviewScope(scope)
      $previewTabs.set([])
    }
    vi.unstubAllGlobals()
    $connection.set(null)
    setApiRequestConnection(null)
    setApiRequestProfile(null)

    for (const key of ['getClientRects', 'getBoundingClientRect']) {
      if (rangeDescriptors[key]) {
        Object.defineProperty(Range.prototype, key, rangeDescriptors[key])
      } else {
        Reflect.deleteProperty(Range.prototype, key)
      }
    }
  })

  it('preserves unsaved draft and conflict prompt across an in-place rename and overwrites to the new path', async () => {
    const { files, writes } = installFakeFs({ files: { '/workspace/note.txt': 'initial baseline' } })
    openFileTab('/workspace/note.txt')
    const { editor, rendered, tab } = await renderEditorForTab()
    replaceEditorText(editor, 'unsaved draft before rename')

    files.set('/workspace/note.txt', 'external agent edit')
    rendered.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={tab.target} />)
    await screen.findByRole('button', { name: 'Overwrite' })

    files.delete('/workspace/note.txt')
    files.set('/workspace/renamed-note.txt', 'external agent edit')
    act(() => {
      retargetPreviewTabsForRename('/workspace/note.txt', '/workspace/renamed-note.txt', {
        connectionId: 'gateway-a',
        profile: 'default'
      })
    })
    rendered.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={$previewTabs.get()[0]!.target} />)

    expect(editor.dom.isConnected).toBe(true)
    expect(editor.state.doc.toString()).toBe('unsaved draft before rename')
    expect(screen.getByRole('button', { name: 'Overwrite' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Overwrite' }))
    await screen.findByRole('button', { name: 'Edit' })

    expect(writes).toEqual([{ content: 'unsaved draft before rename', path: '/workspace/renamed-note.txt', profile: 'default' }])
    expect(files.has('/workspace/note.txt')).toBe(false)
    expect(files.get('/workspace/renamed-note.txt')).toBe('unsaved draft before rename')
  })

  it('keeps an unsaved draft in the editor when its file is renamed to a media extension and reopened', async () => {
    const { writes } = installFakeFs({ files: { '/workspace/note.txt': 'baseline' } })
    openFileTab('/workspace/note.txt')
    const pane = () => <PreviewPane tabId={$previewTabs.get()[0]!.id} target={$previewTabs.get()[0]!.target} />
    const rendered = render(pane())
    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
    replaceEditorText(editor, 'unsaved draft')

    await act(async () => void (await executeFileRename('/workspace/note.txt', 'note.mp4')))
    rendered.rerender(pane())
    const renamed = $previewTabs.get()[0]!.target
    act(() => openPreview({ ...renamed, previewKind: 'video' }))
    rendered.rerender(pane())

    expect($previewTabs.get()).toHaveLength(1)
    expect(rendered.container.querySelector('video')).toBeNull()
    expect(editor.dom.isConnected).toBe(true)
    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() =>
      expect(writes).toEqual([{ content: 'unsaved draft', path: '/workspace/note.mp4', profile: 'default' }])
    )
  })

  it('renders a sanitized HTML iframe in PreviewPane after renaming a remote .txt tab to .html', async () => {
    const htmlDataUrl = `data:text/html;base64,${btoa('<!doctype html><html><body><h1>Rendered After Rename</h1></body></html>')}`
    installFakeFs({
      onReadDataUrl: () => ({ dataUrl: htmlDataUrl }),
      onRename: async () => ({ ok: true, path: '/workspace/page.html' })
    })
    openFileTab('/workspace/page.txt')

    await executeFileRename('/workspace/page.txt', 'page.html')
    const renamedTab = $previewTabs.get()[0]!
    const rendered = render(<PreviewPane tabId={renamedTab.id} target={renamedTab.target} />)
    const iframe = rendered.container.querySelector('iframe[title="page.html"]')

    expect(iframe).toBeTruthy()
    expect(iframe?.getAttribute('srcdoc')).toContain('Rendered After Rename')
  })

  it('waits for an in-flight save to finish writing before executeFileRename moves the file', async () => {
    const saveReadGate = createDeferred()
    const { events, files } = installFakeFs({
      files: { '/workspace/note.txt': 'initial' },
      onReadText: async (_req, _path, readIndex) => {
        if (readIndex === 2) {
          events.push('save-read-start')
          await saveReadGate.promise
          events.push('save-read-end')
        }
      }
    })
    openFileTab('/workspace/note.txt')
    const { editor } = await renderEditorForTab()
    replaceEditorText(editor, 'saved before rename')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(events).toContain('save-read-start'))

    const renamePromise = executeFileRename('/workspace/note.txt', 'renamed.txt')
    await Promise.resolve()
    expect(events.some(event => event.startsWith('rename:'))).toBe(false)

    saveReadGate.resolve()
    await expect(renamePromise).resolves.toBe('/workspace/renamed.txt')

    expect(events.indexOf('write:/workspace/note.txt')).toBeGreaterThan(-1)
    expect(events.indexOf('rename:/workspace/note.txt->/workspace/renamed.txt')).toBeGreaterThan(
      events.indexOf('write:/workspace/note.txt')
    )
    expect(files.has('/workspace/note.txt')).toBe(false)
    expect(files.get('/workspace/renamed.txt')).toBe('saved before rename')
  })

  it('aborts a save started during a parent folder rename without recreating the old file, then saves to the new path', async () => {
    const renameGate = createDeferred()
    let renameStarted = false
    const { files, writes } = installFakeFs({
      files: { '/workspace/dir/note.txt': 'initial' },
      onRename: async () => {
        renameStarted = true
        await renameGate.promise
        const existing = files.get('/workspace/dir/note.txt')
        files.delete('/workspace/dir/note.txt')

        if (existing !== undefined) {
          files.set('/workspace/dir-v2/note.txt', existing)
        }

        return { ok: true, path: '/workspace/dir-v2' }
      }
    })
    openFileTab('/workspace/dir/note.txt')
    const { editor, rendered } = await renderEditorForTab()
    replaceEditorText(editor, 'draft during rename')

    const renamePromise = executeFileRename('/workspace/dir', 'dir-v2')
    await vi.waitFor(() => expect(renameStarted).toBe(true))

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    renameGate.resolve()
    await expect(renamePromise).resolves.toBe('/workspace/dir-v2')

    rendered.rerender(<LocalFilePreview reloadKey={0} target={$previewTabs.get()[0]!.target} />)
    await screen.findByText(/renamed while saving/i)

    expect(writes).toEqual([])
    expect(files.has('/workspace/dir/note.txt')).toBe(false)
    expect(editor.dom.isConnected).toBe(true)
    expect(editor.state.doc.toString()).toBe('draft during rename')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await screen.findByRole('button', { name: 'Edit' })
    expect(writes).toEqual([{ content: 'draft during rename', path: '/workspace/dir-v2/note.txt', profile: 'default' }])
    expect(files.has('/workspace/dir/note.txt')).toBe(false)
  })

  it('aborts a pending save if retargetPreviewTabsForRename fires directly while readTextPreview is awaiting', async () => {
    const readGate = createDeferred()
    let readBlocked = false
    const { files, writes } = installFakeFs({
      files: { '/workspace/direct.txt': 'initial' },
      onReadText: async (_req, _path, readIndex) => {
        if (readIndex === 2) {
          readBlocked = true
          await readGate.promise
        }
      }
    })
    openFileTab('/workspace/direct.txt')
    const { editor, rendered } = await renderEditorForTab()
    replaceEditorText(editor, 'direct draft')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(readBlocked).toBe(true))

    files.delete('/workspace/direct.txt')
    files.set('/workspace/direct-renamed.txt', 'initial')
    act(() => {
      retargetPreviewTabsForRename('/workspace/direct.txt', '/workspace/direct-renamed.txt', {
        connectionId: 'gateway-a',
        profile: 'default'
      })
    })
    rendered.rerender(<LocalFilePreview reloadKey={0} target={$previewTabs.get()[0]!.target} />)

    readGate.resolve()
    await screen.findByText(/renamed while saving/i)

    expect(writes).toEqual([])
    expect(files.has('/workspace/direct.txt')).toBe(false)
    expect(editor.dom.isConnected).toBe(true)
    expect(editor.state.doc.toString()).toBe('direct draft')
  })

  it('does not abort Gateway B same-path save when Gateway A switched-away rename completes', async () => {
    const renameGate = createDeferred()
    const readGate = createDeferred()
    let renameStarted = false
    let readBlocked = false
    const { writes } = installFakeFs({
      files: { '/workspace/shared.txt': 'initial-b' },
      onReadText: async (_req, _path, readIndex) => {
        if (readIndex === 2) {
          readBlocked = true
          await readGate.promise
        }
      },
      onRename: async () => {
        renameStarted = true
        await renameGate.promise

        return { ok: true, path: '/workspace/shared-renamed.txt' }
      }
    })
    openFileTab('/workspace/shared.txt', 'sess-a', 'gateway-a')
    const renameA = executeFileRename('/workspace/shared.txt', 'shared-renamed.txt')
    await vi.waitFor(() => expect(renameStarted).toBe(true))

    activateConnection({ connectionId: 'gateway-b', mode: 'remote', profile: 'default' } as HermesConnection)
    openFileTab('/workspace/shared.txt', 'sess-b', 'gateway-b')
    const tabBIndex = $previewTabs.get().findIndex(tab => tab.connectionId === 'gateway-b')
    const { editor } = await renderEditorForTab(tabBIndex)
    replaceEditorText(editor, 'updated-b')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(readBlocked).toBe(true))

    renameGate.resolve()
    await expect(renameA).resolves.toBe('/workspace/shared-renamed.txt')
    expect($previewTabs.get().find(tab => tab.connectionId === 'gateway-a')?.target.path).toBe(
      '/workspace/shared-renamed.txt'
    )

    readGate.resolve()
    await screen.findByRole('button', { name: 'Edit' })
    expect(writes).toEqual([{ content: 'updated-b', path: '/workspace/shared.txt', profile: 'default' }])
  })

  it('serializes identical filesystem request routes across a preview-only profile switch', async () => {
    const renameGate = createDeferred()
    let renameStarted = false
    const { writes } = installFakeFs({
      files: { '/workspace/shared.txt': 'initial' },
      onRename: async () => {
        renameStarted = true
        await renameGate.promise

        return { ok: true, path: '/workspace/shared-moved.txt' }
      }
    })

    setPreviewScope('work')
    $previewTabs.set([])
    activateConnection({ connectionId: 'gateway-a', mode: 'remote' } as HermesConnection, null)
    openFileTab('/workspace/shared.txt')
    const sameRouteRename = executeFileRename('/workspace/shared.txt', 'shared-moved.txt')
    await vi.waitFor(() => expect(renameStarted).toBe(true))

    setPreviewScope('personal')
    $previewTabs.set([])
    openFileTab('/workspace/shared.txt')
    const { editor } = await renderEditorForTab()
    replaceEditorText(editor, 'stale-same-route')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    renameGate.resolve()
    await expect(sameRouteRename).resolves.toBe('/workspace/shared-moved.txt')

    await screen.findByText(/renamed while saving/i)
    expect(writes).toEqual([])
  })

  it('keeps genuinely distinct request profiles independent during concurrent rename and save', async () => {
    const renameGate = createDeferred()
    const readGate = createDeferred()
    let renameStarted = false
    let readBlocked = false
    const { writes } = installFakeFs({
      files: { '/workspace/shared.txt': 'initial' },
      onReadText: async (req, _path, readIndex) => {
        if (req.profile === 'personal' && readIndex === 2) {
          readBlocked = true
          await readGate.promise
        }
      },
      onRename: async () => {
        renameStarted = true
        await renameGate.promise

        return { ok: true, path: '/workspace/shared-work-v2.txt' }
      }
    })

    setPreviewScope('work')
    $previewTabs.set([])
    activateConnection({ connectionId: 'gateway-a', mode: 'remote', profile: 'work' } as HermesConnection, 'work')
    openFileTab('/workspace/shared.txt')
    const workRename = executeFileRename('/workspace/shared.txt', 'shared-work-v2.txt')
    await vi.waitFor(() => expect(renameStarted).toBe(true))

    setPreviewScope('personal')
    $previewTabs.set([])
    activateConnection({ connectionId: 'gateway-a', mode: 'remote', profile: 'personal' } as HermesConnection, 'personal')
    openFileTab('/workspace/shared.txt')
    const { editor } = await renderEditorForTab()
    replaceEditorText(editor, 'saved-personal')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(readBlocked).toBe(true))

    renameGate.resolve()
    await expect(workRename).resolves.toBe('/workspace/shared-work-v2.txt')

    readGate.resolve()
    await screen.findByRole('button', { name: 'Edit' })
    expect(writes).toEqual([{ content: 'saved-personal', path: '/workspace/shared.txt', profile: 'personal' }])
  })

  it('includes keystrokes typed during conflict read and keeps editor dirty if typed during write', async () => {
    const readGate = createDeferred()
    const writeGate = createDeferred()
    let readBlocked = false
    let writeBlocked = false
    const { writes } = installFakeFs({
      files: { '/workspace/live.txt': 'initial' },
      onReadText: async (_req, _path, readIndex) => {
        if (readIndex === 2) {
          readBlocked = true
          await readGate.promise
        }
      },
      onWriteText: async () => {
        writeBlocked = true
        await writeGate.promise
      }
    })
    openFileTab('/workspace/live.txt')
    const { editor } = await renderEditorForTab()
    replaceEditorText(editor, 'before-read')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(readBlocked).toBe(true))

    replaceEditorText(editor, 'typed-during-read')
    readGate.resolve()
    await vi.waitFor(() => expect(writeBlocked).toBe(true))

    replaceEditorText(editor, 'typed-during-write')
    writeGate.resolve()

    await vi.waitFor(() =>
      expect(writes).toEqual([{ content: 'typed-during-read', path: '/workspace/live.txt', profile: 'default' }])
    )
    expect(editor.dom.isConnected).toBe(true)
    expect(editor.state.doc.toString()).toBe('typed-during-write')
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
  })

  it('aborts save before writeDesktopFileText if a session owner profile resolves differently mid-read', async () => {
    const readGate = createDeferred()
    let readBlocked = false
    let resolvedOwner: { connectionId?: string; profile?: string } | null = null
    setSessionOwnerResolver(id => (id === 'sess-late' ? resolvedOwner : null))

    const { writes } = installFakeFs({
      files: { '/workspace/late.txt': 'initial' },
      onReadText: async (_req, _path, readIndex) => {
        if (readIndex === 2) {
          readBlocked = true
          await readGate.promise
        }
      }
    })
    openFileTab('/workspace/late.txt', 'sess-late')
    const { editor } = await renderEditorForTab(0, 'sess-late')
    replaceEditorText(editor, 'late-owner-edit')

    fireEvent.click(screen.getByRole('button', { name: /Save/ }))
    await vi.waitFor(() => expect(readBlocked).toBe(true))

    resolvedOwner = { connectionId: 'gateway-a', profile: 'work' }
    readGate.resolve()

    await screen.findByText(/original connection/i)
    expect(writes).toEqual([])
  })
})
