import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type { HermesApiRequest, HermesConnection } from '@/global'
import { executeFileRename } from '@/store/file-actions'
import { $previewTabs, openPreview, retargetPreviewTabsForRename } from '@/store/preview'
import { $connection } from '@/store/session'

import { LocalFilePreview } from './preview-file'
import { PreviewPane } from './preview-pane'

vi.mock('@/components/chat/shiki-highlighter', () => ({
  LazyShiki: ({ code }: { code: string }) => <pre>{code}</pre>
}))

it.each(['connection', 'profile', 'local', 'api-route'] as const)(
  'never retargets a pending preview save after a %s switch and permits retry on its owner',
  async destination => {
    const directory = await mkdtemp(path.join(tmpdir(), 'hermes-save-scope-'))
    const originFile = path.join(directory, 'origin.txt')
    const otherFile = path.join(directory, 'other.txt')
    const logicalPath = '/workspace/note.txt'
    const origin = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection

    const other = {
      connectionId:
        destination === 'connection' || destination === 'api-route'
          ? 'gateway-b'
          : destination === 'local'
            ? 'local'
            : 'gateway-a',
      mode: destination === 'local' ? 'local' : 'remote',
      profile: destination === 'profile' ? 'other' : 'default'
    } as HermesConnection

    const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)
    let releaseRead!: () => void

    const pendingRead = new Promise<void>(resolve => {
      releaseRead = resolve
    })

    let originReads = 0
    let validationStarted!: () => void

    const started = new Promise<void>(resolve => {
      validationStarted = resolve
    })

    const writes: string[] = []

    const read = async (file: string) => ({
      path: logicalPath,
      text: await readFile(file, 'utf8'),
      binary: false,
      truncated: false
    })

    const write = async (file: string, content: string) => {
      writes.push(file)
      await writeFile(file, content)

      return { path: logicalPath }
    }

    const activate = (connection: HermesConnection) => {
      $connection.set(connection)
      setApiRequestConnection(connection.connectionId ?? null)
      setApiRequestProfile(connection.profile ?? null)
    }

    try {
      await writeFile(originFile, 'origin baseline')
      await writeFile(otherFile, 'unrelated valuable contents')
      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          const file =
            request.connectionId === origin.connectionId && request.profile === origin.profile ? originFile : otherFile

          if (request.path.startsWith('/api/fs/read-text?')) {
            const snapshot = await read(file)

            if (file === originFile && ++originReads === 2) {
              validationStarted()
              await pendingRead
            }

            return snapshot
          }

          if (request.path === '/api/fs/write-text') {
            return write(file, (request.body as { content: string }).content)
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        },
        readFileText: () => read(otherFile),
        writeTextFile: (_file: string, content: string) => write(otherFile, content)
      })
      Object.defineProperties(Range.prototype, {
        getClientRects: { configurable: true, value: () => [] },
        getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
      })
      activate(origin)

      const rendered = render(
        <LocalFilePreview
          reloadKey={0}
          target={{
            kind: 'file',
            label: 'note.txt',
            path: logicalPath,
            previewKind: 'text',
            source: logicalPath,
            url: `file://${logicalPath}`
          }}
        />
      )

      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'draft for origin' } }))
      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await started

      await act(async () => {
        if (destination === 'api-route') {
          setApiRequestConnection(other.connectionId ?? null)
        } else {
          activate(other)
        }

        releaseRead()
      })
      await screen.findByText(/original connection/)
      expect(await readFile(otherFile, 'utf8')).toBe('unrelated valuable contents')
      expect(writes).toEqual([])
      expect(editor.dom.isConnected).toBe(true)
      expect(editor.state.doc.toString()).toBe('draft for origin')

      // Save is still refused when invoked after the switch.
      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await screen.findByText(/original connection/)
      expect(writes).toEqual([])

      await act(async () => activate(origin))

      if (destination === 'connection') {
        // An Overwrite decision belongs to the same owner as the conflict.
        await writeFile(originFile, 'external edit at origin')
        fireEvent.click(screen.getByRole('button', { name: /Save/ }))
        await screen.findByRole('button', { name: /Overwrite/ })
        await act(async () => activate(other))
        fireEvent.click(screen.getByRole('button', { name: /Overwrite/ }))
        await screen.findByText(/original connection/)
        expect(writes).toEqual([])
        expect(await readFile(otherFile, 'utf8')).toBe('unrelated valuable contents')
        await act(async () => activate(origin))
        fireEvent.click(screen.getByRole('button', { name: /Overwrite/ }))
      } else {
        fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      }

      await screen.findByRole('button', { name: 'Edit' })
      expect(writes).toEqual([originFile])
      expect(await readFile(originFile, 'utf8')).toBe('draft for origin')
      expect(await readFile(otherFile, 'utf8')).toBe('unrelated valuable contents')
    } finally {
      releaseRead()
      cleanup()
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

      await rm(directory, { recursive: true, force: true })
    }
  }
)

it('preserves an unsaved draft and baseline across an in-place rename and saves to the new path', async () => {
  const origin = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection
  const files = new Map<string, string>([['/workspace/note.txt', 'initial baseline']])
  const writes: Array<{ content: string; path: string }> = []
  const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

  try {
    vi.stubGlobal('hermesDesktop', {
      api: async (request: HermesApiRequest) => {
        if (request.path.startsWith('/api/fs/read-text?')) {
          const requestedPath = new URL(request.path, 'http://localhost').searchParams.get('path') || ''
          const text = files.get(requestedPath)

          if (text === undefined) {
            throw new Error(`404: Path not found: ${requestedPath}`)
          }

          return { binary: false, path: requestedPath, text, truncated: false }
        }

        if (request.path === '/api/fs/write-text') {
          const body = request.body as { content: string; path: string }
          writes.push(body)
          files.set(body.path, body.content)

          return { path: body.path }
        }

        if (request.path.startsWith('/api/fs/git-root?')) {
          return { root: null }
        }

        throw new Error(`Unexpected request: ${request.path}`)
      }
    })
    Object.defineProperties(Range.prototype, {
      getClientRects: { configurable: true, value: () => [] },
      getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
    })

    $connection.set(origin)
    setApiRequestConnection('gateway-a')
    setApiRequestProfile('default')
    $previewTabs.set([])

    openPreview({
      kind: 'file',
      label: 'note.txt',
      language: 'text',
      path: '/workspace/note.txt',
      previewKind: 'text',
      source: '/workspace/note.txt',
      url: 'file:///workspace/note.txt'
    })

    const initialTab = $previewTabs.get()[0]!
    const rendered = render(<LocalFilePreview reloadKey={0} target={initialTab.target} />)

    fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
    const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
    act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'unsaved draft before rename' } }))

    // Trigger an external disk modification while editing so conflict banner appears,
    // then rename in place and verify the conflict Overwrite/Reload prompt survives (A2).
    files.set('/workspace/note.txt', 'external agent edit')
    rendered.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={initialTab.target} />)
    await screen.findByRole('button', { name: 'Overwrite' })

    // Simulate backend rename + store retarget while the user is still editing.
    files.delete('/workspace/note.txt')
    files.set('/workspace/renamed-note.txt', 'external agent edit')
    act(() => {
      retargetPreviewTabsForRename('/workspace/note.txt', '/workspace/renamed-note.txt', {
        connectionId: 'gateway-a',
        profile: 'default'
      })
    })
    const renamedTab = $previewTabs.get()[0]!
    rendered.rerender(<LocalFilePreview autoReloadKey={1} reloadKey={0} target={renamedTab.target} />)

    // Editor must stay mounted with both the unsaved draft and the disk-conflict choice intact.
    expect(editor.dom.isConnected).toBe(true)
    expect(editor.state.doc.toString()).toBe('unsaved draft before rename')
    expect(screen.getByRole('button', { name: 'Overwrite' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Overwrite' }))
    await screen.findByRole('button', { name: 'Edit' })

    expect(writes).toEqual([{ content: 'unsaved draft before rename', path: '/workspace/renamed-note.txt' }])
    expect(files.has('/workspace/note.txt')).toBe(false)
    expect(files.get('/workspace/renamed-note.txt')).toBe('unsaved draft before rename')
  } finally {
    cleanup()
    $previewTabs.set([])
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
  }
})

it('renders a sanitized HTML iframe in PreviewPane after renaming a remote .txt tab to .html', async () => {
  const origin = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection
  const htmlDataUrl = `data:text/html;base64,${btoa('<!doctype html><html><body><h1>Rendered After Rename</h1></body></html>')}`

  try {
    vi.stubGlobal('hermesDesktop', {
      api: async (request: HermesApiRequest) => {
        if (request.path === '/api/fs/rename') {
          return { ok: true, path: '/workspace/page.html' }
        }

        if (request.path.startsWith('/api/fs/read-data-url?')) {
          return { dataUrl: htmlDataUrl }
        }

        throw new Error(`Unexpected request: ${request.path}`)
      }
    })
    $connection.set(origin)
    setApiRequestConnection('gateway-a')
    setApiRequestProfile('default')
    $previewTabs.set([])

    openPreview({
      kind: 'file',
      label: 'page.txt',
      language: 'text',
      path: '/workspace/page.txt',
      previewKind: 'text',
      source: '/workspace/page.txt',
      url: 'file:///workspace/page.txt'
    })

    await executeFileRename('/workspace/page.txt', 'page.html')
    const renamedTab = $previewTabs.get()[0]!
    const rendered = render(<PreviewPane tabId={renamedTab.id} target={renamedTab.target} />)
    const iframe = rendered.container.querySelector('iframe[title="page.html"]')

    expect(iframe).toBeTruthy()
    expect(iframe?.getAttribute('srcdoc')).toContain('Rendered After Rename')
  } finally {
    cleanup()
    $previewTabs.set([])
    vi.unstubAllGlobals()
    $connection.set(null)
    setApiRequestConnection(null)
    setApiRequestProfile(null)
  }
})

it('coordinates concurrent save and rename so neither recreates the old file nor loses edits', async () => {
  const origin = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection
  const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })

  try {
    // Scenario 1: Save starts first (readTextPreview pending), then executeFileRename runs while save is in flight.
    // executeFileRename must wait for the save to finish writing the original path before renaming it.
    {
      const files = new Map<string, string>([['/workspace/note.txt', 'initial']])
      const events: string[] = []
      let readCount = 0
      let releaseSaveRead!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path.startsWith('/api/fs/read-text?')) {
            const requestedPath = new URL(request.path, 'http://localhost').searchParams.get('path') || ''
            readCount += 1

            // Second read is saveEdit's conflict-check read; hold it open while rename arrives.
            if (readCount === 2) {
              events.push('save-read-start')
              await new Promise<void>(resolve => {
                releaseSaveRead = resolve
              })
              events.push('save-read-end')
            }

            const text = files.get(requestedPath)

            if (text === undefined) {
              throw new Error(`404: Path not found: ${requestedPath}`)
            }

            return { binary: false, path: requestedPath, text, truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            events.push(`write:${body.path}`)
            files.set(body.path, body.content)

            return { path: body.path }
          }

          if (request.path === '/api/fs/rename') {
            const body = request.body as { name: string; path: string }
            const nextPath = `/workspace/${body.name}`
            events.push(`rename:${body.path}->${nextPath}`)
            const existing = files.get(body.path)

            if (existing !== undefined) {
              files.delete(body.path)
              files.set(nextPath, existing)
            }

            return { ok: true, path: nextPath }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      $connection.set(origin)
      setApiRequestConnection('gateway-a')
      setApiRequestProfile('default')
      $previewTabs.set([])
      openPreview({
        kind: 'file',
        label: 'note.txt',
        language: 'text',
        path: '/workspace/note.txt',
        previewKind: 'text',
        source: '/workspace/note.txt',
        url: 'file:///workspace/note.txt'
      })

      const tab = $previewTabs.get()[0]!
      const rendered = render(<LocalFilePreview reloadKey={0} target={tab.target} />)
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'saved before rename' } }))

      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await vi.waitFor(() => expect(events).toContain('save-read-start'))

      const renamePromise = executeFileRename('/workspace/note.txt', 'renamed.txt')
      await Promise.resolve()
      // Rename must not have executed while save holds the file lock.
      expect(events.some(event => event.startsWith('rename:'))).toBe(false)

      releaseSaveRead()
      await expect(renamePromise).resolves.toBe('/workspace/renamed.txt')

      expect(events.indexOf('write:/workspace/note.txt')).toBeGreaterThan(-1)
      expect(events.indexOf('rename:/workspace/note.txt->/workspace/renamed.txt')).toBeGreaterThan(
        events.indexOf('write:/workspace/note.txt')
      )
      expect(files.has('/workspace/note.txt')).toBe(false)
      expect(files.get('/workspace/renamed.txt')).toBe('saved before rename')
      cleanup()
    }

    // Scenario 2: Parent folder rename starts first (in flight), then Save clicks before rename settles.
    // Save must wait for rename, abort without writing the old path, keep the draft + error visible,
    // and succeed cleanly on a follow-up Save to the new path.
    {
      const files = new Map<string, string>([['/workspace/dir/note.txt', 'initial']])
      const writes: Array<{ content: string; path: string }> = []
      let releaseRename!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path.startsWith('/api/fs/read-text?')) {
            const requestedPath = new URL(request.path, 'http://localhost').searchParams.get('path') || ''
            const text = files.get(requestedPath)

            if (text === undefined) {
              throw new Error(`404: Path not found: ${requestedPath}`)
            }

            return { binary: false, path: requestedPath, text, truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            writes.push(body)
            files.set(body.path, body.content)

            return { path: body.path }
          }

          if (request.path === '/api/fs/rename') {
            await new Promise<void>(resolve => {
              releaseRename = resolve
            })
            const existing = files.get('/workspace/dir/note.txt')
            files.delete('/workspace/dir/note.txt')

            if (existing !== undefined) {
              files.set('/workspace/dir-v2/note.txt', existing)
            }

            return { ok: true, path: '/workspace/dir-v2' }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      $connection.set(origin)
      setApiRequestConnection('gateway-a')
      setApiRequestProfile('default')
      $previewTabs.set([])
      openPreview({
        kind: 'file',
        label: 'note.txt',
        language: 'text',
        path: '/workspace/dir/note.txt',
        previewKind: 'text',
        source: '/workspace/dir/note.txt',
        url: 'file:///workspace/dir/note.txt'
      })

      const tab = $previewTabs.get()[0]!
      const rendered = render(<LocalFilePreview reloadKey={0} target={tab.target} />)
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'draft during rename' } }))

      const renamePromise = executeFileRename('/workspace/dir', 'dir-v2')
      await vi.waitFor(() => expect(releaseRename).toBeTypeOf('function'))

      // User clicks Save while the parent folder rename is still in flight.
      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      releaseRename()
      await expect(renamePromise).resolves.toBe('/workspace/dir-v2')

      // Rerender with the retargeted tab and confirm the stale save aborted cleanly without writing the old path.
      const renamedTab = $previewTabs.get()[0]!
      rendered.rerender(<LocalFilePreview reloadKey={0} target={renamedTab.target} />)
      await screen.findByText(/renamed while saving/i)

      expect(writes).toEqual([])
      expect(files.has('/workspace/dir/note.txt')).toBe(false)
      expect(editor.dom.isConnected).toBe(true)
      expect(editor.state.doc.toString()).toBe('draft during rename')

      // Follow-up Save now writes cleanly to the renamed path.
      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await screen.findByRole('button', { name: 'Edit' })
      expect(writes).toEqual([{ content: 'draft during rename', path: '/workspace/dir-v2/note.txt' }])
      expect(files.has('/workspace/dir/note.txt')).toBe(false)
      cleanup()
    }

    // Scenario 3: Direct retargetPreviewTabsForRename while saveEdit's readTextPreview is pending (bypassing
    // executeFileRename). Even when readTextPreview 404s, saveEdit must not write to the old path.
    {
      const files = new Map<string, string>([['/workspace/direct.txt', 'initial']])
      const writes: Array<{ content: string; path: string }> = []
      let readCount = 0
      let releaseSaveRead!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path.startsWith('/api/fs/read-text?')) {
            const requestedPath = new URL(request.path, 'http://localhost').searchParams.get('path') || ''
            readCount += 1

            if (readCount === 2) {
              await new Promise<void>(resolve => {
                releaseSaveRead = resolve
              })
            }

            const text = files.get(requestedPath)

            if (text === undefined) {
              throw new Error(`404: Path not found: ${requestedPath}`)
            }

            return { binary: false, path: requestedPath, text, truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            writes.push(body)
            files.set(body.path, body.content)

            return { path: body.path }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      $connection.set(origin)
      setApiRequestConnection('gateway-a')
      setApiRequestProfile('default')
      $previewTabs.set([])
      openPreview({
        kind: 'file',
        label: 'direct.txt',
        language: 'text',
        path: '/workspace/direct.txt',
        previewKind: 'text',
        source: '/workspace/direct.txt',
        url: 'file:///workspace/direct.txt'
      })

      const tab = $previewTabs.get()[0]!
      const rendered = render(<LocalFilePreview reloadKey={0} target={tab.target} />)
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'direct draft' } }))

      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await vi.waitFor(() => expect(releaseSaveRead).toBeTypeOf('function'))

      // File is moved + tab retargeted while saveEdit's conflict read is pending.
      files.delete('/workspace/direct.txt')
      files.set('/workspace/direct-renamed.txt', 'initial')
      act(() => {
        retargetPreviewTabsForRename('/workspace/direct.txt', '/workspace/direct-renamed.txt', {
          connectionId: 'gateway-a',
          profile: 'default'
        })
      })
      rendered.rerender(<LocalFilePreview reloadKey={0} target={$previewTabs.get()[0]!.target} />)

      releaseSaveRead()
      await screen.findByText(/renamed while saving/i)

      expect(writes).toEqual([])
      expect(files.has('/workspace/direct.txt')).toBe(false)
      expect(editor.dom.isConnected).toBe(true)
      expect(editor.state.doc.toString()).toBe('direct draft')
    }
  } finally {
    cleanup()
    $previewTabs.set([])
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
  }
})

it('isolates same-path saves across gateways and distinct request profiles while serializing identical routes', async () => {
  const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })

  try {
    // Scenario 4 (A3): Gateway A's switched-away rename completing while Gateway B saves its own
    // same-path file must NOT falsely abort Gateway B's save.
    {
      const filesB = new Map<string, string>([['/workspace/shared.txt', 'initial-b']])
      const writesB: Array<{ content: string; path: string }> = []
      let releaseRenameA!: () => void
      let readCountB = 0
      let releaseReadB!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path === '/api/fs/rename') {
            await new Promise<void>(resolve => {
              releaseRenameA = resolve
            })

            return { ok: true, path: '/workspace/shared-renamed.txt' }
          }

          if (request.path.startsWith('/api/fs/read-text?')) {
            readCountB += 1

            if (readCountB === 2) {
              await new Promise<void>(resolve => {
                releaseReadB = resolve
              })
            }

            return { binary: false, path: '/workspace/shared.txt', text: filesB.get('/workspace/shared.txt')!, truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            writesB.push(body)
            filesB.set(body.path, body.content)

            return { path: body.path }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      $connection.set({ connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection)
      setApiRequestConnection('gateway-a')
      setApiRequestProfile('default')
      $previewTabs.set([])
      openPreview(
        {
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        },
        'sess-a',
        null,
        'default',
        'gateway-a'
      )
      const renameA = executeFileRename('/workspace/shared.txt', 'shared-renamed.txt')
      await vi.waitFor(() => expect(releaseRenameA).toBeTypeOf('function'))

      // Switch to Gateway B and begin saving Gateway B's own `/workspace/shared.txt`.
      $connection.set({ connectionId: 'gateway-b', mode: 'remote', profile: 'default' } as HermesConnection)
      setApiRequestConnection('gateway-b')
      openPreview(
        {
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        },
        'sess-b',
        null,
        'default',
        'gateway-b'
      )
      const tabB = $previewTabs.get().find(tab => tab.connectionId === 'gateway-b')!
      const renderedB = render(<LocalFilePreview reloadKey={0} target={tabB.target} />)
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editorB = EditorView.findFromDOM(renderedB.container.querySelector('.cm-content')!)!
      act(() => editorB.dispatch({ changes: { from: 0, to: editorB.state.doc.length, insert: 'updated-b' } }))

      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await vi.waitFor(() => expect(releaseReadB).toBeTypeOf('function'))

      // Gateway A's rename finishes while Gateway B's conflict read is pending.
      releaseRenameA()
      await expect(renameA).resolves.toBe('/workspace/shared-renamed.txt')
      expect($previewTabs.get().find(tab => tab.connectionId === 'gateway-a')?.target.path).toBe(
        '/workspace/shared-renamed.txt'
      )

      // Gateway B's save must succeed cleanly.
      releaseReadB()
      await screen.findByRole('button', { name: 'Edit' })
      expect(writesB).toEqual([{ content: 'updated-b', path: '/workspace/shared.txt' }])
      cleanup()
    }

    // Scenario 4b (A7): Lock key follows the actual filesystem request route, NOT preview-scope buckets:
    // (a) Same request route across a preview-profile switch (`work` -> `personal` with no explicit profile
    //     on `$connection` or `sessionId`) MUST serialize so the save cannot recreate the renamed file.
    // (b) Genuinely different request profiles (`profile: 'work'` vs `profile: 'personal'`) MUST stay
    //     independent so `personal`'s save does not block on or abort because of `work`'s rename.
    {
      const { setPreviewScope } = await import('@/store/preview')
      const writes: Array<{ content: string; path: string; profile?: null | string }> = []
      let releaseSameRouteRename!: () => void
      let releaseDistinctRename!: () => void
      let readCountDistinct = 0
      let releaseDistinctRead!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path === '/api/fs/rename') {
            if (!request.profile) {
              await new Promise<void>(resolve => {
                releaseSameRouteRename = resolve
              })

              return { ok: true, path: '/workspace/shared-moved.txt' }
            }

            await new Promise<void>(resolve => {
              releaseDistinctRename = resolve
            })

            return { ok: true, path: '/workspace/shared-work-v2.txt' }
          }

          if (request.path.startsWith('/api/fs/read-text?')) {
            if (request.profile === 'personal') {
              readCountDistinct += 1

              if (readCountDistinct === 2) {
                await new Promise<void>(resolve => {
                  releaseDistinctRead = resolve
                })
              }
            }

            return { binary: false, path: '/workspace/shared.txt', text: 'initial', truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            writes.push({ ...body, profile: request.profile })

            return { path: body.path }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      try {
        // (a) Same request route across preview-only switch: must serialize & abort stale save.
        setPreviewScope('work')
        $previewTabs.set([])
        $connection.set({ connectionId: 'gateway-a', mode: 'remote' } as HermesConnection)
        setApiRequestConnection('gateway-a')
        setApiRequestProfile(null)
        openPreview({
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        })
        const sameRouteRename = executeFileRename('/workspace/shared.txt', 'shared-moved.txt')
        await vi.waitFor(() => expect(releaseSameRouteRename).toBeTypeOf('function'))

        setPreviewScope('personal')
        $previewTabs.set([])
        openPreview({
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        })
        const sameRouteRendered = render(<LocalFilePreview reloadKey={0} target={$previewTabs.get()[0]!.target} />)
        fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
        const sameRouteEditor = EditorView.findFromDOM(sameRouteRendered.container.querySelector('.cm-content')!)!
        act(() =>
          sameRouteEditor.dispatch({
            changes: { from: 0, to: sameRouteEditor.state.doc.length, insert: 'stale-same-route' }
          })
        )
        fireEvent.click(screen.getByRole('button', { name: /Save/ }))
        releaseSameRouteRename()
        await expect(sameRouteRename).resolves.toBe('/workspace/shared-moved.txt')
        await screen.findByText(/renamed while saving/i)
        expect(writes).toEqual([])
        cleanup()

        // (b) Genuinely different request profiles (`work` vs `personal`): must remain independent.
        setPreviewScope('work')
        $previewTabs.set([])
        $connection.set({ connectionId: 'gateway-a', mode: 'remote', profile: 'work' } as HermesConnection)
        setApiRequestConnection('gateway-a')
        setApiRequestProfile('work')
        openPreview({
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        })
        const distinctRename = executeFileRename('/workspace/shared.txt', 'shared-work-v2.txt')
        await vi.waitFor(() => expect(releaseDistinctRename).toBeTypeOf('function'))

        setPreviewScope('personal')
        $previewTabs.set([])
        $connection.set({ connectionId: 'gateway-a', mode: 'remote', profile: 'personal' } as HermesConnection)
        setApiRequestProfile('personal')
        openPreview({
          kind: 'file',
          label: 'shared.txt',
          language: 'text',
          path: '/workspace/shared.txt',
          previewKind: 'text',
          source: '/workspace/shared.txt',
          url: 'file:///workspace/shared.txt'
        })
        const personalRendered = render(<LocalFilePreview reloadKey={0} target={$previewTabs.get()[0]!.target} />)
        fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
        const personalEditor = EditorView.findFromDOM(personalRendered.container.querySelector('.cm-content')!)!
        act(() =>
          personalEditor.dispatch({
            changes: { from: 0, to: personalEditor.state.doc.length, insert: 'saved-personal' }
          })
        )

        // Personal's save must enter read-text immediately without blocking on work's rename.
        fireEvent.click(screen.getByRole('button', { name: /Save/ }))
        await vi.waitFor(() => expect(releaseDistinctRead).toBeTypeOf('function'))

        // Work's rename completes while personal's save is awaiting read-text.
        releaseDistinctRename()
        await expect(distinctRename).resolves.toBe('/workspace/shared-work-v2.txt')

        // Personal's save must still write cleanly.
        releaseDistinctRead()
        await screen.findByRole('button', { name: 'Edit' })
        expect(writes).toEqual([{ content: 'saved-personal', path: '/workspace/shared.txt', profile: 'personal' }])
      } finally {
        setPreviewScope('work')
        $previewTabs.set([])
        setPreviewScope('personal')
        $previewTabs.set([])
        setPreviewScope('default')
        $previewTabs.set([])
      }
    }
  } finally {
    cleanup()
    $previewTabs.set([])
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
  }
})

it('includes keystrokes typed during conflict read and keeps editor dirty if typed during write', async () => {
  const origin = { connectionId: 'gateway-a', mode: 'remote', profile: 'default' } as HermesConnection
  const rangeDescriptors = Object.getOwnPropertyDescriptors(Range.prototype)

  Object.defineProperties(Range.prototype, {
    getClientRects: { configurable: true, value: () => [] },
    getBoundingClientRect: { configurable: true, value: () => new DOMRect() }
  })

  try {
    // Scenario 5 (A4): Keystrokes typed during a slow conflict read are included in the write,
    // and keystrokes typed while the write itself is in flight keep the editor open and dirty.
    {
      const files = new Map<string, string>([['/workspace/live.txt', 'initial']])
      const writes: Array<{ content: string; path: string }> = []
      let readCount = 0
      let releaseRead!: () => void
      let releaseWrite!: () => void

      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path.startsWith('/api/fs/read-text?')) {
            readCount += 1

            if (readCount === 2) {
              await new Promise<void>(resolve => {
                releaseRead = resolve
              })
            }

            return { binary: false, path: '/workspace/live.txt', text: files.get('/workspace/live.txt')!, truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            await new Promise<void>(resolve => {
              releaseWrite = resolve
            })
            writes.push(body)
            files.set(body.path, body.content)

            return { path: body.path }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      $connection.set(origin)
      setApiRequestConnection('gateway-a')
      setApiRequestProfile('default')
      $previewTabs.set([])
      openPreview({
        kind: 'file',
        label: 'live.txt',
        language: 'text',
        path: '/workspace/live.txt',
        previewKind: 'text',
        source: '/workspace/live.txt',
        url: 'file:///workspace/live.txt'
      })

      const tab = $previewTabs.get()[0]!
      const rendered = render(<LocalFilePreview reloadKey={0} target={tab.target} />)
      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'before-read' } }))

      fireEvent.click(screen.getByRole('button', { name: /Save/ }))
      await vi.waitFor(() => expect(releaseRead).toBeTypeOf('function'))

      // Type while the conflict read is in flight — must be included in the write.
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'typed-during-read' } }))
      releaseRead()
      await vi.waitFor(() => expect(releaseWrite).toBeTypeOf('function'))

      // Type MORE while the write itself is in flight — editor must stay open & dirty instead of closing.
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'typed-during-write' } }))
      releaseWrite()

      await vi.waitFor(() => expect(writes).toEqual([{ content: 'typed-during-read', path: '/workspace/live.txt' }]))
      expect(editor.dom.isConnected).toBe(true)
      expect(editor.state.doc.toString()).toBe('typed-during-write')
      expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
      cleanup()
    }

    // Scenario 6 (A10): If a session's resolved owner profile appears/changes during the conflict read,
    // saveEdit aborts before writeDesktopFileText instead of writing to an unlocked request route.
    {
      const { setSessionOwnerResolver } = await import('@/api/client')
      const writes: Array<{ content: string; path: string }> = []
      let resolvedOwner: { connectionId?: string; profile?: string } | null = null
      let readCount = 0
      let releaseRead!: () => void

      setSessionOwnerResolver(id => (id === 'sess-late' ? resolvedOwner : null))
      vi.stubGlobal('hermesDesktop', {
        api: async (request: HermesApiRequest) => {
          if (request.path.startsWith('/api/fs/read-text?')) {
            readCount += 1

            if (readCount === 2) {
              await new Promise<void>(resolve => {
                releaseRead = resolve
              })
            }

            return { binary: false, path: '/workspace/late.txt', text: 'initial', truncated: false }
          }

          if (request.path === '/api/fs/write-text') {
            const body = request.body as { content: string; path: string }
            writes.push(body)

            return { path: body.path }
          }

          if (request.path.startsWith('/api/fs/git-root?')) {
            return { root: null }
          }

          throw new Error(`Unexpected request: ${request.path}`)
        }
      })

      try {
        $connection.set(origin)
        setApiRequestConnection('gateway-a')
        setApiRequestProfile('default')
        $previewTabs.set([])
        openPreview(
          {
            kind: 'file',
            label: 'late.txt',
            language: 'text',
            path: '/workspace/late.txt',
            previewKind: 'text',
            source: '/workspace/late.txt',
            url: 'file:///workspace/late.txt'
          },
          'sess-late'
        )
        const rendered = render(<LocalFilePreview reloadKey={0} sessionId="sess-late" target={$previewTabs.get()[0]!.target} />)
        fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
        const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
        act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'late-owner-edit' } }))

        fireEvent.click(screen.getByRole('button', { name: /Save/ }))
        await vi.waitFor(() => expect(releaseRead).toBeTypeOf('function'))

        // Previously unknown session owner resolves to a different profile while read is in flight.
        resolvedOwner = { connectionId: 'gateway-a', profile: 'work' }
        releaseRead()

        await screen.findByText(/original connection/i)
        expect(writes).toEqual([])
      } finally {
        setSessionOwnerResolver(null)
      }
    }
  } finally {
    cleanup()
    $previewTabs.set([])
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
  }
})
