// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { stageDroppedFilePath, useComposerActions } from '@/app/chat/hooks/use-composer-actions'
import { uploadComposerAttachment } from '@/app/session/hooks/use-prompt-actions'
import type { HermesStagedUpload } from '@/global'
import {
  $composerAttachments, clearSessionDraft, type ComposerAttachment, stashSessionDraft, takeSessionDraft
} from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $sessions } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

const source: HermesStagedUpload = {
  install_id: '11111111111111111111111111111111',
  path: '/srv/hermes/profiles/owner/uploads/web-123-notes.txt',
  profile_home: '/srv/hermes/profiles/owner'
}

const sourceName = source.path.split('/').pop()!
const refText = '@file:/srv/hermes/profiles/owner/attachments/web-123-notes.txt'
const file = () => new File(['payload'], 'notes.txt', { type: 'text/plain' })
const pastedText = 'Pasted notes\nこんにちは 🌍'

const rawAttachment = (path = source.path): ComposerAttachment => ({
  id: `file:${path}`, kind: 'file', label: path.split('/').pop() || path, path
})

const attached = () => ({ attached: true, ref_text: refText, uploaded: true })

async function installBrowser(withProvenance = true) {
  Reflect.deleteProperty(window, 'hermesDesktop')
  seedWebappSession('test-token')

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input), window.location.origin)

    if (url.pathname === '/api/chat/file-upload' && init?.method === 'POST') {
      return new Response(JSON.stringify({
        path: source.path,
        ...(withProvenance ? { staged_upload: source } : {})
      }))
    }

    if (url.pathname === '/api/fs/read-data-url') {
      return new Response(JSON.stringify({ dataUrl: 'data:text/plain;base64,cGF5bG9hZA==' }))
    }

    throw new Error(`Unexpected fetch: ${url}`)
  })

  vi.stubGlobal('fetch', fetchMock)
  expect(installBrowserDesktopBridge()).toBe(true)
  $connection.set(await window.hermesDesktop.getConnection('owner'))

  return fetchMock
}

afterEach(() => {
  cleanup()
  clearNotifications()
  $composerAttachments.set([])
  clearSessionDraft('staged-attachment-contract')
  $sessions.set([])
  $connection.set(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
  clearWebappSession()
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser staged attachment transport', () => {
  it('keeps the picked filename readable while retaining the exact staged source identity', async () => {
    await installBrowser()

    const { result } = renderHook(() => useComposerActions({
      activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn()
    }))

    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      Object.defineProperty(this, 'files', { configurable: true, value: [file()] })
      this.dispatchEvent(new Event('change'))
    })

    await act(async () => { await result.current.pickContextPaths('file') })
    const picked = $composerAttachments.get()[0]!

    expect(picked.label).toBe('notes.txt')
    expect(picked.path).toBe(source.path)
    expect(picked.stagedUpload).toEqual(source)
    stashSessionDraft('staged-attachment-contract', 'draft', [picked])
    expect(takeSessionDraft('staged-attachment-contract').attachments[0]?.label).toBe('notes.txt')
  })

  it.each(['picker', 'drop', 'paste', 'edit-message drop'] as const)(
    '%s sends provenance to the owning gateway without downloading or retransmitting bytes',
    async flow => {
      const fetchMock = await installBrowser()
      let attachment: ComposerAttachment

      if (flow === 'edit-message drop') {
        // This is the actual edit-composer chain; it bypasses the main chip store.
        const path = await stageDroppedFilePath({ file: file(), path: '' })
        attachment = rawAttachment(path)
      } else {
        const { result } = renderHook(() => useComposerActions({
          activeSessionId: null,
          currentCwd: '/workspace',
          requestGateway: vi.fn()
        }))

        if (flow === 'picker') {
          vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
            Object.defineProperty(this, 'files', { configurable: true, value: [file()] })
            this.dispatchEvent(new Event('change'))
          })
          await act(async () => { await result.current.pickContextPaths('file') })
        } else if (flow === 'paste') {
          await act(async () => { await result.current.attachPastedText(pastedText) })
        } else {
          await act(async () => { await result.current.attachDroppedItems([{ file: file(), path: '' }]) })
        }

        expect($composerAttachments.get()[0]?.stagedUpload).toEqual(source)
        // A restored draft must not rely on the browser bridge's transient map.
        stashSessionDraft('staged-attachment-contract', 'draft', $composerAttachments.get())
        attachment = takeSessionDraft('staged-attachment-contract').attachments[0]!
        window.hermesDesktop.getStagedFileForAttach = () => undefined
      }

      // The supplied requester can be an explicitly routed tile/edit owner.
      // Changing the foreground profile must not retarget the attachment.
      $connection.set({ ...$connection.get()!, profile: 'foreground-other' })
      const requestGateway = vi.fn(async () => attached() as never)

      const result = await uploadComposerAttachment(attachment, {
        backendCwd: '/workspace', remote: true, requestGateway,
        sessionId: 'owner-runtime', terminalBackend: 'docker'
      })

      expect(requestGateway).toHaveBeenCalledWith('file.attach', {
        name: attachment.label, session_id: 'owner-runtime', staged_upload: source
      })
      expect(result.refText).toBe(refText)
      expect(result.stagedUpload).toEqual(source)
      expect(fetchMock).toHaveBeenCalledTimes(1)
      const [input, init] = fetchMock.mock.calls[0]
      const uploadUrl = new URL(String(input))
      expect(uploadUrl.pathname).toBe('/api/chat/file-upload')
      expect(uploadUrl.searchParams.get('profile')).toBe('owner')

      if (flow === 'paste') {
        const uploadedFile = (init?.body as FormData | undefined)?.get('file') as File
        expect(uploadedFile.name).toMatch(/\.txt$/)
        expect(uploadedFile.type).toBe('text/plain')

        const uploadedText = await new Promise((resolve, reject) => {
          const reader = new FileReader()
          reader.onload = () => resolve(reader.result)
          reader.onerror = () => reject(reader.error)
          reader.readAsText(uploadedFile)
        })

        expect(uploadedText).toBe(pastedText)
      }
    }
  )

  it('keeps source ownership for multiple occurrences of the same staged path', async () => {
    const fetchMock = await installBrowser()
    await stageDroppedFilePath({ file: file(), path: '' })
    const requestGateway = vi.fn(async () => attached() as never)

    for (const sessionId of ['first-composer', 'second-composer']) {
      const result = await uploadComposerAttachment(rawAttachment(), {
        remote: true, requestGateway, sessionId
      })

      expect(result.stagedUpload).toEqual(source)
    }

    expect(requestGateway).toHaveBeenCalledTimes(2)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it('retains the legacy byte transport when an older upload endpoint supplies only a path', async () => {
    const fetchMock = await installBrowser(false)
    const path = await stageDroppedFilePath({ file: file(), path: '' })
    const requestGateway = vi.fn(async () => attached() as never)
    await uploadComposerAttachment(rawAttachment(path), {
      remote: true, requestGateway, sessionId: 'runtime'
    })
    expect(requestGateway).toHaveBeenCalledWith('file.attach', {
      name: sourceName, path, session_id: 'runtime', data_url: 'data:text/plain;base64,cGF5bG9hZA=='
    })
    expect(fetchMock).toHaveBeenCalledTimes(2)
  })

  it('retries a failed attach from the same source without another upload or download', async () => {
    const fetchMock = await installBrowser()
    const path = await stageDroppedFilePath({ file: file(), path: '' })
    const attachment = { ...rawAttachment(path), stagedUpload: source }

    const requestGateway = vi.fn()
      .mockRejectedValueOnce(new Error('temporary write failure'))
      .mockResolvedValueOnce(attached())

    const opts = { remote: true, requestGateway, sessionId: 'runtime' }
    await expect(uploadComposerAttachment(attachment, opts)).rejects.toThrow('temporary write failure')
    expect(attachment.stagedUpload).toEqual(source)
    expect(attachment.attachedSessionId).toBeUndefined()
    await expect(uploadComposerAttachment(attachment, opts)).resolves.toMatchObject({ refText })
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(requestGateway.mock.calls.every(([, params]) => params.staged_upload === source)).toBe(true)
  })

  it('keeps provenance through the existing session-not-found recovery', async () => {
    const fetchMock = await installBrowser()
    await stageDroppedFilePath({ file: file(), path: '' })
    $sessions.set([{ id: 'stored-upload-recovery', profile: 'owner' }] as never)
    let first = true

    const requestGateway = vi.fn(async (method: string) => {
      if (method === 'session.resume') { return { session_id: 'new-runtime' } as never }

      if (first) { first = false; throw new Error('session not found') }

      return attached() as never
    })

    const recovered = vi.fn()

    const result = await uploadComposerAttachment(rawAttachment(), {
      remote: true, requestGateway, sessionId: 'old-runtime', storedSessionId: 'stored-upload-recovery',
      onSessionRecovered: recovered
    })

    expect(result.attachedSessionId).toBe('new-runtime')
    expect(recovered).toHaveBeenCalledWith('new-runtime')
    expect(requestGateway).toHaveBeenLastCalledWith('file.attach', {
      name: sourceName, session_id: 'new-runtime', staged_upload: source
    })
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it.each(['another Hermes backend', 'Profile not found'])(
    'does not replace an authoritative %s rejection with a byte-upload fallback',
    async message => {
      const fetchMock = await installBrowser()
      await stageDroppedFilePath({ file: file(), path: '' })
      const requestGateway = vi.fn().mockRejectedValue(new Error(message))
      await expect(uploadComposerAttachment(rawAttachment(), {
        remote: true, requestGateway, sessionId: 'runtime'
      })).rejects.toThrow(message)
      expect(requestGateway).toHaveBeenCalledTimes(1)
      expect(fetchMock).toHaveBeenCalledTimes(1)
    }
  )

  // Behind nginx's default 1 MiB client_max_body_size a pick or paste gets
  // nginx's HTML 413 page, and a down backend a proxy's 502: neither is JSON.
  it.each([
    {
      body: '<html><head><title>413 Request Entity Too Large</title></head><body>nginx</body></html>',
      message: /\(413\).*larger than/,
      status: 413
    },
    { body: '<html><body><h1>502 Bad Gateway</h1></body></html>', message: /\(502\)/, status: 502 },
    { body: JSON.stringify({ detail: 'Upload request is too large' }), message: /^Upload request is too large$/, status: 413 }
  ])('reports a $status upload failure from its status or server detail', async ({ body, message, status }) => {
    seedWebappSession('test-token')
    vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { status })))
    expect(installBrowserDesktopBridge()).toBe(true)

    for (const stage of [
      () => window.hermesDesktop.stageFileForAttach!(file()),
      () => window.hermesDesktop.savePastedText(pastedText)
    ]) {
      const failure: unknown = await stage().catch((error: unknown) => error)
      expect(failure).toBeInstanceOf(Error)
      expect(failure).not.toBeInstanceOf(SyntaxError)
      expect((failure as Error).message).toMatch(message)
    }
  })

  it('names the staging failure in the drop warning instead of a bare "Could not attach"', async () => {
    seedWebappSession('test-token')
    const nginx413 = '<html><head><title>413 Request Entity Too Large</title></head><body>nginx</body></html>'
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(nginx413, { status: 413 }))
    )
    expect(installBrowserDesktopBridge()).toBe(true)

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    let attached = true

    await act(async () => {
      attached = await result.current.attachDroppedItems([{ file: file(), path: '' }])
    })

    expect(attached).toBe(false)
    expect($composerAttachments.get()).toEqual([])
    expect($notifications.get()).toEqual([
      expect.objectContaining({
        kind: 'warning',
        message: expect.stringMatching(/notes\.txt.*\(413\): the file is larger than the server or a proxy/)
      })
    ])
  })

  it.each([
    ['logo.svg', 'image/svg+xml'],
    ['favicon.ico', 'image/x-icon'],
    ['scan.tiff', 'image/tiff'],
    ['take.caf', 'audio/x-caf']
  ])('stages %s as a regular file with a server receipt, never a blob URL', async (name, type) => {
    const fetchMock = await installBrowser()
    const createObjectURL = vi.spyOn(URL, 'createObjectURL')
    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    await act(async () => {
      await result.current.attachDroppedItems([{ file: new File(['payload'], name, { type }), path: '' }])
    })

    const [attachment] = $composerAttachments.get()
    expect(attachment).toMatchObject({ kind: 'file', label: name, path: source.path, stagedUpload: source })
    const requestGateway = vi.fn(async () => attached() as never)
    await uploadComposerAttachment(attachment!, { requestGateway, sessionId: 'owner-runtime', remote: true })
    expect(requestGateway).toHaveBeenCalledWith('file.attach', { name, session_id: 'owner-runtime', staged_upload: source })
    expect(fetchMock).toHaveBeenCalledOnce()
    expect(createObjectURL).not.toHaveBeenCalled()
  })

  it('refuses an unsupported image-only blob instead of attaching an unreadable URL', async () => {
    const fetchMock = await installBrowser()
    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:http://127.0.0.1:9120/image')
    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    let attached = true
    await act(async () => {
      attached = await result.current.attachImageBlob(new Blob([new Uint8Array([0, 0, 1, 0])], { type: 'image/x-icon' }))
    })

    expect(attached).toBe(false)
    expect($composerAttachments.get()).toEqual([])
    expect($notifications.get()).toContainEqual(expect.objectContaining({
      kind: 'error',
      message: "SVG and ICO images can't be attached in the browser. Attach a PNG, JPEG, GIF, WebP or BMP instead."
    }))
    expect(fetchMock).not.toHaveBeenCalled()
    expect(createObjectURL).not.toHaveBeenCalled()
  })

  it.each([
    { remote: false, terminalBackend: 'local', upload: false },
    { remote: true, terminalBackend: 'local', upload: true },
    { remote: false, terminalBackend: 'docker', upload: true }
  ])('preserves native attachment transport: %j', async ({ remote, terminalBackend, upload }) => {
    const readFileDataUrl = vi.fn(async () => 'data:text/plain;base64,cGF5bG9hZA==')
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { readFileDataUrl } })
    const requestGateway = vi.fn(async () => attached() as never)
    const path = '/native/notes.txt'
    await uploadComposerAttachment(rawAttachment(path), {
      remote, terminalBackend, requestGateway, sessionId: 'runtime'
    })
    expect(readFileDataUrl).toHaveBeenCalledTimes(upload ? 1 : 0)
    expect(requestGateway).toHaveBeenCalledWith('file.attach', {
      name: 'notes.txt', path, session_id: 'runtime',
      ...(upload ? { data_url: 'data:text/plain;base64,cGF5bG9hZA==' } : {})
    })
  })

  it.each([
    [
      'structured path permission_denied',
      new JsonRpcGatewayError('permission_denied', {
        code: 4001,
        data: { reason: 'permission_denied', field: 'path', detail: 'gateway cannot read the attached file' }
      })
    ],
    [
      'legacy storage_unavailable',
      new JsonRpcGatewayError('storage_unavailable', {
        code: 4001,
        data: { reason: 'storage_unavailable' }
      })
    ]
  ])(
    'falls back to Electron byte upload on local path %s (#149139)',
    async (_label, gatewayErr) => {
      const dataUrl = 'data:video/quicktime;base64,dmlkZW8='
      const readFileDataUrlForAttach = vi.fn(async () => dataUrl)
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { readFileDataUrlForAttach } })
      const requestGateway = vi
        .fn()
        .mockRejectedValueOnce(gatewayErr)
        .mockResolvedValueOnce(attached() as never)
      const path = '/Users/example/Downloads/recording.mov'

      const result = await uploadComposerAttachment(
        { id: 'file:rec', kind: 'file', label: 'recording.mov', path },
        { remote: false, terminalBackend: 'local', requestGateway, sessionId: 'runtime' }
      )

      expect(readFileDataUrlForAttach).toHaveBeenCalledExactlyOnceWith(path)
      expect(requestGateway).toHaveBeenCalledTimes(2)
      expect(requestGateway).toHaveBeenNthCalledWith(1, 'file.attach', {
        name: 'recording.mov',
        path,
        session_id: 'runtime'
      })
      expect(requestGateway).toHaveBeenNthCalledWith(2, 'file.attach', {
        data_url: dataUrl,
        name: 'recording.mov',
        session_id: 'runtime'
      })
      expect(result.refText).toBe(refText)
    }
  )

  it('does not fall back to Electron bytes on non-path permission_denied refusals', async () => {
    const readFileDataUrlForAttach = vi.fn(async () => 'data:text/plain;base64,cGF5bG9hZA==')
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { readFileDataUrlForAttach } })
    const refusal = new JsonRpcGatewayError('permission_denied', {
      code: 4001,
      data: { reason: 'permission_denied', field: 'subscription' }
    })
    const requestGateway = vi.fn().mockRejectedValue(refusal)

    await expect(
      uploadComposerAttachment(rawAttachment('/Users/example/Downloads/notes.txt'), {
        remote: false,
        terminalBackend: 'local',
        requestGateway,
        sessionId: 'runtime'
      })
    ).rejects.toBe(refusal)
    expect(readFileDataUrlForAttach).not.toHaveBeenCalled()
    expect(requestGateway).toHaveBeenCalledTimes(1)
  })
})
