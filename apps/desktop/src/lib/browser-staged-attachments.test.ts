// @vitest-environment jsdom
import { JsonRpcGatewayError, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { stageDroppedFilePath, useComposerActions } from '@/app/chat/hooks/use-composer-actions'
import { uploadComposerAttachment } from '@/app/session/hooks/use-prompt-actions'
import type { HermesStagedUpload } from '@/global'
import {
  $composerAttachments, clearSessionDraft, type ComposerAttachment, stashSessionDraft, takeSessionDraft
} from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection, $sessions, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import type { SessionOwnerRoute } from '@/store/session-request-router'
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
  setApiRequestConnection(null)
  _resetSessionOwnerHintsForTests()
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

  // An SVG or ICO has no host path the send can read: a drop or paste of one is refused with the
  // reason, never left as an image chip pointing at a blob: URL.
  it.each([
    ['drop', new File(['<svg xmlns="http://www.w3.org/2000/svg"/>'], 'logo.svg', { type: 'image/svg+xml' })],
    ['paste', new Blob([new Uint8Array([0, 0, 1, 0])], { type: 'image/x-icon' })]
  ] as const)('refuses a %s of an image the browser cannot send and says why', async (flow, image) => {
    const fetchMock = await installBrowser()
    const createObjectURL = vi.spyOn(URL, 'createObjectURL').mockReturnValue('blob:http://127.0.0.1:9120/image')

    const { result } = renderHook(() =>
      useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() })
    )

    let attached = true

    await act(async () => {
      attached = flow === 'drop'
        ? await result.current.attachDroppedItems([{ file: image as File, path: '' }])
        : await result.current.attachImageBlob(image)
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

// The reported bug: a chat owned by another saved machine staged its attachment on the Webapp
// host anyway (the window's ambient connection), and the owner-routed file.attach then refused
// the staged path with permission_denied. Staging must ride the receiving conversation's owner —
// the same gateway connection and profile file.attach routes to.
describe('browser staging follows the receiving conversation owner', () => {
  const OWNER_SESSION = 'owner-chat'
  const miniUpload: HermesStagedUpload = {
    install_id: '22222222222222222222222222222222',
    path: '/srv/hermes/profiles/agent-a/uploads/web-mini-notes.txt',
    profile_home: '/srv/hermes/profiles/agent-a'
  }

  /** The Webapp host plus one saved connection (`mini`); uploads answer per machine so a test
   *  can tell which gateway actually staged the bytes. */
  async function installHostWithSavedGateway() {
    seedWebappSession('test-token')

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), window.location.origin)

      if (url.pathname === '/api/gateway-connections') {
        return new Response(
          JSON.stringify({
            connections: [
              { authMode: 'token', id: 'mini', kind: 'remote', label: 'Mini', profile: 'default', url: 'https://mini.example.test' }
            ],
            launchMode: 'primary',
            primary: LOCAL_CONNECTION_ID,
            version: 2
          })
        )
      }

      if (url.pathname === '/api/chat/file-upload' && init?.method === 'POST') {
        // The real endpoint keeps the uploaded name in the staged path (web-<hex>-<name>), and
        // the composer's image promotion reads that extension: echo it so tests see the same
        // promotion decision production makes.
        const uploaded = (init.body as FormData | undefined)?.get('file')
        const name = uploaded instanceof File ? uploaded.name : 'attachment'

        return new Response(JSON.stringify({ path: `/srv/hermes/uploads/host-${name}` }))
      }

      if (url.pathname === '/api/fs/read-data-url') {
        return new Response(JSON.stringify({ dataUrl: 'data:image/png;base64,[base64 data]' }))
      }

      if (url.pathname === '/api/relay/mini/api/chat/file-upload' && init?.method === 'POST') {
        // The real endpoint keeps each uploaded file's name in its staged path; two documents in
        // one pick must not collide on a single staged path (their chips would dedupe to one).
        const uploaded = (init.body as FormData | undefined)?.get('file')
        const name = uploaded instanceof File ? uploaded.name : 'attachment'
        const staged: HermesStagedUpload = {
          ...miniUpload,
          path: miniUpload.path.replace(/web-mini-[^/]+$/, `web-mini-${name}`)
        }

        return new Response(JSON.stringify({ path: staged.path, staged_upload: staged }))
      }

      throw new Error(`Unexpected fetch: ${url}`)
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    $connection.set({ connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'host-profile' } as never)

    return fetchMock
  }

  const uploadUrls = (fetchMock: ReturnType<typeof vi.fn>): string[] =>
    fetchMock.mock.calls
      .map(([input]) => new URL(String(input), window.location.origin))
      .filter(url => url.pathname.endsWith('/api/chat/file-upload'))
      .map(url => `${url.pathname}${url.search}`)

  /** Host + saved gateway + the owner hint + the composer hook bound to the owner session:
   *  the setup nearly every owner-routing test starts from. */
  async function installOwnerHost(
    owner: SessionOwnerRoute = { connectionId: 'mini', mode: 'remote', profile: 'agent-a' }
  ) {
    const fetchMock = await installHostWithSavedGateway()

    setSessionOwnerHint(OWNER_SESSION, owner)

    const { result } = renderHook(() => useComposerActions({
      activeSessionId: OWNER_SESSION, currentCwd: '/workspace', requestGateway: vi.fn()
    }))

    return { fetchMock, result }
  }

  /** The browser file picker's chosen FileList, as its click hands it over. */
  function pickFiles(files: File[]) {
    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      Object.defineProperty(this, 'files', { configurable: true, value: files })
      this.dispatchEvent(new Event('change'))
    })
  }

  it('stages a dropped file on the owner machine while the window is on the local host', async () => {
    const { fetchMock, result } = await installOwnerHost()

    await act(async () => {
      await result.current.attachDroppedItems([{ file: file(), path: '' }])
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/relay/mini/api/chat/file-upload?profile=agent-a'])
    // The chip carries Mini's source identity, so the owner-routed file.attach accepts it.
    expect($composerAttachments.get()[0]?.stagedUpload).toEqual(miniUpload)
    expect($composerAttachments.get()[0]?.path).toBe(miniUpload.path)
  })

  it('stages a paste on the owner machine', async () => {
    const { fetchMock, result } = await installOwnerHost()

    await act(async () => {
      await result.current.attachPastedText('pasted for the owner')
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/relay/mini/api/chat/file-upload?profile=agent-a'])
  })

  it.each([
    'a classic file pick',
    'a drop while the window is on another saved connection'
  ] as const)('stages %s on the owner machine', async flow => {
    const { fetchMock, result } = await installOwnerHost()
    const drops = flow === 'a drop while the window is on another saved connection'

    if (drops) {
      $connection.set({ connectionId: 'elsewhere', mode: 'remote', profile: 'other' } as never)
    }

    await act(async () => {
      if (drops) {
        await result.current.attachDroppedItems([{ file: file(), path: '' }])
      } else {
        pickFiles([file()])
        await result.current.pickContextPaths('file')
      }
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/relay/mini/api/chat/file-upload?profile=agent-a'])
  })

  it('stages a classic pick of an image on the owner machine: a plain @file chip rides the owner like any other file', async () => {
    const { fetchMock, result } = await installOwnerHost()

    pickFiles([new File(['png-bytes'], 'manual.png', { type: 'image/png' })])

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/relay/mini/api/chat/file-upload?profile=agent-a'])
    expect($composerAttachments.get().map(attachment => attachment.kind)).toEqual(['file'])
  })

  it('routes an image-promoting mixed pick per file: sendable images keep the host, other files ride the owner', async () => {
    // Portal's default picker ("Files and photos") stages one selection that may mix images and
    // documents. Each selected file routes on its own: a sendable image keeps the host staging
    // its image chip preview and send-time readback use, while every other file rides the
    // receiving conversation's owner — the same destination a classic pick gives them.
    const { fetchMock, result } = await installOwnerHost()

    pickFiles([
      new File(['png-bytes'], 'photo.png', { type: 'image/png' }),
      new File(['%PDF-1.4'], 'report.pdf', { type: 'application/pdf' }),
      file()
    ])

    await act(async () => {
      await result.current.pickContextPaths('file', { attachImages: true })
    })

    // The image staged on the host; the PDF and TXT rode Mini's relay under the owner's profile.
    expect(uploadUrls(fetchMock)).toEqual([
      '/api/chat/file-upload?profile=host-profile',
      '/api/relay/mini/api/chat/file-upload?profile=agent-a',
      '/api/relay/mini/api/chat/file-upload?profile=agent-a'
    ])
    // The image chip took the preview route, which reads back from the ambient host.
    const readBacks = fetchMock.mock.calls
      .map(([input]) => new URL(String(input), window.location.origin))
      .filter(readUrl => readUrl.pathname === '/api/fs/read-data-url')

    expect(readBacks).toHaveLength(1)
    // Promotion still decides the chip kind: the image became an image chip, the documents @file:.
    expect($composerAttachments.get().map(attachment => attachment.kind)).toEqual(['image', 'file', 'file'])
  })

  it('stages on the owner profile of a local-owner chat instead of the ambient profile', async () => {
    const { fetchMock, result } = await installOwnerHost({
      connectionId: LOCAL_CONNECTION_ID, mode: 'local', profile: 'work'
    })

    await act(async () => {
      await result.current.attachDroppedItems([{ file: file(), path: '' }])
    })

    // Same machine, but the owner's profile home, not the window's ambient profile.
    expect(uploadUrls(fetchMock)).toEqual(['/api/chat/file-upload?profile=work'])
  })

  it('keeps the ambient default for a conversation with no known owner', async () => {
    const fetchMock = await installHostWithSavedGateway()

    const { result } = renderHook(() => useComposerActions({
      activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn()
    }))

    await act(async () => {
      await result.current.attachDroppedItems([{ file: file(), path: '' }])
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/chat/file-upload?profile=host-profile'])
  })

  it('keeps the captured owner when the window switches machines while the picker is open', async () => {
    const { fetchMock, result } = await installOwnerHost()

    // A remote ambient connection has already loaded its saved registry entry.
    await window.hermesDesktop.connections!.list()
    setApiRequestConnection('mini')
    $connection.set({ connectionId: 'mini', mode: 'remote', profile: 'host-profile' } as never)

    let pickerInput: HTMLInputElement | undefined
    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      pickerInput = this
    })

    let picking: Promise<void> | undefined
    act(() => {
      picking = result.current.pickContextPaths('file')
    })

    // The picker is open with the owner captured; the window switches before a file is chosen.
    setApiRequestConnection('elsewhere')
    $connection.set({ connectionId: 'elsewhere', mode: 'remote', profile: 'other' } as never)

    await act(async () => {
      Object.defineProperty(pickerInput!, 'files', { configurable: true, value: [file()] })
      pickerInput!.dispatchEvent(new Event('change'))
      await picking
    })

    expect(uploadUrls(fetchMock)).toEqual(['/api/relay/mini/api/chat/file-upload?profile=agent-a'])
  })

  it('pins a promoted image to the ambient pair captured when the picker opened, across a mid-pick switch', async () => {
    const { fetchMock, result } = await installOwnerHost()

    let pickerInput: HTMLInputElement | undefined
    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      pickerInput = this
    })

    let picking: Promise<void> | undefined
    act(() => {
      picking = result.current.pickContextPaths('file', { attachImages: true })
    })

    setApiRequestConnection('elsewhere')
    $connection.set({ connectionId: 'elsewhere', mode: 'remote', profile: 'other' } as never)

    await act(async () => {
      Object.defineProperty(pickerInput!, 'files', {
        configurable: true,
        value: [
          new File(['png-bytes'], 'photo.png', { type: 'image/png' }),
          new File(['%PDF-1.4'], 'report.pdf', { type: 'application/pdf' })
        ]
      })
      pickerInput!.dispatchEvent(new Event('change'))
      await picking
    })

    // The image keeps the host and profile frozen when the picker opened; the PDF rides the
    // captured owner whatever machine the window moved to.
    expect(uploadUrls(fetchMock)).toEqual([
      '/api/chat/file-upload?profile=host-profile',
      '/api/relay/mini/api/chat/file-upload?profile=agent-a'
    ])
  })
})
