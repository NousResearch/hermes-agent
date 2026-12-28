// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { createElement } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useComposerDrop } from '@/app/chat/composer/hooks/use-composer-drop'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { stageDroppedFilePath, useComposerActions } from '@/app/chat/hooks/use-composer-actions'
import { mainComposerScope } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'
import { BROWSER_UPLOAD_MAX_BYTES } from './browser-uploads'

afterEach(() => {
  cleanup()
  mainComposerScope.clear()
  clearNotifications()
  clearWebappSession()
  Reflect.deleteProperty(window, 'hermesDesktop')
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  $connection.set(null)
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

function png(size: number): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(size)
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

  return bytes
}

describe('browser upload routing', () => {
  async function onMini(onFirstUpload?: () => void) {
    seedWebappSession('served-token')
    vi.stubGlobal('fetch', async () => Response.json({ connections: [{ id: 'mini', kind: 'remote' }] }))
    expect(installBrowserDesktopBridge()).toBe(true)
    const desktop = window.hermesDesktop!
    await desktop.connections!.list()
    const local = await desktop.getConnection('default')
    $connection.set({ ...local, connectionId: 'mini', profile: 'research' })
    const uploads: URL[] = []
    vi.stubGlobal('fetch', async (url: URL) => {
      uploads.push(url)

      if (uploads.length === 1) {
        onFirstUpload?.()
      }

      return Response.json({ path: `/uploads/file-${uploads.length}` })
    })

    return { desktop, local, uploads }
  }

  it.each(['switch', 'switch back', 'refresh', 'other profile', 'other gateway'])('keeps pasted clips on one gateway on %s', async change => {
    const { local, uploads } = await onMini(() => {
      const mini = $connection.get()!

      if (change === 'refresh' || change.startsWith('other')) {
        $connection.set({ ...mini, isFullscreen: !mini.isFullscreen })

        return
      }

      $connection.set({ ...local, profile: mini.profile })

      if (change === 'switch back') {
        $connection.set(mini)
      }
    })
    const { result: actions } = renderHook(() =>
      useComposerActions({ activeSessionId: 'a', currentCwd: '', requestGateway: vi.fn() })
    )
    const attach = vi.fn(actions.current.attachDroppedItems)
    const owner = {
      ...MAIN_COMPOSER_SCOPE,
      connectionId: change === 'other gateway' ? 'local' : 'mini',
      profile: change === 'other profile' ? 'writing' : 'research'
    }
    const { result } = renderHook(() =>
      useComposerDrop({
        cwd: '',
        inputDisabled: false,
        insertInlineRefs: () => false,
        onAttachDroppedItems: attach,
        queueEntryId: undefined,
        recordUndoPoint: vi.fn(),
        requestMainFocus: vi.fn(),
        sessionKey: 'a'
      }),
      { wrapper: ({ children }) => createElement(ComposerScopeProvider, { value: owner }, children) }
    )
    const clips = ['one.mp4', 'two.mp4'].map(name => new File([name], name, { type: 'video/mp4' }))
    const clipboard = {
      getData: () => '',
      items: clips.map(file => ({ kind: 'file', getAsFile: () => file }))
    } as unknown as DataTransfer

    await act(async () => {
      expect(result.current.handleFilePaste(clipboard)).toBe(true)
      await attach.mock.results[0]?.value
    })

    const relay = '/api/relay/mini/api/chat/media-upload'
    const labels = mainComposerScope.$attachments.get().map(item => item.label)

    if (change.startsWith('other')) {
      expect(uploads).toEqual([])
      expect(labels).toEqual([])
      expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'warning' }))

      return
    }

    expect.soft(uploads.map(url => url.pathname)).toEqual(change === 'refresh' ? [relay, relay] : [relay])
    expect(labels).toEqual(change === 'refresh' ? ['one.mp4', 'two.mp4'] : [])
  })

  it.each(['heic', 'heif', 'avif'])('sends a dropped %s photo through the image converter', async ext => {
    const { uploads } = await onMini()
    const { result } = renderHook(() => useComposerActions({ activeSessionId: 'a', currentCwd: '', requestGateway: vi.fn() }))
    const file = new File(['photo'], `photo.${ext}`, { type: `image/${ext}` })

    await act(async () => {
      await result.current.attachDroppedItems([{ file, path: '' }])
    })

    expect(uploads.map(url => url.pathname)).toEqual(['/api/relay/mini/api/chat/image-upload'])
    expect(mainComposerScope.$attachments.get()[0]?.kind).toBe('image')
  })

  it.each([['', 'image.png'], ['clipboard', 'clipboard.png'], ['photo.JPEG', 'photo.JPEG']])(
    'stages an edit image named "%s" with a readable image suffix',
    async (name, expected) => {
      await onMini()
      const post = vi.fn(async (_url: URL, _init: RequestInit) => Response.json({ path: '/uploads/photo' }))
      vi.stubGlobal('fetch', post)
      const file = new File([png(8)], name, { type: 'image/png' })

      await stageDroppedFilePath({ file, path: '' })

      const [url, init] = post.mock.calls[0]!
      expect(url.pathname).toBe('/api/relay/mini/api/chat/file-upload')
      const staged = (init.body as FormData).get('file') as File
      expect(staged.name).toBe(expected)
      expect(new Uint8Array(await staged.arrayBuffer())).toEqual(png(8))
    }
  )

  it('keeps the gateway and profile from before image and clip encoding', async () => {
    const { desktop, local, uploads } = await onMini()
    const image = desktop.saveImageBuffer(png(8), '.png')
    const clip = desktop.stageFileForAttach!(new File(['clip'], 'clip.mp4', { type: 'video/mp4' }))
    $connection.set(local)
    await Promise.all([image, clip])

    expect(uploads.map(url => [url.pathname, url.searchParams.get('profile')]).sort()).toEqual([
      ['/api/relay/mini/api/chat/image-upload', 'research'],
      ['/api/relay/mini/api/chat/media-upload', 'research']
    ])
  })

  it.each([
    ['video/mp4', 'mp4'],
    ['video/x-m4v', 'm4v'],
    ['video/x-ms-wmv', 'wmv'],
    ['video/x-flv', 'flv']
  ])('stages a MIME-only %s clip and refuses oversized clips before upload', async (type, extension) => {
    const { desktop, uploads } = await onMini()
    const file = new File(['movie'], 'clipboard', { type })
    const path = await desktop.stageFileForAttach!(file)

    expect(desktop.getStagedFileDisplayName?.(path)).toBe(`clipboard.${extension}`)
    Object.defineProperty(file, 'size', { value: 64 * 1024 * 1024 + 1 })
    await expect(desktop.stageFileForAttach!(file)).rejects.toThrow('64 MiB')
    expect(uploads.map(url => url.pathname)).toEqual(['/api/relay/mini/api/chat/media-upload'])
  })

  it.each([
    ['score.mid', 'audio/midi'],
    ['recording.caf', 'audio/x-caf'],
    ['drawing.svg', 'image/svg+xml'],
    ['README', ''],
    ['mix.m3u', 'audio/x-mpegurl']
  ])('uploads %s as a file with its original name', async (name, type) => {
    const { desktop, uploads } = await onMini()
    const path = await desktop.stageFileForAttach!(new File(['data'], name, { type }))

    expect(uploads.map(url => url.pathname)).toEqual(['/api/relay/mini/api/chat/file-upload'])
    expect(desktop.getStagedFileDisplayName?.(path)).toBe(name)
  })

  it('stages files on the gateway and profile that opened the picker', async () => {
    const { desktop, local, uploads } = await onMini()
    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      $connection.set(local)
      Object.defineProperty(this, 'files', { value: [new File(['hello'], 'notes.txt')] })
      this.dispatchEvent(new Event('change'))
    })

    await desktop.selectPaths({})
    const url = uploads[0]!
    expect(url.pathname).toBe('/api/relay/mini/api/chat/file-upload')
    expect(url.searchParams.get('profile')).toBe('research')
  })
})

describe('browser image paste size', () => {
  // A pasted or dropped image is staged on the host, and sending the message reads it back through
  // /api/fs/read-data-url, which stops at 16 MiB. An image over that limit is refused at the paste,
  // with the limit named, instead of attaching an image the message can never send.
  it('refuses an image larger than the browser can send, before uploading it', async () => {
    seedWebappSession('served-token')
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    await expect(window.hermesDesktop!.saveImageBuffer(png(BROWSER_UPLOAD_MAX_BYTES + 1), '.png')).rejects.toThrow(
      'The image is larger than 16 MiB, the largest image the browser can send.'
    )
    expect(fetchMock).not.toHaveBeenCalled()
  })

  it('stages an image of exactly the limit', async () => {
    seedWebappSession('served-token')

    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ path: '/srv/hermes/cache/images/upload.png' }), { status: 200 })
    )

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)

    await expect(window.hermesDesktop!.saveImageBuffer(png(BROWSER_UPLOAD_MAX_BYTES), '.png')).resolves.toBe(
      '/srv/hermes/cache/images/upload.png'
    )
    expect((fetchMock.mock.calls[0] as [URL])[0].pathname).toBe('/api/chat/image-upload')
  })
})

describe('browser file stage size', () => {
  // A picked or dropped file over the upload limit gets the server's 413 "Upload request is too large",
  // which doesn't say what the limit is, and a refused image pick used to show nothing at all.
  const tooLarge = (name: string, type: string) => new File([new Uint8Array(BROWSER_UPLOAD_MAX_BYTES + 1)], name, { type })
  const limitMessage = 'The file is larger than 16 MiB, the largest file the browser can attach.'

  async function installBrowser() {
    seedWebappSession('served-token')

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = new URL(String(input), window.location.origin)

      if (url.pathname === '/api/chat/file-upload') {
        return new Response(JSON.stringify({ detail: 'Upload request is too large' }), { status: 413 })
      }

      throw new Error(`Unexpected fetch: ${url}`)
    })

    vi.stubGlobal('fetch', fetchMock)
    expect(installBrowserDesktopBridge()).toBe(true)
    $connection.set(await window.hermesDesktop.getConnection('owner'))

    const uploads = () => fetchMock.mock.calls.filter(([input]) => String(input).includes('/api/chat/file-upload'))

    return { uploads }
  }

  const renderComposer = () =>
    renderHook(() => useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() }))

  it('refuses a picked image over the limit, names the limit, and uploads nothing', async () => {
    const { uploads } = await installBrowser()
    const { result } = renderComposer()

    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      Object.defineProperty(this, 'files', { configurable: true, value: [tooLarge('huge.png', 'image/png')] })
      this.dispatchEvent(new Event('change'))
    })

    await act(async () => {
      await result.current.pickImages()
    })

    expect(uploads()).toHaveLength(0)
    expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'error', message: limitMessage }))
  })

  // Attach → Files… used to leave the refused stage as an unhandled rejection, with nothing shown.
  it('refuses a picked file over the limit with one notice naming the limit, and uploads nothing', async () => {
    const { uploads } = await installBrowser()
    const { result } = renderComposer()

    vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
      Object.defineProperty(this, 'files', { configurable: true, value: [tooLarge('huge.zip', 'application/zip')] })
      this.dispatchEvent(new Event('change'))
    })

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect(uploads()).toHaveLength(0)
    expect($notifications.get()).toEqual([
      expect.objectContaining({ kind: 'error', message: limitMessage, title: 'Attach failed' })
    ])
  })

  it('names the limit when a dropped file over it cannot be attached', async () => {
    const { uploads } = await installBrowser()
    const { result } = renderComposer()
    let attached = true

    await act(async () => {
      attached = await result.current.attachDroppedItems([{ file: tooLarge('huge.zip', 'application/zip'), path: '' }])
    })

    expect(attached).toBe(false)
    expect(uploads()).toHaveLength(0)
    expect($notifications.get()).toContainEqual(
      expect.objectContaining({ kind: 'warning', message: `Could not attach huge.zip: ${limitMessage}` })
    )
  })

  // The reason is the same for any name: a long one used to push it past readableError's length cap.
  it('still names the limit when the dropped file has a long name', async () => {
    await installBrowser()
    const { result } = renderComposer()
    const name = `${'a'.repeat(150)}.zip`

    await act(async () => {
      await result.current.attachDroppedItems([{ file: tooLarge(name, 'application/zip'), path: '' }])
    })

    const warning = $notifications.get().find(notice => notice.kind === 'warning')

    expect(warning?.message).toMatch(/^Could not attach a+/)
    expect(warning?.message).toContain(limitMessage)
  })
})
