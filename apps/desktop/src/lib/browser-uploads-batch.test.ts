// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { useComposerActions } from '@/app/chat/hooks/use-composer-actions'
import { $composerAttachments } from '@/store/composer'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { installBrowserDesktopBridge } from './browser-desktop-bridge'

const PREVIEW = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB'

function imageFile(name: string, marker = 'a'): File {
  return new File([new Uint8Array([1, 2, 3, marker.charCodeAt(0)])], name, { type: 'image/png' })
}

function textFile(name: string): File {
  return new File(['payload'], name, { type: 'text/plain' })
}

async function installBrowser() {
  seedWebappSession('served-token')

  let uploads = 0

  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const href = String(input)

    // downscaleDataUrlForPreview decodes the data URL through fetch.
    if (href.startsWith('data:')) {
      return new Response(new Uint8Array([0x89, 0x50, 0x4e, 0x47]), { status: 200 })
    }

    const url = new URL(href, window.location.origin)

    if (url.pathname === '/api/chat/file-upload') {
      const body = init?.body

      if (!(body instanceof FormData)) {
        throw new Error('Expected a FormData upload body')
      }

      const file = body.get('file') as File
      uploads += 1

      if (file.name === 'huge.zip') {
        return new Response(JSON.stringify({ detail: 'File is too large; cap is 16 MiB' }), { status: 413 })
      }

      return new Response(JSON.stringify({ path: `/srv/hermes/uploads/web-${uploads}-${file.name}` }), { status: 200 })
    }

    if (url.pathname === '/api/fs/read-data-url') {
      return new Response(JSON.stringify({ dataUrl: PREVIEW }), { status: 200 })
    }

    throw new Error(`Unexpected fetch: ${href}`)
  })

  vi.stubGlobal('fetch', fetchMock)
  expect(installBrowserDesktopBridge()).toBe(true)
  $connection.set(await window.hermesDesktop.getConnection('owner'))

  return fetchMock
}

/** Make the browser picker's synthetic input hand back exactly `files`. */
function pickFiles(files: File[], seen: { multiple?: boolean } = {}): void {
  vi.spyOn(HTMLInputElement.prototype, 'click').mockImplementation(function (this: HTMLInputElement) {
    seen.multiple = this.multiple
    Object.defineProperty(this, 'files', { configurable: true, value: files })
    this.dispatchEvent(new Event('change'))
  })
}

const renderComposer = () =>
  renderHook(() => useComposerActions({ activeSessionId: null, currentCwd: '/workspace', requestGateway: vi.fn() }))

afterEach(() => {
  cleanup()
  clearNotifications()
  $composerAttachments.set([])
  $connection.set(null)
  Reflect.deleteProperty(window, 'hermesDesktop')
  clearWebappSession()
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('browser multi-select attachment picker (HADESK-593)', () => {
  it('lets one file dialog select several mixed files and attaches every one', async () => {
    await installBrowser()
    const { result } = renderComposer()
    const seen: { multiple?: boolean } = {}

    pickFiles([textFile('notes.txt'), textFile('spec.md'), imageFile('photo.png')], seen)

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect(seen.multiple).toBe(true)
    expect($composerAttachments.get()).toEqual([
      expect.objectContaining({ id: 'file:/srv/hermes/uploads/web-1-notes.txt', kind: 'file' }),
      expect.objectContaining({ id: 'file:/srv/hermes/uploads/web-2-spec.md', kind: 'file' }),
      expect.objectContaining({ id: 'file:/srv/hermes/uploads/web-3-photo.png', kind: 'file' })
    ])
  })

  it('lets the image dialog select several images in one pick', async () => {
    await installBrowser()
    const { result } = renderComposer()
    const seen: { multiple?: boolean } = {}

    pickFiles([imageFile('first.png', 'a'), imageFile('second.png', 'b'), imageFile('third.png', 'c')], seen)

    await act(async () => {
      await result.current.pickImages()
    })

    const attachments = $composerAttachments.get()

    expect(seen.multiple).toBe(true)
    expect(attachments.map(attachment => attachment.id)).toEqual([
      'image:/srv/hermes/uploads/web-1-first.png',
      'image:/srv/hermes/uploads/web-2-second.png',
      'image:/srv/hermes/uploads/web-3-third.png'
    ])
    expect(attachments.every(attachment => attachment.kind === 'image')).toBe(true)
  })

  it('keeps earlier selections when another pick adds more', async () => {
    await installBrowser()
    const { result } = renderComposer()

    pickFiles([textFile('first.txt'), textFile('second.txt')])

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    pickFiles([textFile('third.txt')])

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect($composerAttachments.get().map(attachment => attachment.id)).toEqual([
      'file:/srv/hermes/uploads/web-1-first.txt',
      'file:/srv/hermes/uploads/web-2-second.txt',
      'file:/srv/hermes/uploads/web-3-third.txt'
    ])
  })

  it('keeps the valid files when one file in a multi-select fails to stage', async () => {
    await installBrowser()
    const { result } = renderComposer()

    pickFiles([textFile('keep-a.txt'), textFile('huge.zip'), textFile('keep-b.txt')])

    await act(async () => {
      await result.current.pickContextPaths('file')
    })

    expect($composerAttachments.get().map(attachment => attachment.id)).toEqual([
      'file:/srv/hermes/uploads/web-1-keep-a.txt',
      'file:/srv/hermes/uploads/web-3-keep-b.txt'
    ])
    expect($notifications.get()).toEqual([
      expect.objectContaining({
        kind: 'error',
        message: 'Could not attach huge.zip: File is too large; cap is 16 MiB',
        title: 'Attach failed'
      })
    ])
  })
})
