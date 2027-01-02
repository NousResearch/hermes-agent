// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useImageDownload } from './use-image-download'

const { notify, notifyError } = vi.hoisted(() => ({ notify: vi.fn(), notifyError: vi.fn() }))

vi.mock('@/store/notifications', () => ({ notify, notifyError }))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      desktop: {
        imageSaved: 'Image saved',
        downloadStarted: 'Download started',
        restartToUseSaveImage: 'Restart to use Save Image',
        restartToSaveImages: 'Restart to save images',
        imageDownloadFailed: 'Could not save the image'
      }
    }
  })
}))

const BLOB_SRC = 'blob:http://127.0.0.1:9119/2f0c1f4e-image'
const HTTP_SRC = 'https://images.example/product.png'

let saveImageFromUrl: ReturnType<typeof vi.fn>
let clickedDownloads: string[]

function renderDownload(src: string) {
  return renderHook(() => useImageDownload(src))
}

async function runDownload(result: { current: { download: () => Promise<void> } }) {
  await act(async () => {
    await result.current.download()
  })
}

beforeEach(() => {
  saveImageFromUrl = vi.fn(async () => true)
  ;(window as unknown as { hermesDesktop?: object }).hermesDesktop = { saveImageFromUrl }

  clickedDownloads = []
  vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
    this: HTMLAnchorElement
  ) {
    clickedDownloads.push(this.download)
  })

  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(new Blob([new Uint8Array([137, 80, 78, 71])], { type: 'image/png' }))
    )
  )
  Object.defineProperty(URL, 'createObjectURL', {
    configurable: true,
    writable: true,
    value: vi.fn(() => 'blob:renderer-download')
  })
  Object.defineProperty(URL, 'revokeObjectURL', {
    configurable: true,
    writable: true,
    value: vi.fn()
  })
})

afterEach(() => {
  vi.restoreAllMocks()
  delete (window as unknown as { hermesDesktop?: object }).hermesDesktop
  notify.mockReset()
  notifyError.mockReset()
})

describe('saving an image whose URL only exists inside the renderer', () => {
  it('reads a blob: source through the download manager instead of the IPC bridge', async () => {
    const { result } = renderDownload(BLOB_SRC)

    await runDownload(result)

    expect(saveImageFromUrl).not.toHaveBeenCalled()
    expect(fetch).toHaveBeenCalledWith(BLOB_SRC)
    expect(clickedDownloads).toEqual(['2f0c1f4e-image.png'])
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('keeps sending http(s) sources through the IPC bridge', async () => {
    const { result } = renderDownload(HTTP_SRC)

    await runDownload(result)

    expect(saveImageFromUrl).toHaveBeenCalledWith(HTTP_SRC)
    expect(fetch).not.toHaveBeenCalled()
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'success', title: 'Image saved' })
    )
  })

  it('still falls back to a browser download when the IPC handler is missing', async () => {
    saveImageFromUrl.mockRejectedValueOnce(
      new Error("No handler registered for 'hermes:saveImageFromUrl'")
    )
    const { result } = renderDownload(HTTP_SRC)

    await runDownload(result)

    expect(fetch).toHaveBeenCalledWith(HTTP_SRC)
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'info', title: 'Download started' })
    )
  })
})
