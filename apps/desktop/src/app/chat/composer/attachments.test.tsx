import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import type { ComposerAttachment } from '@/store/composer'
import { $previewTabs } from '@/store/preview'

import { AttachmentList } from './attachments'

const DATA_URL = 'data:image/png;base64,iVBORw0KGgoAAAANS'
const THUMBNAIL_URL = 'data:image/png;base64,dGh1bWJuYWls'

function makeAttachment(id: string, label = 'test.pdf'): ComposerAttachment {
  return { id, kind: 'file', label }
}

async function renderWithI18n(ui: React.ReactNode) {
  let result: ReturnType<typeof render>
  await act(async () => {
    result = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        {ui}
      </I18nProvider>
    )
  })

  return result!
}

describe('AttachmentList', () => {
  afterEach(() => {
    cleanup()
    Reflect.deleteProperty(window, 'hermesDesktop')
    vi.restoreAllMocks()
  })

  it('does not crash when attachments array contains undefined entries', async () => {
    // Repro: session switch can leave stale/undefined entries in the
    // attachments array, causing a TypeError at attachment.refText.
    const attachments = [
      makeAttachment('a', 'good.pdf'),
      undefined as unknown as ComposerAttachment,
      makeAttachment('b', 'also-good.png')
    ]

    await expect(renderWithI18n(<AttachmentList attachments={attachments} />)).resolves.toBeTruthy()

    // Only valid attachments should render
    expect(screen.getByText('good.pdf')).toBeDefined()
    expect(screen.getByText('also-good.png')).toBeDefined()
  })

  it('renders the thumbnail in the pill but opens the full-resolution image in the lightbox', async () => {
    $previewTabs.set([])

    const image: ComposerAttachment = {
      id: 'img',
      kind: 'image',
      label: 'shot.png',
      path: '/tmp/shot.png',
      previewUrl: DATA_URL,
      thumbnailUrl: THUMBNAIL_URL
    }

    await renderWithI18n(<AttachmentList attachments={[image]} />)

    expect(screen.getByAltText<HTMLImageElement>('shot.png').getAttribute('src')).toBe(THUMBNAIL_URL)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /shot\.png/ }))
    })

    // The lightbox renders the full-size image in a dialog; the rail stays empty.
    const lightbox = await screen.findByRole('dialog')

    expect(lightbox.querySelector<HTMLImageElement>('img')?.src).toBe(DATA_URL)
    expect($previewTabs.get()).toHaveLength(0)
  })

  it('loads a path-backed full image only when opened and releases it when closed', async () => {
    const readFileDataUrl = vi.fn(async () => DATA_URL)

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const image: ComposerAttachment = {
      id: 'img-on-demand',
      kind: 'image',
      label: 'shot.png',
      path: '/tmp/shot.png',
      thumbnailUrl: THUMBNAIL_URL
    }

    const { container } = await renderWithI18n(<AttachmentList attachments={[image]} />)

    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(screen.getByAltText<HTMLImageElement>('shot.png').getAttribute('src')).toBe(THUMBNAIL_URL)
    expect(container.querySelector(`img[src="${DATA_URL}"]`)).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /shot\.png/ }))
    })

    expect(readFileDataUrl).toHaveBeenCalledOnce()
    const lightboxImage = (await screen.findByRole('dialog')).querySelector<HTMLImageElement>('img')

    expect(lightboxImage?.getAttribute('src')).toBe(DATA_URL)

    await act(async () => {
      fireEvent.click(lightboxImage!)
    })

    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(container.querySelector(`img[src="${DATA_URL}"]`)).toBeNull()
  })

  it('falls back to the original host path after an image was staged for a different filesystem', async () => {
    const stagedPath = '/root/.hermes/attachments/photo.png'
    const hostPath = 'C:\\Users\\alice\\Pictures\\photo.png'

    const readFileDataUrl = vi.fn(async (path: string) => {
      if (path === hostPath) {
        return DATA_URL
      }

      throw new Error(`not readable: ${path}`)
    })

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const image: ComposerAttachment = {
      attachedSessionId: 'session-1',
      detail: hostPath,
      id: 'image:photo.png',
      kind: 'image',
      label: 'photo.png',
      path: stagedPath,
      thumbnailUrl: THUMBNAIL_URL
    }

    await renderWithI18n(<AttachmentList attachments={[image]} />)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /photo\.png/ }))
    })

    expect(readFileDataUrl).toHaveBeenCalledWith(stagedPath)
    expect(readFileDataUrl).toHaveBeenCalledWith(hostPath)
    expect((await screen.findByRole('dialog')).querySelector<HTMLImageElement>('img')?.src).toBe(DATA_URL)
  })

  it('does not let an old occurrence open a replacement lightbox after a deferred read', async () => {
    let resolveOldRead!: (value: string) => void

    const oldRead = new Promise<string>(resolve => {
      resolveOldRead = resolve
    })

    const readFileDataUrl = vi.fn((path: string) =>
      path === '/tmp/old.png' ? oldRead : Promise.resolve('data:image/png;base64,replacement')
    )

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const oldOccurrence: ComposerAttachment = {
      id: 'image:same-path',
      kind: 'image',
      label: 'same.png',
      occurrenceId: 'occurrence-old',
      path: '/tmp/old.png',
      thumbnailUrl: THUMBNAIL_URL
    }

    const replacement: ComposerAttachment = {
      ...oldOccurrence,
      occurrenceId: 'occurrence-replacement',
      path: '/tmp/replacement.png'
    }

    const { rerender } = await renderWithI18n(<AttachmentList attachments={[oldOccurrence]} />)

    fireEvent.click(screen.getByRole('button', { name: /same\.png/ }))
    expect(readFileDataUrl).toHaveBeenCalledWith('/tmp/old.png')

    rerender(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <AttachmentList attachments={[replacement]} />
      </I18nProvider>
    )

    await act(async () => {
      resolveOldRead(DATA_URL)
      await oldRead
    })

    expect(screen.queryByRole('dialog')).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /same\.png/ }))
    })

    expect(readFileDataUrl).toHaveBeenCalledWith('/tmp/replacement.png')
    expect((await screen.findByRole('dialog')).querySelector<HTMLImageElement>('img')?.src).toBe(
      'data:image/png;base64,replacement'
    )
  })

  it('removes an attachment from the composer chip', async () => {
    const onRemove = vi.fn()

    await renderWithI18n(<AttachmentList attachments={[makeAttachment('a', 'doc.pdf')]} onRemove={onRemove} />)

    fireEvent.click(screen.getByRole('button', { name: 'Remove doc.pdf' }))
    expect(onRemove).toHaveBeenCalledWith('a')
    // CSS keeps this control visible and finger-sized on touch; the hook is the
    // contract between the chip markup and portal-composer.css.
    expect(screen.getByRole('button', { name: 'Remove doc.pdf' }).getAttribute('data-slot')).toBe(
      'composer-attachment-remove'
    )
  })

  it('still routes a non-image attachment to the preview rail', async () => {
    $previewTabs.set([])

    const file: ComposerAttachment = { id: 'doc', kind: 'file', label: 'notes.md', path: '/tmp/notes.md' }

    await renderWithI18n(<AttachmentList attachments={[file]} />)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /notes\.md/ }))
    })

    expect(screen.queryByRole('dialog')).toBeNull()
    expect($previewTabs.get().map(tab => tab.target.path)).toEqual(['/tmp/notes.md'])
  })

  it('the redesign chip shows filename + extension and only surfaces size/type on an upload error', async () => {
    const file: ComposerAttachment = {
      detail: '248 KB · application/pdf',
      id: 'report',
      kind: 'file',
      label: 'quarterly/Q3 report.pdf'
    }

    await renderWithI18n(<AttachmentList attachments={[file]} portal />)
    expect(screen.getByText('Q3 report.pdf')).toBeTruthy()
    expect(screen.queryByText('248 KB · application/pdf')).toBeNull()

    cleanup()
    await renderWithI18n(<AttachmentList attachments={[{ ...file, uploadState: 'error' }]} portal />)
    expect(screen.getByText('248 KB · application/pdf')).toBeTruthy()
  })

  it('renders all six images in a wrap-capable strip, with every remove button reachable', async () => {
    const onRemove = vi.fn()
    const images: ComposerAttachment[] = Array.from({ length: 6 }, (_, index) => ({
      id: `image-${index}`,
      kind: 'image' as const,
      label: `shot-${index + 1}.png`,
      path: `/tmp/shot-${index + 1}.png`,
      previewUrl: 'data:image/png;base64,aGVsbG8='
    }))

    const { container } = await renderWithI18n(<AttachmentList attachments={images} onRemove={onRemove} />)
    const strip = container.querySelector<HTMLElement>('[data-slot="composer-attachments"]')!

    expect(strip.className).toContain('flex-wrap')
    expect(strip.className).toContain('max-w-full')
    expect(container.querySelectorAll('[data-slot="composer-attachment"]')).toHaveLength(6)
    expect(container.querySelectorAll('[data-slot="composer-attachment-remove"]')).toHaveLength(6)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /Remove shot-1\.png/ }))
    })

    expect(onRemove).toHaveBeenCalledWith('image-0')
  })

  it('falls back from a broken image thumbnail to the kind icon and recovers when src changes', async () => {
    const broken: ComposerAttachment = {
      id: 'img-tiff',
      kind: 'image',
      label: 'clip.tiff',
      path: '/tmp/clip.tiff',
      previewUrl: 'data:image/tiff;base64,TU0AKg=='
    }

    const { container, rerender } = await renderWithI18n(<AttachmentList attachments={[broken]} />)
    const img = screen.getByAltText<HTMLImageElement>('clip.tiff')

    await act(async () => {
      fireEvent.error(img)
    })

    expect(screen.queryByAltText('clip.tiff')).toBeNull()
    expect(container.querySelector('[data-slot="composer-attachment"] svg')).not.toBeNull()

    await act(async () => {
      rerender(
        <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
          <AttachmentList attachments={[{ ...broken, previewUrl: DATA_URL }]} />
        </I18nProvider>
      )
    })

    expect(screen.getByAltText<HTMLImageElement>('clip.tiff').getAttribute('src')).toBe(DATA_URL)
  })

  it('does not open a broken lightbox when clicking an unrenderable local .tiff chip', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:image/tiff;base64,TU0AKg==')

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { readFileDataUrl }
    })

    const tiffChip: ComposerAttachment = {
      id: 'img-native-tiff',
      kind: 'image',
      label: 'clip.tiff',
      path: '/tmp/clip.tiff'
    }

    await renderWithI18n(<AttachmentList attachments={[tiffChip]} />)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /clip\.tiff/ }))
    })

    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
