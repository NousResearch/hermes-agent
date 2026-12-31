import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ErrorBoundary } from '@/components/error-boundary'
import type * as ZoomPanModule from '@/components/ui/use-zoom-pan'
import { I18nProvider } from '@/i18n/context'
import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { TranscriptLightboxHost, ZoomableImage } from './zoomable-image'

const flags = vi.hoisted(() => ({ throwAlways: false, throwCount: 0, throwWhenEnabled: false }))

vi.mock('@/components/ui/use-zoom-pan', async importOriginal => {
  const actual = await importOriginal<typeof ZoomPanModule>()

  return {
    ...actual,
    useZoomPan: (...args: Parameters<typeof actual.useZoomPan>) => {
      if (flags.throwAlways || (flags.throwWhenEnabled && args[0]?.enabled !== false)) {
        flags.throwCount += 1
        throw new Error('lightbox render failure')
      }

      return actual.useZoomPan(...args)
    }
  }
})

async function renderWithMarkdownBoundary() {
  let result!: ReturnType<typeof render>

  await act(async () => {
    result = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ErrorBoundary fallback={() => <div data-testid="huge-fallback">fallback</div>} label="markdown-render">
          <ZoomableImage alt="shot" src="https://example.com/shot.png" />
        </ErrorBoundary>
      </I18nProvider>
    )
  })

  return result
}

describe('ZoomableImage lightbox isolation', () => {
  afterEach(() => {
    flags.throwAlways = false
    flags.throwCount = 0
    flags.throwWhenEnabled = false
    cleanup()
    resetTranscriptLightbox()
    vi.restoreAllMocks()
  })

  it('latches without looping when the viewer throws even while closed', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    flags.throwAlways = true
    await renderWithMarkdownBoundary()

    expect(screen.queryByTestId('huge-fallback')).toBeNull()
    expect(screen.getByAltText('shot')).toBeTruthy()
    expect(screen.queryByRole('dialog')).toBeNull()
    // A tight reset loop would fire dozens of throws before the assertion.
    expect(flags.throwCount).toBeGreaterThan(0)
    expect(flags.throwCount).toBeLessThan(10)
  })

  it('cleans up the open dialog when the viewer throws after opening', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    await renderWithMarkdownBoundary()

    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })
    expect(screen.getByRole('dialog')).toBeTruthy()

    flags.throwWhenEnabled = true
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /zoom in/i }))
    })

    expect(screen.queryByRole('dialog')).toBeNull()
    expect(globalThis.document.body.getAttribute('data-scroll-locked')).toBeNull()
    expect(globalThis.document.body.style.pointerEvents).toBe('')
    expect(screen.queryByTestId('huge-fallback')).toBeNull()
    expect(screen.getByAltText('shot')).toBeTruthy()

    flags.throwWhenEnabled = false
    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })
    expect(screen.getByRole('dialog')).toBeTruthy()
  })

  it('closes the lightbox and keeps the surrounding markdown content when the viewer throws', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    await renderWithMarkdownBoundary()

    flags.throwWhenEnabled = true
    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })

    expect(screen.queryByTestId('huge-fallback')).toBeNull()
    expect(screen.getByAltText('shot')).toBeTruthy()
    expect(screen.queryByRole('dialog')).toBeNull()

    // The boundary relearned a clean state, so a later open works again.
    flags.throwWhenEnabled = false
    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })
    expect(screen.getByRole('dialog')).toBeTruthy()
  })

  it('keeps the chat host standing when its hosted viewer throws', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    await act(async () => {
      render(
        <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
          <ErrorBoundary fallback={() => <div data-testid="huge-fallback">fallback</div>} label="markdown-render">
            <div data-slot="thread">
              <TranscriptLightboxHost sessionId="one">
                <ZoomableImage alt="shot" src="https://example.com/shot.png" />
              </TranscriptLightboxHost>
            </div>
          </ErrorBoundary>
        </I18nProvider>
      )
    })

    flags.throwWhenEnabled = true
    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })

    expect(screen.queryByTestId('huge-fallback')).toBeNull()
    expect(screen.getByAltText('shot')).toBeTruthy()
    expect(screen.queryByRole('dialog')).toBeNull()

    flags.throwWhenEnabled = false
    await act(async () => {
      fireEvent.click(screen.getByAltText('shot'))
    })
    expect(screen.getByRole('dialog')).toBeTruthy()
  })
})
