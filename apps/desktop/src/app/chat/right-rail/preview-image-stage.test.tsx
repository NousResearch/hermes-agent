import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { translateNow } from '@/i18n'
import { I18nProvider } from '@/i18n/context'

import { PreviewImageStage } from './preview-file'

const SRC = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='
const ALT = 'colony map'

const copy = {
  resetZoom: translateNow('desktop.resetZoom'),
  zoomIn: translateNow('desktop.zoomIn'),
  zoomOut: translateNow('desktop.zoomOut')
}

function stageTree(src: string) {
  return (
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      <PreviewImageStage alt={ALT} src={src} />
    </I18nProvider>
  )
}

async function renderStage(src = SRC) {
  let result!: ReturnType<typeof render>
  await act(async () => {
    result = render(stageTree(src))
  })

  return result
}

function scaleOf(img: HTMLElement): number {
  const match = img.style.transform.match(/scale\(([0-9.]+)\)/)

  return match ? parseFloat(match[1]) : 1
}

function translateOf(img: HTMLElement): { x: number; y: number } {
  const match = img.style.transform.match(/translate\(([-0-9.]+)px, ([-0-9.]+)px\)/)

  return match ? { x: parseFloat(match[1]), y: parseFloat(match[2]) } : { x: 0, y: 0 }
}

function stage(container: HTMLElement): HTMLElement {
  return container.querySelector('[data-slot="preview-image-stage"]') as HTMLElement
}

function percentButton(): HTMLElement {
  return screen.getByRole('button', { name: copy.resetZoom })
}

describe('PreviewImageStage', () => {
  afterEach(() => {
    cleanup()
  })

  // The pane is where a map handout lands (its delivery card opens it here),
  // and before this it rendered as a plain fitted <img> with no way to read a
  // room label. Guard the three gestures and the readout.
  it('zooms in and out from the pill and reports the percentage', async () => {
    await renderStage()
    const img = screen.getByAltText(ALT)

    expect(percentButton().textContent).toBe('100%')
    expect(scaleOf(img)).toBe(1)

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: copy.zoomIn }))
    })

    expect(scaleOf(img)).toBeGreaterThan(1)
    expect(percentButton().textContent).not.toBe('100%')
    // Centre-anchored: a button zoom that translates the image throws it off
    // the pane, which is how the first build looked.
    expect(translateOf(img)).toEqual({ x: 0, y: 0 })

    await act(async () => {
      fireEvent.click(percentButton())
    })

    expect(percentButton().textContent).toBe('100%')
    expect(scaleOf(img)).toBe(1)
  })

  it('zooms on wheel over the empty stage, not only over the image', async () => {
    const { container } = await renderStage()
    const img = screen.getByAltText(ALT)

    await act(async () => {
      fireEvent.wheel(stage(container), { deltaY: -120 })
    })

    expect(scaleOf(img)).toBeGreaterThan(1)
  })

  it('pans on drag and re-centres on reset', async () => {
    const { container } = await renderStage()
    const img = screen.getByAltText(ALT)
    const surface = stage(container)

    await act(async () => {
      surface.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, clientX: 100, clientY: 100, pointerId: 1 }))
      surface.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, clientX: 140, clientY: 130, pointerId: 1 }))
      surface.dispatchEvent(new PointerEvent('pointerup', { bubbles: true, clientX: 140, clientY: 130, pointerId: 1 }))
    })

    expect(translateOf(img)).toEqual({ x: 40, y: 30 })

    await act(async () => {
      fireEvent.click(percentButton())
    })

    expect(translateOf(img)).toEqual({ x: 0, y: 0 })
  })

  it('starts fitted again when the tab switches to another file', async () => {
    const { container, rerender } = await renderStage()
    const img = screen.getByAltText(ALT)

    await act(async () => {
      fireEvent.wheel(stage(container), { deltaY: -120 })
    })
    expect(scaleOf(img)).toBeGreaterThan(1)

    await act(async () => {
      rerender(stageTree(`${SRC}?other`))
    })

    expect(scaleOf(screen.getByAltText(ALT))).toBe(1)
  })
})
