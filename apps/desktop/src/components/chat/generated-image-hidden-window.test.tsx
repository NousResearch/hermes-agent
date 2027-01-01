import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'
import { $connection } from '@/store/session'

import { GeneratedImage } from './generated-image-result'

vi.mock('./image-generation-placeholder', () => ({
  DiffusionCanvas: () => <div data-testid="diffusion-canvas" />
}))

const data = 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" width="800" height="800"/>'

beforeEach(() => {
  $connection.set({ connectionId: 'hidden-window-local', mode: 'local', profile: 'a' } as never)
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  globalThis.document.documentElement.removeAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)
})

function renderLoaded() {
  const mounted = render(<GeneratedImage result={{ success: true, image: data }} />)
  expect(mounted.getByTestId('diffusion-canvas')).toBeTruthy()

  const img = mounted.container.querySelector('img')!
  Object.defineProperties(img, { naturalWidth: { value: 800 }, naturalHeight: { value: 800 } })
  fireEvent.load(img)

  return mounted
}

it('retires the placeholder when the image lands in a hidden window', () => {
  globalThis.document.documentElement.setAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE, 'true')

  const mounted = renderLoaded()

  expect(mounted.queryByTestId('diffusion-canvas')).toBeNull()
})

it('retires the placeholder when hiding cancels the fade', async () => {
  const mounted = renderLoaded()
  const canvas = mounted.getByTestId('diffusion-canvas')
  const fade = canvas.parentElement!
  expect(fade.className).toContain('transition-opacity')

  await act(async () => {
    fade.dispatchEvent(new Event('transitioncancel'))
  })

  expect(mounted.queryByTestId('diffusion-canvas')).toBeNull()
})
