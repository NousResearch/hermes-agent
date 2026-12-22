import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { GeneratedImage } from './generated-image-result'

vi.mock('@/hooks/use-media-image', () => ({
  useMediaImage: () => ({ failed: false, frameStyle: {}, key: 'k', loaded: true, src: 'data:image/png;base64,AA==' })
}))
vi.mock('@/components/chat/image-generation-placeholder', () => ({
  DiffusionCanvas: () => <div data-testid="diffusion-canvas" />
}))

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

it('retires the placeholder canvas when the fade never reports its end', () => {
  const { queryByTestId } = render(
    <I18nProvider configClient={null} initialLocale="en">
      <GeneratedImage result={{ image: 'data:image/png;base64,AA==' }} />
    </I18nProvider>
  )

  // Still there for the visible fade, gone without any `transitionend`.
  expect(queryByTestId('diffusion-canvas')).not.toBeNull()
  act(() => {
    vi.advanceTimersByTime(1000)
  })
  expect(queryByTestId('diffusion-canvas')).toBeNull()
})
