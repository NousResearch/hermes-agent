// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

// The Glass controls are offered on a Mac; the store reads the platform when it loads.
vi.hoisted(() => {
  Object.defineProperty(globalThis.navigator, 'platform', { configurable: true, value: 'MacIntel' })
})

import { ThemeProvider } from '@/themes/context'

import { AppearanceSettings } from './appearance-settings'

afterEach(cleanup)

// Settings covers the window the Glass sliders tune, so it steps aside while one is held. The
// browser moves focus on press: the slider used before gets its blur after the new one is held.
it('previews a slider drag that follows a drag of another slider', () => {
  Object.defineProperty(Element.prototype, 'scrollIntoView', { configurable: true, value: vi.fn() })
  render(
    <MemoryRouter initialEntries={['/settings?tab=config:appearance']}>
      <QueryClientProvider client={new QueryClient()}>
        <ThemeProvider>
          <AppearanceSettings />
        </ThemeProvider>
      </QueryClientProvider>
    </MemoryRouter>
  )

  const previewing = () => window.document.documentElement.hasAttribute('data-hermes-translucency-peek')
  const tint = screen.getByRole('slider', { name: 'Tint' })
  const fade = screen.getByRole('slider', { name: 'Fade' })

  fireEvent.pointerDown(tint)
  tint.focus()
  fireEvent.pointerUp(tint)
  expect(previewing()).toBe(false)

  fireEvent.pointerDown(fade)
  fade.focus()
  expect(previewing()).toBe(true)

  fireEvent.pointerUp(fade)
  expect(previewing()).toBe(false)
})
