// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { ContribBoundary } from './boundary'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('Retry reloads the page when a lazy chunk is gone', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  const reload = vi.fn()
  vi.stubGlobal('location', { reload })

  function Stale(): never {
    throw new Error('Failed to fetch dynamically imported module: https://hermes.example/assets/dialog-abc123.js')
  }

  render(
    <ContribBoundary id="sessions">
      <Stale />
    </ContribBoundary>
  )
  fireEvent.click(screen.getByRole('button', { name: /retry/i }))

  expect(reload).toHaveBeenCalledOnce()
})
