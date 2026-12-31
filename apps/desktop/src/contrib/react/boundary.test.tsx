// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { ContribBoundary, ContribRender } from './boundary'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

it('offers a page reload, not a dead Retry, when a lazy chunk is gone', () => {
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
  fireEvent.click(screen.getByRole('button', { name: 'Reload window' }))

  expect(reload).toHaveBeenCalledOnce()
})

it('shows the fixed version of a plugin page that had crashed, and tries nothing before it is there', () => {
  vi.spyOn(console, 'error').mockImplementation(() => {})
  const attempts = vi.fn()

  const broken = () => {
    attempts()
    throw new Error('broken in version 2')
  }

  const page = (draw: () => ReactNode) => (
    <ContribBoundary id="board">
      <ContribRender render={draw} />
    </ContribBoundary>
  )

  const view = render(page(() => <textarea />))
  view.rerender(page(broken))
  expect(screen.getByText('“board” failed to render')).toBeTruthy()

  // The host draws again for its own reasons: the page is still the broken one.
  const tried = attempts.mock.calls.length
  view.rerender(page(broken))
  expect(attempts).toHaveBeenCalledTimes(tried)

  view.rerender(page(() => <p>version 3</p>))
  expect(screen.getByText('version 3')).toBeTruthy()
})
