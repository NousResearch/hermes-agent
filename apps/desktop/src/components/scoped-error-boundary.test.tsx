// @vitest-environment jsdom
/** A boundary that scopes a crash keeps the rest of the interface on screen.
 *
 *  The root boundary's fallback takes over the whole window. That is the right
 *  behaviour for a crash that really does break the app, but for a race that
 *  heals on the next tick it means the whole interface flashes the "the
 *  interface broke" page at the user — the flash that a self-healing race
 *  should never produce.
 *
 *  These tests pin the behaviour the scoped boundaries rely on: the subtree
 *  that threw is replaced, everything around it survives, and the boundary
 *  still schedules its recovery (which needs `componentDidCatch` to fire).
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ErrorBoundary } from '@/components/error-boundary'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

function Throwing({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) {
    throw new Error('Failed to execute \'insertBefore\' on \'Node\': The node before which the new node is to be inserted is not a child of this node.')
  }

  return <div data-testid="the-view">the view</div>
}

describe('scoped error boundary', () => {
  it('keeps the interface around a crashing subtree on screen', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let setShouldThrow: (value: boolean) => void = () => undefined

    function App() {
      const [shouldThrow, set] = useState(false)

      setShouldThrow = set

      return (
        <div>
          <header data-testid="the-header">the header</header>
          <ErrorBoundary fallback={() => <div data-testid="inner-fallback">inner fallback</div>} label="chat:transcript">
            <Throwing shouldThrow={shouldThrow} />
          </ErrorBoundary>
          <footer data-testid="the-footer">the footer</footer>
        </div>
      )
    }

    render(<App />)

    expect(screen.getByTestId('the-view')).toBeTruthy()

    act(() => {
      setShouldThrow(true)
    })

    // The subtree that threw is replaced by the fallback ...
    expect(screen.queryByTestId('the-view')).toBeNull()
    expect(screen.getByTestId('inner-fallback')).toBeTruthy()
    // ... and everything around it survives, so the window never goes blank.
    expect(screen.getByTestId('the-header')).toBeTruthy()
    expect(screen.getByTestId('the-footer')).toBeTruthy()
  })

  it('schedules its recovery for a self-healing race', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    let setShouldThrow: (value: boolean) => void = () => undefined

    function App() {
      const [shouldThrow, set] = useState(false)

      setShouldThrow = set

      return (
        <ErrorBoundary fallback={() => <div data-testid="inner-fallback">inner fallback</div>} label="chat:transcript">
          <Throwing shouldThrow={shouldThrow} />
        </ErrorBoundary>
      )
    }

    render(<App />)

    act(() => {
      setShouldThrow(true)
    })

    expect(screen.getByTestId('inner-fallback')).toBeTruthy()

    // The race clears on its own; the scheduled recovery puts the view back.
    act(() => {
      setShouldThrow(false)
    })

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 20))
    })

    expect(screen.getByTestId('the-view')).toBeTruthy()
    expect(screen.queryByTestId('inner-fallback')).toBeNull()
  })

  it('hands the component stack to the fallback', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let seenStack: string | null | undefined

    let setShouldThrow: (value: boolean) => void = () => undefined

    function App() {
      const [shouldThrow, set] = useState(false)

      setShouldThrow = set

      return (
        <ErrorBoundary
          fallback={({ componentStack }) => {
            seenStack = componentStack

            return <div data-testid="inner-fallback">inner fallback</div>
          }}
          label="chat:transcript"
        >
          <Throwing shouldThrow={shouldThrow} />
        </ErrorBoundary>
      )
    }

    render(<App />)

    act(() => {
      setShouldThrow(true)
    })

    expect(screen.getByTestId('inner-fallback')).toBeTruthy()
    // The stack names the component that threw — the one piece of evidence a
    // DOM race's own message never carries.
    expect(typeof seenStack).toBe('string')
    expect(seenStack).toContain('Throwing')
  })
})
