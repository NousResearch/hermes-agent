import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { Component, type ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ErrorBoundary } from '../error-boundary'

import { MessageRenderBoundary } from './message-render-boundary'

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.restoreAllMocks()
})

function Boom({ error }: { error: Error | null }): null {
  if (error) {
    throw error
  }

  return null
}

const lookupError = new Error('useClientLookup: Index 2 out of bounds (length: 2)')

const outerCaught: Error[] = []

// Records what propagates past MessageRenderBoundary, so the tests can tell
// a re-thrown error apart from a swallowed one.
class RecordingBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    outerCaught.push(error)
  }

  render() {
    return this.state.error ? null : this.props.children
  }
}

const lookupErrors = [
  ['useClientLookup', lookupError],
  ['tapClientLookup', new Error('tapClientLookup: Index 2 out of bounds (length: 2)')],
  ['tapClientResource', new Error('tapClientResource: Index 2 out of bounds (length: 2)')]
] as const

describe('MessageRenderBoundary', () => {
  it.each(lookupErrors)('swallows the transient %s out-of-bounds store race', (_label, error) => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    const { container } = render(
      <MessageRenderBoundary resetKey="a">
        <Boom error={error} />
      </MessageRenderBoundary>
    )

    expect(container.innerHTML).toBe('')
    spy.mockRestore()
  })

  it('recovers on the next consistent snapshot when resetKey changes', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    const { rerender } = render(
      <MessageRenderBoundary resetKey="a">
        <Boom error={lookupError} />
      </MessageRenderBoundary>
    )

    rerender(
      <MessageRenderBoundary resetKey="b">
        <Boom error={null} />
      </MessageRenderBoundary>
    )

    rerender(
      <MessageRenderBoundary resetKey="b">
        <div>recovered</div>
      </MessageRenderBoundary>
    )

    expect(screen.getByText('recovered')).toBeTruthy()
    spy.mockRestore()
  })

  it('recovers on the retry timer without a resetKey change', () => {
    // The mid-turn race: the message list shrinks and regrows while
    // ids/roles/count stay stable, so resetKey never changes. The boundary
    // must self-retry on a timer instead of rendering null for the rest of
    // the turn.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let failing = true

    function MaybeBoom() {
      if (failing) {
        throw new Error('useClientLookup: index 3 out of bounds')
      }

      return <div>turn content</div>
    }

    render(
      <MessageRenderBoundary resetKey="0:m1:user">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    expect(screen.queryByText('turn content')).toBeNull()

    failing = false

    act(() => {
      vi.advanceTimersByTime(0)
    })

    // Recovered through the retry timer alone; resetKey never changed.
    expect(screen.getByText('turn content')).toBeTruthy()
    spy.mockRestore()
  })

  it('spans the retries over real time instead of burning them in one tick', () => {
    // A keyed lookup miss that heals tens of milliseconds after the error (the
    // next consistent store snapshot) used to stay blank: all five 0ms retries
    // burned inside the same tick, before the snapshot could arrive. After the
    // immediate first retry, the next one must wait for the clock.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let attempts = 0

    function AlwaysBoom(): null {
      attempts += 1
      throw new Error('useClientLookup: Key "history-synthetic-assistant-row-1" not found')
    }

    render(
      <MessageRenderBoundary resetKey="a">
        <AlwaysBoom />
      </MessageRenderBoundary>
    )

    // First retry runs immediately (the common case).
    act(() => {
      vi.advanceTimersByTime(0)
    })

    const immediate = attempts

    expect(immediate).toBeGreaterThan(0)

    // The next retry sits on a backoff delay, so a few milliseconds later the
    // boundary is still waiting for the store snapshot instead of already
    // having spent its retry budget.
    act(() => {
      vi.advanceTimersByTime(10)
    })

    expect(attempts).toBe(immediate)

    // The delayed retry fires once the clock reaches it.
    act(() => {
      vi.advanceTimersByTime(60)
    })

    expect(attempts).toBeGreaterThan(immediate)
    spy.mockRestore()
  })

  it('replaces a pending retry timer when a resetKey change arms the next one', () => {
    // A structural reset while a backoff retry is pending remounts the failing
    // child and catches again: the next retry must replace the pending timer,
    // not overwrite its handle — the lost timer then survives unmount.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    function AlwaysBoom(): null {
      throw new Error('useClientLookup: Key "history-synthetic-assistant-row-1" not found')
    }

    const { rerender, unmount } = render(
      <MessageRenderBoundary resetKey="a">
        <AlwaysBoom />
      </MessageRenderBoundary>
    )

    // The immediate retry fires, re-throws, and arms the 50ms backoff.
    act(() => {
      vi.advanceTimersByTime(0)
    })
    expect(vi.getTimerCount()).toBe(1)

    rerender(
      <MessageRenderBoundary resetKey="b">
        <AlwaysBoom />
      </MessageRenderBoundary>
    )
    expect(vi.getTimerCount()).toBe(1)

    unmount()
    expect(vi.getTimerCount()).toBe(0)
    spy.mockRestore()
  })

  it('stops retrying after the transient retry cap', () => {
    // If the lookup stays out of bounds the boundary must give up instead of
    // looping a setState/render cycle forever.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let attempts = 0

    function AlwaysBoom(): null {
      attempts += 1
      throw lookupError
    }

    const { container } = render(
      <MessageRenderBoundary resetKey="a">
        <AlwaysBoom />
      </MessageRenderBoundary>
    )

    // Drain retries (bounded, so a boundary that never gives up fails here
    // instead of hanging); the exact cap is an implementation choice. Each
    // retry can sit behind a growing delay, so step the clock far enough to
    // fire whichever one is armed.
    for (let retry = 0; retry < 50 && vi.getTimerCount() > 0; retry += 1) {
      act(() => {
        vi.advanceTimersByTime(10_000)
      })
    }

    // The boundary gave up: it stays null and arms no further timer.
    expect(vi.getTimerCount()).toBe(0)
    expect(container.innerHTML).toBe('')

    const settledAttempts = attempts

    act(() => {
      vi.advanceTimersByTime(1000)
    })

    expect(attempts).toBe(settledAttempts)
    spy.mockRestore()
  })

  it('resets the retry budget after a successful recovery', () => {
    // The cap bounds a single streak of consecutive transient catches. A
    // recovered boundary must get a fresh budget, otherwise enough separate
    // races over a long session would permanently blank the turn.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let failing = true

    function MaybeBoom() {
      if (failing) {
        throw lookupError
      }

      return <div>turn content</div>
    }

    const { rerender } = render(
      <MessageRenderBoundary resetKey="a">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    // The mount is the first streak; five more follow. With a lifetime
    // budget the sixth streak would find the cap exhausted and stay blank.
    // Each rerender needs a fresh element: React bails out on an identical
    // element reference and the child would never re-render (or re-throw).
    for (let streak = 0; streak < 6; streak += 1) {
      expect(screen.queryByText('turn content')).toBeNull()

      failing = false

      act(() => {
        vi.advanceTimersByTime(0)
      })

      expect(screen.getByText('turn content')).toBeTruthy()

      failing = true

      rerender(
        <MessageRenderBoundary resetKey="a">
          <MaybeBoom />
        </MessageRenderBoundary>
      )
    }

    spy.mockRestore()
  })

  it('retries the keyed useClientLookup Key-not-found race and recovers', () => {
    // After the Unstable_MessageById switch the store reports the same
    // transient snapshot race with the key wording instead of the index one.
    vi.useFakeTimers()
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let failing = true

    function MaybeBoom() {
      if (failing) {
        throw new Error('useClientLookup: Key "assistant-stream-1" not found')
      }

      return <div>turn content</div>
    }

    render(
      <MessageRenderBoundary resetKey="a">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    expect(screen.queryByText('turn content')).toBeNull()

    failing = false

    act(() => {
      vi.advanceTimersByTime(0)
    })

    expect(screen.getByText('turn content')).toBeTruthy()
    spy.mockRestore()
  })

  it.each([
    ['useClientLookup: Element has no key'],
    ['Key "assistant-stream-1" not found'],
    ['someOtherHook: Key "assistant-stream-1" not found'],
    ['Cannot read properties of undefined (reading "message")']
  ])('contains the structural or non-store error %s inline without retrying', message => {
    vi.useFakeTimers()
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    outerCaught.length = 0

    render(
      <RecordingBoundary>
        <MessageRenderBoundary resetKey="a">
          <Boom error={new Error(message)} />
        </MessageRenderBoundary>
      </RecordingBoundary>
    )

    // Not swallowed silently (a visible fallback), not re-thrown to the pane,
    // and no retry timer for a failure that cannot heal itself.
    expect(screen.getAllByRole('alert')).toHaveLength(1)
    expect(outerCaught).toHaveLength(0)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('auto-recovers a React portal teardown race in place, then shows the card once the budget is spent', () => {
    // Radix portals inside a turn (reaction picker popover) can hit React's
    // own teardown race. ErrorBoundary auto-recovers that class at every
    // scope; the turn boundary must not turn it into a sticky Retry card.
    vi.useFakeTimers()
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    let failing = true

    function PortalRace() {
      if (failing) {
        throw new Error('Tried to unmount a fiber that is already unmounted.')
      }

      return <div>turn content</div>
    }

    const { rerender } = render(
      <MessageRenderBoundary resetKey="a">
        <PortalRace />
      </MessageRenderBoundary>
    )

    failing = false

    act(() => {
      vi.advanceTimersByTime(0)
    })

    expect(screen.getByText('turn content')).toBeTruthy()
    expect(screen.queryAllByRole('alert')).toHaveLength(0)

    // A persistent race exhausts the shared budget (3 per window) and
    // surfaces the inline card instead of looping.
    failing = true

    for (let attempt = 0; attempt < 10; attempt += 1) {
      rerender(
        <MessageRenderBoundary resetKey="a">
          <PortalRace />
        </MessageRenderBoundary>
      )
      act(() => {
        vi.advanceTimersByTime(0)
      })
    }

    expect(vi.getTimerCount()).toBe(0)
    expect(screen.getAllByRole('alert')).toHaveLength(1)
  })

  it('reports a row that first throws during a structural change once, and recovers on the next one', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const reportRendererError = vi.fn()
    vi.stubGlobal('hermesDesktop', { reportRendererError })

    let failing = false

    function MaybeBoom() {
      if (failing) {
        throw new Error('malformed tool card')
      }

      return <div>turn content</div>
    }

    const { rerender } = render(
      <MessageRenderBoundary resetKey="a">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    failing = true
    rerender(
      <MessageRenderBoundary resetKey="b">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    // The reset is for an error caught BEFORE the key changed; a fresh catch
    // in the same update must not be cleared and re-thrown (double report).
    expect(reportRendererError).toHaveBeenCalledTimes(1)
    expect(screen.getAllByRole('alert')).toHaveLength(1)

    failing = false
    rerender(
      <MessageRenderBoundary resetKey="c">
        <MaybeBoom />
      </MessageRenderBoundary>
    )

    expect(screen.getByText('turn content')).toBeTruthy()
    vi.unstubAllGlobals()
  })

  it('keeps sibling rows and the composer mounted when one message throws', () => {
    // Production shape: the chat pane's ContribBoundary wraps every TurnRow
    // (each in its own MessageRenderBoundary) plus the composer. One bad
    // message must not unwind to the pane and blank the rest of the chat.
    vi.spyOn(console, 'error').mockImplementation(() => undefined)

    let broken = true

    function Row({ id }: { id: string }) {
      if (id === 'm2' && broken) {
        throw new Error('malformed tool card')
      }

      return <div data-row={id} />
    }

    const { container } = render(
      <ErrorBoundary fallback={() => <div data-pane-fallback="" />} label="contrib:workspace">
        {['m1', 'm2', 'm3'].map(id => (
          <MessageRenderBoundary key={id} resetKey="a">
            <Row id={id} />
          </MessageRenderBoundary>
        ))}
        <textarea data-composer="" />
      </ErrorBoundary>
    )

    const composer = container.querySelector('[data-composer]')

    expect(container.querySelectorAll('[data-pane-fallback]')).toHaveLength(0)
    expect(container.querySelectorAll('[data-row]')).toHaveLength(2)
    expect(composer).not.toBeNull()
    expect(screen.getAllByRole('alert')).toHaveLength(1)

    // Retry while the turn is still broken: it re-catches into one card.
    fireEvent.click(within(screen.getByRole('alert')).getByRole('button'))
    expect(screen.getAllByRole('alert')).toHaveLength(1)
    expect(container.querySelectorAll('[data-row]')).toHaveLength(2)

    // Fault cleared: Retry restores the turn in place, pane and composer untouched.
    broken = false
    fireEvent.click(within(screen.getByRole('alert')).getByRole('button'))
    expect(screen.queryAllByRole('alert')).toHaveLength(0)
    expect(container.querySelector('[data-row="m2"]')).not.toBeNull()
    expect(container.querySelectorAll('[data-pane-fallback]')).toHaveLength(0)
    expect(container.querySelector('[data-composer]')).toBe(composer)
  })
})
