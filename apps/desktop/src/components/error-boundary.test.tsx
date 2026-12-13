import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { Fragment, StrictMode, useEffect, useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { readOutbox } from '@/lib/ui-preferences/outbox'
import { hydrateFromSnapshot, startUiPreferencesSync } from '@/lib/ui-preferences/sync'

import { ErrorBoundary, RootErrorBoundary } from './error-boundary'

const CURRENT_LOOKUP_ERROR = new Error('useClientLookup: Index 6 out of bounds (length: 2)')
const RELOAD_WINDOW = { name: 'Reload window', role: 'button' } as const

function makeBomb(box: { error: Error | null }) {
  return function Bomb() {
    if (box.error) {
      throw box.error
    }

    return <div>recovered</div>
  }
}

const recoveryWarningCount = (calls: unknown[][]) =>
  calls.filter(call => call.some(value => String(value).includes('auto-recovering from assistant-ui lookup'))).length

describe('ErrorBoundary assistant-ui lookup recovery', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(0)
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })
  it.each([
    ['the current useClientLookup error', CURRENT_LOOKUP_ERROR],
    ['the legacy tapClientLookup error', new Error('tapClientLookup: Index 6 out of bounds (length: 2)')],
    ['the legacy tapClientResource error', new Error('tapClientResource: Index 6 out of bounds (length: 2)')]
  ])('recovers the production root composition without StrictMode after %s clears', (_label, error) => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    box.error = null
    act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(screen.queryByRole(RELOAD_WINDOW.role, { name: RELOAD_WINDOW.name })).toBeNull()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('recovers the production root composition when StrictMode replays its mount lifecycle', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: CURRENT_LOOKUP_ERROR }
    const Bomb = makeBomb(box)

    render(
      <StrictMode>
        <RootErrorBoundary>
          <Bomb />
        </RootErrorBoundary>
      </StrictMode>
    )

    box.error = null
    act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(1)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('stops retrying a persistent lookup error after the recovery budget is exhausted', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: CURRENT_LOOKUP_ERROR }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    for (let attempt = 0; attempt < 4; attempt += 1) {
      act(() => vi.runOnlyPendingTimers())
    }

    expect(screen.getByRole(RELOAD_WINDOW.role, { name: RELOAD_WINDOW.name })).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(3)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('starts a fresh automatic recovery budget at the 5 second window boundary', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: CURRENT_LOOKUP_ERROR }
    const Bomb = makeBomb(box)

    const view = render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    for (let attempt = 0; attempt < 3; attempt += 1) {
      box.error = null
      act(() => vi.runOnlyPendingTimers())
      expect(screen.getByText('recovered')).toBeTruthy()

      if (attempt < 2) {
        box.error = CURRENT_LOOKUP_ERROR
        view.rerender(
          <RootErrorBoundary>
            <Bomb />
          </RootErrorBoundary>
        )
      }
    }

    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(3)
    act(() => vi.advanceTimersByTime(5_000))

    box.error = CURRENT_LOOKUP_ERROR
    view.rerender(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )
    expect(vi.getTimerCount()).toBe(1)

    box.error = null
    act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(4)
  })

  it('manual retry replaces an active timer, resets the budget, and can exhaust again', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: CURRENT_LOOKUP_ERROR }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    expect(vi.getTimerCount()).toBe(1)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(vi.getTimerCount()).toBe(1)

    for (let attempt = 0; attempt < 3; attempt += 1) {
      act(() => vi.runOnlyPendingTimers())
    }

    expect(screen.getByRole(RELOAD_WINDOW.role, { name: RELOAD_WINDOW.name })).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(4)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('cancels an owned automatic recovery timer when unmounted', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: CURRENT_LOOKUP_ERROR })

    const view = render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    expect(vi.getTimerCount()).toBe(1)
    view.unmount()
    expect(vi.getTimerCount()).toBe(0)
    act(() => vi.runAllTimers())
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('does not auto-recover the same error in a scoped boundary', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: CURRENT_LOOKUP_ERROR })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="thread">
        <Bomb />
      </ErrorBoundary>
    )

    act(() => vi.runAllTimers())

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(0)
  })

  it.each([
    ['a differently cased classifier near-miss', new Error('UseClientLookup: Index 6 out of bounds (length: 2)')],
    ['a non-bounds lookup error', new Error('useClientLookup: Key "missing" not found')],
    ['an unrelated render error', new Error('some unrelated application error')]
  ])('does not auto-recover %s at root', (_label, error) => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error })

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    act(() => vi.runAllTimers())

    expect(screen.getByRole(RELOAD_WINDOW.role, { name: RELOAD_WINDOW.name })).toBeTruthy()
    expect(recoveryWarningCount(warnSpy.mock.calls)).toBe(0)
  })
})

// #98654: Radix portal teardown racing a host subtree swap makes vendor React
// throw "Tried to unmount a fiber that is already unmounted" from INSIDE
// whatever boundary hosts the portal (observed as `contrib:workspace`), so the
// pane blanks until a manual Retry. The tree settles once the swap completes,
// so a scoped boundary gets the same capped auto-recovery the root gets for
// assistant-ui races.
const PORTAL_UNMOUNT_ERROR = new Error('Tried to unmount a fiber that is already unmounted')

const portalRecoveryWarningCount = (calls: unknown[][]) =>
  calls.filter(call => call.some(value => String(value).includes('auto-recovering from portal teardown'))).length

describe('ErrorBoundary portal teardown recovery', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(0)
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it('auto-recovers a scoped boundary that hosts the portal race (#98654)', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: PORTAL_UNMOUNT_ERROR }
    const Bomb = makeBomb(box)

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    box.error = null
    act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(screen.queryByText('scoped fallback')).toBeNull()
    expect(portalRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('stops retrying a persistent portal race after the recovery budget is exhausted', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: PORTAL_UNMOUNT_ERROR })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    for (let attempt = 0; attempt < 4; attempt += 1) {
      act(() => vi.runOnlyPendingTimers())
    }

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(portalRecoveryWarningCount(warnSpy.mock.calls)).toBe(3)
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each([
    ['a near-miss unmount message', new Error('Tried to unmount a fiber that was painted twice')],
    ['an unrelated render error', new Error('some unrelated application error')]
  ])('does not auto-recover %s in a scoped boundary', (_label, error) => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    act(() => vi.runAllTimers())

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(portalRecoveryWarningCount(warnSpy.mock.calls)).toBe(0)
  })

  it('recovers at root as well, sharing the same budget as scoped boundaries', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: PORTAL_UNMOUNT_ERROR }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    box.error = null
    act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(portalRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })
})

// The DOM-level sibling of the portal teardown race: React's commitPlacement()
// places a new node with `parent.insertBefore(node, getHostSibling(...))`, and
// when the host subtree was swapped underneath React the reference node is no
// longer a child of the parent, so the browser throws NotFoundError. Chromium
// words it "Failed to execute 'insertBefore' on 'Node': The node before which
// the new node is to be inserted is not a child of this node." — the exact
// crash the desktop app showed. It surfaces through the DOM rather than the
// fiber graph, so the portal-class regex above never matched it and the view
// blanked until a manual Retry.
const DOM_DESYNC_ERRORS = [
  new Error(
    "Failed to execute 'insertBefore' on 'Node': The node before which the new node is to be inserted is not a child of this node."
  ),
  new Error("Failed to execute 'removeChild' on 'Node': The node to be removed is not a child of this node."),
  // jsdom's wording for the same failure.
  new Error('The child can not be found in the parent.')
]

const domRecoveryWarningCount = (calls: unknown[][]) =>
  calls.filter(call => call.some(value => String(value).includes('auto-recovering from DOM desync'))).length

describe('ErrorBoundary DOM desync recovery', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(0)
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
  })

  it.each(DOM_DESYNC_ERRORS)('auto-recovers the commit-phase DOM desync: %s', error => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error }
    const Bomb = makeBomb(box)

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    box.error = null
    void act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(screen.queryByText('scoped fallback')).toBeNull()
    expect(domRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('recovers at the root boundary too', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error: DOM_DESYNC_ERRORS[0] }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    box.error = null
    void act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(domRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('stops retrying a persistent DOM desync after the recovery budget is exhausted', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: DOM_DESYNC_ERRORS[0] })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    for (let attempt = 0; attempt < 4; attempt += 1) {
      void act(() => vi.runOnlyPendingTimers())
    }

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(domRecoveryWarningCount(warnSpy.mock.calls)).toBe(3)
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each([
    ['a near-miss DOM message', new Error('the node is not a child of this container')],
    ['an unrelated render error', new Error('some unrelated application error')]
  ])('does not auto-recover %s', (_label, error) => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Bomb />
      </ErrorBoundary>
    )

    void act(() => vi.runAllTimers())

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(domRecoveryWarningCount(warnSpy.mock.calls)).toBe(0)
  })

  // The synthetic errors above cover the classifier; this one proves the
  // REAL failure reaches the boundary. A component mutates a DOM node React
  // owns (the find-in-page walker splits React's text nodes) and the next
  // commit must place a sibling before it, so React's commitPlacement() calls
  // insertBefore() with a detached reference and the browser throws.
  it('auto-recovers a REAL commit-phase insertBefore desync', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    let bump = () => {}

    function Detaching() {
      const [version, setVersion] = useState(1)

      bump = () => setVersion(2)

      useEffect(() => {
        if (version !== 1) {
          return
        }

        // eslint-disable-next-line no-restricted-globals -- the desync needs the live document
        const para = document.getElementById('para')

        if (!para) {
          return
        }

        const textNode = para.lastChild

        if (!textNode || textNode.nodeType !== 3) {
          return
        }

        // eslint-disable-next-line no-restricted-globals -- the desync needs the live document
        const fragment = document.createDocumentFragment()

        // eslint-disable-next-line no-restricted-globals -- the desync needs the live document
        fragment.appendChild(document.createTextNode('ta'))
        // eslint-disable-next-line no-restricted-globals -- the desync needs the live document
        const mark = document.createElement('mark')

        mark.className = 'find-hit'
        mark.textContent = 'i'
        fragment.appendChild(mark)
        // eslint-disable-next-line no-restricted-globals -- the desync needs the live document
        fragment.appendChild(document.createTextNode('l'))
        para.replaceChild(fragment, textNode)
      }, [version])

      return (
        <div>
          <p id="para">
            {version === 1
              ? [<span key="a">alpha</span>, <Fragment key="t">tail</Fragment>]
              : [<span key="a">alpha</span>, <em key="x">X</em>, <Fragment key="t">tail</Fragment>]}
          </p>
        </div>
      )
    }

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:workspace">
        <Detaching />
      </ErrorBoundary>
    )

    await act(async () => {
      bump()
    })

    // The boundary schedules its recovery on a timer.
    await act(async () => {
      vi.runOnlyPendingTimers()
    })

    expect(domRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
    expect(screen.queryByText('scoped fallback')).toBeNull()
    // The subtree is recreated from scratch, so the view is usable again —
    // this is the difference between a self-heal and the blank view the
    // desktop app showed.
    expect(screen.getByText('alpha')).toBeTruthy()
  })
})

describe('RootErrorFallback classic recovery', () => {
  const SHELL_KEY = 'hermes.desktop.agentShell.v1'
  let stopSync: (() => void) | undefined
  let resetChoice: (() => void) | undefined

  afterEach(() => {
    stopSync?.()
    stopSync = undefined
    resetChoice?.()
    resetChoice = undefined
    cleanup()
    vi.restoreAllMocks()
    document.documentElement.removeAttribute('data-shell')
    window.localStorage.clear()
    window.sessionStorage.clear()
  })

  it('persists the classic choice through the outbox so the next boot cannot restore the redesign', async () => {
    const { $shellChoice } = await import('@/store/shell-variant')
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    window.localStorage.clear()
    window.sessionStorage.clear()
    resetChoice = () => $shellChoice.set(null)
    // The running sync turns the explicit choice into an outbox entry; `hydrateFromSnapshot`
    // honours that entry over the machine snapshot on the next native boot.
    stopSync = startUiPreferencesSync({
      read: () => new Promise<never>(() => {}),
      write: async () => ({ exists: true, revision: 1, values: {} })
    })

    const reload = vi.fn()
    const originalLocation = Object.getOwnPropertyDescriptor(window, 'location')!
    Object.defineProperty(window, 'location', { configurable: true, value: { reload } })
    const SWITCH = { name: 'Switch back to classic', role: 'button' } as const

    try {
      document.documentElement.setAttribute('data-shell', 'portal')
      const Bomb = makeBomb({ error: new Error('an unrelated application error') })

      render(
        <RootErrorBoundary>
          <Bomb />
        </RootErrorBoundary>
      )

      fireEvent.click(screen.getByRole(SWITCH.role, { name: SWITCH.name }))

      expect(window.localStorage.getItem(SHELL_KEY)).toBe('false')
      expect(readOutbox().values.get(SHELL_KEY)).toBe('false')
      expect(document.documentElement.getAttribute('data-shell')).toBeNull()
      expect(reload).toHaveBeenCalledTimes(1)

      // The next native boot still carries the redesign in its machine snapshot. The user's
      // explicit classic choice must survive it rather than trap them in the crash loop.
      hydrateFromSnapshot({
        exists: true,
        generation: 'g1',
        revision: 2,
        values: { [SHELL_KEY]: 'true' }
      })

      expect(window.localStorage.getItem(SHELL_KEY)).toBe('false')
    } finally {
      Object.defineProperty(window, 'location', originalLocation)
    }
  })

  it('offers switching back to classic only in the portal shell', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: new Error('an unrelated application error') })
    const SWITCH = { name: 'Switch back to classic', role: 'button' } as const

    const classic = render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )
    expect(screen.queryByRole(SWITCH.role, { name: SWITCH.name })).toBeNull()
    classic.unmount()

    document.documentElement.setAttribute('data-shell', 'portal')
    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )
    expect(screen.getByRole(SWITCH.role, { name: SWITCH.name })).toBeTruthy()
  })
})
