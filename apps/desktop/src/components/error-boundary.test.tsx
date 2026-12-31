import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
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

  it('keeps self-drawn window controls reachable on crash when custom window controls are enabled', () => {
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
    const originalDesktop = desktopWindow.hermesDesktop
    const close = vi.fn()
    const minimize = vi.fn()
    const toggleMaximize = vi.fn()

    try {
      desktopWindow.hermesDesktop = {
        windowControls: { close, custom: true, minimize, toggleMaximize }
      } as unknown as Window['hermesDesktop']

      const Bomb = makeBomb({ error: new Error('fatal render crash') })

      const first = render(
        <RootErrorBoundary>
          <Bomb />
        </RootErrorBoundary>
      )

      fireEvent.click(screen.getByRole('button', { name: 'Close window' }))
      expect(close).toHaveBeenCalledExactlyOnceWith()
      first.unmount()

      desktopWindow.hermesDesktop = {
        windowControls: { close, custom: false, minimize, toggleMaximize }
      } as unknown as Window['hermesDesktop']

      render(
        <RootErrorBoundary>
          <Bomb />
        </RootErrorBoundary>
      )

      expect(screen.queryByRole('button', { name: 'Close window' })).toBeNull()
    } finally {
      if (originalDesktop) {
        desktopWindow.hermesDesktop = originalDesktop
      } else {
        delete desktopWindow.hermesDesktop
      }
    }
  })
})

// The browser-hosted Webapp shows the sibling throw site of the same teardown
// race: React's commit phase calls `removeChild` on a portal/host node whose
// parent a subtree swap already changed, and the DOM answers NotFoundError.
// Chrome localizes DOMException text, so the browser's own zh-UI wording is the
// message a Chinese user actually sees and must still self-heal.
const REMOVE_CHILD_ERROR_ZH = new DOMException(
  '无法对"Node"执行"removeChild"操作：要删除的节点不是此节点的子节点。',
  'NotFoundError'
)

const REMOVE_CHILD_ERROR_EN = new DOMException(
  "Failed to execute 'removeChild' on 'Node': The node to be removed is not a child of this node.",
  'NotFoundError'
)

const domRemovalRecoveryWarningCount = (calls: unknown[][]) =>
  calls.filter(call => call.some(value => String(value).includes('auto-recovering from DOM removal'))).length

describe('ErrorBoundary DOM removal race recovery', () => {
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
    ['the localized zh-UI message Chrome reports', REMOVE_CHILD_ERROR_ZH],
    ['the English message', REMOVE_CHILD_ERROR_EN]
  ])('auto-recovers the root boundary from %s', (_label, error) => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const box: { error: Error | null } = { error }
    const Bomb = makeBomb(box)

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    box.error = null
    void act(() => vi.runOnlyPendingTimers())

    expect(screen.getByText('recovered')).toBeTruthy()
    expect(domRemovalRecoveryWarningCount(warnSpy.mock.calls)).toBe(1)
  })

  it('stops retrying a persistent DOM removal race after the recovery budget is exhausted', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const Bomb = makeBomb({ error: REMOVE_CHILD_ERROR_ZH })

    render(
      <ErrorBoundary fallback={() => <div>scoped fallback</div>} label="contrib:chat">
        <Bomb />
      </ErrorBoundary>
    )

    for (let attempt = 0; attempt < 4; attempt += 1) {
      void act(() => vi.runOnlyPendingTimers())
    }

    expect(screen.getByText('scoped fallback')).toBeTruthy()
    expect(domRemovalRecoveryWarningCount(warnSpy.mock.calls)).toBe(3)
    expect(vi.getTimerCount()).toBe(0)
  })

  it('does not auto-recover an unrelated Error that only borrows the name', () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    const plain = Object.assign(new Error('session not found'), { name: 'NotFoundError' })
    const Bomb = makeBomb({ error: plain })

    render(
      <RootErrorBoundary>
        <Bomb />
      </RootErrorBoundary>
    )

    void act(() => vi.runAllTimers())

    expect(domRemovalRecoveryWarningCount(warnSpy.mock.calls)).toBe(0)
  })
})
