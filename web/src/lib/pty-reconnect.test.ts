import { describe, expect, it, vi } from 'vitest'

import {
  PTY_RECONNECT_BASE_MS,
  PTY_RECONNECT_MAX_MS,
  deferPtyReconnect,
  ptyReconnectDelayMs,
  shouldBlockPtyInput,
  shouldReconnectPtyOnPageResume
} from './pty-reconnect'

describe('deferPtyReconnect', () => {
  it('defers an inactive route or hidden document exactly once per call', () => {
    for (const [active, visibility] of [[false, 'visible'], [true, 'hidden'], [false, 'hidden']] as const) {
      const onDeferred = vi.fn()
      expect(deferPtyReconnect(active, visibility, onDeferred)).toBe(true)
      expect(onDeferred).toHaveBeenCalledTimes(1)
    }
  })

  it('keeps an active page eligible for reconnect, including without a document', () => {
    const onDeferred = vi.fn()
    expect(deferPtyReconnect(true, 'visible', onDeferred)).toBe(false)
    expect(deferPtyReconnect(true, undefined, onDeferred)).toBe(false)
    expect(onDeferred).not.toHaveBeenCalled()
  })
})

describe('shouldReconnectPtyOnPageResume', () => {
  it('reconnects a missing socket when the active page becomes visible', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: null,
        ptyState: 'reconnecting'
      })
    ).toBe(true)
  })

  it('reconnects closed or closing sockets on visible resume', () => {
    for (const socketReadyState of [2, 3]) {
      expect(
        shouldReconnectPtyOnPageResume({
          isActive: true,
          visibilityState: 'visible',
          online: true,
          socketReadyState,
          ptyState: 'reconnecting'
        })
      ).toBe(true)
    }
  })

  it('does not restart the ladder on focus/online after it gave up; only the Reconnect button does', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: 3,
        ptyState: 'closed',
        reconnectGaveUp: true
      })
    ).toBe(false)
  })

  it('does not reconnect an open socket on visible resume', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: 1,
        ptyState: 'open'
      })
    ).toBe(false)
  })

  it('reconnects a still-connecting socket when the page is already in reconnecting state', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: 0,
        ptyState: 'reconnecting'
      })
    ).toBe(true)
  })

  it('does not reconnect while the page is hidden', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'hidden',
        online: true,
        socketReadyState: 3,
        ptyState: 'reconnecting'
      })
    ).toBe(false)
  })

  it('defers reconnect while offline', () => {
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: false,
        socketReadyState: 3,
        ptyState: 'reconnecting'
      })
    ).toBe(false)
  })

  it('does not fire a redundant reconnect while a connect is in flight (wsRef not yet assigned)', () => {
    // The async socket-open IIFE has begun but not yet assigned wsRef, so
    // socketReadyState reads null. Without the connectInFlight guard this
    // would return true and double-connect.
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: null,
        ptyState: 'connecting',
        connectInFlight: true
      })
    ).toBe(false)
  })

  it('still reconnects an in-flight connect when the page already believes it is closed', () => {
    // A stuck attempt the user is actively trying to recover (manual reconnect
    // or a closed state) must not be suppressed by the in-flight guard.
    expect(
      shouldReconnectPtyOnPageResume({
        isActive: true,
        visibilityState: 'visible',
        online: true,
        socketReadyState: null,
        ptyState: 'closed',
        connectInFlight: true
      })
    ).toBe(true)
  })
})

describe('shouldBlockPtyInput', () => {
  it('allows input only while the PTY socket is open', () => {
    expect(shouldBlockPtyInput('open')).toBe(false)
    expect(shouldBlockPtyInput('connecting')).toBe(true)
    expect(shouldBlockPtyInput('reconnecting')).toBe(true)
    expect(shouldBlockPtyInput('closed')).toBe(true)
    expect(shouldBlockPtyInput('ended')).toBe(true)
  })
})

describe('ptyReconnectDelayMs', () => {
  it('doubles from the base on each attempt and clamps at the cap', () => {
    expect(ptyReconnectDelayMs(1)).toBe(PTY_RECONNECT_BASE_MS)
    expect(ptyReconnectDelayMs(2)).toBe(Math.min(PTY_RECONNECT_BASE_MS * 2, PTY_RECONNECT_MAX_MS))
    expect(ptyReconnectDelayMs(99)).toBe(PTY_RECONNECT_MAX_MS)
  })
})
