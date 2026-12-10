// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { dispatchPluginNativeNotification } from '@/store/native-notifications'

import { emitGatewayEvent } from './events'
import { createPluginContext } from './plugin'

vi.mock('@/store/native-notifications', () => ({ dispatchPluginNativeNotification: vi.fn() }))

describe('createPluginContext.onDispose', () => {
  it('collects arbitrary cleanups so the host runs them on deactivate', () => {
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))

    let cleaned = false
    ctx.onDispose(() => {
      cleaned = true
    })

    // The cleanup is tracked alongside contribution/socket disposers, so the
    // loader's deactivate (which runs every collected disposer) tears it down.
    expect(disposers).toHaveLength(1)
    disposers.forEach(dispose => dispose())
    expect(cleaned).toBe(true)
  })
})

describe('createPluginContext.onEvent', () => {
  it('retires the gateway listener with the plugin, even when subscribed after register()', () => {
    // Runtime plugins are re-imported as a fresh module on every hot reload; a
    // gateway subscription the loader cannot see outlives its incarnation and
    // one event then fires once per reload (#112366). The ctx door is tracked.
    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))
    const seen: string[] = []

    // Deliberately outside any loader register() scope — the late-subscription case.
    ctx.onEvent('gateway.reconnecting', event => seen.push(event.type))
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 1 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])

    disposers.forEach(dispose => dispose())
    emitGatewayEvent({ type: 'gateway.reconnecting', payload: { attempt: 2 } } as never)
    expect(seen).toEqual(['gateway.reconnecting'])
  })
})

describe('createPluginContext.os', () => {
  it('dispatches a native notification attributed to the plugin', () => {
    const ctx = createPluginContext('demo')
    ctx.os.notify({ body: 'b', title: 't' })
    expect(dispatchPluginNativeNotification).toHaveBeenCalledWith('demo', { body: 'b', title: 't' })
  })

  it('resolves false (never throws) when the desktop bridge is missing', async () => {
    const ctx = createPluginContext('demo')

    // jsdom has no window.hermesDesktop — the exact older-shell/browser case.
    await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(false)
    await expect(ctx.os.revealPath('/tmp')).resolves.toBe(false)
    await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    // The pickers answer with a path, so their "unavailable" is null.
    await expect(ctx.os.pickSavePath()).resolves.toBeNull()
    await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
  })

  it('file pickers return the chosen path, and null on cancel', async () => {
    const bridge = {
      selectPaths: vi.fn().mockResolvedValue(['/tmp/board.tar.gz']),
      selectSavePath: vi.fn().mockResolvedValue('/tmp/out.tar.gz')
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')

      await expect(ctx.os.pickSavePath({ title: 'Save' })).resolves.toBe('/tmp/out.tar.gz')
      expect(bridge.selectSavePath).toHaveBeenCalledWith({ title: 'Save' })

      await expect(ctx.os.pickOpenPath({ title: 'Open' })).resolves.toBe('/tmp/board.tar.gz')
      expect(bridge.selectPaths).toHaveBeenCalledWith({ multiple: false, title: 'Open' })

      // Cancel: the save dialog resolves null, the open dialog an empty list.
      bridge.selectSavePath.mockResolvedValue(null)
      bridge.selectPaths.mockResolvedValue([])
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('file pickers degrade to null on an older shell that lacks them', async () => {
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {}

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.pickSavePath()).resolves.toBeNull()
      await expect(ctx.os.pickOpenPath()).resolves.toBeNull()
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })

  it('routes through the bridge and turns a bridge throw into false', async () => {
    const bridge = {
      openExternal: vi.fn().mockResolvedValue(undefined),
      revealPath: vi.fn().mockResolvedValue(true),
      writeClipboard: vi.fn().mockRejectedValue(new Error('nope'))
    }

    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = bridge

    try {
      const ctx = createPluginContext('demo')
      await expect(ctx.os.openExternal('https://example.com')).resolves.toBe(true)
      expect(bridge.openExternal).toHaveBeenCalledWith('https://example.com')
      await expect(ctx.os.revealPath('/tmp')).resolves.toBe(true)
      await expect(ctx.os.writeClipboard('hi')).resolves.toBe(false)
    } finally {
      delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    }
  })
})

describe('createPluginContext.setInterval', () => {
  afterEach(() => {
    vi.useRealTimers()
    vi.restoreAllMocks()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' })
  })

  it('pauses when the window is hidden or minimized and resumes when visible again', () => {
    vi.useFakeTimers()

    let onWindowState: ((payload: { isMinimized?: boolean; isVisible?: boolean }) => void) | undefined
    const offWindowState = vi.fn()
    ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
      onWindowStateChanged: (cb: (payload: { isMinimized?: boolean; isVisible?: boolean }) => void) => {
        onWindowState = cb
        return offWindowState
      }
    }

    const disposers: Array<() => void> = []
    const ctx = createPluginContext('demo', dispose => disposers.push(dispose))
    const ticks = vi.fn()

    ctx.setInterval(ticks, 1000)

    vi.advanceTimersByTime(2500)
    expect(ticks).toHaveBeenCalledTimes(2)

    // Hide via Page Visibility API: ticks stop.
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' })
    document.dispatchEvent(new Event('visibilitychange'))
    vi.advanceTimersByTime(5000)
    expect(ticks).toHaveBeenCalledTimes(2)

    // Visible again: ticks resume.
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' })
    document.dispatchEvent(new Event('visibilitychange'))
    vi.advanceTimersByTime(2000)
    expect(ticks).toHaveBeenCalledTimes(4)

    // Minimized via Electron window state: ticks pause again.
    onWindowState?.({ isMinimized: true, isVisible: true })
    vi.advanceTimersByTime(4000)
    expect(ticks).toHaveBeenCalledTimes(4)

    // Restored: ticks resume.
    onWindowState?.({ isMinimized: false, isVisible: true })
    vi.advanceTimersByTime(1000)
    expect(ticks).toHaveBeenCalledTimes(5)

    // Plugin unload cleans up both timer and window-state subscription.
    disposers.forEach(dispose => dispose())
    vi.advanceTimersByTime(5000)
    expect(ticks).toHaveBeenCalledTimes(5)
    expect(offWindowState).toHaveBeenCalledTimes(1)
  })

  it('does not schedule while created in an already-hidden window until shown', () => {
    vi.useFakeTimers()
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' })

    const ctx = createPluginContext('demo')
    const ticks = vi.fn()
    const stop = ctx.setInterval(ticks, 1000)

    vi.advanceTimersByTime(4000)
    expect(ticks).toHaveBeenCalledTimes(0)

    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'visible' })
    document.dispatchEvent(new Event('visibilitychange'))
    vi.advanceTimersByTime(2000)
    expect(ticks).toHaveBeenCalledTimes(2)

    stop()
    vi.advanceTimersByTime(3000)
    expect(ticks).toHaveBeenCalledTimes(2)
  })

  it('keeps firing when runInBackground is explicitly enabled', () => {
    vi.useFakeTimers()
    Object.defineProperty(document, 'visibilityState', { configurable: true, value: 'hidden' })

    const ctx = createPluginContext('demo')
    const ticks = vi.fn()
    const stop = ctx.setInterval(ticks, 1000, { runInBackground: true })

    vi.advanceTimersByTime(3000)
    expect(ticks).toHaveBeenCalledTimes(3)

    stop()
  })
})
