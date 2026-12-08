// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { installMockApiClient, MockApiClient } from './mock-api-client'
import { resetDesktopFileState, resetDesktopTestState } from './reset-desktop-state'

describe('MockApiClient', () => {
  it('matches registered routes by method, path, and scope while recording requests', async () => {
    installMockApiClient()

    const profilesSpy = MockApiClient.addMockResponse({
      body: { profiles: ['default', 'work'] },
      method: 'GET',
      path: '/api/profiles',
      profile: 'work'
    })

    const createSpy = MockApiClient.addMockResponse({
      body: { ok: true },
      method: 'POST',
      path: /^\/api\/sessions/g
    })

    const profiles = await window.hermesDesktop.api<{ profiles: string[] }>({
      path: '/api/profiles?include_hidden=1',
      profile: 'work'
    })

    const createdFirst = await window.hermesDesktop.api<{ ok: boolean }>({
      body: { title: 'Draft 1' },
      method: 'POST',
      path: '/api/sessions'
    })

    const createdSecond = await window.hermesDesktop.api<{ ok: boolean }>({
      body: { title: 'Draft 2' },
      method: 'POST',
      path: '/api/sessions'
    })

    expect(profiles).toEqual({ profiles: ['default', 'work'] })
    expect(createdFirst).toEqual({ ok: true })
    expect(createdSecond).toEqual({ ok: true })
    expect(profilesSpy).toHaveBeenCalledTimes(1)
    expect(createSpy).toHaveBeenCalledTimes(2)
    expect(MockApiClient.getRequests()).toHaveLength(3)
  })

  it('rejects unregistered routes and clears routes on resetDesktopTestState', async () => {
    installMockApiClient()
    MockApiClient.addMockResponse({ body: { ok: true }, path: '/api/status' })
    await expect(window.hermesDesktop.api({ path: '/api/status' })).resolves.toEqual({ ok: true })

    resetDesktopTestState()
    installMockApiClient()

    await expect(window.hermesDesktop.api({ path: '/api/status' })).rejects.toThrow(
      'MockApiClient: unexpected GET /api/status'
    )
    expect(MockApiClient.getRequests()).toHaveLength(1)
  })
})

describe('resetDesktopTestState and resetDesktopFileState', () => {
  it('preserves file-level root dataset in per-test reset and restores globals, listeners, and storage on file reset', () => {
    const listener = vi.fn()
    const hmrKey = Symbol.for('hermes.desktop.testResetProbe')

    document.documentElement.dataset.hermesDesktopHost = 'browser'
    document.body.setAttribute('data-scroll-locked', '1')
    document.body.style.pointerEvents = 'none'
    Object.defineProperty(navigator, 'platform', { configurable: true, value: 'Win32' })
    window.localStorage.setItem('probe-key', 'value')
    window.addEventListener('hermes-reset-probe', listener)
    ;(globalThis as Record<symbol, unknown>)[hmrKey] = { dirty: true }
    ;(window as unknown as Record<string, unknown>).__HERMES_PROBE__ = 'dirty'

    resetDesktopTestState()
    expect(document.documentElement.dataset.hermesDesktopHost).toBe('browser')
    expect(document.body.hasAttribute('data-scroll-locked')).toBe(false)
    expect(document.body.style.pointerEvents).toBe('')

    resetDesktopFileState()
    window.dispatchEvent(new Event('hermes-reset-probe'))

    expect(listener).not.toHaveBeenCalled()
    expect(document.documentElement.dataset.hermesDesktopHost).toBeUndefined()
    expect(navigator.platform).not.toBe('Win32')
    expect(window.localStorage.getItem('probe-key')).toBeNull()
    expect(hmrKey in globalThis).toBe(false)
    expect('__HERMES_PROBE__' in window).toBe(false)
  })

  it('skips a requestAnimationFrame callback canceled by an earlier callback in the same frame', async () => {
    const second = vi.fn()
    let secondId = 0

    const first = vi.fn(() => {
      window.cancelAnimationFrame(secondId)
    })

    window.requestAnimationFrame(first)
    secondId = window.requestAnimationFrame(second)

    await new Promise<void>(resolve => {
      window.setTimeout(resolve, 40)
    })

    expect(first).toHaveBeenCalledTimes(1)
    expect(second).not.toHaveBeenCalled()
  })

  it('restores non-writable URL static descriptors on file reset', () => {
    Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:stale') })
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })

    resetDesktopFileState()

    expect(vi.isMockFunction(URL.createObjectURL)).toBe(false)
    expect(vi.isMockFunction(URL.revokeObjectURL)).toBe(false)

    // Restored static methods must be writable again (assignment must not throw).
    const originalCreate = URL.createObjectURL
    const originalRevoke = URL.revokeObjectURL
    URL.createObjectURL = vi.fn(() => 'blob:writable')
    URL.revokeObjectURL = vi.fn()
    URL.createObjectURL = originalCreate
    URL.revokeObjectURL = originalRevoke
  })

  it('keeps fake timers returning Node-compatible handles with unref() after a numeric setTimeout stub', () => {
    vi.stubGlobal('setTimeout', () => 0)
    resetDesktopFileState()

    vi.useFakeTimers()

    try {
      const handle = globalThis.setTimeout(() => undefined, 50) as unknown as { unref?: () => unknown }
      expect(typeof handle.unref).toBe('function')
      handle.unref?.()
    } finally {
      vi.useRealTimers()
    }
  })
})
