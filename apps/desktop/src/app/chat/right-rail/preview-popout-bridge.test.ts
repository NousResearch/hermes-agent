// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import type * as WindowsStore from '@/store/windows'

const isBrowserWindow = vi.hoisted(() => vi.fn(() => false))
const actOnActivePreview = vi.hoisted(() => vi.fn())
const readActivePreview = vi.hoisted(() => vi.fn())
const activePreviewScriptRunner = vi.hoisted(() => vi.fn(() => null))
const activePreviewNav = vi.hoisted(() => vi.fn(() => null))
const evaluatePreviewVaultBinding = vi.hoisted(() => vi.fn())
const openPreviewVaultBinding = vi.hoisted(() => vi.fn())
const closePreviewVaultBinding = vi.hoisted(() => vi.fn())

type Listener = (event: MessageEvent) => void

/** Same-origin BroadcastChannel never delivers to the posting window, so the
 *  unit test needs a bus that fans out to every subscriber including the sender. */
class LoopbackChannel {
  static listeners = new Map<string, Set<Listener>>()

  name: string

  constructor(name: string) {
    this.name = name
    const set = LoopbackChannel.listeners.get(name) ?? new Set()
    LoopbackChannel.listeners.set(this.name, set)
  }

  addEventListener(_type: 'message', listener: Listener) {
    const set = LoopbackChannel.listeners.get(this.name) ?? new Set()
    set.add(listener)
    LoopbackChannel.listeners.set(this.name, set)
  }

  removeEventListener(_type: 'message', listener: Listener) {
    LoopbackChannel.listeners.get(this.name)?.delete(listener)
  }

  postMessage(data: unknown) {
    const snapshot = [...(LoopbackChannel.listeners.get(this.name) ?? [])]

    for (const listener of snapshot) {
      listener({ data } as MessageEvent)
    }
  }

  close() {}
}

vi.stubGlobal('BroadcastChannel', LoopbackChannel)

vi.mock('@/store/windows', async importOriginal => {
  const actual = await importOriginal<typeof WindowsStore>()

  return {
    ...actual,
    isBrowserWindow: () => isBrowserWindow()
  }
})

vi.mock('./preview-act', () => ({
  actOnActivePreview: (...args: unknown[]) => actOnActivePreview(...args)
}))

vi.mock('./preview-reader', () => ({
  readActivePreview: (...args: unknown[]) => readActivePreview(...args)
}))

vi.mock('./preview-script-runner', () => ({
  activePreviewScriptRunner: () => activePreviewScriptRunner()
}))

vi.mock('./preview-nav', () => ({
  activePreviewNav: () => activePreviewNav()
}))

vi.mock('./preview-vault', () => ({
  evaluatePreviewVaultBinding: (...args: unknown[]) => evaluatePreviewVaultBinding(...args),
  openPreviewVaultBinding: (...args: unknown[]) => openPreviewVaultBinding(...args),
  closePreviewVaultBinding: (...args: unknown[]) => closePreviewVaultBinding(...args)
}))

/** Loopback stand-in for the preload IPC relay (window.hermesDesktop.windowRelay). */
function installDesktopRelay() {
  const listeners = new Set<(payload: unknown) => void>()

  const desktopWindow = window as unknown as { hermesDesktop?: Record<string, unknown> }

  desktopWindow.hermesDesktop = {
    windowRelay: {
      onMessage: (callback: (payload: unknown) => void) => {
        listeners.add(callback)

        return () => listeners.delete(callback)
      },
      send: (payload: unknown) => {
        for (const listener of [...listeners]) {
          listener(payload)
        }
      }
    }
  }

  return () => {
    delete desktopWindow.hermesDesktop
    listeners.clear()
  }
}

describe('preview pop-out bridge', () => {
  afterEach(() => {
    LoopbackChannel.listeners.clear()
    vi.resetModules()
    isBrowserWindow.mockReturnValue(false)
    actOnActivePreview.mockReset()
    readActivePreview.mockReset()
    activePreviewScriptRunner.mockReturnValue(null)
    activePreviewNav.mockReturnValue(null)
    evaluatePreviewVaultBinding.mockReset()
    openPreviewVaultBinding.mockReset()
    closePreviewVaultBinding.mockReset()
  })

  it('round-trips an act request to the browser pop-out responder', { timeout: 60_000 }, async () => {
    isBrowserWindow.mockReturnValue(true)
    actOnActivePreview.mockResolvedValue({ acted: 'click', success: true })

    const { installPopoutPreviewResponder, requestPopoutPreviewAct } = await import('./preview-popout-bridge')
    const stop = installPopoutPreviewResponder()

    try {
      const result = await requestPopoutPreviewAct({ kind: 'click', ref: 'btn-1' })

      expect(actOnActivePreview).toHaveBeenCalledWith({ kind: 'click', ref: 'btn-1' })
      expect(result).toEqual({ acted: 'click', success: true })
    } finally {
      stop()
    }
  })

  it('round-trips a read request over the preload IPC relay', async () => {
    isBrowserWindow.mockReturnValue(true)
    readActivePreview.mockResolvedValue({ kind: 'url', text: 'page' })
    const removeRelay = installDesktopRelay()

    try {
      const { installPopoutPreviewResponder, requestPopoutPreviewRead } = await import('./preview-popout-bridge')
      const stop = installPopoutPreviewResponder()

      try {
        const result = await requestPopoutPreviewRead({ count: 10, start: 0 })

        expect(readActivePreview).toHaveBeenCalledWith({ count: 10, start: 0 })
        expect(result).toEqual({ kind: 'url', text: 'page' })
      } finally {
        stop()
      }
    } finally {
      removeRelay()
    }
  })

  it('acts here once a page opened a moment ago turns up, instead of waiting for a pop-out', async () => {
    vi.useFakeTimers()

    try {
      const { requestPopoutPreviewAct, requestPopoutPreviewRead } = await import('./preview-popout-bridge')
      const settled = vi.fn()
      void requestPopoutPreviewAct({ kind: 'click', ref: 'btn-1' }, 'sess-a').then(settled)
      void requestPopoutPreviewRead({}, 'sess-a').then(settled)

      await vi.advanceTimersByTimeAsync(200)
      expect(settled).not.toHaveBeenCalled()

      activePreviewScriptRunner.mockReturnValue((async () => '') as never)
      await vi.advanceTimersByTimeAsync(100)
      // Null hands the call to this window's page.
      expect(settled.mock.calls).toEqual([[null], [null]])
    } finally {
      vi.useRealTimers()
    }
  })

  it('gives up on a chat with no page before the backend does, which would blame a missing app', async () => {
    vi.useFakeTimers()

    try {
      const { requestPopoutPreviewAct } = await import('./preview-popout-bridge')
      const settled = vi.fn()
      void requestPopoutPreviewAct({ kind: 'elements' }, 'sess-none').then(settled)

      // The gateway's first wait for an app is 10 seconds.
      await vi.advanceTimersByTimeAsync(5_000)
      expect(settled).toHaveBeenCalledWith(null)
    } finally {
      vi.useRealTimers()
    }
  })

  it('leaves a popped-out tab to its pop-out even when another page is live here', async () => {
    vi.useFakeTimers()
    const { $previewTabs, markBrowserTabPopped } = await import('@/store/preview')

    try {
      const { requestPopoutPreviewAct } = await import('./preview-popout-bridge')
      const target = { kind: 'url' as const, label: 'a', source: 'https://a.example', url: 'https://a.example' }
      $previewTabs.set([{ id: 'url:browser-a', pinned: false, sessionId: 'sess-a', target }])
      markBrowserTabPopped('url:browser-a', true)
      activePreviewScriptRunner.mockReturnValue((async () => '') as never)
      const settled = vi.fn()
      void requestPopoutPreviewAct({ kind: 'click', ref: 'btn-1' }, 'sess-a').then(settled)

      await vi.advanceTimersByTimeAsync(5_000)
      expect(settled).not.toHaveBeenCalled()
    } finally {
      markBrowserTabPopped('url:browser-a', false)
      vi.useRealTimers()
    }
  })

  it('answers only for the session whose tab the pop-out shows (#73890)', async () => {
    isBrowserWindow.mockReturnValue(true)
    actOnActivePreview.mockResolvedValue({ acted: 'click', success: true })
    window.history.replaceState(null, '', '/?win=browser&tab=url:browser-a')
    const { $previewTabs } = await import('@/store/preview')
    const url = (u: string) => ({ kind: 'url' as const, label: u, source: u, url: u })

    $previewTabs.set([
      { id: 'url:browser-a', pinned: false, sessionId: 'sess-a', target: url('https://a.example') },
      { id: 'url:browser-b', pinned: false, sessionId: 'sess-b', target: url('https://b.example') }
    ])

    const { installPopoutPreviewResponder, requestPopoutPreviewAct } = await import('./preview-popout-bridge')
    const stop = installPopoutPreviewResponder()
    vi.useFakeTimers()

    try {
      // sess-b's agent: the pop-out shows sess-a's tab, so it stays silent.
      const refused = requestPopoutPreviewAct({ kind: 'click', ref: 'btn-1' }, 'sess-b')
      await vi.advanceTimersByTimeAsync(20_100)

      expect(await refused).toBeNull()
      expect(actOnActivePreview).not.toHaveBeenCalled()

      // sess-a's agent is answered.
      expect(await requestPopoutPreviewAct({ kind: 'click', ref: 'btn-1' }, 'sess-a')).toEqual({
        acted: 'click',
        success: true
      })
    } finally {
      vi.useRealTimers()
      stop()
      $previewTabs.set([])
      window.history.replaceState(null, '', '/')
    }
  })

  // F5 (SECURITY): a Stop on the chat window must abort the pop-out's in-flight fill BEFORE it reaches
  // the page. The chat window owns the gate; it forwards a cancel by request id and the pop-out aborts
  // its local controller. Pre-fix the pop-out ran evaluate with no signal, so a stopped request could
  // still dispatch the password/code once guest activity was acquired.
  it('aborts a forwarded vault fill when the chat window stops the request', async () => {
    isBrowserWindow.mockReturnValue(true)
    vi.useFakeTimers()
    let dispatched = false

    // Model the pop-out acquiring guest activity on a short delay, then dispatching the fill to the
    // page UNLESS its signal was aborted first. The chat window's Stop aborts that signal before the
    // delay elapses, so the password is never written. Pre-fix no signal reached here at all.
    evaluatePreviewVaultBinding.mockImplementation(
      ({ signal }: { signal?: AbortSignal }) =>
        new Promise(resolve => {
          const timer = setTimeout(() => {
            dispatched = true
            resolve({ result: 'filled', success: true })
          }, 50)

          signal?.addEventListener(
            'abort',
            () => {
              clearTimeout(timer)
              resolve({ error: 'interrupted', success: false })
            },
            { once: true }
          )
        })
    )

    const { installPopoutPreviewResponder, requestPopoutPreviewVault } = await import('./preview-popout-bridge')
    const stop = installPopoutPreviewResponder()
    const controller = new AbortController()

    try {
      const pending = requestPopoutPreviewVault(
        { expression: 'fill', operation: 'evaluate', owner: undefined, scope: {} as never, target: 'bind-1' },
        undefined,
        controller.signal
      )

      // The user hits Stop while the pop-out is still waiting to acquire guest activity.
      controller.abort()
      // Let the (cancelled) guest-activity delay elapse: a correct fix already aborted it.
      await vi.advanceTimersByTimeAsync(200)

      expect(await pending).toBeNull()
      expect(dispatched).toBe(false)
    } finally {
      vi.useRealTimers()
      stop()
    }
  })
})
