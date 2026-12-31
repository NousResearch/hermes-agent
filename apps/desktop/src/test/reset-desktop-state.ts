import { clearTimeout as nodeClearTimeout, setTimeout as nodeSetTimeout } from 'node:timers'

import { cleanup } from '@testing-library/react'
import { vi } from 'vitest'

import { InertResizeObserver, installHighlightRegistryStub } from './jsdom'
import {
  captureDescriptors,
  clearHermesGlobalKeys,
  clearTrackedTimers,
  createTrackedTimerState,
  flushNanostoresBatchQueue,
  installTrackedTimers,
  resetSharedDesktopTestCaches,
  restoreDescriptors,
  type SavedDescriptor,
  type TrackedTimerState
} from './reset-worker-state'

const WINDOW_RESET_KEYS = [
  'Audio',
  'Blob',
  'BroadcastChannel',
  'CSS',
  'ClipboardItem',
  'EventSource',
  'FileReader',
  'Image',
  'IntersectionObserver',
  'MediaRecorder',
  'MessageChannel',
  'MutationObserver',
  'Notification',
  'RTCPeerConnection',
  'ResizeObserver',
  'URL',
  'WebSocket',
  'alert',
  'cancelAnimationFrame',
  'cancelIdleCallback',
  'clearInterval',
  'clearTimeout',
  'close',
  'confirm',
  'devicePixelRatio',
  'fetch',
  'getComputedStyle',
  'getSelection',
  'hermesDesktop',
  'indexedDB',
  'innerHeight',
  'innerWidth',
  'isSecureContext',
  'localStorage',
  'matchMedia',
  'open',
  'outerHeight',
  'outerWidth',
  'performance',
  'prompt',
  'queueMicrotask',
  'requestAnimationFrame',
  'requestIdleCallback',
  'screenX',
  'screenY',
  'scrollTo',
  'sessionStorage',
  'setInterval',
  'setTimeout',
  'visualViewport'
] as const

const DOCUMENT_RESET_KEYS = [
  'activeElement',
  'elementFromPoint',
  'elementsFromPoint',
  'execCommand',
  'fonts',
  'hasFocus',
  'hidden',
  'visibilityState'
] as const

const NAVIGATOR_RESET_KEYS = [
  'clipboard',
  'language',
  'languages',
  'locks',
  'mediaDevices',
  'onLine',
  'permissions',
  'platform',
  'serviceWorker',
  'storage',
  'userAgent',
  'vibrate'
] as const

const ELEMENT_PROTO_KEYS = [
  'animate',
  'clientHeight',
  'clientWidth',
  'getBoundingClientRect',
  'hasPointerCapture',
  'releasePointerCapture',
  'scrollHeight',
  'scrollIntoView',
  'scrollTo',
  'scrollWidth',
  'setPointerCapture'
] as const

const HTML_ELEMENT_PROTO_KEYS = [
  'animate',
  'blur',
  'clientHeight',
  'clientWidth',
  'currentCSSZoom',
  'focus',
  'getBoundingClientRect',
  'hasPointerCapture',
  'isContentEditable',
  'offsetHeight',
  'offsetWidth',
  'releasePointerCapture',
  'scrollHeight',
  'scrollIntoView',
  'scrollTo',
  'scrollWidth',
  'setPointerCapture'
] as const

const URL_STATIC_KEYS = ['createObjectURL', 'revokeObjectURL'] as const
const CRYPTO_RESET_KEYS = ['subtle'] as const

// Stored on a non-`hermes.` symbol so `vi.resetModules()` never discards the pristine
// per-worker jsdom baseline or stacks duplicate wrappers across files.
const BASELINE_SYMBOL = Symbol.for('vitest.desktopTestBaseline')

interface TrackedListener {
  capture: boolean
  listener: EventListenerOrEventListenerObject
  target: EventTarget
  type: string
}

interface WorkerBaselineState {
  broadcastChannels: BroadcastChannel[]
  captured: boolean
  cryptoDescriptors: Map<string, SavedDescriptor>
  documentDescriptors: Map<string, SavedDescriptor>
  elementProtoDescriptors: Map<string, SavedDescriptor>
  globalDescriptors: Map<string, SavedDescriptor>
  headChildCount: number
  htmlElementProtoDescriptors: Map<string, SavedDescriptor>
  listenerTrackingInstalled: boolean
  navigatorDescriptors: Map<string, SavedDescriptor>
  timers: TrackedTimerState<number>
  trackedListeners: TrackedListener[]
  urlStaticDescriptors: Map<string, SavedDescriptor>
  windowDescriptors: Map<string, SavedDescriptor>
  windowRef: Window & typeof globalThis
}

function getWorkerBaseline(): WorkerBaselineState {
  const holder = globalThis as unknown as Record<symbol, WorkerBaselineState | undefined>
  let state = holder[BASELINE_SYMBOL]

  if (!state) {
    state = {
      broadcastChannels: [],
      captured: false,
      cryptoDescriptors: new Map(),
      documentDescriptors: new Map(),
      elementProtoDescriptors: new Map(),
      globalDescriptors: new Map(),
      headChildCount: 0,
      htmlElementProtoDescriptors: new Map(),
      listenerTrackingInstalled: false,
      navigatorDescriptors: new Map(),
      timers: createTrackedTimerState<number>(),
      trackedListeners: [],
      urlStaticDescriptors: new Map(),
      windowDescriptors: new Map(),
      windowRef: globalThis as Window & typeof globalThis
    }
    holder[BASELINE_SYMBOL] = state
  }

  return state
}

function extractCapture(options?: AddEventListenerOptions | boolean): boolean {
  if (typeof options === 'boolean') {
    return options
  }

  return Boolean(options?.capture)
}

function installListenerTracking(state: WorkerBaselineState, target: EventTarget): void {
  const originalAdd = target.addEventListener.bind(target)
  const originalRemove = target.removeEventListener.bind(target)

  Object.defineProperty(target, 'addEventListener', {
    configurable: true,
    value(
      type: string,
      listener: EventListenerOrEventListenerObject | null,
      options?: AddEventListenerOptions | boolean
    ) {
      if (listener) {
        state.trackedListeners.push({ capture: extractCapture(options), listener, target, type })
      }

      return originalAdd(type, listener, options)
    },
    writable: true
  })

  Object.defineProperty(target, 'removeEventListener', {
    configurable: true,
    value(type: string, listener: EventListenerOrEventListenerObject | null, options?: EventListenerOptions | boolean) {
      if (listener) {
        const capture = extractCapture(options)

        const idx = state.trackedListeners.findIndex(
          entry =>
            entry.target === target && entry.type === type && entry.listener === listener && entry.capture === capture
        )

        if (idx >= 0) {
          state.trackedListeners.splice(idx, 1)
        }
      }

      return originalRemove(type, listener, options)
    },
    writable: true
  })
}

function removeTrackedFileListeners(state: WorkerBaselineState): void {
  for (const entry of state.trackedListeners.splice(0)) {
    try {
      entry.target.removeEventListener(entry.type, entry.listener, entry.capture)
    } catch {
      // Target may already be detached if a test replaced a document node.
    }
  }
}

/** A finished file's copy of the app must not answer the next file's messages to other windows. */
function trackBroadcastChannels(state: WorkerBaselineState): void {
  const Native = globalThis.BroadcastChannel

  globalThis.BroadcastChannel = class extends Native {
    constructor(name: string) {
      super(name)
      state.broadcastChannels.push(this)
    }
  }
}

export function hasCapturedBaselineDomState(): boolean {
  return getWorkerBaseline().captured
}

export function captureBaselineDomState(): void {
  const baseline = getWorkerBaseline()

  if (baseline.captured || typeof window === 'undefined') {
    return
  }

  if (!baseline.listenerTrackingInstalled) {
    installListenerTracking(baseline, window)
    installListenerTracking(baseline, document)
    trackBroadcastChannels(baseline)

    // Prevent pop-out close tests from calling jsdom's native window.close(), which permanently
    // tears down the shared jsdom window's event loop, and replace jsdom's closure-guarded
    // requestAnimationFrame (whose single setInterval wedges if any test calls
    // `vi.useFakeTimers({ toFake: ['setInterval', ...] })`).
    let nextRafId = 1
    let rafTimer: ReturnType<typeof nodeSetTimeout> | null = null
    const pendingRafs = new Map<number, FrameRequestCallback>()

    const flushRafFrame = (): void => {
      rafTimer = null

      // If jsdom has already torn down at worker exit, drop queued callbacks instead of
      // letting a trailing rAF tick (e.g. composer rich-editor) throw ReferenceError: window.
      // Do NOT clear pendingRafs at file boundaries while jsdom is live: externalized
      // singletons like motion/react latch their frame-loop flag on a scheduled rAF.
      if (typeof window === 'undefined') {
        pendingRafs.clear()

        return
      }

      const frameIds = [...pendingRafs.keys()]
      const now = performance.now()
      let firstError: unknown
      let hasError = false

      for (const id of frameIds) {
        const callback = pendingRafs.get(id)

        if (!callback) {
          continue
        }

        pendingRafs.delete(id)

        try {
          callback(now)
        } catch (error) {
          if (!hasError) {
            firstError = error
            hasError = true
          }
        }
      }

      if (hasError) {
        throw firstError
      }
    }

    const safeRequestAnimationFrame = (callback: FrameRequestCallback): number => {
      const id = nextRafId++
      pendingRafs.set(id, callback)

      if (rafTimer === null) {
        rafTimer = nodeSetTimeout(flushRafFrame, 16)
      }

      return id
    }

    const safeCancelAnimationFrame = (id: number): void => {
      pendingRafs.delete(id)

      if (pendingRafs.size === 0 && rafTimer !== null) {
        nodeClearTimeout(rafTimer)
        rafTimer = null
      }
    }

    window.close = () => undefined
    window.requestAnimationFrame = safeRequestAnimationFrame
    window.cancelAnimationFrame = safeCancelAnimationFrame
    installTrackedTimers(baseline.timers, window as unknown as Parameters<typeof installTrackedTimers<number>>[1], {
      bindTarget: true
    })

    // Eagerly construct Vitest's per-worker FakeTimers instance while globalThis.setTimeout
    // still returns a Node Timeout object (with .unref()). Otherwise, if the worker's first
    // file stubs setTimeout to return a number before afterEach calls vi.isFakeTimers(),
    // @sinonjs/fake-timers latches addTimerReturnsObject=false for the worker's lifetime and
    // Node's undici fastNowTimeout?.unref() throws in later fake-timer files.
    void vi.isFakeTimers()

    baseline.listenerTrackingInstalled = true
  }

  baseline.windowRef = window
  baseline.windowDescriptors = captureDescriptors(window, WINDOW_RESET_KEYS)
  baseline.globalDescriptors = captureDescriptors(globalThis, WINDOW_RESET_KEYS)
  baseline.urlStaticDescriptors = captureDescriptors(window.URL, URL_STATIC_KEYS)
  baseline.cryptoDescriptors =
    typeof globalThis.crypto === 'object' && globalThis.crypto
      ? captureDescriptors(globalThis.crypto, CRYPTO_RESET_KEYS)
      : new Map()
  baseline.documentDescriptors = captureDescriptors(document, DOCUMENT_RESET_KEYS)
  baseline.navigatorDescriptors = captureDescriptors(navigator, NAVIGATOR_RESET_KEYS)
  baseline.elementProtoDescriptors = captureDescriptors(Element.prototype, ELEMENT_PROTO_KEYS)
  baseline.htmlElementProtoDescriptors = captureDescriptors(HTMLElement.prototype, HTML_ELEMENT_PROTO_KEYS)
  baseline.headChildCount = document.head.childNodes.length
  baseline.captured = true
}

function restoreWindowRef(baseline: WorkerBaselineState): void {
  if (!baseline.captured) {
    return
  }

  if (globalThis.window !== baseline.windowRef) {
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      value: baseline.windowRef,
      writable: true
    })
  }
}

function clearStorageSafely(storage: Storage | undefined): void {
  try {
    storage?.clear()
  } catch {
    // Some tests install read-only storage doubles; descriptor restore runs at file boundary.
  }
}

function resetDomTree(baseline: WorkerBaselineState, fullReset: boolean): void {
  if (typeof document === 'undefined') {
    return
  }

  document.body.innerHTML = ''
  document.title = ''

  // Radix dialogs/sheets set `data-scroll-locked` and `style="pointer-events: none"` on body.
  for (const attr of [...document.body.attributes]) {
    document.body.removeAttribute(attr.name)
  }

  document.documentElement.removeAttribute('style')

  if (!fullReset) {
    return
  }

  document.documentElement.className = ''
  Reflect.deleteProperty(document.body, 'scrollTop')
  Reflect.deleteProperty(document.documentElement, 'clientWidth')
  Reflect.deleteProperty(document.documentElement, 'clientHeight')

  for (const attr of [...document.documentElement.attributes]) {
    if (attr.name.startsWith('data-') || attr.name === 'dir' || attr.name === 'lang') {
      document.documentElement.removeAttribute(attr.name)
    }
  }

  // Remove custom elements mounted directly on <html> outside <head>/<body> (e.g. <hermes-watch>).
  for (const child of [...document.documentElement.children]) {
    if (child !== document.head && child !== document.body) {
      child.remove()
    }
  }

  while (document.head.childNodes.length > baseline.headChildCount) {
    document.head.lastChild?.remove()
  }
}

function clearHermesGlobals(): void {
  clearHermesGlobalKeys(globalThis)

  if (typeof window !== 'undefined' && (window as unknown) !== globalThis) {
    clearHermesGlobalKeys(window)
  }
}

/**
 * Per-test cleanup: keep file-level `vi.hoisted` / `beforeAll` globals intact while
 * clearing React trees, body attributes (e.g. Radix scroll locks), selection ranges,
 * fake timers, and API stubs.
 */
export function resetDesktopTestState(): void {
  const baseline = getWorkerBaseline()

  if (vi.isFakeTimers()) {
    vi.useRealTimers()
  }

  restoreWindowRef(baseline)

  try {
    window.getSelection?.()?.removeAllRanges()
  } catch {
    // Some tests stub getSelection with a partial double.
  }

  cleanup()
  resetDomTree(baseline, false)
  resetSharedDesktopTestCaches()
}

/**
 * Restore all shared worker globals, DOM, storage, listeners, and timers without resetting the
 * Vite module graph. Safe to call at the start of `vitest.setup.ts` before file #2+ runs so
 * filtered runs (`vitest -t`) whose skipped files never execute `afterAll` cannot leak globals.
 */
export function resetDesktopSharedGlobals(): void {
  const baseline = getWorkerBaseline()

  if (vi.isFakeTimers()) {
    vi.useRealTimers()
  }

  // Cancel any timers/intervals leaked by the finished file (e.g. refreshProfiles retries)
  // before the next file mounts its own API bridge; rAF runs on nodeSetTimeout and is unaffected.
  clearTrackedTimers(baseline.timers)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()
  restoreWindowRef(baseline)
  removeTrackedFileListeners(baseline)
  baseline.broadcastChannels.splice(0).forEach(channel => channel.close())

  if (baseline.captured) {
    restoreDescriptors(baseline.windowRef, baseline.windowDescriptors)

    if (globalThis !== (baseline.windowRef as unknown)) {
      restoreDescriptors(globalThis, baseline.globalDescriptors)
    }

    restoreDescriptors(baseline.windowRef.URL, baseline.urlStaticDescriptors)

    if (typeof globalThis.crypto === 'object' && globalThis.crypto && baseline.cryptoDescriptors.size > 0) {
      restoreDescriptors(globalThis.crypto, baseline.cryptoDescriptors)
    }

    restoreDescriptors(document, baseline.documentDescriptors)
    restoreDescriptors(navigator, baseline.navigatorDescriptors)
    restoreDescriptors(Element.prototype, baseline.elementProtoDescriptors)
    restoreDescriptors(HTMLElement.prototype, baseline.htmlElementProtoDescriptors)
  }

  globalThis.ResizeObserver ??= InertResizeObserver as unknown as typeof ResizeObserver
  globalThis.requestIdleCallback ??= () => 0
  globalThis.cancelIdleCallback ??= () => undefined
  globalThis.CSS ??= { escape: (value: string) => value, supports: () => false } as unknown as typeof CSS
  installHighlightRegistryStub()
  ;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true

  cleanup()
  resetDomTree(baseline, true)
  clearHermesGlobals()

  if (typeof window !== 'undefined') {
    try {
      window.getSelection?.()?.removeAllRanges()
    } catch {
      // Ignore partial getSelection doubles.
    }

    // Clear jsdom's internal document focus flag left by earlier tests that focused inputs.
    try {
      const focusSink = document.createElement('button')
      document.body.appendChild(focusSink)
      focusSink.focus()
      focusSink.blur()
      focusSink.remove()
    } catch {
      // Ignore partial DOM doubles.
    }

    clearStorageSafely(window.localStorage)
    clearStorageSafely(window.sessionStorage)

    try {
      if (window.location.pathname !== '/' || window.location.search !== '' || window.location.hash !== '') {
        window.history.replaceState(null, '', '/')
      }
    } catch {
      // Cross-origin history state cannot be replaced in jsdom.
    }
  }

  resetSharedDesktopTestCaches()
  flushNanostoresBatchQueue()
}

/**
 * Per-file cleanup before the shared jsdom worker moves to the next test file:
 * restore all shared worker globals/DOM/storage/listeners/timers and reset the module graph.
 */
export function resetDesktopFileState(): void {
  resetDesktopSharedGlobals()
  vi.resetModules()
}
