import { promisify } from 'node:util'

import { batch } from 'nanostores'
import { vi } from 'vitest'

import { clearPlaybackSourceCache } from '@/lib/playback-source-cache'

import { MockApiClient } from './mock-api-client'

const GLOBAL_RESET_KEYS = [
  'BroadcastChannel',
  'EventSource',
  'FileReader',
  'IntersectionObserver',
  'MutationObserver',
  'Notification',
  'ResizeObserver',
  'URL',
  'WebSocket',
  'cancelAnimationFrame',
  'cancelIdleCallback',
  'clearInterval',
  'clearTimeout',
  'document',
  'fetch',
  'localStorage',
  'matchMedia',
  'navigator',
  'performance',
  'queueMicrotask',
  'requestAnimationFrame',
  'requestIdleCallback',
  'sessionStorage',
  'setInterval',
  'setTimeout',
  'window'
] as const

const URL_STATIC_KEYS = ['createObjectURL', 'revokeObjectURL'] as const
const CRYPTO_RESET_KEYS = ['subtle'] as const

// Stored on a non-`hermes.` symbol so `vi.resetModules()` never discards the pristine
// per-worker Node baseline or stacks duplicate timer wrappers across files.
const BASELINE_SYMBOL = Symbol.for('vitest.desktopNodeTestBaseline')

interface SavedDescriptor {
  descriptor: PropertyDescriptor | undefined
  hasAccessorValue: boolean
  value: unknown
}

interface NodeWorkerBaselineState {
  activeIntervals: Set<ReturnType<typeof globalThis.setInterval>>
  activeTimeouts: Set<ReturnType<typeof globalThis.setTimeout>>
  captured: boolean
  cryptoDescriptors: Map<string, SavedDescriptor>
  globalDescriptors: Map<string, SavedDescriptor>
  nativeClearInterval: ((id?: ReturnType<typeof globalThis.setInterval>) => void) | null
  nativeClearTimeout: ((id?: ReturnType<typeof globalThis.setTimeout>) => void) | null
  timerTrackingInstalled: boolean
  urlStaticDescriptors: Map<string, SavedDescriptor>
}

function getNodeWorkerBaseline(): NodeWorkerBaselineState {
  const holder = globalThis as unknown as Record<symbol, NodeWorkerBaselineState | undefined>
  let state = holder[BASELINE_SYMBOL]

  if (!state) {
    state = {
      activeIntervals: new Set(),
      activeTimeouts: new Set(),
      captured: false,
      cryptoDescriptors: new Map(),
      globalDescriptors: new Map(),
      nativeClearInterval: null,
      nativeClearTimeout: null,
      timerTrackingInstalled: false,
      urlStaticDescriptors: new Map()
    }
    holder[BASELINE_SYMBOL] = state
  }

  return state
}

function installTimerTracking(state: NodeWorkerBaselineState): void {
  const nativeSetTimeout = globalThis.setTimeout
  const nativeClearTimeout = globalThis.clearTimeout
  const nativeSetInterval = globalThis.setInterval
  const nativeClearInterval = globalThis.clearInterval

  state.nativeClearTimeout = id => nativeClearTimeout(id)
  state.nativeClearInterval = id => nativeClearInterval(id)

  const trackedSetTimeout = ((handler: TimerHandler, timeout?: number, ...args: unknown[]) => {
    let id: ReturnType<typeof globalThis.setTimeout>
    const wrapped =
      typeof handler === 'function'
        ? (...cbArgs: unknown[]) => {
            state.activeTimeouts.delete(id)

            return (handler as (...a: unknown[]) => unknown)(...cbArgs)
          }
        : handler

    id = nativeSetTimeout(wrapped as (...a: unknown[]) => void, timeout, ...args)
    state.activeTimeouts.add(id)

    return id
  }) as unknown as typeof globalThis.setTimeout

  const customPromisify = (nativeSetTimeout as unknown as Record<symbol, unknown>)[promisify.custom]

  if (customPromisify !== undefined) {
    Object.defineProperty(trackedSetTimeout, promisify.custom, {
      configurable: true,
      value: customPromisify
    })
  }

  const trackedClearTimeout = ((id?: ReturnType<typeof globalThis.setTimeout>) => {
    if (id !== undefined) {
      state.activeTimeouts.delete(id)
    }

    return nativeClearTimeout(id)
  }) as unknown as typeof globalThis.clearTimeout

  const trackedSetInterval = ((handler: TimerHandler, timeout?: number, ...args: unknown[]) => {
    const id = nativeSetInterval(handler as (...a: unknown[]) => void, timeout, ...args)
    state.activeIntervals.add(id)

    return id
  }) as unknown as typeof globalThis.setInterval

  const trackedClearInterval = ((id?: ReturnType<typeof globalThis.setInterval>) => {
    if (id !== undefined) {
      state.activeIntervals.delete(id)
    }

    return nativeClearInterval(id)
  }) as unknown as typeof globalThis.clearInterval

  globalThis.setTimeout = trackedSetTimeout
  globalThis.clearTimeout = trackedClearTimeout
  globalThis.setInterval = trackedSetInterval
  globalThis.clearInterval = trackedClearInterval
}

function clearTrackedTimers(state: NodeWorkerBaselineState): void {
  if (state.nativeClearTimeout) {
    for (const id of state.activeTimeouts) {
      state.nativeClearTimeout(id)
    }
  }

  state.activeTimeouts.clear()

  if (state.nativeClearInterval) {
    for (const id of state.activeIntervals) {
      state.nativeClearInterval(id)
    }
  }

  state.activeIntervals.clear()
}

function captureDescriptors(target: object, keys: readonly string[]): Map<string, SavedDescriptor> {
  const map = new Map<string, SavedDescriptor>()

  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(target, key)
    let hasAccessorValue = false
    let value: unknown

    if (descriptor?.get && descriptor.set) {
      try {
        value = (target as Record<string, unknown>)[key]
        hasAccessorValue = true
      } catch {
        // Ignore accessors that reject bare reads (e.g. Node 26 localStorage without --localstorage-file).
      }
    }

    map.set(key, { descriptor, hasAccessorValue, value })
  }

  return map
}

function restoreDescriptors(target: object, descriptors: Map<string, SavedDescriptor>): void {
  for (const [key, saved] of descriptors.entries()) {
    const current = Object.getOwnPropertyDescriptor(target, key)

    if (current && !current.configurable) {
      continue
    }

    if (saved.descriptor) {
      Object.defineProperty(target, key, saved.descriptor)

      if (saved.hasAccessorValue) {
        try {
          ;(target as Record<string, unknown>)[key] = saved.value
        } catch {
          // Ignore setters that reject restoring an initial undefined/opaque value.
        }
      }
    } else if (key in target) {
      Reflect.deleteProperty(target, key)
    }
  }
}

function clearHermesGlobals(): void {
  for (const sym of Object.getOwnPropertySymbols(globalThis)) {
    if (sym.description?.startsWith('hermes.')) {
      Reflect.deleteProperty(globalThis, sym)
    }
  }

  for (const key of Object.getOwnPropertyNames(globalThis)) {
    if (key.startsWith('__HERMES_') || key.startsWith('__hermes')) {
      Reflect.deleteProperty(globalThis, key)
    }
  }
}

export function hasCapturedBaselineNodeState(): boolean {
  return getNodeWorkerBaseline().captured
}

export function captureBaselineNodeState(): void {
  const baseline = getNodeWorkerBaseline()

  if (baseline.captured) {
    return
  }

  if (!baseline.timerTrackingInstalled) {
    installTimerTracking(baseline)
    // Eagerly construct Vitest's per-worker FakeTimers instance while globalThis.setTimeout
    // still returns a Node Timeout object (with .unref()), matching reset-desktop-state.ts.
    void vi.isFakeTimers()
    baseline.timerTrackingInstalled = true
  }

  baseline.globalDescriptors = captureDescriptors(globalThis, GLOBAL_RESET_KEYS)
  baseline.urlStaticDescriptors =
    typeof globalThis.URL === 'function' ? captureDescriptors(globalThis.URL, URL_STATIC_KEYS) : new Map()
  baseline.cryptoDescriptors =
    typeof globalThis.crypto === 'object' && globalThis.crypto
      ? captureDescriptors(globalThis.crypto, CRYPTO_RESET_KEYS)
      : new Map()
  baseline.captured = true
}

/**
 * Per-test cleanup for Node-only desktop unit tests: keep file-level `vi.hoisted` / `beforeAll`
 * stubs intact while clearing fake timers, mock API responses, and playback source cache.
 */
export function resetDesktopNodeTestState(): void {
  if (vi.isFakeTimers()) {
    vi.useRealTimers()
  }

  MockApiClient.clearMockResponses()
  clearPlaybackSourceCache()
}

/**
 * Per-file cleanup before the shared Node worker moves to the next test file:
 * cancel leaked timers, restore mocks/globals/envs/descriptors, clear shared caches,
 * and reset the Vite module graph.
 */
export function resetDesktopNodeFileState(): void {
  const baseline = getNodeWorkerBaseline()

  if (vi.isFakeTimers()) {
    vi.useRealTimers()
  }

  clearTrackedTimers(baseline)
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.unstubAllEnvs()

  if (baseline.captured) {
    restoreDescriptors(globalThis, baseline.globalDescriptors)

    if (typeof globalThis.URL === 'function' && baseline.urlStaticDescriptors.size > 0) {
      restoreDescriptors(globalThis.URL, baseline.urlStaticDescriptors)
    }

    if (typeof globalThis.crypto === 'object' && globalThis.crypto && baseline.cryptoDescriptors.size > 0) {
      restoreDescriptors(globalThis.crypto, baseline.cryptoDescriptors)
    }
  }

  clearHermesGlobals()
  MockApiClient.clearMockResponses()
  clearPlaybackSourceCache()

  try {
    batch(() => {})
  } catch {
    // Discard any listener error left in nanostores' queue by a test that asserted on a throw.
  }

  vi.resetModules()
}
