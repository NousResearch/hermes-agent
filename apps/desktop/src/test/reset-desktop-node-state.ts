import { vi } from 'vitest'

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

type NodeTimerId = ReturnType<typeof globalThis.setTimeout>

interface NodeWorkerBaselineState {
  captured: boolean
  cryptoDescriptors: Map<string, SavedDescriptor>
  globalDescriptors: Map<string, SavedDescriptor>
  timerTrackingInstalled: boolean
  timers: TrackedTimerState<NodeTimerId>
  urlStaticDescriptors: Map<string, SavedDescriptor>
}

function getNodeWorkerBaseline(): NodeWorkerBaselineState {
  const holder = globalThis as unknown as Record<symbol, NodeWorkerBaselineState | undefined>
  let state = holder[BASELINE_SYMBOL]

  if (!state) {
    state = {
      captured: false,
      cryptoDescriptors: new Map(),
      globalDescriptors: new Map(),
      timerTrackingInstalled: false,
      timers: createTrackedTimerState<NodeTimerId>(),
      urlStaticDescriptors: new Map()
    }
    holder[BASELINE_SYMBOL] = state
  }

  return state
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
    installTrackedTimers(
      baseline.timers,
      globalThis as unknown as Parameters<typeof installTrackedTimers<NodeTimerId>>[1],
      {
        preservePromisifyCustom: true
      }
    )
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

  resetSharedDesktopTestCaches()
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

  clearTrackedTimers(baseline.timers)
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

  clearHermesGlobalKeys(globalThis)
  resetSharedDesktopTestCaches()
  flushNanostoresBatchQueue()
  vi.resetModules()
}
