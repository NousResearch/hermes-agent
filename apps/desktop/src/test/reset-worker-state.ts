import { promisify } from 'node:util'

import { batch } from 'nanostores'

import { _resetSettledTurnsForTests } from '@/app/session/hooks/use-session-actions/settled-turns'
import { clearPlaybackSourceCache } from '@/lib/playback-source-cache'
import { _resetDraftUrlSyncForTests } from '@/store/draft-url-sync'

import { MockApiClient } from './mock-api-client'

export interface SavedDescriptor {
  descriptor: PropertyDescriptor | undefined
  hasAccessorValue: boolean
  value: unknown
}

export interface TrackedTimerState<TId> {
  activeIntervals: Set<TId>
  activeTimeouts: Set<TId>
  nativeClearInterval: ((id?: TId) => void) | null
  nativeClearTimeout: ((id?: TId) => void) | null
}

interface TimerTarget<TId> {
  clearInterval: (id?: TId) => void
  clearTimeout: (id?: TId) => void
  setInterval: (...args: any[]) => TId
  setTimeout: (...args: any[]) => TId
}

export function createTrackedTimerState<TId>(): TrackedTimerState<TId> {
  return {
    activeIntervals: new Set(),
    activeTimeouts: new Set(),
    nativeClearInterval: null,
    nativeClearTimeout: null
  }
}

export function installTrackedTimers<TId>(
  state: TrackedTimerState<TId>,
  target: TimerTarget<TId>,
  options: { bindTarget?: boolean; preservePromisifyCustom?: boolean } = {}
): void {
  const nativeSetTimeout = options.bindTarget ? target.setTimeout.bind(target) : target.setTimeout
  const nativeClearTimeout = options.bindTarget ? target.clearTimeout.bind(target) : target.clearTimeout
  const nativeSetInterval = options.bindTarget ? target.setInterval.bind(target) : target.setInterval
  const nativeClearInterval = options.bindTarget ? target.clearInterval.bind(target) : target.clearInterval

  state.nativeClearTimeout = id => nativeClearTimeout(id)
  state.nativeClearInterval = id => nativeClearInterval(id)

  const trackedSetTimeout = (handler: TimerHandler, timeout?: number, ...args: unknown[]): TId => {
    let id: TId
    const wrapped =
      typeof handler === 'function'
        ? (...cbArgs: unknown[]) => {
            state.activeTimeouts.delete(id)

            return (handler as (...a: unknown[]) => unknown)(...cbArgs)
          }
        : handler

    id = nativeSetTimeout(wrapped, timeout, ...args)
    state.activeTimeouts.add(id)

    return id
  }

  if (options.preservePromisifyCustom) {
    const customPromisify = (nativeSetTimeout as unknown as Record<symbol, unknown>)[promisify.custom]

    if (customPromisify !== undefined) {
      Object.defineProperty(trackedSetTimeout, promisify.custom, {
        configurable: true,
        value: customPromisify
      })
    }
  }

  const trackedClearTimeout = (id?: TId): void => {
    if (id !== undefined) {
      state.activeTimeouts.delete(id)
    }

    nativeClearTimeout(id)
  }

  const trackedSetInterval = (handler: TimerHandler, timeout?: number, ...args: unknown[]): TId => {
    const id = nativeSetInterval(handler, timeout, ...args)
    state.activeIntervals.add(id)

    return id
  }

  const trackedClearInterval = (id?: TId): void => {
    if (id !== undefined) {
      state.activeIntervals.delete(id)
    }

    nativeClearInterval(id)
  }

  target.setTimeout = trackedSetTimeout
  target.clearTimeout = trackedClearTimeout
  target.setInterval = trackedSetInterval
  target.clearInterval = trackedClearInterval
}

export function clearTrackedTimers<TId>(state: TrackedTimerState<TId>): void {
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

export function captureDescriptors(target: object, keys: readonly string[]): Map<string, SavedDescriptor> {
  const map = new Map<string, SavedDescriptor>()

  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(target, key)
    // Vitest's jsdom proxy exposes many window properties as getter/setter accessors.
    // Re-applying the accessor descriptor alone leaves the underlying backing slot mutated
    // after `window.foo = stub`, so we also snapshot the value to write back via the setter.
    let hasAccessorValue = false
    let value: unknown

    if (descriptor?.get && descriptor.set) {
      try {
        value = (target as Record<string, unknown>)[key]
        hasAccessorValue = true
      } catch {
        // Ignore accessors that throw on bare prototype objects or unconfigured Node globals.
      }
    }

    map.set(key, { descriptor, hasAccessorValue, value })
  }

  return map
}

export function restoreDescriptors(target: object, descriptors: Map<string, SavedDescriptor>): void {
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

export function clearHermesGlobalKeys(target: object): void {
  for (const sym of Object.getOwnPropertySymbols(target)) {
    if (sym.description?.startsWith('hermes.')) {
      Reflect.deleteProperty(target, sym)
    }
  }

  for (const key of Object.getOwnPropertyNames(target)) {
    if (key.startsWith('__HERMES_') || key.startsWith('__hermes')) {
      Reflect.deleteProperty(target, key)
    }
  }
}

export function resetSharedDesktopTestCaches(): void {
  MockApiClient.clearMockResponses()
  clearPlaybackSourceCache()
  ;(globalThis as Record<symbol, (() => void) | undefined>)[Symbol.for('hermes.desktop.resetChatLock')]?.()
  _resetDraftUrlSyncForTests()
  _resetSettledTurnsForTests()
}

export function flushNanostoresBatchQueue(): void {
  try {
    batch(() => {})
  } catch {
    // Discard any listener error left in nanostores' queue by a test that asserted on a throw.
  }
}
