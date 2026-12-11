import { vi } from 'vitest'

import { type BrowserAmbientCueArbiter, createBrowserAmbientCueArbiter } from '@/lib/browser-ambient-cue'

/**
 * In-memory IndexedDB fake whose `readwrite` transactions serialize per store
 * asynchronously across tabs, mirroring browser IndexedDB transaction scheduling.
 */
export function installMockIndexedDb() {
  const stores = new Map<string, Map<string, unknown>>()
  let txTail: Promise<void> = Promise.resolve()

  const factory = {
    open: vi.fn((_name: string, _version?: number) => {
      const request: Record<string, unknown> = {
        error: null,
        onblocked: null,
        onerror: null,
        onsuccess: null,
        onupgradeneeded: null,
        result: null
      }

      const database = {
        close: vi.fn(),
        createObjectStore: (storeName: string) => {
          if (!stores.has(storeName)) {
            stores.set(storeName, new Map())
          }

          return {}
        },
        objectStoreNames: {
          contains: (storeName: string) => stores.has(storeName)
        },
        onclose: null as (() => void) | null,
        onversionchange: null as (() => void) | null,
        transaction: (storeName: string, _mode: IDBTransactionMode) => {
          const tx: Record<string, unknown> = {
            error: null,
            onabort: null,
            oncomplete: null,
            onerror: null
          }
          const getQueue: Array<{ key: string; req: Record<string, unknown> }> = []

          const store = {
            delete: (key: string) => {
              stores.get(storeName)?.delete(key)

              return {}
            },
            get: (key: string) => {
              const req: Record<string, unknown> = { onsuccess: null, result: undefined }
              getQueue.push({ key, req })

              return req
            },
            put: (value: unknown, key: string) => {
              stores.get(storeName)?.set(key, structuredClone(value))

              return {}
            }
          }

          tx.objectStore = () => store

          const prior = txTail
          let release!: () => void
          txTail = prior.then(
            () =>
              new Promise<void>(resolve => {
                release = resolve
              })
          )

          void prior.then(async () => {
            await Promise.resolve()

            for (const item of getQueue) {
              const existing = stores.get(storeName)?.get(item.key)
              item.req.result = existing === undefined ? undefined : structuredClone(existing)
              ;(item.req.onsuccess as (() => void) | null)?.()
            }

            await Promise.resolve()
            ;(tx.oncomplete as (() => void) | null)?.()
            release()
          })

          return tx
        }
      }

      queueMicrotask(() => {
        request.result = database

        if (stores.size === 0) {
          ;(request.onupgradeneeded as (() => void) | null)?.()
        }

        ;(request.onsuccess as (() => void) | null)?.()
      })

      return request
    })
  }

  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: factory
  })

  return {
    factory,
    readLedger: (key: string) => stores.get('ledgers')?.get(key) as Record<string, number> | undefined,
    writeLedger: (key: string, value: unknown) => {
      if (!stores.has('ledgers')) {
        stores.set('ledgers', new Map())
      }

      stores.get('ledgers')!.set(key, value)
    }
  }
}

export function installFailingIndexedDb(message = 'Transient IDB failure', name = 'AbortError') {
  const open = vi.fn(() => {
    throw new DOMException(message, name)
  })

  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: { open }
  })

  return { open }
}

export function installDeferredOpenIndexedDb(message = 'Slow transient IDB failure', name = 'AbortError') {
  let rejectOpen: (() => void) | null = null
  const open = vi.fn(() => {
    const req: Record<string, unknown> = {
      error: new DOMException(message, name),
      onblocked: null,
      onerror: null,
      onsuccess: null,
      onupgradeneeded: null,
      result: null
    }
    rejectOpen = () => (req.onerror as (() => void) | null)?.()

    return req
  })

  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: { open }
  })

  return {
    getRejectOpen: () => rejectOpen,
    open
  }
}

/**
 * IndexedDB fake that stages `put()` writes until `tx.oncomplete` fires, so tests
 * can hold commits in flight or drop uncommitted writes to simulate abrupt tab close.
 */
export function installControllableIndexedDb() {
  const stores = new Map<string, Map<string, unknown>>([['ledgers', new Map()]])
  let stagedWrite: { key: string; value: unknown } | null = null
  let holdCommit = true

  const db = {
    close: vi.fn(),
    createObjectStore: (name: string) => {
      stores.set(name, new Map())

      return {}
    },
    objectStoreNames: { contains: (name: string) => stores.has(name) },
    onclose: null as (() => void) | null,
    onversionchange: null as (() => void) | null,
    transaction: (storeName: string) => {
      const tx: Record<string, unknown> = { error: null, onabort: null, oncomplete: null, onerror: null }
      const getQueue: Array<{ key: string; req: Record<string, unknown> }> = []
      const store = {
        delete: (key: string) => {
          stores.get(storeName)?.delete(key)

          return {}
        },
        get: (key: string) => {
          const req: Record<string, unknown> = { onsuccess: null, result: undefined }
          getQueue.push({ key, req })

          return req
        },
        put: (value: unknown, key: string) => {
          stagedWrite = { key, value: structuredClone(value) }

          return {}
        }
      }
      tx.objectStore = () => store

      queueMicrotask(() => {
        for (const item of getQueue) {
          const existing = stores.get(storeName)?.get(item.key)
          item.req.result = existing === undefined ? undefined : structuredClone(existing)
          ;(item.req.onsuccess as (() => void) | null)?.()
        }

        if (!holdCommit) {
          if (stagedWrite) {
            stores.get(storeName)?.set(stagedWrite.key, stagedWrite.value)
            stagedWrite = null
          }

          ;(tx.oncomplete as (() => void) | null)?.()
        }
      })

      return tx
    }
  }

  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: {
      open: vi.fn(() => {
        const req: Record<string, unknown> = {
          error: null,
          onblocked: null,
          onerror: null,
          onsuccess: null,
          onupgradeneeded: null,
          result: db
        }
        queueMicrotask(() => (req.onsuccess as (() => void) | null)?.())

        return req
      })
    }
  })

  return {
    dropStagedWrite: () => {
      stagedWrite = null
    },
    setHoldCommit: (hold: boolean) => {
      holdCommit = hold
    }
  }
}

/** Spy-only Web Locks stub for asserting IndexedDB claims never touch `navigator.locks`. */
export function spyOnWebLocks() {
  const request = vi.fn()

  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: { request }
  })

  return { request }
}

export function removeWebLocks() {
  Object.defineProperty(navigator, 'locks', {
    configurable: true,
    value: undefined
  })
}

export function removeIndexedDb() {
  Object.defineProperty(window, 'indexedDB', {
    configurable: true,
    value: undefined
  })
}

export function disableLocalStorage() {
  Object.defineProperty(window, 'localStorage', {
    configurable: true,
    get() {
      throw new DOMException('Storage disabled', 'SecurityError')
    }
  })
}

export function setDocumentVisibility(state: DocumentVisibilityState) {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    value: state
  })
}

function restoreProperty(target: object, key: string, descriptor: PropertyDescriptor | undefined) {
  if (descriptor) {
    Object.defineProperty(target, key, descriptor)
  } else {
    Reflect.deleteProperty(target, key)
  }
}

export function createBrowserAmbientCueTestEnv() {
  const originalLocks = Object.getOwnPropertyDescriptor(navigator, 'locks')
  const originalUserActivation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')
  const originalGetAutoplayPolicy = Object.getOwnPropertyDescriptor(navigator, 'getAutoplayPolicy')
  const originalAudioContext = Object.getOwnPropertyDescriptor(window, 'AudioContext')
  const originalVisibility = Object.getOwnPropertyDescriptor(document, 'visibilityState')
  const originalLocalStorage = Object.getOwnPropertyDescriptor(window, 'localStorage')
  const originalIndexedDb = Object.getOwnPropertyDescriptor(window, 'indexedDB')
  const activeArbiters: BrowserAmbientCueArbiter[] = []

  const createArbiter = (
    options: Parameters<typeof createBrowserAmbientCueArbiter>[0] = {}
  ): BrowserAmbientCueArbiter => {
    const arbiter = createBrowserAmbientCueArbiter(options)
    activeArbiters.push(arbiter)

    return arbiter
  }

  const cleanup = () => {
    while (activeArbiters.length > 0) {
      activeArbiters.pop()!.dispose()
    }

    vi.useRealTimers()
    restoreProperty(navigator, 'locks', originalLocks)
    restoreProperty(navigator, 'userActivation', originalUserActivation)
    restoreProperty(navigator, 'getAutoplayPolicy', originalGetAutoplayPolicy)
    restoreProperty(window, 'AudioContext', originalAudioContext)
    restoreProperty(window, 'indexedDB', originalIndexedDb)
    restoreProperty(document, 'visibilityState', originalVisibility)

    if (originalLocalStorage) {
      Object.defineProperty(window, 'localStorage', originalLocalStorage)
    }

    window.localStorage.clear()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  }

  return { cleanup, createArbiter }
}
