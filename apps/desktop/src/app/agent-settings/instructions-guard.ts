/** Pre-navigation guard for an unsaved Instructions draft (HADESK-380).
 *
 *  React Router's HashRouter is declarative here, so `useBlocker` cannot help. Every in-app
 *  navigation, however, reaches `window.history.pushState`/`replaceState`, and browser Back
 *  reaches `popstate`. While a draft is dirty this module intercepts those before React Router
 *  renders the next route: the guarded URL is pushed back immediately and the page asks first.
 *  A blocked navigation is kept as a thunk, so "Discard changes" can replay it unchanged. */
type PendingNavigation = { apply: () => void; target: string }

interface HistoryPatch {
  descriptor?: PropertyDescriptor
}

let guardedUrl: null | string = null
let guardedHistoryState: unknown = null
let pending: null | PendingNavigation = null
let listener: null | (() => void) = null
let installed = false
let pushPatch: HistoryPatch | null = null
let replacePatch: HistoryPatch | null = null

function absolute(url: null | string | undefined) {
  if (!url) {
    return window.location.href
  }

  try {
    return new URL(String(url), window.location.href).href
  } catch {
    return window.location.href
  }
}

function notify() {
  listener?.()
}

function emitPopState() {
  window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
}

function applyNavigation(target: string, method: 'push' | 'replace' = 'push') {
  const native = (window.history as unknown as Record<string, History['pushState']>)[
    method === 'push' ? '__hermesNativePush' : '__hermesNativeReplace'
  ]

  if (native) {
    native.call(window.history, null, '', target)
  } else {
    // The guard is already uninstalled: History.prototype is the browser's own implementation.
    window.history[method === 'push' ? 'pushState' : 'replaceState'](null, '', target)
  }

  emitPopState()
}

function onPopState() {
  if (!guardedUrl) {
    return
  }

  const target = window.location.href

  if (target === guardedUrl) {
    return
  }

  // Put the guarded route and HashRouter's own state/index back before React renders the previous
  // entry. The native method is kept on the history object for exactly this replay.
  const nativePush = (window.history as unknown as Record<string, History['pushState']>).__hermesNativePush

  if (nativePush) {
    nativePush.call(window.history, guardedHistoryState, '', guardedUrl)
  }

  emitPopState()
  pending = { apply: () => applyNavigation(target), target }
  notify()
}

function install() {
  if (installed) {
    return
  }

  installed = true
  const nativePush = window.history.pushState
  const nativeReplace = window.history.replaceState
  pushPatch = { descriptor: Object.getOwnPropertyDescriptor(window.history, 'pushState') }
  replacePatch = { descriptor: Object.getOwnPropertyDescriptor(window.history, 'replaceState') }
  Object.defineProperty(window.history, '__hermesNativePush', {
    configurable: true,
    value: nativePush,
    writable: true
  })
  Object.defineProperty(window.history, '__hermesNativeReplace', {
    configurable: true,
    value: nativeReplace,
    writable: true
  })

  Object.defineProperty(window.history, 'pushState', {
    configurable: true,
    value(state: unknown, title: string, url?: null | string) {
      if (guardedUrl) {
        const target = absolute(url)

        if (target !== window.location.href) {
          pending = {
            apply: () => {
              nativePush.call(window.history, state, title, url)
              emitPopState()
            },
            target
          }
          notify()

          return
        }
      }

      nativePush.call(window.history, state, title, url)
    },
    writable: true
  })
  Object.defineProperty(window.history, 'replaceState', {
    configurable: true,
    value(state: unknown, title: string, url?: null | string) {
      if (guardedUrl) {
        const target = absolute(url)

        if (target !== window.location.href) {
          pending = {
            apply: () => {
              nativeReplace.call(window.history, state, title, url)
              emitPopState()
            },
            target
          }
          notify()

          return
        }
      }

      nativeReplace.call(window.history, state, title, url)
    },
    writable: true
  })
  window.addEventListener('popstate', onPopState)
}

function uninstall() {
  if (!installed) {
    return
  }

  installed = false
  window.removeEventListener('popstate', onPopState)

  for (const [key, patch] of [
    ['pushState', pushPatch],
    ['replaceState', replacePatch]
  ] as const) {
    if (patch?.descriptor) {
      Object.defineProperty(window.history, key, patch.descriptor)
    } else {
      delete (window.history as unknown as Record<string, unknown>)[key]
    }
  }

  delete (window.history as unknown as Record<string, unknown>).__hermesNativePush
  delete (window.history as unknown as Record<string, unknown>).__hermesNativeReplace
  pushPatch = null
  replacePatch = null
}

/** Mark the URL whose draft is dirty (`null` clears the guard). */
export function setInstructionsDirtyUrl(url: null | string) {
  guardedUrl = url

  if (url) {
    guardedHistoryState = window.history.state
    install()
  } else {
    pending = null
    uninstall()
  }
}

export function subscribeInstructionsGuard(next: () => void) {
  listener = next

  return () => {
    if (listener === next) {
      listener = null
    }
  }
}

export function pendingInstructionsNavigation() {
  return pending
}

/** Keep editing: forget the blocked navigation so a later breadcrumb cannot replay it. */
export function clearPendingInstructionsNavigation() {
  pending = null
}

/** Replay the blocked navigation; only the page's Discard action calls this. The guard is
 *  uninstalled before replay, so the target is reached with the browser's own history method. */
export function discardInstructionsNavigation() {
  const next = pending
  pending = null
  guardedUrl = null
  uninstall()
  next?.apply()

  return next !== null
}
