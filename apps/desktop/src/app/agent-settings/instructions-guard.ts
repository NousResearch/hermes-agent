/** Pre-navigation guard for an unsaved Instructions draft (HADESK-380).
 *
 *  React Router's HashRouter is declarative here, so `useBlocker` cannot help. Every in-app
 *  navigation, however, reaches `window.history.pushState`/`replaceState`, and browser Back
 *  reaches `popstate`. While a draft is dirty this module intercepts those before React Router
 *  renders the next route: the guarded URL is pushed back immediately and the page asks first.
 *  A blocked navigation is kept as a thunk, so "Discard changes" can replay it unchanged. */
type PendingNavigation = { apply: () => void; target: string }

let guardedUrl: null | string = null
let pending: null | PendingNavigation = null
let listener: (() => void) | null = null
let installed = false
let restoring = false
let originalPush: History['pushState'] | null = null
let originalReplace: History['replaceState'] | null = null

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

function applyNavigation(target: string) {
  if (!originalPush) {
    return
  }

  originalPush.call(window.history, null, '', target)
  window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
}

function onPopState() {
  if (restoring || !guardedUrl || !originalPush) {
    return
  }

  const target = window.location.href
  restoring = true
  // Put the guarded route back before React Router renders the previous entry.
  originalPush.call(window.history, window.history.state, '', guardedUrl)
  window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
  restoring = false
  pending = { apply: () => applyNavigation(target), target }
  notify()
}

function install() {
  if (installed) {
    return
  }

  installed = true
  originalPush = window.history.pushState.bind(window.history)
  originalReplace = window.history.replaceState.bind(window.history)
  window.history.pushState = ((state: unknown, title: string, url?: null | string) => {
    if (guardedUrl) {
      const target = absolute(url)

      if (target !== window.location.href) {
        pending = {
          apply: () => {
            originalPush!.call(window.history, state, title, url)
            window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
          },
          target
        }
        notify()

        return
      }
    }

    originalPush!.call(window.history, state, title, url)
  }) as History['pushState']
  window.history.replaceState = ((state: unknown, title: string, url?: null | string) => {
    if (guardedUrl) {
      const target = absolute(url)

      if (target !== window.location.href) {
        pending = {
          apply: () => {
            originalReplace!.call(window.history, state, title, url)
            window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
          },
          target
        }
        notify()

        return
      }
    }

    originalReplace!.call(window.history, state, title, url)
  }) as History['replaceState']
  window.addEventListener('popstate', onPopState)
}

function uninstall() {
  if (!installed) {
    return
  }

  installed = false
  window.removeEventListener('popstate', onPopState)

  if (originalPush) {
    window.history.pushState = originalPush
  }

  if (originalReplace) {
    window.history.replaceState = originalReplace
  }

  originalPush = null
  originalReplace = null
}

/** Mark the URL whose draft is dirty (`null` clears the guard). */
export function setInstructionsDirtyUrl(url: null | string) {
  guardedUrl = url

  if (url) {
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

/** Replay the blocked navigation; only the page's Discard action calls this. */
export function discardInstructionsNavigation() {
  const next = pending
  pending = null
  next?.apply()
}
