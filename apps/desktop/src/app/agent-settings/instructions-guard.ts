/** Pre-navigation guard for an unsaved Instructions draft (HADESK-380).
 *
 *  React Router's HashRouter is declarative here, so `useBlocker` cannot help. Every in-app
 *  navigation, however, reaches `window.history.pushState`/`replaceState`, and browser Back
 *  reaches `popstate`. While a draft is dirty this module intercepts those before React Router
 *  renders the next route: the guarded URL is pushed back immediately and the page asks first.
 *  A blocked navigation is kept as a thunk, so "Discard changes" can replay it unchanged.
 *
 *  More than one agent page can be mounted at once (the Settings overlay and a docked Settings
 *  tile), so each dirty page arms its own entry and carries its own way to ask (HADESK-474). The
 *  history patch stays while any entry is armed, and a block always reaches the page that owns
 *  the guarded URL: a navigation is never snapped back with nobody to ask. A blocked navigation
 *  belongs to the entry that was asked, and is dropped with it: another page's Discard never
 *  replays it. */
type PendingNavigation = { apply: () => void; target: string }

interface GuardEntry {
  /** Opens this page's leave dialog. */
  onBlocked: () => void
  /** The navigation this page was asked about. */
  pending: null | PendingNavigation
  state: unknown
  url: string
}

/** One page's armed guard. */
export interface InstructionsGuard {
  /** Disarm this page; safe to call twice. Drops its blocked navigation. */
  release: () => void
  /** Whether this page was asked about a blocked navigation it has not answered. */
  hasPending: () => boolean
  /** Keep editing: forget this page's blocked navigation so a later breadcrumb cannot replay it. */
  keepEditing: () => void
  /** Discard: disarm this page, then replay its blocked navigation, reaching it without asking
   *  again. Returns whether there was one. */
  discard: () => boolean
}

type HistoryMethod = History['pushState']
type HistoryKey = 'pushState' | 'replaceState'

interface HistoryPatch {
  /** The own property `history` carried before the patch (`undefined`: the prototype's method). */
  previous: PropertyDescriptor | undefined
  patched: HistoryMethod
  /** Set once uninstalled. A wrapper installed later may still call ours, so a retired patch
   *  passes through for good: a newer guard's own patch is the one that asks. */
  retired: boolean
}

const entries: GuardEntry[] = []
let nativePush: HistoryMethod | null = null
let patches: null | Record<HistoryKey, HistoryPatch> = null

/** The page that armed last guards the navigation: its URL is the one on screen. */
function guarded(): GuardEntry | null {
  return entries.at(-1) ?? null
}

function absolute(url: null | string | undefined | URL) {
  if (!url) {
    return window.location.href
  }

  try {
    return new URL(String(url), window.location.href).href
  } catch {
    return window.location.href
  }
}

function emitPopState() {
  window.dispatchEvent(new PopStateEvent('popstate', { state: window.history.state }))
}

function push(state: unknown, url: string) {
  ;(nativePush ?? window.history.pushState).call(window.history, state, '', url)
}

function block(next: PendingNavigation) {
  const entry = guarded()

  if (!entry) {
    return false
  }

  entry.pending = next
  entry.onBlocked()

  return true
}

function onPopState() {
  const entry = guarded()
  const target = window.location.href

  if (!entry || target === entry.url) {
    return
  }

  // Put the guarded route and HashRouter's own state/index back before React renders the previous
  // entry, then ask the page that owns it.
  push(entry.state, entry.url)
  emitPopState()
  block({
    apply: () => {
      push(null, target)
      emitPopState()
    },
    target
  })
}

function patch(key: HistoryKey): HistoryPatch {
  const previous = Object.getOwnPropertyDescriptor(window.history, key)
  // Whatever answers now (the prototype's own method in Chromium) is what the guard defers to.
  const native = window.history[key]

  const patched: HistoryMethod = (state, title, url) => {
    const target = absolute(url)

    const blocked =
      !historyPatch.retired &&
      target !== window.location.href &&
      block({
        apply: () => {
          native.call(window.history, state, title, url)
          emitPopState()
        },
        target
      })

    if (!blocked) {
      native.call(window.history, state, title, url)
    }
  }

  const historyPatch: HistoryPatch = { patched, previous, retired: false }
  Object.defineProperty(window.history, key, { configurable: true, value: patched, writable: true })

  return historyPatch
}

function restore(key: HistoryKey, historyPatch: HistoryPatch) {
  historyPatch.retired = true

  // Something else wrapped history after us: leave its wrapper; ours now passes through for good.
  if (window.history[key] !== historyPatch.patched) {
    return
  }

  if (historyPatch.previous) {
    Object.defineProperty(window.history, key, historyPatch.previous)
  } else {
    delete (window.history as unknown as Record<string, unknown>)[key]
  }
}

function install() {
  if (patches) {
    return
  }

  nativePush = window.history.pushState
  patches = { pushState: patch('pushState'), replaceState: patch('replaceState') }
  window.addEventListener('popstate', onPopState)
}

function uninstall() {
  if (!patches) {
    return
  }

  window.removeEventListener('popstate', onPopState)
  restore('pushState', patches.pushState)
  restore('replaceState', patches.replaceState)
  patches = null
  nativePush = null
}

/** Arm the guard for the dirty draft shown at `url`. `onBlocked` opens that page's leave dialog;
 *  the returned handle answers it for exactly this entry. */
export function armInstructionsGuard(url: string, onBlocked: () => void): InstructionsGuard {
  const entry: GuardEntry = { onBlocked, pending: null, state: window.history.state, url }
  entries.push(entry)
  install()

  const release = () => {
    entry.pending = null
    const index = entries.indexOf(entry)

    if (index === -1) {
      return
    }

    entries.splice(index, 1)

    if (!entries.length) {
      uninstall()
    }
  }

  return {
    discard: () => {
      const next = entry.pending
      release()
      next?.apply()

      return next !== null
    },
    hasPending: () => entry.pending !== null,
    keepEditing: () => {
      entry.pending = null
    },
    release
  }
}
