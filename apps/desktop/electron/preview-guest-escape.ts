/**
 * The preview pane's escape hatch (#97213, #170453).
 *
 * A `<webview>` guest is its own out-of-process webContents: once a guest
 * page takes HTML5 fullscreen it owns the input focus, and nothing in the
 * host renderer — menus, HUD chords, the app's own keybinds — can reach
 * the user while the guest holds the screen. On Wayland there is no
 * xdotool/wmctrl to force a window change from outside either, so a page
 * that swallows Esc (or simply never offers one) locks the whole display.
 *
 * Electron's `before-input-event` fires on the guest's webContents BEFORE
 * the page sees the key, which is the one interception point the host
 * always owns. This module holds both the pure routing decision and the
 * host/guest HTML-fullscreen lifecycle tracker so every branch is
 * unit-testable without a live Electron process.
 */

export type PreviewGuestInputAction = 'close-preview' | 'exit-host-fullscreen' | 'exit-html-fullscreen'

/** The subset of Electron's `Input` the decision needs. */
export interface PreviewGuestInput {
  control?: boolean
  isAutoRepeat?: boolean
  key: string
  meta?: boolean
  shift?: boolean
  type: string
}

/** Fullscreen ownership state for the host window embedding a preview guest. */
export interface PreviewGuestFullscreenState {
  /** True while HTML5 Fullscreen API content is active inside the host window. */
  guestHtmlFullscreen: boolean
  /** True when the host window was already in native fullscreen before HTML5 fullscreen started. */
  preserveHostFullscreen: boolean
}

export interface PreviewGuestContentsLike {
  executeJavaScript(code: string, userGesture?: boolean): Promise<unknown>
  isDestroyed(): boolean
  on(
    event: 'before-input-event',
    listener: (event: { preventDefault(): void }, input: PreviewGuestInput) => void
  ): unknown
  on(event: 'enter-html-full-screen', listener: () => void): unknown
  on(event: 'leave-html-full-screen', listener: () => void): unknown
}

export interface PreviewGuestWindowLike {
  isDestroyed(): boolean
  isFullScreen(): boolean
  on(event: string, listener: () => void): unknown
  setFullScreen(flag: boolean): void
}

interface HostFullscreenState {
  enteredWindowFullscreenThisTurn: boolean
  htmlFullscreen: boolean
  preserveHostFullscreen: boolean
}

// Call `Document.prototype.exitFullscreen` directly so a guest page that
// shadows `document.exitFullscreen` cannot trap Escape (#97213).
const EXIT_GUEST_HTML_FULLSCREEN_JS = [
  'if (document.fullscreenElement) {',
  '  Promise.resolve(Document.prototype.exitFullscreen.call(document)).catch(() => {})',
  '}'
].join('\n')

const hostFullscreenStates = new WeakMap<PreviewGuestWindowLike, HostFullscreenState>()

function noteHtmlFullscreenEntered(owner: PreviewGuestWindowLike, state: HostFullscreenState): void {
  if (state.htmlFullscreen) {
    return
  }

  state.htmlFullscreen = true
  // On Windows/Linux, Electron's `SetHtmlApiFullscreen(true)` can invoke
  // `SetFullScreen(true)` (firing `enter-full-screen`) synchronously right
  // before emitting `enter-html-full-screen`. Checking
  // `!enteredWindowFullscreenThisTurn` distinguishes a window that was ALREADY
  // in native fullscreen from one that entered fullscreen because of the guest.
  state.preserveHostFullscreen = !owner.isDestroyed() && owner.isFullScreen() && !state.enteredWindowFullscreenThisTurn
}

function noteHtmlFullscreenLeft(owner: PreviewGuestWindowLike, state: HostFullscreenState): void {
  if (!state.htmlFullscreen) {
    return
  }

  state.htmlFullscreen = false
  const shouldRestore = state.preserveHostFullscreen
  state.preserveHostFullscreen = false

  if (!shouldRestore || owner.isDestroyed()) {
    return
  }

  // Electron's `WebContents::UpdateHtmlApiFullscreen(false)` emits
  // `leave-html-full-screen` on the embedder before iterating child `<webview>`
  // guests and calling `guest->SetHtmlApiFullscreen(false)`, which can invoke
  // `owner->SetFullScreen(false)` when the guest's own `native_fullscreen_`
  // flag was never set (#170453). Deferring restoration to a microtask lets
  // that synchronous loop finish first so `setFullScreen(true)` restores native
  // fullscreen (or is a harmless no-op when Electron already preserved it).
  queueMicrotask(() => {
    if (!owner.isDestroyed()) {
      owner.setFullScreen(true)
    }
  })
}

/**
 * Track native vs. HTML5 fullscreen transitions on a host BrowserWindow once.
 * Safe to call repeatedly for the same window.
 */
export function trackPreviewHostWindow(owner: PreviewGuestWindowLike): PreviewGuestFullscreenState {
  const existing = hostFullscreenStates.get(owner)

  if (existing) {
    return {
      guestHtmlFullscreen: existing.htmlFullscreen,
      preserveHostFullscreen: existing.preserveHostFullscreen
    }
  }

  const state: HostFullscreenState = {
    enteredWindowFullscreenThisTurn: false,
    htmlFullscreen: false,
    preserveHostFullscreen: false
  }
  hostFullscreenStates.set(owner, state)

  owner.on('enter-full-screen', () => {
    state.enteredWindowFullscreenThisTurn = true
    queueMicrotask(() => {
      state.enteredWindowFullscreenThisTurn = false
    })
  })

  // If the user explicitly exits native fullscreen (macOS green button,
  // Ctrl+Cmd+F, F11) while a guest still holds HTML fullscreen, clear the
  // preservation flag so leaving HTML fullscreen does not bounce the window
  // back into fullscreen. Defer to a microtask so a synchronous
  // `leave-full-screen` emitted immediately before `leave-html-full-screen`
  // during guest exit does not cancel preservation.
  const onHostLeavingNativeFullscreen = () => {
    queueMicrotask(() => {
      if (state.htmlFullscreen) {
        state.preserveHostFullscreen = false
      }
    })
  }

  owner.on('will-leave-full-screen', onHostLeavingNativeFullscreen)
  owner.on('leave-full-screen', onHostLeavingNativeFullscreen)
  owner.on('enter-html-full-screen', () => noteHtmlFullscreenEntered(owner, state))
  owner.on('leave-html-full-screen', () => noteHtmlFullscreenLeft(owner, state))

  return {
    guestHtmlFullscreen: state.htmlFullscreen,
    preserveHostFullscreen: state.preserveHostFullscreen
  }
}

/**
 * Decide what a keypress inside a preview guest must trigger on the host.
 *
 * - Escape while the guest holds HTML5 fullscreen:
 *   - If the host window was already in native fullscreen, exit only the
 *     guest's HTML5 fullscreen so the app stays in native fullscreen (#170453).
 *   - Otherwise, exit host fullscreen directly so a page that swallows Escape
 *     can never lock the display (#97213).
 * - Escape when the guest is NOT in HTML5 fullscreen: pass through to the page
 *   unchanged, even when the host window itself is in native fullscreen.
 * - Ctrl/Cmd+Shift+W: close the preview pane. This mirrors the host's
 *   close-tab chord so muscle memory works no matter who has focus.
 *
 * Returns null when the page should see the key unchanged.
 */
export function previewGuestInputAction(
  input: PreviewGuestInput,
  fullscreen: PreviewGuestFullscreenState
): PreviewGuestInputAction | null {
  if (input.type !== 'keyDown' || input.isAutoRepeat) {
    return null
  }

  if (input.key === 'Escape') {
    if (!fullscreen.guestHtmlFullscreen) {
      return null
    }

    return fullscreen.preserveHostFullscreen ? 'exit-html-fullscreen' : 'exit-host-fullscreen'
  }

  if ((input.control || input.meta) && input.shift && input.key.toLowerCase() === 'w') {
    return 'close-preview'
  }

  return null
}

/**
 * Wire the escape hatch and HTML-fullscreen tracking onto a `<webview>` guest.
 */
export function attachPreviewGuestEscapeHatch(
  contents: PreviewGuestContentsLike,
  getOwner: () => null | PreviewGuestWindowLike,
  onClosePreview: () => void
): void {
  const resolveHostState = (): { owner: PreviewGuestWindowLike; state: HostFullscreenState } | null => {
    const owner = getOwner()

    if (!owner || owner.isDestroyed()) {
      return null
    }

    trackPreviewHostWindow(owner)
    const state = hostFullscreenStates.get(owner)

    return state ? { owner, state } : null
  }

  resolveHostState()

  contents.on('enter-html-full-screen', () => {
    const host = resolveHostState()

    if (host) {
      noteHtmlFullscreenEntered(host.owner, host.state)
    }
  })

  contents.on('leave-html-full-screen', () => {
    const host = resolveHostState()

    if (host) {
      noteHtmlFullscreenLeft(host.owner, host.state)
    }
  })

  contents.on('before-input-event', (event, input) => {
    const host = resolveHostState()
    const action = previewGuestInputAction(input, {
      guestHtmlFullscreen: host?.state.htmlFullscreen ?? false,
      preserveHostFullscreen: host?.state.preserveHostFullscreen ?? false
    })

    switch (action) {
      case 'exit-html-fullscreen': {
        event.preventDefault()

        if (!contents.isDestroyed()) {
          void contents.executeJavaScript(EXIT_GUEST_HTML_FULLSCREEN_JS, true).catch(() => {})
        }

        break
      }

      case 'exit-host-fullscreen': {
        event.preventDefault()

        if (host && !host.owner.isDestroyed()) {
          host.owner.setFullScreen(false)
        }

        if (!contents.isDestroyed()) {
          void contents.executeJavaScript(EXIT_GUEST_HTML_FULLSCREEN_JS, true).catch(() => {})
        }

        break
      }

      case 'close-preview': {
        event.preventDefault()
        onClosePreview()

        break
      }

      default:
        break
    }
  })
}

/**
 * Recognize the `--close-preview` summon flag in an argv, accepting both
 * the bare form and the `--close-preview=<value>` form Electron may pass
 * through verbatim. Mirrors `hasQuickEntryFlag` so the CLI can forward the
 * same flag shape (#82654's compositor-keybind path).
 */
export function hasClosePreviewFlag(argv: readonly string[]): boolean {
  return argv.some(arg => arg === '--close-preview' || arg.startsWith('--close-preview='))
}
