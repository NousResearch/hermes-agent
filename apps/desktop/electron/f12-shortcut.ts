export interface F12Input {
  alt?: boolean
  code?: string
  control?: boolean
  isAutoRepeat?: boolean
  key: string
  meta?: boolean
  shift?: boolean
  type: string
}

export type F12ShortcutDecision = 'block' | 'devtools' | 'forward' | 'ignore'

export function f12ShortcutDecision(input: F12Input, shortcutActive: boolean, disabled: boolean): F12ShortcutDecision {
  if (input.type !== 'keyDown') {
    return 'ignore'
  }

  if (shortcutActive) {
    return 'forward'
  }

  if (disabled) {
    return 'block'
  }

  return 'devtools'
}

export function toF12KeyboardEventPayload(input: F12Input) {
  return {
    alt: Boolean(input.alt),
    code: input.code,
    control: Boolean(input.control),
    key: input.key,
    meta: Boolean(input.meta),
    repeat: Boolean(input.isAutoRepeat),
    shift: Boolean(input.shift)
  }
}

/** The subset of a BrowserWindow the DevTools toggle needs. */
export interface DevToolsWindow {
  isDestroyed?(): boolean
  webContents?: {
    closeDevTools(): void
    isDevToolsOpened(): boolean
    openDevTools(options?: { mode?: string }): void
  }
}

/** Open DevTools if closed, close it if open. */
export function toggleDevTools(window: DevToolsWindow | null | undefined): void {
  if (!window || window.isDestroyed?.() || !window.webContents) {
    return
  }

  // DevTools is enabled in packaged builds so users can diagnose renderer
  // issues without needing a dev build. Trade-off: tiny attack surface
  // increase versus a much better support story when WS connection or
  // CSP issues surface in the field.
  const { webContents } = window

  if (webContents.isDevToolsOpened()) {
    webContents.closeDevTools()
  } else {
    webContents.openDevTools({ mode: 'detach' })
  }
}
