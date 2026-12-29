export interface HermesNotification {
  title?: string
  body?: string
  /** macOS Dock bounce for this notification; absent means `persistent` (until focus). */
  dockBounce?: 'off' | 'once' | 'persistent'
  silent?: boolean
  kind?: string
  sessionId?: string
  /** Durable click target captured before runtime bindings can be recycled. */
  focusSessionId?: string
  /** Dedupe discriminator for session-less notifications (e.g. plugin id). */
  tag?: string
  /** Shared claim across windows for notifications that all say the same thing
   *  (a full disk behind N failing sessions). */
  coalesceKey?: string
  /** How long `coalesceKey` stays claimed in main; default the tick-sized window. */
  coalesceTtlMs?: number
  /** Absolute icon path for Electron `Notification`. */
  icon?: string
  /** Resolved hash-router path opened on body click (plugin / deeplink-compatible). */
  activate?: string
  /** Renderer handle for onActivate / onAction callbacks. */
  notifyId?: string
  actions?: { id: string; text: string; activate?: string }[]
}
