/**
 * chat-lock-ipc.ts
 *
 * Registers Electron IPC handlers and auto-lock lifecycle hooks for the
 * desktop per-chat padlock (`electron/chat-lock.ts`).
 *
 * `attachChatLockLifecycle` accepts narrow injectable Electron seams so OS lock,
 * suspend, idle timer, multi-window blur debounce, and quit cleanup unit-test
 * directly without booting Electron.
 */

import path from 'node:path'

import { app, BrowserWindow, ipcMain, powerMonitor, shell } from 'electron'

import {
  CHAT_LOCK_FILE,
  type ChatLockActionResult,
  type ChatLockSettings,
  type ChatLockSnapshot,
  type ChatLockStore,
  createChatLockStore,
  createFileChatLockIo,
  DEFAULT_CHAT_LOCK_SETTINGS
} from './chat-lock'

const IDLE_POLL_MS = 15_000
const ALL_WINDOWS_BLUR_DEBOUNCE_MS = 75

let dialogOpenCount = 0

/** Suppresses all-windows-blur auto-lock while an OS-native open/save dialog holds focus. */
export function beginChatLockNativeDialog(): () => void {
  dialogOpenCount += 1
  let released = false

  return () => {
    if (released) {
      return
    }

    released = true
    dialogOpenCount = Math.max(0, dialogOpenCount - 1)
  }
}

export async function withChatLockNativeDialog<T>(fn: () => Promise<T>): Promise<T> {
  const release = beginChatLockNativeDialog()

  try {
    return await fn()
  } finally {
    release()
  }
}

export function getChatLockDialogOpenCount(): number {
  return dialogOpenCount
}

export function resetChatLockDialogOpenCountForTests(): void {
  dialogOpenCount = 0
}

export interface ChatLockWebContentsLike {
  isDestroyed: () => boolean
  send: (channel: string, payload: unknown) => void
}

export interface ChatLockWindowLike {
  isDestroyed: () => boolean
  isFocused: () => boolean
  on: {
    (event: 'blur', listener: () => void): unknown
    (event: 'closed', listener: () => void): unknown
    (event: 'focus', listener: () => void): unknown
  }
  webContents: ChatLockWebContentsLike
}

export interface ChatLockIpcMainLike {
  handle: (channel: string, listener: (event: unknown, ...args: unknown[]) => unknown) => void
  on: (channel: string, listener: (event: { returnValue: unknown }, ...args: unknown[]) => void) => void
}

export interface ChatLockPowerMonitorLike {
  getSystemIdleTime: () => number
  on: {
    (event: 'lock-screen', listener: () => void): unknown
    (event: 'suspend', listener: () => void): unknown
  }
  removeListener?: {
    (event: 'lock-screen', listener: () => void): unknown
    (event: 'suspend', listener: () => void): unknown
  }
}

export interface ChatLockAppLike {
  isReady?: () => boolean
  whenReady?: () => Promise<unknown>
  on: {
    (event: 'before-quit', listener: () => void): unknown
    (event: 'browser-window-created', listener: (_event: unknown, window: ChatLockWindowLike) => void): unknown
  }
}

export interface AttachChatLockDeps {
  app: ChatLockAppLike
  appOrigin?: string
  getWindows: () => ChatLockWindowLike[]
  ipcMain: ChatLockIpcMainLike
  isTrustedSenderUrl?: (url: string) => boolean
  powerMonitor: ChatLockPowerMonitorLike
  /** Reveals the lock file in the OS file manager (unreadable-state recovery UI). */
  revealLockFile?: () => unknown
  store: ChatLockStore
  blurDebounceMs?: number
  idlePollMs?: number
}

export interface ChatLockController {
  dispose: () => void
  isSessionLocked: (sessionId: string | null | undefined) => boolean
  lockAll: () => ChatLockSnapshot
  status: () => ChatLockSnapshot
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : {}
}

function isTrustedIpcEvent(
  event: unknown,
  appOrigin?: string,
  isTrustedSenderUrl?: (url: string) => boolean
): boolean {
  if (!appOrigin && !isTrustedSenderUrl) {
    return true
  }

  const candidate = event as
    | { sender?: { mainFrame?: unknown }; senderFrame?: { url?: unknown } | null }
    | null
    | undefined

  if (!candidate?.senderFrame) {
    return false
  }

  if (candidate.sender?.mainFrame && candidate.senderFrame !== candidate.sender.mainFrame) {
    return false
  }

  const url = candidate.senderFrame.url

  if (typeof url !== 'string' || !url) {
    return false
  }

  if (isTrustedSenderUrl) {
    return isTrustedSenderUrl(url)
  }

  try {
    return new URL(url).origin === new URL(appOrigin!).origin
  } catch {
    return url.startsWith(appOrigin!)
  }
}

function broadcastSnapshot(getWindows: () => ChatLockWindowLike[], snapshot: ChatLockSnapshot): void {
  for (const win of getWindows()) {
    if (win.isDestroyed()) {
      continue
    }

    if (!win.webContents.isDestroyed()) {
      win.webContents.send('hermes:chat-lock:changed', snapshot)
    }
  }
}

/** What an untrusted sender gets: no lock state at all. */
function untrustedSnapshot(): ChatLockSnapshot {
  return {
    cooldownUntil: null,
    failedAttempts: 0,
    hasPasscode: false,
    hasRecoveryPassphrase: false,
    lockedSessionIds: [],
    settings: { ...DEFAULT_CHAT_LOCK_SETTINGS },
    stateError: null,
    unlockedSessionIds: []
  }
}

export function attachChatLockLifecycle({
  app: appLike,
  appOrigin,
  blurDebounceMs = ALL_WINDOWS_BLUR_DEBOUNCE_MS,
  getWindows,
  idlePollMs = IDLE_POLL_MS,
  ipcMain: ipc,
  isTrustedSenderUrl,
  powerMonitor: monitor,
  revealLockFile,
  store
}: AttachChatLockDeps): ChatLockController {
  const trackedWindows = new WeakSet<ChatLockWindowLike>()
  let blurTimer: ReturnType<typeof setTimeout> | null = null
  let idleTimer: ReturnType<typeof setInterval> | null = null
  let disposed = false
  let powerWired = false

  const broadcast = (snapshot: ChatLockSnapshot) => {
    if (!disposed) {
      broadcastSnapshot(getWindows, snapshot)
    }
  }

  const lockAllAndBroadcast = (): ChatLockSnapshot => {
    const beforeUnlocked = store.status().unlockedSessionIds.length
    const snapshot = store.lockAll()

    if (beforeUnlocked > 0) {
      broadcast(snapshot)
    }

    return snapshot
  }

  const clearBlurTimer = () => {
    if (blurTimer) {
      clearTimeout(blurTimer)
      blurTimer = null
    }
  }

  const scheduleBlurCheck = () => {
    if (disposed || dialogOpenCount > 0 || !store.status().settings.lockOnAllWindowsBlur) {
      return
    }

    clearBlurTimer()
    blurTimer = setTimeout(() => {
      blurTimer = null

      if (disposed || dialogOpenCount > 0 || !store.status().settings.lockOnAllWindowsBlur) {
        return
      }

      const anyHermesFocused = getWindows().some(win => !win.isDestroyed() && win.isFocused())

      if (!anyHermesFocused) {
        lockAllAndBroadcast()
      }
    }, blurDebounceMs)
    blurTimer.unref?.()
  }

  const trackWindow = (win: ChatLockWindowLike) => {
    if (trackedWindows.has(win)) {
      return
    }

    trackedWindows.add(win)
    win.on('focus', clearBlurTimer)
    win.on('blur', scheduleBlurCheck)
    win.on('closed', () => {
      if (store.status().settings.lockOnClose && getWindows().every(candidate => candidate.isDestroyed())) {
        lockAllAndBroadcast()
      }
    })
  }

  const onOsLockOrSuspend = () => {
    if (store.status().settings.lockOnOsLock) {
      lockAllAndBroadcast()
    }
  }

  const pollIdle = () => {
    const snapshot = store.status()
    const { idleMinutes } = snapshot.settings

    if (idleMinutes <= 0 || snapshot.unlockedSessionIds.length === 0) {
      return
    }

    try {
      const idleSeconds = monitor.getSystemIdleTime()

      if (Number.isFinite(idleSeconds) && idleSeconds >= idleMinutes * 60) {
        lockAllAndBroadcast()
      }
    } catch {
      // System idle clock unavailable on this platform/session.
    }
  }

  const wirePowerMonitor = () => {
    if (disposed || powerWired) {
      return
    }

    powerWired = true

    try {
      monitor.on('lock-screen', onOsLockOrSuspend)
      monitor.on('suspend', onOsLockOrSuspend)
    } catch {
      // powerMonitor unavailable on this platform.
    }

    idleTimer = setInterval(pollIdle, idlePollMs)
    idleTimer.unref?.()
  }

  const replyAndBroadcast = (result: ChatLockActionResult): ChatLockActionResult => {
    broadcast(result.snapshot)

    return result
  }

  const handleAction = (
    channel: string,
    handler: (payload: Record<string, unknown>) => ChatLockActionResult
  ) => {
    ipc.handle(channel, (event, payload) => {
      if (!isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl)) {
        return { error: 'untrusted_sender', ok: false, snapshot: store.status() } satisfies ChatLockActionResult
      }

      return replyAndBroadcast(handler(asRecord(payload)))
    })
  }

  ipc.on('hermes:chat-lock:snapshot', event => {
    event.returnValue = isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl) ? store.status() : untrustedSnapshot()
  })
  ipc.handle('hermes:chat-lock:status', event =>
    isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl) ? store.status() : untrustedSnapshot()
  )
  ipc.handle('hermes:chat-lock:reveal-file', event => {
    if (!isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl)) {
      return false
    }

    try {
      revealLockFile?.()

      return Boolean(revealLockFile)
    } catch {
      return false
    }
  })
  handleAction('hermes:chat-lock:set-passcode', ({ passcode, recoveryPassphrase }) =>
    store.setPasscode(
      typeof passcode === 'string' ? passcode : '',
      typeof recoveryPassphrase === 'string' ? recoveryPassphrase : undefined
    )
  )
  handleAction('hermes:chat-lock:change-passcode', ({ currentPasscode, nextPasscode }) =>
    store.changePasscode(
      typeof currentPasscode === 'string' ? currentPasscode : '',
      typeof nextPasscode === 'string' ? nextPasscode : ''
    )
  )
  handleAction('hermes:chat-lock:regenerate-recovery', ({ currentPasscode, recoveryPassphrase }) =>
    store.regenerateRecoveryPassphrase(
      typeof currentPasscode === 'string' ? currentPasscode : '',
      typeof recoveryPassphrase === 'string' ? recoveryPassphrase : ''
    )
  )
  handleAction('hermes:chat-lock:reset-passcode', ({ recoveryPassphrase }) =>
    store.resetPasscode(typeof recoveryPassphrase === 'string' ? recoveryPassphrase : '')
  )
  handleAction('hermes:chat-lock:lock-session', ({ sessionId }) =>
    store.lockSession(typeof sessionId === 'string' ? sessionId : '')
  )
  handleAction('hermes:chat-lock:unlock-session', ({ passcode, sessionId }) =>
    store.unlockSession(typeof sessionId === 'string' ? sessionId : '', typeof passcode === 'string' ? passcode : '')
  )
  handleAction('hermes:chat-lock:remove-lock', ({ passcode, sessionId }) =>
    store.removeLock(typeof sessionId === 'string' ? sessionId : '', typeof passcode === 'string' ? passcode : '')
  )
  ipc.handle('hermes:chat-lock:lock-all', event => {
    if (!isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl)) {
      return store.status()
    }

    const snapshot = store.lockAll()
    broadcast(snapshot)

    return snapshot
  })
  ipc.handle('hermes:chat-lock:update-settings', (event, payload) => {
    if (!isTrustedIpcEvent(event, appOrigin, isTrustedSenderUrl)) {
      return store.status()
    }

    const snapshot = store.updateSettings(asRecord(payload) as Partial<ChatLockSettings>)
    broadcast(snapshot)

    return snapshot
  })

  for (const win of getWindows()) {
    trackWindow(win)
  }

  appLike.on('browser-window-created', (_event, window) => {
    if (window && typeof window === 'object') {
      trackWindow(window as ChatLockWindowLike)
    }
  })

  const dispose = () => {
    if (disposed) {
      return
    }

    disposed = true
    clearBlurTimer()

    if (idleTimer) {
      clearInterval(idleTimer)
      idleTimer = null
    }

    if (powerWired) {
      monitor.removeListener?.('lock-screen', onOsLockOrSuspend)
      monitor.removeListener?.('suspend', onOsLockOrSuspend)
    }
  }

  appLike.on('before-quit', () => {
    store.lockAll()
    dispose()
  })

  if (!appLike.whenReady || appLike.isReady?.()) {
    wirePowerMonitor()
  } else {
    void appLike.whenReady().then(wirePowerMonitor)
  }

  return {
    dispose,
    isSessionLocked: sessionId => store.isSessionLocked(sessionId),
    lockAll: lockAllAndBroadcast,
    status: () => store.status()
  }
}

export interface RegisterChatLockOptions {
  appOrigin?: string
  isTrustedSenderUrl?: (url: string) => boolean
}

export function registerChatLock(userDataDir: string, options: RegisterChatLockOptions = {}): ChatLockController {
  const filePath = path.join(userDataDir, CHAT_LOCK_FILE)
  const store = createChatLockStore({
    io: createFileChatLockIo(filePath),
    lockFilePath: filePath
  })

  return attachChatLockLifecycle({
    app,
    appOrigin: options.appOrigin,
    getWindows: () => BrowserWindow.getAllWindows(),
    ipcMain,
    isTrustedSenderUrl: options.isTrustedSenderUrl,
    powerMonitor,
    revealLockFile: () => shell.showItemInFolder(filePath),
    store
  })
}
