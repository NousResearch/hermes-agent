import { app, BrowserWindow, ipcMain, Notification } from 'electron'

import { createEventDeduper } from './event-dedupe'
import { resolveNotificationAction } from './notification-actions'
import { createNotificationLaunches } from './notification-launch'
import type { createLinuxNotifications } from './notification-linux'
import { createNotificationRegistry } from './notification-registry'
import type { HermesNotification } from './notification-types'

interface NotificationHost {
  getMainWindow: () => BrowserWindow | null
  focusWindow: (window: BrowserWindow) => void
  platform?: NodeJS.Platform
  windowsStore?: boolean
  execPath?: string
}

interface NativeNotifications {
  dispose: () => void
  /** Answers a toast click that came back as a link (null), or returns the link to route as usual. */
  followLaunchLink: (url: string) => string | null
}

const flashingWindows = new WeakSet<BrowserWindow>()

export function requestAttention(window: BrowserWindow | null | undefined): void {
  if (!window || window.isDestroyed() || window.isFocused() || flashingWindows.has(window)) {
    return
  }

  flashingWindows.add(window)
  window.flashFrame(true)
  window.once('focus', () => {
    flashingWindows.delete(window)

    if (!window.isDestroyed()) {
      window.flashFrame(false)
    }
  })
}

function bounceDockOnce(window: BrowserWindow | null | undefined): void {
  if (window && !window.isDestroyed() && !window.isFocused()) {
    app.dock?.bounce('informational') // Bounce level 'informational' triggers one bounce only.
  }
}

export function registerNativeNotifications({
  getMainWindow,
  focusWindow,
  platform = process.platform,
  windowsStore = Boolean(process.windowsStore),
  execPath = process.execPath
}: NotificationHost): NativeNotifications {
  const dedupeIntervalMs = 1000
  const isDuplicateNotification = createEventDeduper(dedupeIntervalMs)
  const deliveries = new Map<string, Promise<boolean>>()
  const isLinux = platform === 'linux'
  const isMsix = platform === 'win32' && windowsStore
  let linuxController: ReturnType<typeof createLinuxNotifications> | undefined
  let linuxControllerPromise: Promise<ReturnType<typeof createLinuxNotifications>> | undefined
  let disposed = false

  const getLinuxNotifications = (): Promise<ReturnType<typeof createLinuxNotifications>> => {
    if (!linuxControllerPromise) {
      linuxControllerPromise = import('./notification-linux').then(
        ({ createLinuxNotifications: create }) => {
          const controller = create()
          linuxController = controller

          if (disposed) {
            controller.dispose()
          }

          return controller
        },
        error => {
          linuxControllerPromise = undefined
          throw error
        }
      )
    }

    return linuxControllerPromise
  }

  const notifications = createNotificationRegistry({ releaseOnClose: isLinux })
  const launches = createNotificationLaunches(execPath)
  const supported = () => isLinux || Notification.isSupported()

  ipcMain.handle('hermes:notify', async (event, payload: HermesNotification) => {
    // The source renderer owns runtime bindings and plugin callbacks.
    const sourceWindow = BrowserWindow.fromWebContents(event.sender)
    const targetWindow = () => (sourceWindow && !sourceWindow.isDestroyed() ? sourceWindow : getMainWindow())

    if (!supported()) {
      return false
    }

    // Peer renderers share one OS notification for the same event, or for every
    // event that names the same coalesce key (one full disk, N failing chats).
    const key = payload?.coalesceKey || `${payload?.kind ?? ''}:${payload?.sessionId ?? payload?.tag ?? ''}`
    const dedupeTtlMs =
      typeof payload?.coalesceTtlMs === 'number' && payload.coalesceTtlMs > 0
        ? payload.coalesceTtlMs
        : dedupeIntervalMs

    if (isDuplicateNotification(key, Date.now(), dedupeTtlMs)) {
      return deliveries.get(key) ?? false
    }

    const actions = Array.isArray(payload?.actions) ? payload.actions : []
    const icon = typeof payload?.icon === 'string' && payload.icon.trim() ? payload.icon.trim() : undefined

    const options = {
      title: payload?.title || 'Hermes',
      body: payload?.body || '',
      silent: Boolean(payload?.silent),
      ...(icon ? { icon } : {}),
      actions: actions.map(action => ({ type: 'button' as const, text: String(action?.text || '') }))
    }

    // Register the shared delivery promise synchronously before any async import so
    // concurrent peer renderers on the first Linux toast await the same outcome.
    const delivery = (async () => {
      const launch = isMsix ? launches.describe(options, payload?.focusSessionId) : undefined

      const notification = isLinux
        ? (await getLinuxNotifications()).create(options)
        : new Notification(launch ? { ...options, toastXml: launch.toastXml } : options)

      notification.on('click', () => {
        const window = targetWindow()

        if (!window || window.isDestroyed()) {
          return
        }

        focusWindow(window)

        const focusSessionId = payload?.focusSessionId || payload?.sessionId

        if (focusSessionId) {
          window.webContents.send('hermes:focus-session', focusSessionId)
        }

        if (payload?.activate || payload?.notifyId) {
          window.webContents.send('hermes:notification-activate', {
            activate: payload?.activate,
            notifyId: window === sourceWindow ? payload?.notifyId : undefined,
            tag: payload?.tag
          })
        }
      })
      notification.on('action', (actionEvent, index) => {
        const window = targetWindow()

        if (!window || window.isDestroyed()) {
          return
        }

        const action = resolveNotificationAction(actions, actionEvent, index)

        if (!action?.id) {
          return
        }

        if (payload?.sessionId && !payload?.notifyId && !payload?.activate) {
          // Runtime actions belong to the source renderer, never the fallback.
          if (window !== sourceWindow) {
            return
          }

          window.webContents.send('hermes:notification-action', { sessionId: payload.sessionId, actionId: action.id })

          return
        }

        focusWindow(window)
        window.webContents.send('hermes:notification-activate', {
          actionId: action.id,
          activate: action.activate || payload?.activate,
          notifyId: window === sourceWindow ? payload?.notifyId : undefined,
          tag: payload?.tag
        })
      })
      // A coalesced one speaks for several chats, so seeing one of them does not close it.
      notifications.retain(notification, payload?.coalesceKey ? undefined : payload?.sessionId)

      if (launch) {
        launches.prune(notifications.has)
        launches.track(launch.ticket, {
          notification,
          reachable: () => targetWindow()?.isDestroyed() === false
        })
      }

      // The toast is transient; flash the taskbar/dock entry until the window is focused.
      // On macOS the user can choose a single Dock bounce, or none.
      if (platform === 'darwin' && payload?.dockBounce === 'once') {
        bounceDockOnce(targetWindow())
      } else if (platform !== 'darwin' || payload?.dockBounce !== 'off') {
        requestAttention(targetWindow())
      }

      // Peers share the actual outcome, including pending/failed Linux delivery.
      const result = await Promise.resolve(notification.show())

      return result !== false
    })()

    deliveries.set(key, delivery)
    setTimeout(() => {
      if (deliveries.get(key) === delivery) {
        deliveries.delete(key)
      }
    }, dedupeTtlMs).unref()

    return delivery
  })
  ipcMain.handle('hermes:notify:seen', async (_event, sessionId: unknown) => {
    // Closing one that Linux is still delivering would count as a failed delivery and hold back the next ones.
    await Promise.allSettled(deliveries.values())

    if (typeof sessionId === 'string' && sessionId) {
      notifications.closeFor(sessionId)
    }
  })
  // Read-only, so the renderer can tell ahead of time whether `hermes:notify` could show anything.
  // Linux asks the session bus for a notification service each time it is asked.
  ipcMain.handle('hermes:notify:supported', () => (isLinux ? getLinuxNotifications().then(linux => linux.available()) : supported()))
  ipcMain.handle('hermes:do-not-disturb', async () => isLinux && (await getLinuxNotifications()).doNotDisturb())

  return {
    followLaunchLink: launches.follow,
    dispose: () => {
      disposed = true
      linuxController?.dispose()
    }
  }
}
