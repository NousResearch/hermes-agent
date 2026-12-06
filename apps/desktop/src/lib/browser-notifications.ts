/**
 * The Webapp's half of `hermesDesktop.notify`: what Electron's notification IPC
 * does in main, done with the browser's Notification API.
 *
 * Permission is asked only from a click in Settings (browsers ignore or
 * penalise prompts that no gesture started), so an event arriving before the
 * user opted in shows nothing here and the tab-title flash carries it alone.
 * The API needs a secure context: Tailscale serve (https) and localhost have
 * it, a plain-http LAN address does not.
 */

import { sessionWindowKey } from '@/lib/browser-window'
import { flagTabAttention } from '@/store/browser-tab-attention'
import { $connection } from '@/store/session'
import { runtimeSessionOwner } from '@/store/session-states'
import { windowConnectionOverride, windowProfileOverride } from '@/store/windows'

export type BrowserNotificationPermission = 'default' | 'denied' | 'granted' | 'insecure' | 'unsupported'

export function browserNotificationPermission(): BrowserNotificationPermission {
  if (typeof window === 'undefined') {
    return 'unsupported'
  }

  if (!window.isSecureContext) {
    return 'insecure'
  }

  return 'Notification' in window ? Notification.permission : 'unsupported'
}

/** The live permission check `showBrowserNotification` applies, readable before anything is shown. */
export function browserNotificationsAllowed(): boolean {
  return browserNotificationPermission() === 'granted'
}

/** Call from a click handler only. */
export async function requestBrowserNotificationPermission(): Promise<BrowserNotificationPermission> {
  if (browserNotificationPermission() === 'default') {
    await Notification.requestPermission()
  }

  return browserNotificationPermission()
}

export interface BrowserFocusSessionOwner {
  connectionId?: null | string
  profile?: null | string
}

type FocusSessionListener = (sessionId: string, owner?: BrowserFocusSessionOwner) => void

const focusSessionListeners = new Set<FocusSessionListener>()

/** Same contract as Electron's `onFocusSession`: a notification click names the session to open. */
export function onBrowserFocusSession(callback: FocusSessionListener): () => void {
  focusSessionListeners.add(callback)

  return () => focusSessionListeners.delete(callback)
}

export interface BrowserNotifyPayload {
  body?: string
  connectionId?: null | string
  focusSessionId?: string
  kind?: string
  profile?: null | string
  sessionId?: string
  tag?: string
  title?: string
}

/** Flash the tab, then show a browser notification when the user allowed it. */
export function showBrowserNotification(payload: BrowserNotifyPayload): boolean {
  const title = payload.title || 'Hermes'

  flagTabAttention(title)

  if (!browserNotificationsAllowed()) {
    return false
  }

  const focusSessionId = payload.focusSessionId || payload.sessionId
  const owner = payload.sessionId ? runtimeSessionOwner(payload.sessionId) : null
  const ownerConnectionId = owner && typeof owner === 'object' ? owner.connectionId : null
  const ownerProfile = owner && typeof owner === 'object' ? owner.profile : owner
  const connection = $connection.get()
  const notificationConnectionId =
    payload.connectionId ?? ownerConnectionId ?? connection?.connectionId ?? windowConnectionOverride() ?? null
  const notificationProfile =
    payload.profile ?? ownerProfile ?? connection?.profile ?? windowProfileOverride() ?? null
  const scopeTag = focusSessionId
    ? sessionWindowKey({
        connectionId: notificationConnectionId,
        profile: notificationProfile,
        sessionId: focusSessionId
      })
    : (payload.tag ?? '')

  const notification = new Notification(title, {
    body: payload.body,
    // One OS entry per (connectionId, profile, sessionId)+kind: a replayed event
    // replaces, never stacks, while local and relayed sessions never collide.
    tag: `hermes:${payload.kind ?? ''}:${scopeTag}`
  })

  notification.onclick = () => {
    // A click on our own notification is the user's request to come back.
    window.focus()
    notification.close()

    if (focusSessionId) {
      const focusOwner =
        notificationConnectionId || notificationProfile
          ? { connectionId: notificationConnectionId, profile: notificationProfile }
          : undefined

      focusSessionListeners.forEach(listener => listener(focusSessionId, focusOwner))
    }
  }

  return true
}
