import type { EventEmitter } from 'node:events'

interface RetainedNotification extends EventEmitter {
  close: () => void
}

// Windows emits close on banner timeout even while Action Center keeps the
// notification clickable. Linux's terminal NotificationClosed can opt into release.
const RELEASE_EVENTS = ['click', 'action', 'failed']
const NOTIFICATION_RETENTION_TTL_MS = 10 * 60 * 1000

export function createNotificationRegistry({ ttlMs = NOTIFICATION_RETENTION_TTL_MS, releaseOnClose = false } = {}) {
  /** Each with the runtime session it is about, when it is about one. */
  const live = new Map<RetainedNotification, { release: () => void; sessionId?: string }>()
  const releaseEvents = releaseOnClose ? [...RELEASE_EVENTS, 'close'] : RELEASE_EVENTS

  function retain(notification: RetainedNotification, sessionId?: string): void {
    const release = () => {
      clearTimeout(timer)
      live.delete(notification)

      for (const event of releaseEvents) {
        notification.removeListener(event, release)
      }
    }

    live.set(notification, { release, sessionId })

    for (const event of releaseEvents) {
      notification.on(event, release)
    }

    // Bound retention without leaving an OS notification whose handler is gone.
    const timer = setTimeout(() => {
      notification.close()
      release()
    }, ttlMs)

    timer.unref()
  }

  /** The user has this session's chat on screen: its notifications have done their job. */
  function closeFor(sessionId: string): void {
    for (const [notification, entry] of [...live]) {
      if (entry.sessionId === sessionId) {
        notification.close()
        entry.release()
      }
    }
  }

  return { retain, closeFor, has: (notification: EventEmitter) => live.has(notification as RetainedNotification) }
}
