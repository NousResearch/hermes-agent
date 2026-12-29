import { agentPluginUpdatesHref } from '@/app/agent-settings/agent-page-route'
import { translateNow } from '@/i18n'
import { withdrawPluginUpdateNotices } from '@/store/agent-notices'
import { dismissNotification, notify } from '@/store/notifications'
import {
  $activePluginReviews,
  type OwnerPluginReviews,
  pluginReviewOwnerKey,
  type PluginUpdateReview
} from '@/store/plugin-update-reviews'
import { requestRoute } from '@/store/recovery-requests'
import { $portalShell } from '@/store/shell-variant'

/**
 * The reminder for the active agent's unresolved plugin reviews. It only ever opens that agent's Plugins page.
 * Closing it (× or Later) quiets those exact updates for five days in this run of the app: nothing is stored,
 * so the next launch asks again, and a new plugin or a newer target asks at once.
 */

const PLUGIN_REVIEW_SNOOZE_MS = 5 * 24 * 60 * 60 * 1000

export const PLUGIN_REVIEW_TOAST_ID = 'plugin-update-reviews'

/** Agent + revision → when it may ask again. */
const snoozedUntil = new Map<string, number>()
/** What was asked since this agent became active, so a re-read never re-opens a toast its button closed. */
const asked = new Set<string>()
const timers = new Set<ReturnType<typeof setTimeout>>()
/** The revisions the toast on screen is about; null while there is none. */
let showing: null | string[] = null

const reviewKey = (active: OwnerPluginReviews, review: PluginUpdateReview) =>
  JSON.stringify([pluginReviewOwnerKey(active.owner), review.revision])

function snoozed(key: string): boolean {
  const until = snoozedUntil.get(key)

  if (until === undefined) {
    return false
  }

  if (Date.now() < until) {
    return true
  }

  snoozedUntil.delete(key)
  asked.delete(key)

  return false
}

function snooze(keys: readonly string[]): void {
  for (const key of keys) {
    snoozedUntil.set(key, Date.now() + PLUGIN_REVIEW_SNOOZE_MS)
  }

  const timer = setTimeout(() => {
    timers.delete(timer)
    syncPluginReviewToast()
  }, PLUGIN_REVIEW_SNOOZE_MS)

  timers.add(timer)
}

function show(active: OwnerPluginReviews, reviews: PluginUpdateReview[]): void {
  const keys = reviews.map(review => reviewKey(active, review))

  showing = keys
  keys.forEach(key => asked.add(key))
  notify({
    action: {
      label: translateNow('skills.plugins.reviewUpdates'),
      onClick: () => requestRoute(agentPluginUpdatesHref(active.owner, $portalShell.get()))
    },
    durationMs: 0,
    id: PLUGIN_REVIEW_TOAST_ID,
    kind: 'info',
    message: reviews.map(review => review.name).join(', '),
    onDismiss: reason => {
      showing = null

      if (reason === 'user') {
        snooze(keys)
      } else if (reason !== 'action') {
        // The app took it away unanswered: it may ask again.
        keys.forEach(key => asked.delete(key))
      }
    },
    persistent: true,
    secondaryAction: { label: translateNow('skills.plugins.reviewLater'), onClick: () => snooze(keys) },
    title: translateNow('skills.plugins.reviewTitle', reviews.length)
  })
}

/** Bring the toast in line with the active agent's reviews and the snoozes. Safe to call at any time. */
export function syncPluginReviewToast(): void {
  const active = $activePluginReviews.get()

  if (active) {
    withdrawPluginUpdateNotices(
      pluginReviewOwnerKey(active.owner),
      active.reviews.flatMap(review => review.aliases)
    )
  } else {
    asked.clear()
  }

  const due = active ? active.reviews.filter(review => !snoozed(reviewKey(active, review))) : []

  if (!active || !due.length) {
    if (showing) {
      dismissNotification(PLUGIN_REVIEW_TOAST_ID)
    }

    return
  }

  const keys = due.map(review => reviewKey(active, review))
  const changed = showing !== null && JSON.stringify(showing) !== JSON.stringify(keys)

  if (changed || keys.some(key => !asked.has(key))) {
    show(active, due)
  }
}

/** Follow the active agent until the returned function runs. */
export function followPluginReviewToast(): () => void {
  const unsubscribe = $activePluginReviews.subscribe(syncPluginReviewToast)

  return () => {
    unsubscribe()
    timers.forEach(timer => clearTimeout(timer))
    timers.clear()
  }
}
