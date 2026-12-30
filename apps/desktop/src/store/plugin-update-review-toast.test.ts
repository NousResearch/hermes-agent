import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as AgentNotices from './agent-notices'
import type * as Notifications from './notifications'
import type * as ReviewToast from './plugin-update-review-toast'
import type * as Reviews from './plugin-update-reviews'
import type * as Recovery from './recovery-requests'

let notices: typeof AgentNotices
let notifications: typeof Notifications
let recovery: typeof Recovery
let reviews: typeof Reviews
let toast: typeof ReviewToast
let stop: () => void

const FIVE_DAYS_MS = 432_000_000

const work = { connectionId: 'homelab', profile: 'work' }
const home = { connectionId: 'local', profile: 'default' }

const row = (name: string, target: string, status: 'available' | 'failed' | 'needs_hermes' | 'needs_review' = 'needs_review') => ({
  install_dir: `/srv/plugins/${name}-folder`,
  key: name,
  name,
  update_review_status: status,
  update_target: target
})

const setRows = (owner: typeof work, ...rows: ReturnType<typeof row>[]) =>
  reviews.setPluginReviews(owner, reviews.reviewsFromRows(rows))

const shown = () => notifications.$notifications.get().find(item => item.id === toast.PLUGIN_REVIEW_TOAST_ID)

/** A launch of the app: every module starts over, only what was persisted would remain. */
async function launch() {
  stop?.()
  vi.resetModules()
  notifications = await import('./notifications')
  recovery = await import('./recovery-requests')
  reviews = await import('./plugin-update-reviews')
  notices = await import('./agent-notices')
  toast = await import('./plugin-update-review-toast')
  stop = toast.followPluginReviewToast()
  reviews.$pluginReviewOwner.set(work)
}

beforeEach(async () => {
  vi.useFakeTimers()
  await launch()
})

afterEach(() => {
  stop()
  vi.useRealTimers()
})

describe('the plugin review reminder', () => {
  it('opens the owning agent’s Plugins page and does nothing else', () => {
    setRows(work, row('notes', 'a'))
    shown()!.action!.onClick()

    expect(recovery.$routeRequest.get()?.path).toBe(
      '/settings?agentProfile=work&connection=homelab&panel=capabilities&tab=plugins'
    )
  })

  it('opens Capabilities > Plugins for that agent in the classic shell, which has no agent page', async () => {
    const { $shellChoice } = await import('./shell-variant')
    $shellChoice.set(false)
    setRows(work, row('notes', 'a'))
    shown()!.action!.onClick()
    $shellChoice.set(null)

    expect(recovery.$routeRequest.get()?.path).toBe('/capabilities?tab=plugins&agentProfile=work&connection=homelab')
  })

  it('asks only about updates a person can settle', () => {
    setRows(work, row('a', '1', 'available'), row('b', '1', 'needs_hermes'))
    expect(shown()).toBeUndefined()
    setRows(work, row('c', '1', 'failed'))
    expect(shown()?.message).toBe('c')
  })

  it.each(['close', 'Later'] as const)('stays away five days after %s, then asks again without a restart', how => {
    setRows(work, row('notes', 'a'))

    if (how === 'Later') {
      shown()!.secondaryAction!.onClick()
      notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'action')
    } else {
      notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    }

    vi.advanceTimersByTime(FIVE_DAYS_MS - 1)
    // Neither a reconnect nor coming back to the window cuts the five days short.
    reviews.$pluginReviewOwner.set(null)
    reviews.$pluginReviewOwner.set(work)
    toast.syncPluginReviewToast()
    expect(shown()).toBeUndefined()
    vi.advanceTimersByTime(1)
    expect(shown()?.message).toBe('notes')
  })

  it('asks again on return to the window when the computer slept through the five days', () => {
    setRows(work, row('notes', 'a'))
    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    vi.setSystemTime(Date.now() + FIVE_DAYS_MS)
    toast.syncPluginReviewToast()
    expect(shown()).toBeDefined()
  })

  it('asks again on the next launch', async () => {
    setRows(work, row('notes', 'a'))
    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    expect(shown()).toBeUndefined()
    await launch()
    setRows(work, row('notes', 'a'))
    expect(shown()).toBeDefined()
  })

  it('asks at once about a new plugin or a newer target while the rest stay snoozed', () => {
    setRows(work, row('notes', 'a'))
    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    setRows(work, row('notes', 'a'), row('maps', 'a'))
    expect(shown()?.message).toBe('maps')
    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    setRows(work, row('notes', 'b'), row('maps', 'a'))
    expect(shown()?.message).toBe('notes')
  })

  it('does not count its own button or a clear by the app as closing it', () => {
    setRows(work, row('notes', 'a'))
    // Sending a message clears passing toasts; this one stands.
    notifications.clearNotifications()
    expect(shown()).toBeDefined()

    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID)
    toast.syncPluginReviewToast()
    expect(shown()).toBeDefined()

    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'action')
    toast.syncPluginReviewToast()
    expect(shown()).toBeUndefined() // the page it opened is not covered again by a re-read
    reviews.$pluginReviewOwner.set(null)
    reviews.$pluginReviewOwner.set(work)
    expect(shown()).toBeDefined() // but nothing was snoozed
  })

  it('never shows or snoozes one agent’s reviews for another', () => {
    setRows(work, row('notes', 'a'))
    notifications.dismissNotification(toast.PLUGIN_REVIEW_TOAST_ID, 'user')
    setRows(home, row('notes', 'a'))
    expect(shown()).toBeUndefined()

    reviews.$pluginReviewOwner.set(home)
    shown()!.action!.onClick()
    expect(recovery.$routeRequest.get()?.path).toContain('agentProfile=default&connection=local')

    reviews.$pluginReviewOwner.set({ ...work, connectionId: 'other' })
    expect(shown()).toBeUndefined()
  })

  it('shrinks and leaves as reviews are resolved', () => {
    setRows(work, row('notes', 'a'), row('maps', 'a'))
    setRows(work, row('maps', 'a'))
    expect(shown()?.message).toBe('maps')
    setRows(work)
    expect(shown()).toBeUndefined()
  })
})

describe('with the gateway’s one-time plain-text notice', () => {
  const notice = (name: string, failed = false) => ({
    key: `startup-warning.${name}`,
    text: failed
      ? `Plugin update for ${name} could not be applied automatically. Run \`hermes plugins update ${name}\` in a terminal to see why. (x)`
      : `Plugin update for ${name} needs your review; nothing was changed. Run \`hermes plugins update ${name}\` in a terminal. (x)`
  })

  // An unregistered local window's frames name no connection: only `backend` tells whose they are.
  const local = { backend: 'default', sessionId: 's' }
  const others = () => notifications.$notifications.get().filter(item => item.id !== toast.PLUGIN_REVIEW_TOAST_ID)

  it.each([
    [false, 'default'],
    [true, 'default'],
    [false, 'conn:local::default']
  ])('shows one toast whichever comes first (failed: %s, from %s)', (failed, backend) => {
    const local = { backend, sessionId: 's' }
    reviews.$pluginReviewOwner.set(home)
    notices.showAgentNotice(notice('notes-folder', failed), local)
    expect(others()).toHaveLength(1)

    setRows(home, row('notes', 'a', failed ? 'failed' : 'needs_review'))
    expect(others()).toHaveLength(0)
    expect(shown()).toBeDefined()

    notices.showAgentNotice(notice('notes-folder', failed), local)
    expect(others()).toHaveLength(0)
  })

  it('keeps the notice of another agent, another plugin and an older gateway', () => {
    setRows(home, row('notes', 'a'))
    reviews.$pluginReviewOwner.set(home)
    notices.showAgentNotice(notice('notes'), { backend: 'conn:homelab::default', sessionId: 's' })
    notices.showAgentNotice(notice('maps'), local)
    expect(others()).toHaveLength(2)
  })

  it('asks for a fresh list, so a newer target the notice announces is found', () => {
    const before = reviews.$pluginReviewsStale.get()
    notices.showAgentNotice(notice('notes'), local)
    notices.showAgentNotice({ key: 'credits.usage', text: 'Plugin update for x needs your review;' }, local)
    expect(reviews.$pluginReviewsStale.get()).toBe(before + 1)
  })
})
