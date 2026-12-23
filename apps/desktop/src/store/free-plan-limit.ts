import { atom } from 'nanostores'

import type { SubscriptionStateResponse } from '@/app/settings/billing/types'
import { scheduledRetryDelayMs } from '@/lib/error-surface'

export type FreeLimitPhase = 'blocked' | 'inactive' | 'offer' | 'queued'
type ReturnedPlan = 'free' | 'paid' | 'unknown' | 'other-account'

interface Host {
  current(): boolean
  subscription(): Promise<SubscriptionStateResponse>
  reload(): Promise<void>
}

const turns = new Map<string, FreePlanRecovery>()

// Only the server knows whether this subscription actually unlocks paid usage;
// catalog labels, balance, and pending plan changes aren't that verdict.
function planAtReturn(state: SubscriptionStateResponse, orgId?: string): ReturnedPlan {
  if (!state.ok || !state.logged_in || state.error) {
    return 'unknown'
  }

  if (!orgId || !state.org_id || state.org_id !== orgId) {
    return 'other-account'
  }

  return state.paid_plan === true ? 'paid' : state.paid_plan === false ? 'free' : 'unknown'
}

/** One decision per refused turn, shared by the transcript and all mounted views
 * of that conversation. Never retain a runtime callback after its view unmounts. */
export class FreePlanRecovery {
  readonly phase = atom<FreeLimitPhase>('blocked')
  private readonly hosts = new Set<Host>()
  private timer?: number
  private revision = 0

  constructor(
    private key: string,
    private resetsAt?: number,
    private orgId?: string
  ) {}

  private currentHost() {
    for (const host of this.hosts) {
      if (host.current()) {
        return host
      }
    }
  }

  private offer() {
    clearTimeout(this.timer)
    this.phase.set('offer')
  }

  private async send(host: Host) {
    // Claim synchronously: two panes, a second click, or a late refresh cannot
    // enter the rewind/submit path again while it still plans the retry.
    this.phase.set('inactive')

    try {
      await host.reload()
    } catch {
      // The normal reload path reports refused submissions and restores the
      // failed turn. A rejected adapter may be retried; a resolved one may not.
      if (this.currentHost()) {
        this.offer()
      }
    }
  }

  private refresh = async () => {
    const host = this.currentHost()
    const phase = this.phase.get()

    if (!host || (phase !== 'blocked' && phase !== 'queued')) {
      return
    }

    const revision = ++this.revision
    let plan: ReturnedPlan = 'unknown'

    try {
      plan = planAtReturn(await host.subscription(), this.orgId)
    } catch {
      // A transport failure isn't proof the plan changed. At the deadline ask
      // for confirmation rather than spending on an unverified account.
    }

    const liveHost = this.currentHost()

    if (revision !== this.revision || !liveHost) {
      return
    }

    if (plan === 'paid') {
      this.offer()
    } else if (plan === 'other-account') {
      this.cancel()
    } else if (this.resetsAt !== undefined && this.resetsAt * 1000 <= Date.now()) {
      if (plan === 'free' && this.phase.get() === 'queued') {
        await this.send(liveHost)
      } else {
        this.offer()
      }
    }
  }

  private onDeadline = () => {
    const remaining = scheduledRetryDelayMs(this.resetsAt)

    // A reset is epoch seconds, often with microseconds. Browser delays are
    // whole milliseconds; clocks may also move between arming and firing.
    // Re-evaluate the real deadline instead of consuming an early wake-up.
    if (remaining !== null) {
      this.timer = window.setTimeout(this.onDeadline, Math.ceil(remaining))
    } else {
      void this.refresh()
    }
  }

  private onReturn = () => {
    if (document.visibilityState !== 'hidden') {
      void this.refresh()
    }
  }

  queue = () => {
    if (this.phase.get() === 'blocked' && scheduledRetryDelayMs(this.resetsAt) !== null && this.currentHost()) {
      this.phase.set('queued')
    }
  }

  cancel = () => {
    if (this.phase.get() === 'queued') {
      this.phase.set('blocked')
    }
  }

  retry = () => {
    const host = this.currentHost()

    if (host && this.phase.get() === 'offer') {
      void this.send(host)
    }
  }

  attach(host: Host) {
    this.hosts.add(host)

    if (this.hosts.size === 1) {
      clearTimeout(this.timer)
      const delay = scheduledRetryDelayMs(this.resetsAt)

      if (delay !== null) {
        this.timer = window.setTimeout(this.onDeadline, Math.ceil(delay))
      }

      window.addEventListener('focus', this.onReturn)
      document.addEventListener('visibilitychange', this.onReturn)
      // Also reconcile on remount: the window may already have regained focus.
      void this.refresh()
    }

    return () => {
      this.hosts.delete(host)

      if (this.hosts.size) {
        return
      }

      ++this.revision
      clearTimeout(this.timer)
      window.removeEventListener('focus', this.onReturn)
      document.removeEventListener('visibilitychange', this.onReturn)
      const remaining = scheduledRetryDelayMs(this.resetsAt)

      if (this.phase.get() === 'queued' && remaining !== null && host.current()) {
        // A transient remount can reclaim the queue. With no thread at its
        // deadline, do not submit through a stale adapter: returning will offer.
        this.timer = window.setTimeout(() => turns.delete(this.key), remaining)
      } else {
        turns.delete(this.key)
      }
    }
  }
}

export function attachFreePlanRecovery(key: string, host: Host, resetsAt?: number, orgId?: string) {
  const flow = turns.get(key) ?? new FreePlanRecovery(key, resetsAt, orgId)
  turns.set(key, flow)

  return { flow, detach: flow.attach(host) }
}
