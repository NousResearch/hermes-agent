import type { BillingBlock } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { openExternalLink } from '@/lib/external-link'
import { persistStringArray, storedStringArray } from '@/lib/storage'

import { dismissNotification } from './notifications'

/** Whose account a wall is about: `backend` is the (connection, profile) scope key of the frame that raised it. */
export interface BillingBlockSource {
  backend: string
  connectionId: null | string
  /** The failed turn, the same on every delivery of it; null when its frame carried no identity. */
  failureId: null | string
  profile: string
}

/**
 * One chat's inference billing wall. Set from the gateway `message.complete` event when a turn fails with
 * `FailoverReason.billing` (see `agent/billing_links.py`), one per chat: two chats can be on two accounts, agents or
 * machines, and one's wall says nothing about the other's. It ends when the user dismisses it, a new turn starts in
 * the chat, or the Nous account recovers (`endNousBillingBlocks`).
 */
export interface ActiveBillingBlock extends BillingBlockSource {
  block: BillingBlock
  sessionId: string
}

export const $billingBlocks = atom<Record<string, ActiveBillingBlock>>({})

export function sessionBillingBlock(sessionId: null | string) {
  return computed($billingBlocks, blocks => (sessionId ? blocks[sessionId] : undefined))
}

// Failed turns whose wall already ended, kept across reloads: a second delivery of the same failure must not bring the
// banner back. Read fresh on each use, so a dismissal in one window holds in the others too.
const ENDED_KEY = 'hermes.desktop.billing.endedFailures'
const ENDED_MAX = 100

/**
 * Navigation intent counter. A toast fired outside React (or any surface
 * without router context) bumps this to ask the shell — which owns
 * `useNavigate` — to open Settings → Billing in-app. See `contrib/wiring.tsx`.
 */
export const $billingSettingsRequest = atom(0)

/** Raise the wall. False when this failure's wall is already up or already ended (a second delivery of its frame). */
export function setBillingBlock(sessionId: string, block: BillingBlock, source?: Partial<BillingBlockSource>): boolean {
  const failureId = source?.failureId ?? null
  const blocks = $billingBlocks.get()

  if (failureId && (blocks[sessionId]?.failureId === failureId || storedStringArray(ENDED_KEY).includes(failureId))) {
    return false
  }

  $billingBlocks.set({
    ...blocks,
    [sessionId]: { backend: '', connectionId: null, profile: 'default', ...source, block, failureId, sessionId }
  })

  return true
}

/** One toast per provider and backend stands for that account's walls in every chat off screen. */
export function billingToastId({ backend, block }: Pick<ActiveBillingBlock, 'backend' | 'block'>): string {
  return `billing-block:${block.provider}:${backend}`
}

function endBillingBlocks(ended: ActiveBillingBlock[]): void {
  if (!ended.length) {
    return
  }

  const left = Object.values($billingBlocks.get()).filter(wall => !ended.includes(wall))
  const failures = ended.flatMap(wall => wall.failureId ?? [])

  if (failures.length) {
    persistStringArray(ENDED_KEY, [...storedStringArray(ENDED_KEY), ...failures].slice(-ENDED_MAX))
  }

  $billingBlocks.set(Object.fromEntries(left.map(wall => [wall.sessionId, wall])))

  for (const toast of new Set(ended.map(billingToastId))) {
    if (!left.some(wall => billingToastId(wall) === toast)) {
      dismissNotification(toast)
    }
  }
}

/** End one chat's wall. `startingTurn` is the turn whose start ended it: a re-sent start of the failed turn does not. */
export function clearBillingBlock(sessionId: string, startingTurn?: null | string): void {
  const wall = $billingBlocks.get()[sessionId]

  if (wall && !(startingTurn && wall.failureId === startingTurn)) {
    endBillingBlocks([wall])
  }
}

/** `backend`'s Nous account can pay again: its Nous walls are over in every chat, no other account's are. */
export function endNousBillingBlocks(backend: string): void {
  endBillingBlocks(Object.values($billingBlocks.get()).filter(wall => wall.block.is_nous && wall.backend === backend))
}

export function requestBillingSettings(): void {
  $billingSettingsRequest.set($billingSettingsRequest.get() + 1)
}

/**
 * The single recovery action for a billing wall, shared by the toast and the
 * in-chat banner so both behave identically: Nous routes to the in-app
 * Settings → Billing surface; a third-party provider deep-links to its own
 * billing page (falling back to the in-app surface only if we have no URL).
 */
export function runBillingRecovery(block: BillingBlock): void {
  if (block.is_nous) {
    requestBillingSettings()

    return
  }

  if (block.billing_url) {
    openExternalLink(block.billing_url)

    return
  }

  requestBillingSettings()
}

export function billingCtaLabel(block: BillingBlock, copy: { addCredits: string; openBilling: string }): string {
  return block.is_nous ? copy.openBilling : copy.addCredits
}
