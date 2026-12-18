/**
 * PREVIEW TAB LEASES — which Browser tab an agent is working in, and which
 * tabs the user has taken back.
 *
 * An agent's preview tools resolve "the page the user is looking at" (hover,
 * then focused zone, then the rail's selection). That is the right answer for
 * the FIRST look of a turn — the user points at a page — and the wrong one for
 * every action after it: moving the pointer to read another tab mid-turn used
 * to redirect the agent's next click into that tab, and closing the agent's
 * tab sent its next keystrokes to a sibling. So the first resolution of a turn
 * LEASES the tab to the runtime asking, and every later read or action of that
 * turn stays on it (or refuses, when it is gone or taken back). The lease ends
 * with the turn, so the next turn's first look follows the user again.
 *
 * "Take control" is the user's side of the same record: a held tab refuses
 * the agent (its in-flight action is aborted at the next step), is skipped by
 * every fresh resolution and by agent opens, and on hand-back the agent must
 * re-inventory before acting if the page moved to another site meanwhile.
 *
 * Memory-only, renderer-local: a lease is one turn's binding in this window.
 */

import { atom } from 'nanostores'

import type { PreviewOwner } from './preview-ownership'

/** runtime id → the tab its current turn works in. */
export const $previewAgentLeases = atom<ReadonlyMap<string, string>>(new Map())

/** tab id → the page origin when the user took control of it. */
export const $heldPreviewTabs = atom<ReadonlyMap<string, string>>(new Map())

// tab id → origin at takeover, armed by hand-back and cleared by the agent's
// next look at the page (a read or an `elements` inventory).
const handedBack = new Map<string, string>()

// tab id → aborters of the agent actions running on it right now.
const inFlight = new Map<string, Set<AbortController>>()

// runtime id → how many turns of it have ended. A lease write captured under
// an older count belongs to a finished turn and is dropped.
const endedTurns = new Map<string, number>()

export const TAKEN_OVER_REASON = 'The user took control of this tab.'

/** The lease key of one delegated worker of `runtimeId`. Workers of one chat
 *  run in parallel, so each holds its own tab; a worker's lease outlives the
 *  chat's turn and ends when the worker finishes. */
export function laneLeaseKey(runtimeId: string, lane: string): string {
  return `${runtimeId}\u241flane:${lane}`
}

/** The lease key of an agent request: its runtime id, or its worker lane. A
 *  bare id or nothing is a request from the chat on screen, which holds no
 *  lease. */
export function previewLeaseKey(owner: PreviewOwner | undefined): null | string {
  if (!owner || typeof owner !== 'object' || !owner.runtimeId) {
    return null
  }

  return owner.lane ? laneLeaseKey(owner.runtimeId, owner.lane) : owner.runtimeId
}

/** True when `tabId` is the working tab of an agent other than `key` (another
 *  worker, or the chat's agent): no fresh resolution or open may take it. */
export function isPreviewTabLeasedToOther(tabId: string, key: null | string): boolean {
  for (const [holder, leased] of $previewAgentLeases.get()) {
    if (leased === tabId && holder !== key) {
      return true
    }
  }

  return false
}

export function agentLeasedTabId(key: null | string): string | undefined {
  return key ? $previewAgentLeases.get().get(key) : undefined
}

/** The turn `key` is in now; pass it back to `bindAgentLease` from work that
 *  awaited something, so a result landing after the turn ended binds nothing. */
export function agentLeaseTurn(key: string): number {
  return endedTurns.get(key) ?? 0
}

export function bindAgentLease(key: string, tabId: string, turn = agentLeaseTurn(key)): void {
  if (turn !== agentLeaseTurn(key) || $previewAgentLeases.get().get(key) === tabId) {
    return
  }

  $previewAgentLeases.set(new Map($previewAgentLeases.get()).set(key, tabId))
}

/** The turn of `key` ended: its next look follows the user again. */
export function releaseAgentLease(key: string): void {
  endedTurns.set(key, agentLeaseTurn(key) + 1)

  if (!$previewAgentLeases.get().has(key)) {
    return
  }

  const next = new Map($previewAgentLeases.get())

  next.delete(key)
  $previewAgentLeases.set(next)
}

export function isPreviewTabHeld(tabId: string): boolean {
  return $heldPreviewTabs.get().has(tabId)
}

/** The user takes `tabId` back: the agent's running action on it stops and
 *  its later ones refuse until hand-back. */
export function takeControlOfPreviewTab(tabId: string, origin: string): void {
  $heldPreviewTabs.set(new Map($heldPreviewTabs.get()).set(tabId, origin))
  handedBack.delete(tabId)

  for (const controller of inFlight.get(tabId) ?? []) {
    controller.abort(TAKEN_OVER_REASON)
  }
}

/** The user returns `tabId` to the agent. */
export function handBackPreviewTab(tabId: string): void {
  const origin = $heldPreviewTabs.get().get(tabId)

  if (origin === undefined) {
    return
  }

  const next = new Map($heldPreviewTabs.get())

  next.delete(tabId)
  handedBack.set(tabId, origin)
  $heldPreviewTabs.set(next)
}

/** Forget every user-side record of tabs that closed. A lease naming one stays,
 *  so that agent's next action refuses instead of moving to a sibling tab. */
export function forgetClosedPreviewTabs(tabIds: Iterable<string>): void {
  const held = new Map($heldPreviewTabs.get())
  let changed = false

  for (const tabId of tabIds) {
    changed = held.delete(tabId) || changed
    handedBack.delete(tabId)
  }

  if (changed) {
    $heldPreviewTabs.set(held)
  }
}

/** The site a page is on, for the hand-back check. */
export function pageOrigin(url: string): string {
  try {
    return new URL(url).origin
  } catch {
    return url
  }
}

/** After a hand-back, the agent's first step on `tabId`: null = proceed. A
 *  look at the page (`looks`) may proceed and clears the check only once it
 *  succeeds (`acknowledgeLook`); any other action refuses while the page sits
 *  on a different site than when the user took it. */
export function handBackCheck(tabId: string, currentOrigin: string, looks: boolean): null | string {
  const origin = handedBack.get(tabId)

  if (origin === undefined) {
    return null
  }

  if (origin === currentOrigin) {
    handedBack.delete(tabId)

    return null
  }

  if (looks) {
    return null
  }

  return (
    `The user handed this tab back on a different site (${currentOrigin}; it was on ${origin}). ` +
    "Call action='elements' to check the page before acting on it."
  )
}

/** The agent saw the page on `tabId` (a read or inventory that succeeded):
 *  the hand-back check is satisfied. A failed look leaves it armed. */
export function acknowledgeLook(tabId: string): void {
  handedBack.delete(tabId)
}

/** Register an agent action running on `tabId`, so taking control stops it.
 *  Returns the action's signal and the release to call when it settles. */
export function trackAgentAction(tabId: string, signal?: AbortSignal): { done: () => void; signal: AbortSignal } {
  const controller = new AbortController()
  const set = inFlight.get(tabId) ?? new Set<AbortController>()

  set.add(controller)
  inFlight.set(tabId, set)

  return {
    done: () => {
      set.delete(controller)

      if (set.size === 0 && inFlight.get(tabId) === set) {
        inFlight.delete(tabId)
      }
    },
    signal: signal ? AbortSignal.any([signal, controller.signal]) : controller.signal
  }
}
