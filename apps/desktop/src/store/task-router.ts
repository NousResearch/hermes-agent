import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'

import type {
  DesktopRouteTaskInput,
  DesktopSubmitTaskResult,
  DesktopTaskProgress,
  DesktopTaskRouteDecision,
  DesktopTaskRouteEvent
} from '@/global'

/**
 * OPEN-VERSE v2.0.6 / v2.1.0 — renderer view of the Task Router.
 *
 * Main is authoritative for every route: this store only mirrors what main
 * broadcasts, so a stale window can never disagree with the process that will
 * actually run the task. Nothing here computes a decision.
 *
 * Everything is keyed by the conversation it belongs to. A Task view shows the
 * card for ITS chat only — another tab going to tier 3 must never paint over
 * the one in front.
 */

/** conversationId -> taskId -> last progress main reported. Merge, never
 *  clobber: a late event for an old task must not wipe a newer one. */
export const $taskProgressByConversation = atom<Record<string, Record<string, DesktopTaskProgress>>>({})

/** conversationId -> the tier-3 decision for that chat, so the Task view can
 *  render the verbatim message and its two actions without re-deriving
 *  anything. Null (or absent) means there is no card to show. */
export const $taskDecisionByConversation = atom<Record<string, DesktopTaskRouteDecision>>({})

let listenerInstalled = false

function applyEvent(event: DesktopTaskRouteEvent | null | undefined): void {
  if (!event || event.kind === 'output') {
    // Output is appended by the streaming surface; the router store only
    // tracks state so it stays cheap to subscribe to.
    return
  }
  const { progress } = event
  const conversationId = progress.conversationId
  if (!conversationId) return
  const all = $taskProgressByConversation.get()
  $taskProgressByConversation.set({
    ...all,
    [conversationId]: { ...(all[conversationId] ?? {}), [progress.taskId]: progress }
  })
}

export function installTaskRouterListener(): void {
  if (listenerInstalled || typeof window === 'undefined') return
  const api = window.hermesDesktop?.taskRouter
  if (!api) return
  listenerInstalled = true
  api.onEvent(applyEvent)
}

function rememberDecision(conversationId: string, decision: DesktopTaskRouteDecision | null): void {
  const all = $taskDecisionByConversation.get()
  if (!decision) {
    if (!(conversationId in all)) return
    const next = { ...all }
    delete next[conversationId]
    $taskDecisionByConversation.set(next)
    return
  }
  $taskDecisionByConversation.set({ ...all, [conversationId]: decision })
}

/** Route, then dispatch only on tier 2. Tier 1 returns without touching the
 *  network; tier 3 returns the structured status and sends nothing. */
export async function submitTask(input: DesktopRouteTaskInput): Promise<DesktopSubmitTaskResult | null> {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.taskRouter
  if (!api) return null
  try {
    const result = await api.submit(input)
    rememberDecision(
      input.conversationId,
      result.decision.tier === 'unavailable' ? result.decision : null
    )
    applyEvent({
      kind: 'progress',
      progress: localProgressFor(input, result.decision)
    })
    return result
  } catch {
    // Main owns the truth; an IPC failure leaves the last known state alone.
    return null
  }
}

/** Tier 1 has no progress event of its own — record that it is running here
 *  so the view is not left waiting for a broadcast that will never come. */
function localProgressFor(
  input: DesktopRouteTaskInput,
  decision: DesktopTaskRouteDecision
): DesktopTaskProgress {
  return {
    taskId: input.taskId,
    conversationId: input.conversationId,
    tier: decision.tier,
    state: decision.tier === 'local' ? 'running' : 'dispatching',
    targetDeviceId: null,
    detail: null,
    updatedAt: Date.now()
  }
}

/** Tier 3, the `Queue Task` action. The card retires the moment it lands. */
export async function queueTask(input: DesktopRouteTaskInput): Promise<DesktopTaskProgress | null> {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.taskRouter
  if (!api) return null
  try {
    const progress = await api.queue(input)
    applyEvent({ kind: 'progress', progress })
    rememberDecision(input.conversationId, null)
    return progress
  } catch {
    return null
  }
}

/** Tier 3, the `Cancel` action — and the way out of any stuck state. */
export async function cancelTask(input: DesktopRouteTaskInput): Promise<DesktopTaskProgress | null> {
  const api = typeof window === 'undefined' ? undefined : window.hermesDesktop?.taskRouter
  if (!api) return null
  try {
    const progress = await api.cancel(input.taskId)
    applyEvent({ kind: 'progress', progress })
    rememberDecision(input.conversationId, null)
    return progress
  } catch {
    return null
  }
}

/** The card for ONE conversation: its tier-3 decision plus every task's
 *  progress in it. Returns nulls when there is nothing to show, so the status
 *  stack drops the section entirely. */
export function useTaskRoute(conversationId: null | string): {
  decision: DesktopTaskRouteDecision | null
  progress: DesktopTaskProgress[]
} {
  const decisions = useStore($taskDecisionByConversation)
  const progressByTask = useStore($taskProgressByConversation)
  if (!conversationId) return { decision: null, progress: [] }
  return {
    decision: decisions[conversationId] ?? null,
    progress: Object.values(progressByTask[conversationId] ?? {})
  }
}
