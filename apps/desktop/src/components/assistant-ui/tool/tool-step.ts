import { useAuiState, useThreadRuntime } from '@assistant-ui/react'
import { useLayoutEffect, useRef } from 'react'

import { connectorCalls, mcpTargets } from '@/lib/connector-tools'
import { isCardTool } from '@/lib/tool-render-class'
import { retractToolDisclosure, retractToolDisclosures } from '@/store/tool-view'

export interface StepPart {
  text?: string
  toolName?: string
  args?: unknown
  type: string
}

/**
 * A card (diff, approval, plan, message bubble) ends a run of transcript
 * activity. Mirrors `splitRunItems`/`toolGroupKey`: connector calls and direct
 * MCP calls are cards even though their tool name is not one of the card
 * names.
 */
export function isRunBreakingTool(toolName: string, args: unknown): boolean {
  if (isCardTool(toolName)) {
    return true
  }

  return Boolean(connectorCalls(toolName, args as never).length || mcpTargets(toolName, args as never).length)
}

/**
 * The steps visible so far in one assistant message.
 *
 * A step starts when a reasoning block appears, when a reply text part gets its
 * first visible token, or when a tool call that is not part of the current run
 * arrives (a card, or the first activity call after one). New calls inside the
 * open run intentionally do not advance the signature: a tool row the user
 * opened while sequential commands run must not flicker shut between them.
 */
export function toolStepSignature(parts: readonly StepPart[]): string {
  const steps: string[] = []
  let inRun = false

  parts.forEach((part, index) => {
    if (part.type === 'reasoning') {
      steps.push(`reasoning:${index}`)
      inRun = false

      return
    }

    if (part.type === 'text') {
      if (/\S/.test(part.text ?? '')) {
        steps.push(`reply:${index}`)
      }

      inRun = false

      return
    }

    if (part.type === 'tool-call') {
      if (isRunBreakingTool(part.toolName ?? '', part.args)) {
        steps.push(`card:${index}`)
        inRun = false
      } else {
        if (!inRun) {
          steps.push(`run:${index}`)
        }

        inRun = true
      }

      return
    }

    inRun = false
  })

  return steps.join('|')
}

type ThreadMessageLike = { id: string; role: string }

// A message that has already been reconciled to rest collapsed in this app
// session. Virtualization remounts messages as they scroll; without this, a
// row the user reopened in a finished turn would snap shut again when it came
// back into view. A reload starts a new set, so history still restores closed.
const collapsedMessages = new Set<string>()
const MAX_COLLAPSED_MEMORY = 500

function rememberCollapsed(messageIds: readonly string[]): void {
  for (const id of messageIds) {
    collapsedMessages.add(id)
  }

  while (collapsedMessages.size > MAX_COLLAPSED_MEMORY) {
    const oldest = collapsedMessages.values().next().value

    if (oldest === undefined) {
      break
    }

    collapsedMessages.delete(oldest)
  }
}

/**
 * The assistant messages that belong to the same user turn as `messageId`.
 * Tool drawers retract per turn, so a step in a later assistant message also
 * lets go of a drawer left open in an earlier one.
 */
export function assistantTurnMessageIds(messages: readonly ThreadMessageLike[], messageId: string): string[] {
  let lastUser = -1

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    if (messages[index].role === 'user') {
      lastUser = index

      break
    }
  }

  const ids = messages
    .slice(lastUser + 1)
    .filter(message => message.role === 'assistant')
    .map(message => message.id)

  if (ids.includes(messageId) || ids.length === 0) {
    return ids.length > 0 ? ids : [messageId]
  }

  return [...ids, messageId]
}

/**
 * Retract open tool drawers when the agent moves on.
 *
 * Mounted once per assistant message. It watches the message's step signature
 * and run status:
 *
 *   - a new step during a live turn retracts every open drawer in the turn;
 *   - settling the turn retracts whatever was still open;
 * - a message that mounts out of history retracts its own drawers, so a
 *   reload or a virtualized remount never resurrects an open drawer.
 *
 * Reduced motion and the renderer's paused switch do not disable this — the
 * drawer still collapses, only without the animation.
 */
export function useToolDrawerAutoRetract(messageId: string): void {
  const threadRuntime = useThreadRuntime()
  const running = useAuiState(state => state.message.status?.type === 'running')
  const step = useAuiState(state =>
    state.message.status?.type === 'running' ? toolStepSignature(state.message.parts) : ''
  )
  const previous = useRef<null | { running: boolean; step: string }>(null)

  // Runs before paint: a message mounted from history is already collapsed,
  // and a step change retracts the open drawer in the same frame the next
  // step's part appears, so the drawer never paints beside its successor.
  useLayoutEffect(() => {
    const last = previous.current

    previous.current = { running, step }

    if (!last) {
      if (!running && !collapsedMessages.has(messageId)) {
        retractToolDisclosure(messageId)
        rememberCollapsed([messageId])
      }

      return
    }

    if (!last.running) {
      return
    }

    if (!running || last.step !== step) {
      const state = threadRuntime.getState() as unknown as { messages?: readonly ThreadMessageLike[] }
      const messages = state.messages ?? []
      const ids = messages.some(message => message.id === messageId)
        ? assistantTurnMessageIds(messages, messageId)
        : [messageId]

      retractToolDisclosures(ids)
      rememberCollapsed(ids)
    }
  }, [messageId, running, step, threadRuntime])
}

/**
 * Leaf-only mount for `useToolDrawerAutoRetract`.
 *
 * The hook subscribes to the message's run status and step signature, both of
 * which flip at stream rate. Rendering it as its own null component keeps
 * those subscriptions from re-rendering the assistant message root, whose
 * subtree is the entire message (see status-invalidation-scope.test.tsx).
 */
export function ToolDrawerAutoRetract({ messageId }: { messageId: string }): null {
  useToolDrawerAutoRetract(messageId)

  return null
}
