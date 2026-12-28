import { QUESTION_CARD_TOOLS } from '@/lib/chat-messages'
import { isSilentTool } from '@/lib/tool-render-class'

/**
 * Seconds of silence before an unnamed wait earns a row of its own.
 *
 * Long enough that the pause between one tool call finishing and the next
 * arriving stays silent — a row that appeared for 300ms between every call
 * would strobe down a long run — short enough that a real gap is timed almost
 * as soon as it starts.
 */
export const TURN_QUIET_S = 2

export interface ActivityPart {
  completedAt?: number
  result?: unknown
  text?: unknown
  toolName?: string
  type: string
}

// A sealed call carries a completion marker and no result.
const settled = (part: ActivityPart): boolean => part.result !== undefined || part.completedAt !== undefined

// A question card is the user's move, not the agent's. Open, the user is
// answering it; answered, it narrates nothing, and its result landing is the
// user's answer coming back rather than the agent producing something. The
// indicator times that hand-back itself.
const isQuestionCard = (part: ActivityPart): boolean =>
  part.type === 'tool-call' && QUESTION_CARD_TOOLS.has(part.toolName ?? '')

/**
 * What the tail message has produced so far, as a value that changes exactly
 * when the turn makes visible progress.
 *
 * Part count and text length cover streamed prose and each new call. Settled
 * calls are counted separately because a result lands by MUTATING the part
 * that was already there: neither the count nor the text changes, so a
 * signature without it reads a finished tool call as more of the same silence
 * and dates the gap after it from whenever the call started.
 */
export function activitySignature(content: readonly ActivityPart[], reasoningShown = true): string {
  let parts = 0
  let textLength = 0
  let settledTools = 0

  for (const part of content) {
    // Reasoning the transcript does not draw (the guided chat, or the user
    // turned it off) is the model thinking in silence, not progress on screen.
    if (!reasoningShown && part.type === 'reasoning') {
      continue
    }

    parts += 1

    if (typeof part.text === 'string') {
      textLength += part.text.length
    }

    if (part.type === 'tool-call' && settled(part) && !isQuestionCard(part)) {
      settledTools += 1
    }
  }

  return `${parts}:${textLength}:${settledTools}`
}

/**
 * Whether a tool call is already narrating this wait.
 *
 * A call in flight renders its own row, with its own timer, so a second
 * spinner under it would count the same seconds twice. Silent tools don't:
 * `todo` is hoisted to its own panel and a reaction's UI is the emoji landing
 * on the bubble, so neither leaves anything on screen to time — a wait on one
 * of those is as unnarrated as a wait on nothing at all.
 */
export function toolNarratesWait(content: readonly ActivityPart[]): boolean {
  return content.some(
    part => part.type === 'tool-call' && !settled(part) && !isSilentTool(part.toolName ?? '') && !isQuestionCard(part)
  )
}

export interface ActivityMessage {
  content: readonly ActivityPart[]
  metadata?: { custom?: Record<string, unknown> }
  role: string
  status?: { type: string }
}

const NO_PARTS: readonly ActivityPart[] = []

/**
 * The reply the row at the tail speaks for, or undefined when the tail stands for a reply still to come.
 *
 * A notice landing mid-turn (a self-improvement review, a steer) goes under the reply, and the runtime then
 * appends an empty reply under the notice. The work is still the one above it, unless that reply had already
 * finished: the notice then came between turns.
 */
export function tailReply<M extends ActivityMessage>(messages: readonly M[]): M | undefined {
  const tail = messages.at(-1)

  if (!tail || tail.content.length > 0 || messages.at(-2)?.role !== 'system') {
    return tail?.content.length ? tail : undefined
  }

  const above = messages.findLast((message, index) => index < messages.length - 1 && message.role !== 'system')
  const open = above?.status?.type === 'running' || above?.metadata?.custom?.interim === true

  return above?.role === 'assistant' && open ? above : undefined
}

export const tailContent = (messages: readonly ActivityMessage[]): readonly ActivityPart[] =>
  tailReply(messages)?.content ?? NO_PARTS

/**
 * The tools of the last reply with anything in it, for the empty reply drawn under a message sent mid-turn:
 * whether one still runs above, else when the last one ended (epoch ms, 0 for none).
 */
export function toolsAbove(messages: readonly ActivityMessage[]): 'running' | number {
  const reply = messages.findLast(message => message.role === 'assistant' && message.content.length > 0)

  if (!reply) {
    return 0
  }

  if (reply.status?.type === 'running' && toolNarratesWait(reply.content)) {
    return 'running'
  }

  return Math.max(0, ...reply.content.map(part => (part.type === 'tool-call' ? (part.completedAt ?? 0) * 1000 : 0)))
}

/** Seconds before initial TTFT clarifies that we are waiting for the first token. */
export const TTFT_FIRST_TOKEN_S = 10
/** Seconds before hidden thinking or post-tool pause shifts to a sustained-wait message. */
export const SUSTAINED_WAIT_S = 25
/** Seconds before any unnamed wait acknowledges that the model is taking longer than usual. */
export const LONG_WAIT_S = 45

export type WaitPhaseKind = 'after-tool' | 'gap' | 'hidden-thinking' | 'ttft'

export interface WaitStatusCopy {
  continuingWithModel: (model: string) => string
  responseContinuing: string
  reviewingToolOutput: string
  stillThinking: string
  thinking: string
  waitingFirstToken: (model: string) => string
  waitingForModel: (model: string) => string
  waitingForResponse: string
  waitingSlowModel: (model: string) => string
  waitingSlowResponse: string
}

/** Whether the most recent visible part of the tail message is a settled tool call. */
export function lastPartIsSettledTool(content: readonly ActivityPart[]): boolean {
  for (let i = content.length - 1; i >= 0; i -= 1) {
    const part = content[i]

    if (part.type === 'reasoning') {
      continue
    }

    if (part.type === 'tool-call') {
      if (isSilentTool(part.toolName ?? '') || isQuestionCard(part)) {
        continue
      }

      return settled(part)
    }

    return false
  }

  return false
}

/** Truthful status copy for an unnamed turn wait — derived strictly from elapsed time,
 *  session model, and what the transcript has produced so far. */
export function resolveWaitStatus(opts: {
  copy: WaitStatusCopy
  elapsed: number
  kind: WaitPhaseKind
  modelName: string
}): { label: string; prolonged: boolean } {
  const { copy, elapsed, kind, modelName } = opts
  const prolonged = elapsed >= LONG_WAIT_S

  if (kind === 'hidden-thinking') {
    return {
      label: elapsed >= SUSTAINED_WAIT_S ? copy.stillThinking : copy.thinking,
      prolonged
    }
  }

  if (prolonged) {
    return {
      label: modelName ? copy.waitingSlowModel(modelName) : copy.waitingSlowResponse,
      prolonged: true
    }
  }

  if (kind === 'ttft') {
    if (elapsed >= TTFT_FIRST_TOKEN_S && modelName) {
      return { label: copy.waitingFirstToken(modelName), prolonged: false }
    }

    return {
      label: modelName ? copy.waitingForModel(modelName) : copy.waitingForResponse,
      prolonged: false
    }
  }

  if (kind === 'after-tool' && elapsed < SUSTAINED_WAIT_S) {
    return { label: copy.reviewingToolOutput, prolonged: false }
  }

  return {
    label: modelName ? copy.continuingWithModel(modelName) : copy.responseContinuing,
    prolonged: false
  }
}
