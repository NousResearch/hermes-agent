import type { ToolLabel } from '@hermes/shared'

import { TOOL_LABELS_ARG } from '@/lib/connector-tools'
import { losesNumbers } from '@/lib/json-precision'
import { firstStringField, normalize } from '@/lib/text'
import { isTodoToolName, parseTodos } from '@/lib/todos'
import { effectiveToolCall } from '@/lib/tool-media-renderers'
import { isCardToolName } from '@/lib/tool-render-class'
import type { ToolResultMetadata } from '@/lib/tool-result-metadata'
import { untrustedToolPayload } from '@/lib/untrusted-tool-result'
import type { SessionMessage, StoredToolCallLabels } from '@/types/hermes'

import { storedRowId } from './stored-ids'
import { textFromUnknown } from './text-coerce'
import type { ChatMessage, ChatMessagePart, GatewayEventPayload } from './types'

function toolId(payload: GatewayEventPayload | undefined): string {
  return payload?.tool_id || payload?.tool_call_id || payload?.id || ''
}

export const QUESTION_CARD_TOOLS = new Set(['clarify'])

const REQUEST_BACKED_TOOLS = new Set([...QUESTION_CARD_TOOLS, 'setup_mcp'])

let liveToolCounter = 0

function nextLiveToolId(name: string): string {
  liveToolCounter += 1

  return `live-tool:${name}:${liveToolCounter}`
}

function normalizeToolMatchValue(value: string): string {
  return normalize(value)
}

function collectToolMatchValues(query: string, context: string, preview: string): string[] {
  return [...new Set([query, context, preview].map(normalizeToolMatchValue).filter(Boolean))]
}

/** The gateway names what a bridged `tool_call` actually runs; the row renders those words.
 *  Under a key no tool can take as an argument, so a tool's own `labels` never collides. */
function labelArgs(labels: ToolLabel[] | undefined): { [TOOL_LABELS_ARG]: ToolLabel[] } | undefined {
  return labels?.length ? { [TOOL_LABELS_ARG]: labels } : undefined
}

function recordFromUnknown(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' ? (value as Record<string, unknown>) : null
}

function parseMaybeJsonObject(value: unknown): Record<string, unknown> {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    return value as Record<string, unknown>
  }

  if (typeof value !== 'string' || !value.trim()) {
    return {}
  }

  try {
    const parsed = JSON.parse(value)

    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {}
  } catch {
    return {}
  }
}

function firstNonEmptyObject(...values: unknown[]): Record<string, unknown> {
  for (const value of values) {
    const parsed = parseMaybeJsonObject(value)

    if (Object.keys(parsed).length > 0) {
      return parsed
    }
  }

  return {}
}

function liveToolArgs(payload: GatewayEventPayload | undefined): Record<string, unknown> {
  const direct = firstNonEmptyObject(payload?.args, payload?.arguments)
  const input = firstNonEmptyObject(payload?.input)
  const fn = recordFromUnknown(input.function)

  const nested = firstNonEmptyObject(
    input.args,
    input.arguments,
    input.parameters,
    input.input,
    fn?.arguments,
    fn?.args,
    fn?.parameters
  )

  return {
    ...input,
    ...nested,
    ...direct
  }
}

function toolPayloadMatchValues(payload: GatewayEventPayload | undefined): string[] {
  const payloadArgs = liveToolArgs(payload)

  // A synthetic row hydrated from `clarify.request` (a fresh request id) must
  // correlate with the `tool.start` row (the model's tool_call_id) so the two
  // ids don't produce a duplicate clarify card — same correlation
  // ClarifyToolPending uses for request↔args.
  // A connection request carries the model's tool_call_id itself, so it needs no arg match.
  const query =
    firstStringField(payloadArgs, ['search_term', 'query', 'question', 'command', 'code', 'path']) ||
    batchClarifyMatchValue(payloadArgs.questions)

  const context = typeof payload?.context === 'string' ? payload.context.trim() : ''
  const preview = typeof payload?.preview === 'string' ? payload.preview.trim() : ''

  return collectToolMatchValues(query, context, preview)
}

/**
 * A batch payload has no top-level `question`, only `questions[]`, so without
 * this the request row and the tool.start row never match and the card mounts
 * twice. The joined per-question texts identify the batch.
 */
function batchClarifyMatchValue(questions: unknown): string {
  if (!Array.isArray(questions)) {
    return ''
  }

  const texts = questions
    .map(entry => {
      if (!entry || typeof entry !== 'object') {
        return ''
      }

      const question = (entry as Record<string, unknown>).question

      return typeof question === 'string' ? question.trim() : ''
    })
    .filter(Boolean)

  return texts.length > 0 ? texts.join('\u0000') : ''
}

function toolPartMatchValues(part: ChatMessagePart): string[] {
  if (part.type !== 'tool-call' || !part.args || typeof part.args !== 'object') {
    return []
  }

  const args = part.args as Record<string, unknown>

  const query =
    firstStringField(args, ['search_term', 'query', 'question', 'server', 'command', 'code', 'path']) ||
    batchClarifyMatchValue(args.questions)

  const context = typeof args.context === 'string' ? args.context.trim() : ''
  const preview = typeof args.preview === 'string' ? args.preview.trim() : ''

  return collectToolMatchValues(query, context, preview)
}

function hasToolMatchOverlap(left: string[], right: string[]): boolean {
  if (!left.length || !right.length) {
    return false
  }

  const rightSet = new Set(right)

  return left.some(value => rightSet.has(value))
}

function findToolPartIndex(
  parts: ChatMessagePart[],
  name: string,
  stableId: string,
  payload: GatewayEventPayload | undefined,
  phase: 'running' | 'complete'
): number {
  const matchValues = toolPayloadMatchValues(payload)
  const overlaps = (index: number) => hasToolMatchOverlap(matchValues, toolPartMatchValues(parts[index]))

  if (stableId) {
    const stableIndex = parts.findIndex(
      part => part.type === 'tool-call' && part.toolCallId === stableId && !Object.hasOwn(part, 'result')
    )

    if (stableIndex >= 0) {
      return stableIndex
    }

    const repeatedIndex =
      phase === 'complete'
        ? parts.findLastIndex(
            part =>
              part.type === 'tool-call' &&
              part.toolCallId === stableId &&
              (payload?.result === undefined || sameResult(payload.result, part.result))
          )
        : -1

    if (repeatedIndex >= 0) {
      return repeatedIndex
    }

    // Some live streams start without an id, then complete with one. Fall
    // through to pending same-name/context matching so the completion updates
    // the synthetic live row instead of appending a duplicate completed row.
    if (phase === 'running' && !matchValues.length) {
      return -1
    }
  }

  const pendingIndices: number[] = []

  for (let index = 0; index < parts.length; index += 1) {
    const part = parts[index]

    if (
      part.type === 'tool-call' &&
      part.toolName === name &&
      part.result === undefined &&
      part.completedAt === undefined
    ) {
      // Interactive request IDs differ from provider call IDs and correlate by identifying arguments.
      const requestBacked = REQUEST_BACKED_TOOLS.has(name)

      if (
        !requestBacked &&
        stableId &&
        phase === 'running' &&
        part.toolCallId &&
        !part.toolCallId.startsWith('live-tool:')
      ) {
        continue
      }

      pendingIndices.push(index)
    }
  }

  if (pendingIndices.length === 0) {
    return -1
  }

  if (matchValues.length) {
    const contextualIndex = pendingIndices.find(overlaps)

    if (contextualIndex !== undefined) {
      return contextualIndex
    }
  }

  if (pendingIndices.length === 1) {
    const [singlePendingIndex] = pendingIndices

    if (phase === 'running' && matchValues.length && !overlaps(singlePendingIndex)) {
      return stableId ? singlePendingIndex : -1
    }

    return singlePendingIndex
  }

  // Completion events without stable IDs frequently arrive after multiple
  // same-name starts (parallel tool calls). Resolve them oldest-first so we
  // don't collapse an entire burst into a single row.
  if (phase === 'complete') {
    return pendingIndices[0]
  }

  if (stableId) {
    return pendingIndices[0]
  }

  // For progress/running events with no stable id, update the most-recent
  // pending same-name tool instead of creating a phantom extra row.
  return pendingIndices.at(-1) ?? -1
}

// Carry todo state across sparse progress payloads: if this todo event lacks
// a `todos` field, fall back to whatever we previously stored on the part.
function carryTodos(payload: GatewayEventPayload | undefined, ...prev: unknown[]): { todos: unknown } | undefined {
  if (payload && Object.hasOwn(payload, 'todos')) {
    const next = parseTodos(payload.todos)

    return next === null ? undefined : { todos: next }
  }

  if (!isTodoToolName(payload?.name)) {
    return undefined
  }

  for (const p of prev) {
    const carried = parseTodos(recordFromUnknown(p)?.todos)

    if (carried !== null) {
      return { todos: carried }
    }
  }

  return undefined
}

function toolArgs(payload: GatewayEventPayload | undefined, prevArgs?: unknown): Record<string, unknown> {
  const prev = parseMaybeJsonObject(prevArgs)
  const eventArgs = liveToolArgs(payload)

  return {
    ...prev,
    ...eventArgs,
    ...(payload?.context ? { context: payload.context } : {}),
    ...(payload?.preview ? { preview: payload.preview } : {}),
    ...labelArgs(payload?.labels),
    ...carryTodos(payload, prevArgs)
  }
}

function toolResultMetadata(
  payload: GatewayEventPayload | undefined,
  previous: ToolResultMetadata | undefined,
  prevResult?: unknown,
  prevArgs?: unknown
): ToolResultMetadata {
  return {
    ...previous,
    ...(payload?.inline_diff !== undefined ? { inline_diff: payload.inline_diff } : {}),
    ...(payload?.summary !== undefined ? { summary: payload.summary } : {}),
    ...(payload?.message !== undefined ? { message: payload.message } : {}),
    ...(payload?.preview !== undefined ? { preview: payload.preview } : {}),
    ...(payload?.duration_s !== undefined ? { duration_s: payload.duration_s } : {}),
    ...carryTodos(payload, prevResult, prevArgs),
    ...(payload?.error !== undefined ? { error: payload.error } : {})
  }
}

function completeOpenStreamParts(parts: ChatMessagePart[], completedAt: number): ChatMessagePart[] {
  const next = parts.slice()

  for (let index = 0; index < next.length; index += 1) {
    const part = next[index]

    if ((part.type === 'text' || part.type === 'reasoning') && part.completedAt === undefined) {
      next[index] = { ...part, completedAt } as ChatMessagePart
    }
  }

  return next
}

function eventToolUid(payload: GatewayEventPayload | undefined) {
  return payload?.tool_call_uid ? { toolCallUid: payload.tool_call_uid } : {}
}

function eventToolPartIndex(parts: ChatMessagePart[], name: string, id: string, payload: GatewayEventPayload | undefined, phase: 'running' | 'complete'): number {
  const uid = payload?.tool_call_uid
  return uid
    ? parts.findIndex(part => part.type === 'tool-call' && part.toolCallUid === uid)
    : findToolPartIndex(parts, name, id, payload, phase)
}

export function upsertToolPart(
  parts: ChatMessagePart[],
  payload: GatewayEventPayload | undefined,
  phase: 'running' | 'complete',
  occurredAt = Date.now() / 1000
): ChatMessagePart[] {
  const stableId = toolId(payload)
  const name = payload?.name || 'tool'
  // A completion can be the first tool event observed after reconnect, so it
  // also constitutes a text/reasoning -> tool boundary when no start arrived.
  const next = completeOpenStreamParts(parts, occurredAt)

  const index = eventToolPartIndex(next, name, stableId, payload, phase)

  const prev = index >= 0 ? next[index] : null
  const prevArgs = prev && 'args' in prev ? prev.args : undefined
  const prevResult = prev && 'result' in prev ? prev.result : undefined
  const args = toolArgs(payload, prevArgs)

  const id =
    stableId ||
    (prev && 'toolCallId' in prev && typeof prev.toolCallId === 'string' ? prev.toolCallId : '') ||
    nextLiveToolId(name)

  const base = {
    type: 'tool-call' as const,
    toolCallId: id,
    ...eventToolUid(payload),
    toolName: name,
    args: args as never,
    argsText: JSON.stringify(args),
    timestamp: prev?.timestamp ?? occurredAt,
    ...(phase === 'complete' && {
      completedAt: occurredAt,
      result: payload?.result !== undefined ? payload.result : prevResult,
      toolResultMetadata: toolResultMetadata(payload, prev?.toolResultMetadata, prevResult, prevArgs),
      isError:
        payload?.error !== undefined ? Boolean(payload.error) : Boolean(prev && 'isError' in prev && prev.isError)
    })
  } satisfies ChatMessagePart

  if (index === -1) {
    next.push(base)
  } else if (
    phase === 'running' &&
    prev?.type === 'tool-call' &&
    prev.completedAt !== undefined &&
    prev.result === undefined
  ) {
    // A settle-time seal (interim boundary, mid-turn user message, lost
    // completion) closed this call without a result. A running event for the
    // same id says the tool is still executing, so the row goes live again
    // instead of reading "Result unavailable" over a ticking sibling.
    const { completedAt: _completedAt, ...unsealed } = next[index] as Extract<ChatMessagePart, { type: 'tool-call' }>
    next[index] = { ...unsealed, ...base }
  } else {
    next[index] = { ...next[index], ...base }
  }

  return next
}

export interface PendingClarifyProjection {
  messages: ChatMessage[]
  streamId: string
}

export interface SettledClarifyProjection {
  messages: ChatMessage[]
  streamId: string | null
}

/** A tool call that neither returned nor was sealed: it is still running. */
export const hasUnresolvedToolCall = (message: ChatMessage) =>
  message.parts.some(part => part.type === 'tool-call' && part.result === undefined && part.completedAt === undefined)

/**
 * Find the message that owns a tool call, by its stable call id, anywhere in
 * the transcript — not just in the currently-streaming bubble.
 *
 * Interim commentary and turn settles seal the streaming bubble and drop the
 * stream id while a long-running tool is still executing. When the completion
 * finally arrives it must reconcile with the part that already exists (and,
 * sealed with `completedAt` but no `result`, renders as "Result unavailable"),
 * instead of seeding a fresh bubble with a duplicate row (#113035).
 *
 * Only an UNRESOLVED part (never completed: no `result` key, sealed or not)
 * can own an event. Tool call ids are not unique across turns — llama.cpp
 * emits one constant id for every call and Hermes' own deterministic ids
 * repeat — so a part that already carries its completion is a finished call
 * from an earlier turn, not the owner of the new one. Routing to it would
 * draw the new call over the old row and leave the live turn empty.
 *
 * The `phase` splits the sealed-without-result case (a part `sealOpenToolParts`
 * closed with `completedAt` but no `result` because the `tool.complete` was
 * lost to a degraded websocket):
 *
 * • a `complete`-phase event is the call's own result arriving after settle
 *   (#113035), so a sealed-no-result part is always its reconciled owner no
 *   matter whether the owning turn has settled;
 * • a `running`-phase event on a sealed-no-result part is a NEW call reusing
 *   the id. Only re-arm it when the owning message is itself still in flight
 *   (`pending` or `interim`) — the interim-boundary / mid-turn-user-message
 *   paths that re-arm a sealed part seal the bubble IN PLACE and mark that
 *   same message `interim`, so the evidence lives on the candidate row, not on
 *   a session-wide `interimBoundaryPending` bit that can belong to a different
 *   bubble. A sealed-no-result part on a settled prior turn (`pending` and
 *   `interim` both false) is history, so the new call seeds its own bubble
 *   instead of clobbering the prior turn's row. So is an `interim` row at or
 *   above `turnAnchorId` (the newest row when this turn's `message.start`
 *   arrived): the seal belonged to an earlier turn, and `interim` outlives it.
 *
 * Newest-first among unresolved parts: interim boundaries append bubbles, so
 * the owner of an in-flight call is the most recent message that carries the
 * id without a result.
 */
export function toolCallOwnerMessageId(
  messages: ChatMessage[],
  payload: GatewayEventPayload | undefined,
  phase: 'running' | 'complete',
  turnAnchorId?: null | string
): string | null {
  const stableId = toolId(payload)

  if (!stableId) {
    return null
  }

  const anchorIndex = turnAnchorId ? messages.findIndex(message => message.id === turnAnchorId) : -1

  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const message = messages[messageIndex]

    for (const part of message.parts) {
      if (part.type !== 'tool-call' || part.toolCallId !== stableId || Object.hasOwn(part, 'result')) {
        continue
      }

      // A sealed-without-result part is a reconciled owner for a late
      // COMPLETION (#113035: the call's own result arriving after settle) no
      // matter whether the turn has settled. A RUNNING event on a sealed
      // part is a NEW call reusing the id; only re-arm it when the owner is
      // still in flight — the interim-boundary / mid-turn-user-message paths
      // that re-arm a sealed part mark the owning message itself `interim`,
      // so this is per-row evidence. A sealed part on a settled prior turn
      // (`pending`/`interim` both false) is history, not the new call's owner;
      // a session-wide boundary bit is deliberately not consulted, since it
      // can be raised by a different bubble than the candidate row.
      const inFlight = message.pending || (message.interim && messageIndex > anchorIndex)

      if (phase === 'running' && part.completedAt !== undefined && !inFlight) {
        continue
      }

      return message.id
    }
  }

  return null
}

const sameJson = (left: unknown, right: unknown) => JSON.stringify(left) === JSON.stringify(right)

/** A completion's result against a row's: one of them may still be the tool's own text (kept for a
 *  number parsing would change) while an older backend sent the other already parsed. */
const sameResult = (left: unknown, right: unknown) =>
  sameJson(left, right) || (typeof left !== typeof right && sameJson(plainResult(left), plainResult(right)))

function plainResult(value: unknown): unknown {
  try {
    return typeof value === 'string' ? JSON.parse(value) : value
  } catch {
    return value
  }
}

// Keys `toolArgs` folds into a row's args from the event itself, not the call:
// `todos` is the snapshot a todo tool's completion carries beside its args.
const EVENT_ARG_KEYS = new Set(['context', 'preview', 'todos', TOOL_LABELS_ARG])

/** True when an event carries exactly the arguments the row was called with. */
function sameCallArgs(partArgs: unknown, payload: GatewayEventPayload | undefined): boolean {
  const args = liveToolArgs(payload)
  const argKeys = Object.keys(args)
  const stored = parseMaybeJsonObject(partArgs)
  const storedKeys = Object.keys(stored).filter(key => Object.hasOwn(args, key) || !EVENT_ARG_KEYS.has(key))

  return storedKeys.length === argKeys.length && argKeys.every(key => sameJson(args[key], stored[key]))
}

/**
 * The message a tool event should update.
 *
 * While a turn is live, a running event only re-arms a sealed row whose own
 * message is still in flight (`toolCallOwnerMessageId`). With no turn live, a
 * running event is usually a late copy of a call already on screen, so it
 * takes the late-completion rule, but only when it carries exactly that
 * row's arguments. A start whose `message.start` was missed also arrives
 * with no turn live, and must not take over an older turn's row.
 */
export function toolEventOwnerMessageId(
  messages: ChatMessage[],
  payload: GatewayEventPayload | undefined,
  phase: 'running' | 'complete',
  turnLive: boolean,
  turnAnchorId?: null | string
): string | null {
  if (payload?.tool_call_uid) {
    return messages.findLast(message => message.parts.some(part =>
      part.type === 'tool-call' && part.toolCallUid === payload.tool_call_uid
    ))?.id ?? null
  }
  if (turnLive || phase === 'complete') {
    return toolCallOwnerMessageId(messages, payload, phase, turnAnchorId)
  }

  const settledId = toolCallOwnerMessageId(messages, payload, 'complete')
  const stableId = toolId(payload)

  const settledPart = messages
    .find(message => message.id === settledId)
    ?.parts.find(part => part.type === 'tool-call' && part.toolCallId === stableId && !Object.hasOwn(part, 'result'))

  return settledPart?.type === 'tool-call' && sameCallArgs(settledPart.args, payload)
    ? settledId
    : toolCallOwnerMessageId(messages, payload, phase, turnAnchorId)
}

// Background cards render as system messages but start a turn just like a user prompt.
export const isTurnPrompt = (message: ChatMessage) => message.role === 'user' || Boolean(message.asyncResultKind)

const isQueuedPromptRow = (message: ChatMessage) => message.role === 'user' && message.id.startsWith('user-queued-')

/**
 * True while a projected queued prompt still waits for a later turn.
 *
 * Resume projects the queued prompt below the running turn's rows, and it
 * stays on screen after its own turn starts, until history replaces it. The
 * next `message.start` after it is drawn is that prompt's turn starting, so
 * `markQueuedPromptStarted` records it on the row. Until then the row belongs
 * to a later turn, whatever the running turn has drawn above or below it.
 */
export function queuedPromptAwaitsNextTurn(messages: ChatMessage[]): boolean {
  const queued = messages.findLast(isQueuedPromptRow)

  return Boolean(queued && !queued.queuedTurnStarted)
}

/** Record that the queued prompt's turn has started (on `message.start`). */
export function markQueuedPromptStarted(messages: ChatMessage[]): ChatMessage[] {
  const queuedIndex = messages.findLastIndex(isQueuedPromptRow)

  if (queuedIndex < 0 || messages[queuedIndex].queuedTurnStarted) {
    return messages
  }

  return messages.map((message, index) => (index === queuedIndex ? { ...message, queuedTurnStarted: true } : message))
}

/**
 * True when a tool event is another copy of a call this turn already finished.
 *
 * Only an unresolved part can own an event (`toolCallOwnerMessageId`), so a
 * second `tool.start` or `tool.complete` for a call that has already returned
 * routes to the live bubble and gets drawn again as a new row. A background
 * `delegate_task` returns in about a second, so any re-delivery of its
 * frames showed the whole fan-out twice.
 *
 * Ids alone can't prove it's the same call: older backends pass through a
 * provider's constant id (llama.cpp names every call alike). A copy also
 * matches the finished part's content: a start carries exactly the same
 * arguments (the same keys, ignoring the ones the event itself adds), a
 * completion the same result. The search stops at the newest user message;
 * a projected queued prompt is passed over only while it still waits for a
 * later turn (`queuedPromptAwaitsNextTurn`). A later turn that reuses an id
 * with the same arguments gets its own row.
 *
 * Content can't tell one case apart: an older constant-id backend running the
 * same command twice in one turn. Its second call is hidden while it runs,
 * and entirely when the output repeats. Current backends rename a reused id
 * before `tool.start` goes out, so that only reaches an older backend.
 */
export function isRedeliveredToolEvent(
  messages: ChatMessage[],
  payload: GatewayEventPayload | undefined,
  phase: 'running' | 'complete',
  { queuedIsNextTurn = false, turnAnchorId }: { queuedIsNextTurn?: boolean; turnAnchorId?: null | string } = {}
): boolean {
  const stableId = toolId(payload)

  if (!stableId) {
    return false
  }

  // A call still waiting on this event wins only when it is newer than the
  // finished match: an older turn's sealed row must not take the copy.
  const ownerId = toolCallOwnerMessageId(messages, payload, phase, turnAnchorId)

  const repeats = (part: Extract<ChatMessagePart, { type: 'tool-call' }>) =>
    phase === 'complete'
      ? payload?.result !== undefined && sameResult(payload.result, part.result)
      : sameCallArgs(part.args, payload)

  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const message = messages[messageIndex]

    if (message.id === ownerId || (isTurnPrompt(message) && !(queuedIsNextTurn && isQueuedPromptRow(message)))) {
      return false
    }

    for (const part of message.parts) {
      if (
        part.type === 'tool-call' &&
        (payload?.tool_call_uid ? part.toolCallUid === payload.tool_call_uid : part.toolCallId === stableId) &&
        (!payload?.name || part.toolName === payload.name) &&
        Object.hasOwn(part, 'result') &&
        repeats(part)
      ) {
        return true
      }
    }
  }

  return false
}

interface PendingClarifyLocation {
  messageIndex: number
  partIndex: number
}

function findPendingClarifyLocation(
  messages: ChatMessage[],
  payload: GatewayEventPayload,
  toolNames: ReadonlySet<string>
): PendingClarifyLocation | null {
  const stableId = toolId(payload)
  const matchValues = toolPayloadMatchValues(payload)
  let solePending: PendingClarifyLocation | null = null
  let pendingCount = 0

  for (let messageIndex = messages.length - 1; messageIndex >= 0; messageIndex -= 1) {
    const message = messages[messageIndex]

    for (let partIndex = message.parts.length - 1; partIndex >= 0; partIndex -= 1) {
      const part = message.parts[partIndex]

      if (part.type !== 'tool-call' || !toolNames.has(part.toolName) || part.result !== undefined) {
        continue
      }

      const exactId = Boolean(stableId && part.toolCallId === stableId)
      const contextual = hasToolMatchOverlap(matchValues, toolPartMatchValues(part))

      if (exactId || contextual) {
        return { messageIndex, partIndex }
      }

      // A sealed call (settle-time `completedAt`, no result) is a clarify the
      // turn stopped on without an answer. It is history, not the session's
      // open question, so it may only be re-armed by a genuine correlation
      // above, never adopted as the fallback for an uncorrelated request.
      if (part.completedAt !== undefined) {
        continue
      }

      pendingCount += 1
      solePending = { messageIndex, partIndex }
    }
  }

  // Older/sparse projections can lose the identifying args. One session can
  // only block on one clarify at a time, so a sole open clarify is still the
  // authoritative row even without a usable correlation value.
  return pendingCount === 1 ? solePending : null
}

function skippedClarifyResult(part: Extract<ChatMessagePart, { type: 'tool-call' }>): Record<string, unknown> {
  const args = recordFromUnknown(part.args) ?? {}
  const questions = Array.isArray(args.questions) ? args.questions : []

  return {
    outcome: 'cancelled',
    responses: questions.map(entry => ({
      question: firstStringField(recordFromUnknown(entry) ?? {}, ['question']),
      status: 'unanswered',
      user_response: null
    }))
  }
}

/** Mark one pending clarify as timed out/settled without ending a later phase
 * of the same assistant turn. `keepMessageRunning` keeps the containing message
 * open for subsequent deltas while the clarify part itself becomes settled. */
export function settlePendingClarifyToolCall(
  messages: ChatMessage[],
  payload: GatewayEventPayload,
  keepMessageRunning: boolean,
  occurredAt = Date.now() / 1000
): SettledClarifyProjection {
  const location = findPendingClarifyLocation(
    messages,
    payload,
    payload.name ? new Set([payload.name]) : QUESTION_CARD_TOOLS
  )

  if (!location) {
    return { messages, streamId: null }
  }

  const message = messages[location.messageIndex]
  const part = message.parts[location.partIndex]

  if (part.type !== 'tool-call') {
    return { messages, streamId: null }
  }

  const parts = [...message.parts]
  parts[location.partIndex] = {
    ...part,
    completedAt: occurredAt,
    result: skippedClarifyResult(part)
  }

  const next = [...messages]
  next[location.messageIndex] = { ...message, parts, pending: keepMessageRunning }

  return { messages: next, streamId: message.id }
}

/** Remove ephemeral clarify liveness before writing the durable transcript-tail
 * cache. A synthetic request-id part is dropped; a provider-authored call stays
 * visible but loses its local `pending` bit until an authoritative resume
 * snapshot re-arms it. */
export function stripPendingClarifyProjectionForCache(messages: ChatMessage[], requestId?: string): ChatMessage[] {
  let changed = false
  const next: ChatMessage[] = []

  for (const message of messages) {
    const hasOpenClarify = message.parts.some(
      part => part.type === 'tool-call' && QUESTION_CARD_TOOLS.has(part.toolName) && part.result === undefined
    )

    if (!hasOpenClarify) {
      next.push(message)

      continue
    }

    const parts = message.parts.filter(
      part =>
        !(
          requestId &&
          part.type === 'tool-call' &&
          QUESTION_CARD_TOOLS.has(part.toolName) &&
          part.result === undefined &&
          part.toolCallId === requestId
        )
    )

    changed = true

    if (parts.length > 0) {
      next.push({ ...message, parts, pending: false })
    }
  }

  return changed ? next : messages
}

/**
 * Re-arm a clarify request against a transcript that may already have been
 * hydrated from REST/session.resume.
 *
 * Provider transcript shapes differ: Codex commonly persists a tool-only
 * assistant row, while DeepSeek can persist visible assistant text and the
 * clarify call on the same row. The clarify request id is distinct from the
 * provider's tool-call id and can arrive when `state.streamId` is null, so the
 * generic live-stream mutator would append a second assistant row at the tail.
 * Match the existing open clarify by its question(s), keep that row's provider
 * tool id/position, and mark it running. If the backend projection omitted the
 * tool call, attach it to trailing assistant commentary or seed one tail row as
 * a last resort.
 */
export function restorePendingClarifyToolCall(
  messages: ChatMessage[],
  payload: GatewayEventPayload,
  occurredAt = Date.now() / 1000
): PendingClarifyProjection {
  const { at, ...projection } = rearmBlockingToolCall(messages, { name: 'clarify', ...payload }, occurredAt)
  const requestId = toolId(payload)

  return at && requestId ? { ...projection, messages: bindClarifyRow(projection.messages, at, requestId) } : projection
}

/**
 * Tie the live clarify request to the one row the re-arm picked: that row carries the request id, every
 * other open clarify row `''`, so `ClarifyToolLive` renders the request on that row only. Question text
 * cannot decide this: an earlier call left without its completion, or a duplicated copy of this one, can
 * ask the same question. A row already tied to another request keeps that id.
 */
function bindClarifyRow(messages: ChatMessage[], at: PendingClarifyLocation, requestId: string): ChatMessage[] {
  return messages.map((message, messageIndex) => {
    let changed = false

    const parts = message.parts.map((part, partIndex) => {
      if (part.type !== 'tool-call' || !QUESTION_CARD_TOOLS.has(part.toolName) || part.result !== undefined) {
        return part
      }

      const owner = messageIndex === at.messageIndex && partIndex === at.partIndex

      const clarifyRequestId = owner
        ? requestId
        : part.clarifyRequestId === undefined || part.clarifyRequestId === requestId
          ? ''
          : part.clarifyRequestId

      if (part.clarifyRequestId === clarifyRequestId) {
        return part
      }

      changed = true

      return { ...part, clarifyRequestId }
    })

    return changed ? { ...message, parts } : message
  })
}

/** Restore a blocking tool row (clarify, connection card) from a resume snapshot: mark the
 *  existing pending part's message live, or append a row when the transcript has none. */
export function restorePendingBlockingToolCall(
  messages: ChatMessage[],
  clarifyPayload: GatewayEventPayload & { name: string },
  occurredAt = Date.now() / 1000
): PendingClarifyProjection {
  const { at: _at, ...projection } = rearmBlockingToolCall(messages, clarifyPayload, occurredAt)

  return projection
}

/** `restorePendingBlockingToolCall`, plus where the re-armed or appended part sits. */
function rearmBlockingToolCall(
  messages: ChatMessage[],
  clarifyPayload: GatewayEventPayload & { name: string },
  occurredAt: number
): PendingClarifyProjection & { at: null | PendingClarifyLocation } {
  const location = findPendingClarifyLocation(messages, clarifyPayload, new Set([clarifyPayload.name]))

  if (location) {
    const message = messages[location.messageIndex]
    const part = message.parts[location.partIndex]

    if (part.type !== 'tool-call') {
      return { at: null, messages, streamId: message.id }
    }

    // A correlated row that settle sealed (stop, lost completion) is live
    // again: drop the seal so the card renders as pending, not as history.
    // A sparse hydrated projection may already be marked pending while still
    // lacking the authoritative clarify.request args, so re-arm in place and
    // merge the live payload into that provider-authored part, preserving its
    // tool-call id and transcript position.
    const { completedAt: _completedAt, ...unsealed } = part
    const args = toolArgs(clarifyPayload, part.args)
    const parts = [...message.parts]
    parts[location.partIndex] = {
      ...unsealed,
      args: args as never,
      argsText: JSON.stringify(args)
    } as ChatMessagePart

    const next = [...messages]
    next[location.messageIndex] = { ...message, parts, pending: true }

    return { at: location, messages: next, streamId: message.id }
  }

  const parts = upsertToolPart([], clarifyPayload, 'running', occurredAt)
  const tailIndex = messages.findLastIndex(message => !message.hidden)
  const tail = messages[tailIndex]

  if (tail?.role === 'assistant') {
    const next = [...messages]
    const tailParts = [...completeOpenStreamParts(tail.parts, occurredAt), ...parts]
    next[tailIndex] = { ...tail, parts: tailParts, pending: true }

    return { at: { messageIndex: tailIndex, partIndex: tailParts.length - 1 }, messages: next, streamId: tail.id }
  }

  const streamId = nextLiveToolId(`${clarifyPayload.name}-message`)

  return {
    at: { messageIndex: messages.length, partIndex: 0 },
    messages: [
      ...messages,
      {
        id: streamId,
        role: 'assistant',
        parts,
        pending: true,
        timestamp: occurredAt
      }
    ],
    streamId
  }
}

/**
 * Turn-settle reconciliation: close every tool-call part that never received
 * its completion event. A `tool.complete` lost to a degraded websocket
 * (reconnect, profile swap, hidden window) leaves the part without a `result`,
 * which renders as a permanently spinning tool row even though the turn itself
 * completed. A settled session cannot have tools still running, so an open
 * part at settle time is a lost event, not live work. Pending messages are
 * left alone, and no-op calls return the input array unchanged.
 */
export function sealOpenToolParts(messages: ChatMessage[]): ChatMessage[] {
  let changed = false

  const next = messages.map(message => {
    if (message.role !== 'assistant' || message.pending) {
      return message
    }

    let partChanged = false

    const parts = message.parts.map(part => {
      if (part.type !== 'tool-call' || part.completedAt !== undefined || Object.hasOwn(part, 'result')) {
        return part
      }

      partChanged = true

      return { ...part, completedAt: part.timestamp ?? 0 }
    })

    if (!partChanged) {
      return message
    }

    changed = true

    return { ...message, parts }
  })

  return changed ? next : messages
}

const unresolvedToolCallIds = (message: ChatMessage): string[] =>
  message.parts.flatMap(part =>
    part.type === 'tool-call' && part.result === undefined && part.completedAt === undefined && part.toolCallId
      ? [part.toolCallId]
      : []
  )

/**
 * Running-turn counterpart of `sealOpenToolParts`. Stored rows carry no
 * liveness, so a transcript rebuilt from them mid-turn puts the call still
 * executing (its row is stored, its result is not) on a settled row, and a
 * settled row draws an unanswered call as "Result unavailable" for as long as
 * the tool runs. The rebuilt row of a call the local turn was waiting on
 * (`previous`, the transcript before the rebuild) takes that row's liveness
 * back. Newest row first, and that row settles an id whether or not its call
 * was answered: call ids repeat across turns, and an older row reusing one is
 * history.
 */
export function keepWaitingToolCallsRunning(messages: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  const waiting = new Map<string, ChatMessage>()

  for (const message of previous) {
    if (message.pending) {
      unresolvedToolCallIds(message).forEach(id => waiting.set(id, message))
    }
  }

  let next = messages

  for (let index = messages.length - 1; index >= 0 && waiting.size > 0; index -= 1) {
    const message = messages[index]

    if (message.role !== 'assistant') {
      continue
    }

    const local = unresolvedToolCallIds(message)
      .map(id => waiting.get(id))
      .find(Boolean)

    for (const part of message.parts) {
      if (part.type === 'tool-call' && part.toolCallId) {
        waiting.delete(part.toolCallId)
      }
    }

    if (local && !message.pending) {
      next = next === messages ? [...messages] : next
      // A bubble a steer sealed is `interim` too: that is what un-pends it at the turn's completion.
      next[index] = { ...message, pending: true, ...(local.interim ? { interim: true } : {}) }
    }
  }

  return next
}

/**
 * The same rebuild with no local turn to consult (a reload, a second window,
 * a chat opened while it runs elsewhere): on a session its owner reports
 * running, a transcript that ENDS on an unanswered call is waiting on it. A
 * dangling call from an earlier, crashed turn has rows after it and stays
 * history.
 */
const isEmptyPendingAssistantShell = (message: ChatMessage | undefined): boolean =>
  Boolean(message && message.role === 'assistant' && message.pending && message.parts.length === 0 && !message.error)

export function rearmRunningToolTail(messages: ChatMessage[]): ChatMessage[] {
  let index = messages.findLastIndex(message => !message.hidden)

  // Live resume projections append an empty `assistant-stream-*` shell after
  // the stored tool-call row while the command is still executing.
  while (index > 0 && isEmptyPendingAssistantShell(messages[index])) {
    index = messages.slice(0, index).findLastIndex(message => !message.hidden)
  }

  const tail = messages[index]

  if (tail?.role !== 'assistant' || tail.pending || !hasUnresolvedToolCall(tail)) {
    return messages
  }

  const next = [...messages]
  next[index] = { ...tail, pending: true }

  return next
}

// ── Stored-tool conversion (hydration path) ────────────────────────────────

export function parseStoredToolResult(content: unknown): unknown {
  if (content === null) {
    return null
  }

  if (content && typeof content === 'object') {
    return content
  }

  const storedText = textFromUnknown(content)
  const textContent = untrustedToolPayload(storedText) ?? storedText

  if (!textContent.trim()) {
    return ''
  }

  try {
    // Kept as the tool's own text when parsing would change a number; a live result arrives the same way.
    return losesNumbers(textContent) ? textContent : JSON.parse(textContent)
  } catch {
    return textContent
  }
}

export function toolPartFromStoredCall(
  call: unknown,
  fallbackIndex: number,
  timestamp?: number,
  labels?: StoredToolCallLabels,
  uidForCall?: (id: string) => string | undefined
): ChatMessagePart {
  const row = recordFromUnknown(call) ?? {}
  const fn = recordFromUnknown(row.function)
  const id = String(row.id || row.tool_call_id || `stored-tool-${fallbackIndex}`)

  const stored = {
    args: firstNonEmptyObject(fn?.arguments, row.arguments, row.args, row.input),
    toolName: String(
      row.name || row.tool_name || fn?.name || (recordFromUnknown(row.input)?.name as string | undefined) || 'tool'
    )
  }

  // A card tool reached through the deferred-tool bridge is stored as `tool_call` but streams live under its
  // own name; hydrate it under that name so its card, and the resume re-arm of an open card, still find it.
  const bridged = effectiveToolCall(stored)
  const { args: callArgs, toolName } = isCardToolName(bridged.toolName ?? '') ? (bridged as typeof stored) : stored
  const args = { ...callArgs, ...labelArgs(labels?.[id]) }
  const toolCallUid = uidForCall?.(id)

  return {
    type: 'tool-call',
    toolCallId: id,
    ...(toolCallUid && { toolCallUid }),
    toolName,
    args: args as never,
    argsText: Object.keys(args).length ? JSON.stringify(args) : '',
    ...(timestamp !== undefined ? { timestamp } : {})
  }
}

export function toolPartsFromStoredCalls(message: SessionMessage): ChatMessagePart[] {
  if (!Array.isArray(message.tool_calls)) {
    return []
  }
  const uidForCall = storedToolCallUids(message.tool_call_uids)
  return message.tool_calls.map((call, index) =>
    toolPartFromStoredCall(call, index, message.timestamp, message.tool_call_labels, uidForCall))
}

function storedToolCallUids(value: unknown): (id: string) => string | undefined {
  const uids = parseMaybeJsonObject(value)
  const offsets = new Map<string, number>()

  return id => {
    const stored = Object.hasOwn(uids, id) ? uids[id] : undefined
    const index = offsets.get(id) ?? 0
    offsets.set(id, index + 1)
    const uid = Array.isArray(stored) ? stored[index] : index === 0 ? stored : undefined
    return typeof uid === 'string' && uid ? uid : undefined
  }
}

function storedToolResultMetadata(toolMessage: SessionMessage): ToolResultMetadata | undefined {
  const display = parseMaybeJsonObject(toolMessage.display_metadata)
  const metadata = parseMaybeJsonObject(display.tool_result_metadata)

  return typeof metadata.inline_diff === 'string' ? { inline_diff: metadata.inline_diff } : undefined
}

function storedResultFields(toolMessage: SessionMessage): {
  storedResultRowId?: number
  resultRowId?: number
  resultTruncated?: boolean
  resultBytes?: number
  resultChars?: number
} {
  const rowId = storedRowId(toolMessage)

  if (typeof rowId !== 'number' || !Number.isInteger(rowId) || rowId <= 0) {
    return {}
  }

  if (toolMessage.content_truncated !== true) {
    return { storedResultRowId: rowId }
  }

  return {
    storedResultRowId: rowId,
    resultRowId: rowId,
    resultTruncated: true,
    ...(typeof toolMessage.content_bytes === 'number' ? { resultBytes: toolMessage.content_bytes } : {}),
    ...(typeof toolMessage.content_chars === 'number' ? { resultChars: toolMessage.content_chars } : {})
  }
}

export function applyStoredToolResult(messages: ChatMessage[], toolMessage: SessionMessage): boolean {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i]

    if (message.role !== 'assistant') {
      continue
    }

    const parts = applyStoredToolResultToParts(message.parts, toolMessage)

    if (!parts) {
      continue
    }

    messages[i] = { ...message, parts, serverRowSpan: (message.serverRowSpan ?? 1) + 1 }

    return true
  }

  return false
}

export function applyStoredToolResultToParts(
  parts: ChatMessagePart[],
  toolMessage: SessionMessage
): ChatMessagePart[] | null {
  const toolCallId = toolMessage.tool_call_id || undefined
  const toolCallUid = toolMessage.tool_call_uid
  const toolName = toolMessage.tool_name || toolMessage.name || 'tool'

  const content =
    toolMessage.content !== undefined
      ? toolMessage.content
      : (toolMessage.text ?? toolMessage.context ?? toolMessage.name)

  // Tool-call ids are not unique across turns (llama.cpp/Hermes reuse them),
  // so only an unresolved part may own a stored result. Property presence,
  // not truthiness: `false`/`null`/`''`/`0` are completed results too.
  const partIndex = parts.findIndex(
    part =>
      part.type === 'tool-call' &&
      !Object.hasOwn(part, 'result') &&
      (toolCallUid ? part.toolCallUid === toolCallUid :
        toolCallId ? part.toolCallId === toolCallId : part.toolName === toolName)
  )

  if (partIndex < 0) {
    return null
  }

  const next = [...parts]
  const existing = next[partIndex]
  next[partIndex] = {
    ...existing,
    completedAt: toolMessage.timestamp,
    storedResultToolName: toolName,
    result: parseStoredToolResult(content),
    toolResultMetadata: storedToolResultMetadata(toolMessage),
    ...storedResultFields(toolMessage),
    isError: false
  } as ChatMessagePart

  return next
}

export function storedToolMessagePart(toolMessage: SessionMessage, fallbackIndex: number): ChatMessagePart {
  const name = toolMessage.tool_name || toolMessage.name || 'tool'
  const context = textFromUnknown(toolMessage.context || toolMessage.text || toolMessage.content || '')
  // Prefer the full arguments when the gateway projection carries them:
  // `context` is an 80-char display preview, and the expanded tool row
  // rebuilds the real command from args. Keep `context` alongside as the
  // title-side placeholder.
  const storedArgs = parseMaybeJsonObject(toolMessage.args)

  const args = { ...storedArgs, ...(context ? { context } : {}), ...labelArgs(toolMessage.labels) }

  return {
    type: 'tool-call',
    toolCallId: toolMessage.tool_call_id || `stored-tool-message-${fallbackIndex}`,
    toolName: name,
    unpairedStoredToolResult: true,
    ...(fallbackIndex === 0 ? { startsResultPage: true } : {}),
    args: args as never,
    argsText: Object.keys(args).length ? JSON.stringify(args) : '',
    timestamp: toolMessage.timestamp,
    completedAt: toolMessage.timestamp,
    result: toolMessage.content !== undefined ? parseStoredToolResult(toolMessage.content) : context ? { context } : {},
    toolResultMetadata: storedToolResultMetadata(toolMessage),
    ...storedResultFields(toolMessage),
    isError: false
  }
}

/**
 * Merge an activation page's stream row (`earlier`) with the live store's copy
 * of that turn (`later`) so each tool call appears once. A call keeps its place
 * in `earlier`, so text and reasoning that followed it there still follow it,
 * and the live copy's fields win unless only the page's copy carries a result.
 * Two parts are one call when tool name and id match and either their args
 * match or neither has finished: ids repeat across calls (llama.cpp sends one
 * constant id), and a finished call must not replace a running call, or an
 * answered clarify an open one, that shares its id. A re-delivered
 * `open_requests` marks the cached row changed, and a raw concat rendered the
 * same call twice.
 */
export function concatPartsByToolCall(earlier: ChatMessagePart[], later: ChatMessagePart[]): ChatMessagePart[] {
  const hasResult = (part: ChatMessagePart) => part.type === 'tool-call' && part.result !== undefined

  const argsOf = (part: ChatMessagePart) =>
    part.type === 'tool-call' ? (part.argsText ?? JSON.stringify(part.args ?? {})) : ''

  const sameCall = (a: ChatMessagePart, b: ChatMessagePart) =>
    a.type === 'tool-call' &&
    b.type === 'tool-call' &&
    Boolean(a.toolCallId) &&
    a.toolCallId === b.toolCallId &&
    a.toolName === b.toolName &&
    (argsOf(a) === argsOf(b) || (!hasResult(a) && !hasResult(b)))

  const placed = new Set<ChatMessagePart>()

  const merged = earlier.map(part => {
    const live = later.find(candidate => !placed.has(candidate) && sameCall(part, candidate))

    if (!live) {
      return part
    }

    placed.add(live)

    return hasResult(part) && !hasResult(live) ? part : live
  })

  return [...merged, ...later.filter(part => !placed.has(part))]
}

export function withUniqueToolCallIds(messages: ChatMessage[]): ChatMessage[] {
  return messages.map(message => {
    const seen = new Set<string>()
    let changed = false

    const parts = message.parts.map((part, index) => {
      if (part.type !== 'tool-call') {
        return part
      }

      const id = part.toolCallId || `${message.id}-tool-${index}`

      if (!seen.has(id)) {
        seen.add(id)

        if (part.toolCallId) {
          return part
        }

        changed = true

        return { ...part, toolCallId: id } as ChatMessagePart
      }

      changed = true
      const uniqueId = `${id}-${message.id}-${index}`
      seen.add(uniqueId)

      return { ...part, originalToolCallId: part.originalToolCallId ?? id, toolCallId: uniqueId } as ChatMessagePart
    })

    return changed ? { ...message, parts } : message
  })
}

/**
 * Ensure no two `tool-call` parts of a SINGLE message share a `toolCallId`.
 *
 * assistant-ui's `useResources` derives one resource key per content part
 * (`toolCallId-<id>`) and throws `Duplicate key <key> in useResources` on a
 * collision, which the desktop error boundary turns into a renderer crash loop
 * that blanks the window (#87857). Two paths can produce a message whose parts
 * carry the same id: the streaming reducer appends the same tool-call part
 * twice under a specific optimistic-update ordering, and coalescing tool-only
 * assistant turns can fold two parts with the same id into one message. Neither
 * passes through {@link withUniqueToolCallIds} — that runs only on the static
 * `toChatMessages` output, not the live runtime boundary — so the dedup is
 * applied again at the point ChatMessages are converted for the runtime.
 *
 * The scope is deliberately per-message (a fresh seen-set each call): the
 * assistant-ui key space is per-message, so a `toolCallId` shared across
 * different messages is not a collision and must not be renamed. Only the
 * later duplicate within one message is renamed, mirroring the list-level
 * helper. Returns the same reference when nothing changes, so the runtime
 * repository's identity cache is preserved for the common no-duplicate case.
 */
export function withUniqueToolCallIdsWithinMessage(message: ChatMessage): ChatMessage {
  let seen: null | Set<string> = null
  let changed = false

  const parts = message.parts.map((part, index) => {
    if (part.type !== 'tool-call' || !part.toolCallId) {
      return part
    }

    if (seen === null) {
      seen = new Set<string>()
    }

    if (!seen.has(part.toolCallId)) {
      seen.add(part.toolCallId)

      return part
    }

    changed = true
    const uniqueId = `${part.toolCallId}-dup-${index}`
    seen.add(uniqueId)

    return { ...part, toolCallId: uniqueId } as ChatMessagePart
  })

  return changed ? { ...message, parts } : message
}
