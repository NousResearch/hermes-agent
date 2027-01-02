import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import { type ChatMessage, type ChatMessagePart, heldSubmissionIds, isTurnPrompt, normalizeWs } from '@/lib/chat-messages'
import { sameToolCall } from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

type ToolCall = Extract<ChatMessagePart, { type: 'tool-call' }>

/** A streamed bubble the store has not given a row to yet. */
const isLiveBubble = (message: ChatMessage): boolean =>
  message.role === 'assistant' && message.rowId === undefined && isLiveTailReplyId(message.id)

const sameProviderCall = (stored: ChatMessagePart, live: ToolCall): boolean =>
  stored.type === 'tool-call' &&
  !stored.unpairedStoredToolResult &&
  Boolean(live.toolCallId) &&
  (stored.originalToolCallId ?? stored.toolCallId) === (live.originalToolCallId ?? live.toolCallId) &&
  (!stored.toolName || !live.toolName || stored.toolName === live.toolName)

const hasWholeLines = (haystack: string, needle: string) => `\n${haystack}\n`.includes(`\n${needle}\n`)

/**
 * A fold carries sealed text verbatim as a text part, or inside Thinking when
 * the provider stored public commentary in `reasoning` (Codex Responses, #119716).
 */
export const foldCarriesText = (fold: ChatMessage, text: string) =>
  fold.parts.some(part =>
    part.type === 'text'
      ? textWithoutReferenceLines(part.text).trim() === text
      : part.type === 'reasoning' && hasWholeLines(part.text, text)
  )

/** The parts between the call at `after` and the next one: one response's prose and thoughts. */
function responseAfter(stored: ChatMessagePart[], after: number): ChatMessagePart[] {
  const next = stored.findIndex((part, index) => index > after && part.type === 'tool-call')

  return stored.slice(after + 1, next < 0 ? undefined : next)
}

/** `shown` is the prose the screen already drew for this response: one stored line covers one shown line. */
function holdsProse(response: ChatMessagePart[], shown: ChatMessagePart[], part: ChatMessagePart): boolean {
  if (part.type !== 'text' && part.type !== 'reasoning') {
    return false
  }

  const text = normalizeWs(part.text)

  // The store can be a few words ahead of the screen. The reverse is text only the screen has.
  const holding = (parts: ChatMessagePart[]) =>
    parts.filter(other => other.type === part.type && normalizeWs(other.text).startsWith(text)).length

  return holding(response) > holding(shown)
}

const startsTurn = (message: ChatMessage): boolean => isTurnPrompt(message) || Boolean(message.afterHiddenPrompt)

const samePrompt = (local: ChatMessage, stored: ChatMessage): boolean => {
  if (local.role !== stored.role || !isTurnPrompt(stored)) {
    return false
  }

  return (
    (local.rowId !== undefined && local.rowId === stored.rowId) ||
    (Boolean(local.messageUid) && local.messageUid === stored.messageUid) ||
    heldSubmissionIds(stored).some(id => heldSubmissionIds(local).includes(id) || local.id === `user-${id}`)
  )
}

const differentSourceSessions = (left: ToolCall, right: ToolCall): boolean =>
  Boolean(left.sourceSessionId && right.sourceSessionId && left.sourceSessionId !== right.sourceSessionId)

function sameCallSource(local: ToolCall, stored: ToolCall): boolean {
  if (differentSourceSessions(local, stored)) {
    return false
  }
  if (local.toolCallUid) {
    return local.toolCallUid === stored.toolCallUid
  }
  if (local.sourceRowId !== undefined && stored.sourceRowId !== undefined) {
    return local.sourceRowId === stored.sourceRowId
  }

  return Boolean(local.sourceSessionId && local.sourceSessionId === stored.sourceSessionId &&
    local.sourceMessageUid && local.sourceMessageUid === stored.sourceMessageUid)
}

const hasCallSource = (call: ToolCall): boolean =>
  call.sourceRowId !== undefined || Boolean(call.toolCallUid || call.sourceMessageUid)

const hasFullResult = (call: ToolCall): boolean => call.result !== undefined && !call.resultTruncated

function keepRicherResult(results: Map<ChatMessagePart, ToolCall>, stored: ToolCall, live: ToolCall): void {
  const shown = results.get(stored) ?? stored
  if (live.result !== undefined && (shown.result === undefined || (shown.resultTruncated && hasFullResult(live)))) {
    results.set(stored, live)
  }
}

/** A result that moved into a durable card must survive the next preview-only refresh too. */
function rememberFullResults(previous: ChatMessage[], messages: ChatMessage[]): Map<ChatMessagePart, ToolCall> {
  const full = new Map<number, ToolCall>()
  for (const { parts } of previous) {
    for (const part of parts) {
      if (part.type === 'tool-call' && part.storedResultRowId !== undefined && hasFullResult(part)) {
        full.set(part.storedResultRowId, part)
      }
    }
  }

  const results = new Map<ChatMessagePart, ToolCall>()
  for (const { parts } of messages) {
    for (const part of parts) {
      if (part.type !== 'tool-call' || !part.resultTruncated || part.storedResultRowId === undefined) {
        continue
      }
      const shown = full.get(part.storedResultRowId)
      if (shown && sameProviderCall(part, shown)) {
        results.set(part, shown)
      }
    }
  }
  return results
}

/** Match occurrences only inside a proven turn. A partial page can omit the turn's prompt: in that
 *  case, only exact part provenance can prove an occurrence, not provider ids or equal prompt text. */
function storedCallPositions(stored: ChatMessagePart[], local: ChatMessagePart[], anchored: boolean) {
  const positions = new Map<ChatMessagePart, number>()
  const previous = new Map<string, number>()
  const claimed = new Set<number>()

  for (const call of local) {
    if (call.type !== 'tool-call') {
      continue
    }

    const key = call.originalToolCallId ?? call.toolCallId
    if (!key) {
      continue
    }

    const after = previous.get(key) ?? -1
    const matches = (part: ChatMessagePart, index: number): part is ToolCall =>
      !claimed.has(index) && sameProviderCall(part, call)
    let at = -1

    if (hasCallSource(call)) {
      const exact = stored.flatMap((part, index) => (matches(part, index) && sameCallSource(call, part) ? [index] : []))
      at = exact.length === 1 ? exact[0] : -1
    } else if (anchored) {
      const candidates = stored.flatMap((part, index) => {
        if (index <= after || !matches(part, index) || part.toolCallUid) {
          return []
        }

        const savedArgs = part.argsText
        const liveArgs = call.argsText
        return !savedArgs || !liveArgs || savedArgs === liveArgs ? [index] : []
      })
      // A partial live tail can omit a call even when its opening prompt is present.
      at = candidates.length === 1 ? candidates[0] : -1
    }

    if (at >= 0) {
      positions.set(call, at)
      claimed.add(at)
    }

    // Don't shift a later unproven occurrence into the slot of one the page missed.
    previous.set(key, at >= 0 ? at : stored.length)
  }

  return positions
}

/** The parts of a live bubble that stored rows draw. */
function storedParts(
  live: ChatMessage,
  above: ChatMessage[],
  messages: ChatMessage[],
  results: Map<ChatMessagePart, ToolCall>,
  matchedCalls: Map<ChatMessagePart, ToolCall>
): ChatMessagePart[] {
  const turn = above.findLastIndex(startsTurn)
  const prompt = above[turn]
  const userRowId = live.persistedTurn?.user_row_id
  const anchors = messages.flatMap((message, index) =>
    isTurnPrompt(message) &&
    (userRowId != null ? message.rowId === userRowId : prompt && samePrompt(prompt, message)) ? [index] : []
  )
  const anchored = anchors.length === 1 && !live.afterHiddenPrompt
  const end = anchored ? messages.findIndex((message, index) => index > anchors[0] && startsTurn(message)) : -1
  const stored = messages.slice(anchored ? anchors[0] + 1 : 0, end < 0 ? undefined : end)
    .flatMap(message => message.role === 'assistant' && !isLiveBubble(message) ? message.parts : [])
  const partsAbove = (live.afterHiddenPrompt ? [] : above.slice(turn + (prompt?.afterHiddenPrompt ? 0 : 1)))
    .flatMap(message => message.role === 'assistant' ? message.parts : [])
  const positions = storedCallPositions(stored, [...partsAbove, ...live.parts], anchored)
  const lastAbove = partsAbove.findLast(part => part.type === 'tool-call')

  // The stored call the prose being looked at follows.
  let after = lastAbove ? (positions.get(lastAbove) ?? -1) : -1
  let shown = responseAfter(partsAbove, lastAbove ? partsAbove.lastIndexOf(lastAbove) : -1)

  return live.parts.filter((part, index) => {
    if (part.type === 'tool-call') {
      after = positions.get(part) ?? -1
      shown = []

      const saved = stored[after]
      if (saved?.type === 'tool-call') {
        matchedCalls.set(part, saved)
        keepRicherResult(results, saved, part)
      }

      return after >= 0
    }

    const earlier = shown
    shown = [...shown, part]

    const following = live.parts.slice(index).find(other => other.type === 'tool-call')
    const before = following ? (positions.get(following) ?? -1) : -1

    // Prose ahead of a stored call sits in that call's own row.
    const from = before >= 0 ? stored.findLastIndex((other, at) => at < before && other.type === 'tool-call') : after

    return anchored && (before >= 0 || after >= 0) && holdsProse(responseAfter(stored, from), earlier, part)
  })
}

/** Parallel calls are stored when the last one ends, so the screen can hold a result the rows lack. */
function withShownResults(messages: ChatMessage[], results: Map<ChatMessagePart, ToolCall>): ChatMessage[] {
  if (!results.size) {
    return messages
  }

  return messages.map(message => {
    if (message.role !== 'assistant') {
      return message
    }

    let patched = false
    const parts = message.parts.map(part => {
      const shown = results.get(part)
      if (part.type !== 'tool-call' || !shown) {
        return part
      }

      patched = true
      const { completedAt, isError, result, resultRowId, resultTruncated, resultBytes, resultChars, toolResultMetadata } = shown

      return { ...part, completedAt, isError, result, resultRowId, resultTruncated, resultBytes, resultChars, toolResultMetadata }
    })

    return patched ? { ...message, parts } : message
  })
}

/**
 * Take out of each live bubble what the stored rows already draw.
 *
 * A running turn's steps are stored one by one, while its live bubble holds a
 * step together with whatever streamed after it. Keeping the whole bubble drew
 * the stored step twice; dropping it whole lost text that has no row yet. The
 * call id is the proof: prose counts as stored only in the response next to a
 * stored call, so a line the model repeats at every step survives.
 *
 * The bubble is judged as the screen held it (`previous`), with every call it
 * had: a caller may already have taken a stored call off its front, or put the
 * owner's unsaved text in its place, and neither is a second copy of a step.
 */
export function withoutStoredLiveSteps(messages: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  if (!messages.some(message => !isLiveBubble(message) && message.parts.some(part => part.type === 'tool-call'))) {
    return messages
  }

  let changed = false
  const results = rememberFullResults(previous, messages)

  const next = messages.flatMap(message => {
    const index = isLiveBubble(message) ? previous.findIndex(row => row.id === message.id) : -1
    if (index < 0) {
      return [message]
    }

    const live = previous[index]
    const matchedCalls = new Map<ChatMessagePart, ToolCall>()
    const covered = new Set(storedParts(live, previous.slice(0, index), messages, results, matchedCalls))
    const parts = message.parts.filter(part => {
      let match = part
      if (!live.parts.includes(part) && part.type === 'tool-call' && part.timestamp !== undefined) {
        const copies = live.parts.filter(other =>
          other.type === 'tool-call' && sameToolCall(other, part) && other.timestamp === part.timestamp && other.argsText === part.argsText
        )
        if (copies.length === 1) {
          match = copies[0]
        }
      }

      if (!covered.delete(match)) {
        return true
      }

      const stored = matchedCalls.get(match)
      if (stored && part.type === 'tool-call') {
        keepRicherResult(results, stored, part)
      }
      return false
    })

    if (parts.length === message.parts.length) {
      return [message]
    }

    changed = true

    const empty = parts.every(part => part.type === 'text' && !part.text.trim())

    return empty && !message.error ? [] : [{ ...message, parts }]
  })

  return withShownResults(changed ? next : messages, results)
}
