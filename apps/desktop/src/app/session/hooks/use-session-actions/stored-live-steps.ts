import { textWithoutReferenceLines } from '@/components/assistant-ui/reference-kinds'
import {
  type ChatMessage,
  type ChatMessagePart,
  chatMessageText,
  heldSubmissionIds,
  isTurnPrompt,
  normalizeWs
} from '@/lib/chat-messages'
import { sameToolCall } from '@/lib/chat-messages/coverage'
import { isLiveTailReplyId } from '@/lib/spoken-reply'

type ToolCall = Extract<ChatMessagePart, { type: 'tool-call' }>

/** A streamed bubble the store has not given a row to yet. */
const isLiveBubble = (message: ChatMessage): boolean =>
  message.role === 'assistant' && message.rowId === undefined && isLiveTailReplyId(message.id)

const callsOf = (message: ChatMessage): ToolCall[] => message.parts.filter(part => part.type === 'tool-call')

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

const samePrompt = (left: ChatMessage | undefined, right: ChatMessage | undefined): boolean =>
  Boolean(left && right) &&
  (left!.id === right!.id ||
    (left!.rowId !== undefined && left!.rowId === right!.rowId) ||
    (Boolean(left!.messageUid) && left!.messageUid === right!.messageUid) ||
    heldSubmissionIds(left!).some(id => heldSubmissionIds(right!).includes(id)) ||
    (left!.role === right!.role && chatMessageText(left!).trim() === chatMessageText(right!).trim()))

/** The stored assistant parts in order, and the prompt each call answers. */
function storedSteps(messages: ChatMessage[]) {
  const parts: ChatMessagePart[] = []
  const prompts = new Map<ChatMessagePart, ChatMessage>()
  let prompt: ChatMessage | undefined

  for (const message of messages) {
    if (isTurnPrompt(message)) {
      prompt = message
    } else if (message.role === 'assistant' && !isLiveBubble(message)) {
      parts.push(...message.parts)

      if (prompt) {
        callsOf(message).forEach(call => prompts.set(call, prompt!))
      }
    }
  }

  return { parts, prompts }
}

type StoredSteps = ReturnType<typeof storedSteps>

/** Where a live call sits in the stored parts, or -1 while its step has no row. Ids can repeat across
 *  turns, so the rows must hold more calls of that id than the screen drew for earlier steps, and the
 *  stored one must answer a prompt the screen shows above the bubble. */
function storedCallAt({ parts, prompts }: StoredSteps, call: ToolCall, above: ChatMessage[]): number {
  const turn = above.findLastIndex(isTurnPrompt)

  const earlier = above
    .filter((row, index) => index < turn || isLiveBubble(row))
    .flatMap(callsOf)
    .filter(other => sameToolCall(other, call)).length

  const at = parts.findLastIndex(part => sameToolCall(part, call))
  const prompt = prompts.get(parts[at])

  return parts.filter(part => sameToolCall(part, call)).length > earlier &&
    (!prompt || above.some(row => isTurnPrompt(row) && samePrompt(row, prompt)))
    ? at
    : -1
}

/** The parts of a live bubble that stored rows draw. */
function storedParts(live: ChatMessage, above: ChatMessage[], steps: StoredSteps): ChatMessagePart[] {
  const stored = steps.parts

  const positions = new Map<ChatMessagePart, number>(
    callsOf(live).map(call => [call, storedCallAt(steps, call, above)])
  )

  const partsAbove = above.slice(above.findLastIndex(isTurnPrompt) + 1).flatMap(message => message.parts)
  const lastAbove = partsAbove.findLast(part => part.type === 'tool-call')

  // The stored call the prose being looked at follows.
  let after = lastAbove ? stored.findLastIndex(part => sameToolCall(part, lastAbove)) : -1
  let shown = responseAfter(partsAbove, lastAbove ? partsAbove.lastIndexOf(lastAbove) : -1)

  return live.parts.filter((part, index) => {
    if (part.type === 'tool-call') {
      after = positions.get(part) ?? -1
      shown = []

      return after >= 0
    }

    const earlier = shown
    shown = [...shown, part]

    const following = live.parts.slice(index).find(other => other.type === 'tool-call')
    const before = following ? (positions.get(following) ?? -1) : -1

    // Prose ahead of a stored call sits in that call's own row.
    const from = before >= 0 ? stored.findLastIndex((other, at) => at < before && other.type === 'tool-call') : after

    return (before >= 0 || after >= 0) && holdsProse(responseAfter(stored, from), earlier, part)
  })
}

/** Parallel calls are stored when the last one ends, so the screen can hold a result the rows lack. */
function withShownResults(messages: ChatMessage[], previous: ChatMessage[]): ChatMessage[] {
  const shownFrom = previous.findLastIndex(isTurnPrompt)
  const storedFrom = messages.findLastIndex(isTurnPrompt)

  const answered = previous
    .slice(shownFrom + 1)
    .flatMap(callsOf)
    .filter(call => call.result !== undefined)

  if (!answered.length || !samePrompt(previous[shownFrom], messages[storedFrom])) {
    return messages
  }

  let changed = false

  const next = messages.map((message, index) => {
    if (index < storedFrom || message.role !== 'assistant') {
      return message
    }

    let patched = false

    const parts = message.parts.map(part => {
      const shown =
        part.type === 'tool-call' && part.result === undefined && answered.find(call => sameToolCall(call, part))

      if (!shown) {
        return part
      }

      patched = true

      const { completedAt, isError, result, toolResultMetadata } = shown

      return { ...part, completedAt, isError, result, toolResultMetadata } as ChatMessagePart
    })

    changed ||= patched

    return patched ? { ...message, parts } : message
  })

  return changed ? next : messages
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
  const steps = storedSteps(messages)

  if (!steps.parts.some(part => part.type === 'tool-call')) {
    return messages
  }

  let changed = false

  const next = messages.flatMap(message => {
    const index = isLiveBubble(message) ? previous.findIndex(row => row.id === message.id) : -1
    const drawn = index < 0 ? [] : storedParts(previous[index], previous.slice(0, index), steps)
    const parts = message.parts.filter(part => !drawn.some(other => other === part || sameToolCall(other, part)))

    if (parts.length === message.parts.length) {
      return [message]
    }

    changed = true

    const empty = parts.every(part => part.type === 'text' && !part.text.trim())

    return empty && !message.error ? [] : [{ ...message, parts }]
  })

  return withShownResults(changed ? next : messages, previous)
}
