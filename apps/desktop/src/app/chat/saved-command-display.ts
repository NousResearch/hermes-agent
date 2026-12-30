import { useLayoutEffect, useMemo, useRef } from 'react'

import type { ChatMessage, ChatMessagePart } from '@/lib/chat-messages'

type Command = Extract<ChatMessagePart, { type: 'tool-call' }> & { storedResultRowId: number }

function savedCommand(part: ChatMessagePart): part is Command {
  return (
    part.type === 'tool-call' &&
    part.toolName === 'terminal' &&
    part.storedResultRowId !== undefined &&
    !part.interrupted &&
    Object.hasOwn(part, 'result')
  )
}

// A page can start inside a batch of silent calls. Never infer a missing batch
// from similar prose, a provider id, or a reply with no overlapping result.
function savedAnswer(message: ChatMessage) {
  const last = message.parts.at(-1)
  if (
    message.role === 'assistant' &&
    message.durableComplete &&
    !message.pending &&
    !message.hidden &&
    !message.interrupted &&
    !message.error &&
    last?.type === 'text' &&
    last.sourceRowId !== undefined &&
    last.sourceRowId === message.rowId
  ) {
    return last
  }
}

function savedBatch(message: ChatMessage) {
  const answer = savedAnswer(message)
  if (!answer) {
    return
  }

  // Hydration puts the final answer's reasoning immediately before its text.
  const end = message.parts.at(-2)?.type === 'reasoning' ? -2 : -1
  const commands = message.parts.slice(0, end)
  if (commands.length && commands.every(savedCommand)) {
    return { answer, commands, tail: message.parts.slice(end) }
  }
}

function restoreCommands(previous: ChatMessage, current: ChatMessage): ChatMessage | undefined {
  const before = savedBatch(previous)
  const after = savedBatch(current)
  if (
    !before ||
    !after ||
    before.answer.sourceSessionId !== after.answer.sourceSessionId ||
    before.answer.text !== after.answer.text ||
    previous.messageUid !== current.messageUid ||
    previous.branchGroupId !== current.branchGroupId
  ) {
    return
  }

  // The previous page can itself start on an orphan. Only the fully paired
  // suffix supplies arguments; don't infer a command for an earlier result.
  const start = before.commands.findIndex(p => !p.unpairedStoredToolResult)
  if (start < 0) {
    return
  }
  const held = before.commands.slice(start)
  const fresh = after.commands
  if (held.some(p => p.unpairedStoredToolResult)) {
    return
  }

  const remaining = new Map(fresh.map(p => [p.storedResultRowId, p]))
  if (remaining.size !== fresh.length || new Set(held.map(p => p.storedResultRowId)).size !== held.length) {
    return
  }

  // Results can arrive in reverse order. Keep the call order and arguments,
  // but use the page's result and expansion address for every row it supplied.
  const parts: ChatMessagePart[] = []
  for (const call of held) {
    const result = remaining.get(call.storedResultRowId)
    if (!result) {
      parts.push(call)
      continue
    }
    if (
      result.toolCallId !== call.toolCallId ||
      (result.args?.command !== undefined && result.args.command !== call.args?.command) ||
      (!result.unpairedStoredToolResult && result.argsText !== call.argsText)
    ) {
      return
    }
    remaining.delete(call.storedResultRowId)
    parts.push(
      result.unpairedStoredToolResult
        ? {
            ...result,
            args: call.args,
            argsText: call.argsText,
            timestamp: call.timestamp,
            unpairedStoredToolResult: undefined,
            startsResultPage: undefined
          }
        : result
    )
  }

  if (!remaining.size) {
    return { ...current, parts: [...parts, ...after.tail] }
  }
}

interface Paint {
  scope?: string
  messages: ChatMessage[]
  restored?: Map<ChatMessage, ChatMessage>
}

function ownsAnswer(message: ChatMessage, rowId: number) {
  return message.rowId === rowId || message.parts.some(p => p.type === 'text' && p.sourceRowId === rowId)
}

function recover(previous: Paint, clipped: ChatMessage, rowId: number) {
  const cached = previous.restored?.get(clipped)
  if (cached) {
    return cached
  }
  const matches = previous.messages.filter(m => ownsAnswer(m, rowId))
  if (matches.length === 1 && matches[0].rowId === rowId) {
    return restoreCommands(previous.restored?.get(matches[0]) ?? matches[0], clipped)
  }
}

// Check all proposed restorations together: a shared result can be missing
// from both raw pages. Suppress display without forgetting either batch.
function displayUnshared(messages: ChatMessage[], restored: Map<ChatMessage, ChatMessage>) {
  const counts = new Map<number, number>()
  for (const message of messages) {
    for (const { storedResultRowId: id } of (restored.get(message) ?? message).parts) {
      if (id !== undefined) {
        counts.set(id, (counts.get(id) ?? 0) + 1)
      }
    }
  }
  return messages.map(message => {
    const candidate = restored.get(message)
    if (candidate?.parts.every(p => p.storedResultRowId === undefined || counts.get(p.storedResultRowId) === 1)) {
      return candidate
    }
    return message
  })
}

function project(messages: ChatMessage[], scope: string | undefined, previous: Paint): Paint {
  const paint: Paint = { messages, scope }
  if (!scope || scope !== previous.scope) {
    return paint
  }

  for (const [index, clipped] of messages.entries()) {
    const { rowId } = clipped
    if (rowId === undefined || !clipped.parts.some(p => p.startsResultPage && p.unpairedStoredToolResult)) {
      continue
    }
    const restored = recover(previous, clipped, rowId)
    if (restored && !messages.some((m, i) => i !== index && ownsAnswer(m, rowId))) {
      paint.restored ??= new Map()
      paint.restored.set(clipped, restored)
    }
  }
  if (paint.restored) {
    paint.messages = displayUnshared(messages, paint.restored)
  }
  return paint
}

// Only the committed display, never an input to resume, rewind or live-turn
// selection. Forget it on navigation and as soon as a reply leaves the window.
export function useSavedCommandDisplay(messages: ChatMessage[], scope?: string) {
  const previous = useRef<Paint>({ messages: [] })
  const paint = useMemo(() => project(messages, scope, previous.current), [messages, scope])
  useLayoutEffect(() => {
    previous.current = paint
  }, [paint])

  return paint.messages
}
