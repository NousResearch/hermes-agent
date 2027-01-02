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

// The same physical result can be read without the earlier occurrence that
// made hydration rename its key. Never infer a provider id from a key suffix.
function sameInvocation(call: Command, result: Command) {
  return (
    (result.repeatedToolCallId ?? result.toolCallId) === (call.repeatedToolCallId ?? call.toolCallId) &&
    (result.args?.command === undefined || result.args.command === call.args?.command) &&
    (result.unpairedStoredToolResult || result.argsText === call.argsText)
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

// Hydrating the call page separately leaves the completed commands immediately
// before their answer. Only a clipped read of the same physical results can use them.
function splitCommands(message: ChatMessage, leading?: ChatMessage) {
  if (
    !message.afterHiddenPrompt &&
    leading?.role === 'assistant' &&
    leading.rowId === undefined &&
    leading.durableComplete === false &&
    !leading.pending &&
    !leading.hidden &&
    !leading.interrupted &&
    !leading.error &&
    leading.branchGroupId === message.branchGroupId
  ) {
    return leading.parts
  }
  return []
}

function savedBatch(message: ChatMessage, leading?: ChatMessage) {
  const answer = savedAnswer(message)
  if (!answer) {
    return
  }

  // Hydration puts the final answer's reasoning immediately before its text.
  const end = message.parts.at(-2)?.type === 'reasoning' ? -2 : -1
  const own = message.parts.slice(0, end)
  const commands = own.length ? own : splitCommands(message, leading)
  if (commands.length && commands.every(savedCommand)) {
    return { answer, commands, tail: message.parts.slice(end) }
  }
}

function restoreCommands(previous: ChatMessage, current: ChatMessage, leading?: ChatMessage): ChatMessage | undefined {
  const before = savedBatch(previous, leading)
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
    if (!sameInvocation(call, result)) {
      return
    }
    remaining.delete(call.storedResultRowId)
    parts.push({
      ...result,
      toolCallId: call.toolCallId,
      repeatedToolCallId: call.repeatedToolCallId,
      ...(result.unpairedStoredToolResult
        ? {
            args: call.args,
            argsText: call.argsText,
            timestamp: call.timestamp,
            unpairedStoredToolResult: undefined,
            startsResultPage: undefined
          }
        : {})
    })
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

// Compaction can put another copy of a row elsewhere in the same window.
// Don't supply an omitted call if the new window already shows its result.
function overlapsAnotherReply(messages: ChatMessage[], clipped: ChatMessage, restored: ChatMessage) {
  const rows = new Set(restored.parts.map(p => p.storedResultRowId).filter(id => id !== undefined))
  return messages.some(
    m =>
      m !== clipped &&
      (m.rowId === clipped.rowId ||
        m.parts.some(p => p.storedResultRowId !== undefined && rows.has(p.storedResultRowId)))
  )
}

function project(messages: ChatMessage[], scope: string | undefined, previous: Paint): Paint {
  const paint: Paint = { messages, scope }
  if (!scope || scope !== previous.scope) {
    return paint
  }

  for (const [index, clipped] of messages.entries()) {
    if (!clipped.parts.some(p => p.startsResultPage && p.unpairedStoredToolResult)) {
      continue
    }

    let restored = previous.restored?.get(clipped)
    if (!restored) {
      const matches = previous.messages.filter(m => m.rowId === clipped.rowId)
      if (matches.length === 1) {
        const leading = clipped.afterHiddenPrompt
          ? undefined
          : previous.messages[previous.messages.indexOf(matches[0]) - 1]
        restored = restoreCommands(matches[0], clipped, leading)
      }
    }
    if (!restored || overlapsAnotherReply(messages, clipped, restored)) {
      continue
    }

    if (!paint.restored) {
      paint.restored = new Map()
      paint.messages = messages.slice()
    }
    paint.restored.set(clipped, restored)
    paint.messages[index] = restored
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
