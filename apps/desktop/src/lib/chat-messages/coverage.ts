import { appendAssistantTextPart, chatMessageText, normalizeWs as normalizedText, partsText } from './parts'
import type { ChatMessage, ChatMessagePart } from './types'

/** Merge the journal's last assistant row into the base's live projection row.
 *
 * The journal carries structure (tool calls, reasoning) the backend snapshot
 * lacks; the backend text may be newer than the journal's last throttled
 * write. Keep the journal's parts, but let the longer text win — and keep the
 * BASE row's id so live deltas keep appending to the row the stream handler
 * already targets.
 */
function hasStructuralParts(message: ChatMessage): boolean {
  return message.parts.some(part => part.type === 'reasoning' || part.type === 'tool-call')
}

/** The journal's parts plus the text the projection adds after them, so prose keeps its place around tools. */
function withProjectedTail(parts: ChatMessagePart[], journalText: string, projectionText: string): ChatMessagePart[] {
  const suffix = projectionText.startsWith(journalText)
    ? projectionText.slice(journalText.length)
    : projectionText.trim().slice(journalText.trim().length)

  return suffix ? appendAssistantTextPart(parts, suffix) : parts
}

export function overlayProjectionRow(projection: ChatMessage, journalRow: ChatMessage, rewrite: boolean): ChatMessage {
  // A projected error (retained failed turn) must survive the overlay.
  const error = projection.error ?? journalRow.error

  const merged: ChatMessage = {
    ...journalRow,
    ...projection,
    parts: journalRow.parts,
    id: projection.id,
    pending: projection.pending,
    ...(error ? { error } : {})
  }

  if (!rewrite && chatMessageText(projection).length <= chatMessageText(journalRow).length) {
    return merged
  }

  // Backend text is newer than the journal's last throttled write — swap it
  // into the journal's first text part, keeping tool calls and reasoning.
  // When the journal already carries structure, only accept a *strict*
  // extension of the answer text. A longer flat dump that starts with
  // thinking chatter must not overwrite / insert as answer text (#76444).
  const projectionText = chatMessageText(projection)
  const journalText = chatMessageText(journalRow).trim()

  if (!rewrite && hasStructuralParts(journalRow)) {
    const next = projectionText.trim()

    if (!journalText || !next.startsWith(journalText)) {
      return merged
    }

    return { ...merged, parts: withProjectedTail(journalRow.parts, chatMessageText(journalRow), projectionText) }
  }

  const parts: ChatMessagePart[] = []
  let textReplaced = false

  for (const part of journalRow.parts) {
    if (part.type !== 'text') {
      parts.push(part)
    } else if (!textReplaced) {
      parts.push({ ...part, text: projectionText })
      textReplaced = true
    }
  }

  if (!textReplaced) {
    parts.push(...projection.parts.filter(part => part.type === 'text'))
  }

  return { ...merged, parts }
}

function sameOccurrencePart(stored: ChatMessagePart, local: ChatMessagePart): boolean {
  if (stored.type === 'tool-call' && local.type === 'tool-call') {
    return Boolean(stored.toolCallId) && stored.toolCallId === local.toolCallId
  }

  return stored.type === 'text' && local.type === 'text' && normalizedText(stored.text) === normalizedText(local.text)
}

/** The store finished a sentence this copy caught mid-stream (a reload keeps the half it had). */
function extendsText(stored: ChatMessagePart, local: ChatMessagePart): boolean {
  const text = local.type === 'text' ? normalizedText(local.text) : ''

  return Boolean(text) && stored.type === 'text' && normalizedText(stored.text).startsWith(text)
}

/** Subtract an ordered, tool-anchored prefix within an already matched user
 * interval. Hydration can fold several live bubbles into one durable row;
 * bubble ordinals and equal text alone cannot establish that coverage. */
export function withoutCoveredAssistantPrefix(stored: ChatMessage[], local: ChatMessage[]): ChatMessage[] {
  // Narration is not an occurrence, on either side. A window that attached
  // mid-turn holds the answer text but never saw the `reasoning.delta` frames,
  // and a live row can lead with reasoning the durable row never received
  // (`appendReasoningDelta`'s replace branch attaches it before any text).
  // Either asymmetry would stall the walk before the shared tool anchor and
  // leave the live bubble of an already-covered answer on screen.
  const parts = stored
    .flatMap(message => (message.role === 'assistant' ? message.parts : []))
    .filter(part => part.type !== 'reasoning')

  let cursor = 0
  let anchored = false
  let stopped = false
  const remaining: ChatMessage[] = []

  for (const message of local) {
    if (stopped || message.role !== 'assistant' || message.error) {
      stopped = true
      remaining.push(message)

      continue
    }

    const walkable = message.parts.filter(part => part.type !== 'reasoning')

    // A row that is nothing but narration has no occurrence to prove coverage
    // with — it is never folded.
    if (!walkable.length) {
      stopped = true
      remaining.push(message)

      continue
    }

    let consumed = 0
    let sliceFrom = 0

    for (let index = 0; index < message.parts.length; index += 1) {
      const part = message.parts[index]

      if (part.type === 'reasoning') {
        continue
      }

      // The durable fold also carries tool occurrences the live window never
      // rendered — a turn that streamed while the pane was away can lose the
      // second tool of a parallel pair to the frame watermarks, while the
      // stored rows keep it. Stored TOOL parts between matched occurrences
      // are coverage, not identity: skip them. Stored TEXT is not skippable —
      // that would let a later equal paragraph stand in for prose the run
      // never streamed — and the anchor rule below still demands at least one
      // matched tool before anything folds. The one exception is a run that
      // opens on a tool: the window came back after the prose, and the call id
      // alone proves where it joins the stored turn.
      const opensOnTool = cursor === 0 && part.type === 'tool-call'

      for (;;) {
        const stored = parts[cursor]

        if (!stored || (stored.type !== 'tool-call' && !opensOnTool)) {
          break
        }

        if (sameOccurrencePart(stored, part)) {
          break
        }

        cursor += 1
      }

      const cutShort = anchored && message.pending === true && part === message.parts.at(-1)

      if (!parts[cursor] || !(sameOccurrencePart(parts[cursor], part) || (cutShort && extendsText(parts[cursor], part)))) {
        break
      }

      anchored ||= part.type === 'tool-call'
      cursor += 1
      consumed += 1
      sliceFrom = index + 1
    }

    if (consumed < walkable.length) {
      stopped = true
      remaining.push(consumed ? { ...message, parts: message.parts.slice(sliceFrom) } : message)
    } else if (sliceFrom < message.parts.length) {
      // Narration after the last covered occurrence can belong to the next
      // segment. No durable occurrence proves this trailing part was seen.
      stopped = true
      remaining.push({ ...message, parts: message.parts.slice(sliceFrom) })
    }
  }

  // A coincidentally equal paragraph, without the same tool occurrence after
  // it, is insufficient evidence to remove anything.
  return anchored ? remaining : local
}

export function sameToolCall(stored: ChatMessagePart, local: ChatMessagePart): boolean {
  return (
    stored.type === 'tool-call' &&
    local.type === 'tool-call' &&
    Boolean(stored.toolCallId) &&
    stored.toolCallId === local.toolCallId &&
    (!stored.toolName || !local.toolName || stored.toolName === local.toolName)
  )
}

type ToolCall = Extract<ChatMessagePart, { type: 'tool-call' }>

function mergeToolCall(stub: ToolCall, part: ToolCall): ToolCall {
  const completed = stub.result !== undefined && part.result === undefined ? stub : part
  return { ...stub, ...part, ...completed, args: Object.keys(part.args ?? {}).length ? part.args : stub.args }
}

// Hydration may project the answer separately from the tool history. In
// that case prose has a turn-wide ordinal; thoughts still belong to the
// interval after their preceding tool, regardless of bubble boundaries.
function snapshotSlots(parts: ChatMessagePart[], projectedText: boolean) {
  const cursor = { text: 0, reasoning: 0 }
  let anchored = true
  return (part: ChatMessagePart) => {
    if (part.type === 'tool-call') {
      const index = parts.findIndex(other => sameToolCall(part, other))
      // Reordered parallel calls must not rewind the interval.
      anchored = index >= 0
      cursor.reasoning = Math.max(cursor.reasoning, index + 1)
      if (!projectedText) { cursor.text = Math.max(cursor.text, index + 1) }
      return parts[index]
    }
    const kind = part.type
    if (kind !== 'reasoning' && kind !== 'text') { return }
    const projected = projectedText && kind === 'text'
    if (!anchored && !projected) { return }
    while (cursor[kind] < parts.length) {
      const candidate: ChatMessagePart = parts[cursor[kind]]
      if (candidate.type === 'tool-call' && !projected) { break }
      cursor[kind]++
      if (candidate.type === kind) { return candidate }
    }
    return undefined
  }
}

// Only grow a thought at its own slot. History and the journal can each
// be the newer side; keep the durable occurrence and its metadata.
function mergeSnapshotSlot(part: ChatMessagePart, candidate: ChatMessagePart): ChatMessagePart | undefined {
  if (part.type === 'tool-call' && candidate.type === 'tool-call') { return mergeToolCall(candidate, part) }
  if ((part.type !== 'text' && part.type !== 'reasoning') || candidate.type !== part.type) { return }
  if (part.type === 'reasoning' && candidate.type === 'reasoning' && part.parentId !== candidate.parentId) { return }
  if (part.sourceRowId != null && candidate.sourceRowId != null && part.sourceRowId !== candidate.sourceRowId) { return }
  const current = normalizedText(part.text)
  const saved = normalizedText(candidate.text)
  if (current.startsWith(saved)) { return part }
  if (part.type === 'reasoning' && saved.startsWith(current)) { return { ...part, text: candidate.text } }
}

// Compare the whole prefix without rewriting the snapshot. When history
// covers the tools, keep its single Markdown part with all its metadata.
// Otherwise only the journal tells us which response each fragment belongs
// to: deltas and the final replace just the text after the last tool.
function projectedRemainder(
  parts: ChatMessagePart[],
  row: ChatMessage,
  answer: Extract<ChatMessagePart, { type: 'text' }>,
  covered: ReadonlyMap<ChatMessagePart, unknown>
) {
  const saved = parts.filter(part => part.type === 'text')
  const source = answer.sourceRowId
  if (source != null && saved.some(part => part.sourceRowId != null && part.sourceRowId !== source)) { return }
  const prefix = partsText(saved)
  if (!prefix.trim() || !answer.text.startsWith(prefix)) { return }

  const first = parts.indexOf(saved[0])
  // A live buffer can extend past a trailing tool even if the journal
  // stopped right at the call. A stored or sealed answer ends at its row.
  const end = row.pending && row.rowId == null ? parts.length : parts.findLastIndex(part => part.type === 'text') + 1
  const newProgress = (part: ChatMessagePart) => part.type !== 'text' && !covered.has(part)
  if (!parts.slice(0, end).some(newProgress)) {
    return [...row.parts, ...parts.slice(end).filter(newProgress)]
  }
  // A correction seals one Markdown document. Only an open response
  // needs a separate post-tool target for the next delta or final.
  if (row.pending && parts.slice(first, end).some(part => part.type === 'tool-call')) {
    const suffix = answer.text.slice(prefix.length)
    return suffix ? appendAssistantTextPart(parts, suffix) : parts
  }
  return [...parts.slice(0, first), answer, ...parts.slice(first + 1).filter(part => part.type !== 'text')]
}

export function matchSnapshotParts(rows: ChatMessage[], saved: ChatMessage[]) {
  const parts = saved.flatMap(row => row.parts)
  const last = rows.length - 1
  const separate = rows.slice(0, last).every(row => row.parts.every(part => part.type !== 'text'))
  const prose = rows[last].parts.filter(part => part.type === 'text')
  // On replay the projected row may already contain recovered tools.
  const single = separate && prose.length === 1
  const projectedText = single || (separate && prose.length === rows[last].parts.length)
  const slot = snapshotSlots(parts, projectedText)
  const covered = new Map<ChatMessagePart, { row: number; anchor: ChatMessagePart }>()
  const stored = rows.map((row, i) => ({
    ...row,
    parts: row.parts.flatMap(part => {
      const candidate = slot(part)
      if (!candidate) { return part }
      const anchor = mergeSnapshotSlot(part, candidate)
      if (!anchor) {
        // Preserve incompatible thoughts separately. The journal occurrence
        // occupies its own slot so the next replay finds it there.
        if (i === last || part.type !== 'reasoning') { return part }
        covered.set(candidate, { row: i, anchor: candidate })
        return [candidate, part]
      }
      covered.set(candidate, { row: i, anchor })
      return anchor
    })
  }))
  // Insert new thoughts at their next anchor, never by replaying them
  // from the start of a folded row. New tools follow the durable calls
  // even when parallel calls arrived out of order.
  const remainder: ChatMessagePart[] = []
  let target: { row: number; anchor: ChatMessagePart } | undefined
  for (const part of parts.toReversed()) {
    const match = covered.get(part)
    if (match || part.type !== 'reasoning') { target = match }
    if (!target || target.row === last) {
      remainder.push(part)
    } else if (!match) {
      const dest = stored[target.row].parts
      dest.splice(dest.indexOf(target.anchor), 0, part)
      target = { row: target.row, anchor: part }
    }
  }
  remainder.reverse()
  const flat = single ? projectedRemainder(remainder, stored[last], prose[0], covered) : undefined
  return {
    stored,
    complete: parts.every(part => covered.has(part) || (flat !== undefined && part.type === 'text')) && !saved.some(row => row.error),
    remainder: flat ?? remainder
  }
}

// The journal keeps tool identities and order but omits payloads. Within
// each tool interval consume reasoning once, ignoring intervening prose.
export function mergeProgress(saved: ChatMessage, live: ChatMessage): ChatMessage {
  const parts = [...saved.parts]
  let cursor = 0
  for (const part of live.parts) {
    if (part.type === 'tool-call') {
      const index = part.toolCallId
        ? parts.findIndex(p => sameToolCall(p, part))
        : parts.findIndex((p, i) => i >= cursor && p.type === 'tool-call' && !p.toolCallId && p.toolName === part.toolName)
      const stub = parts[index]
      if (stub?.type === 'tool-call') {
        parts[index] = mergeToolCall(stub, part)
        cursor = index + 1
      } else {
        cursor = parts.push(part)
      }
    } else if (part.type === 'reasoning') {
      cursor = mergeReasoning(parts, cursor, part)
    }
  }
  return { ...saved, parts }
}

function mergeReasoning(parts: ChatMessagePart[], cursor: number, part: Extract<ChatMessagePart, { type: 'reasoning' }>) {
  const incoming = normalizedText(part.text)
  let insert = cursor
  for (let i = cursor; i < parts.length && parts[i].type !== 'tool-call'; i++) {
    const existing = parts[i]
    if (existing.type !== 'reasoning') {
      continue
    }
    insert = i + 1
    const current = normalizedText(existing.text)
    if (existing.parentId === part.parentId && (current.startsWith(incoming) || incoming.startsWith(current))) {
      parts[i] = current.length >= incoming.length ? existing : part
      return insert
    }
  }
  parts.splice(insert, 0, part)
  return insert + 1
}

function storedTailCoversPart(storedTail: ChatMessagePart[], part: ChatMessagePart): boolean {
  if (part.type === 'text') {
    const text = normalizedText(part.text)

    return Boolean(text) && storedTail.some(candidate => candidate.type === 'text' && normalizedText(candidate.text).startsWith(text))
  }

  if (part.type === 'reasoning') {
    const text = normalizedText(part.text)

    return Boolean(text) && storedTail.some(candidate => candidate.type === 'reasoning' && normalizedText(candidate.text) === text)
  }

  return false
}

function trimLeadingCoveredNonToolParts(messages: ChatMessage[], storedTail: ChatMessagePart[]): ChatMessage[] {
  const remaining: ChatMessage[] = []
  let stopped = false

  for (const message of messages) {
    if (stopped || message.role !== 'assistant' || message.error) {
      stopped = true
      remaining.push(message)

      continue
    }

    let consumed = 0

    for (const part of message.parts) {
      if (!storedTailCoversPart(storedTail, part)) {
        break
      }

      consumed += 1
    }

    if (consumed < message.parts.length) {
      stopped = true
      remaining.push(consumed ? { ...message, parts: message.parts.slice(consumed) } : message)
    }
  }

  return remaining
}

export function withoutPageTruncatedCoveredPrefix(stored: ChatMessage[], local: ChatMessage[]): ChatMessage[] | null {
  const storedParts = stored.flatMap(message => (message.role === 'assistant' ? message.parts : []))
  const storedTools = new Map<string, { index: number; part: ChatMessagePart }>()

  storedParts.forEach((part, index) => {
    if (part.type === 'tool-call' && part.toolCallId) {
      storedTools.set(part.toolCallId, { index, part })
    }
  })

  if (storedTools.size === 0) {
    return null
  }

  let match: { messageIndex: number; partIndex: number; storedIndex: number } | null = null

  local.forEach((message, messageIndex) => {
    if (message.role !== 'assistant' || message.error) {
      return
    }

    message.parts.forEach((part, partIndex) => {
      if (part.type !== 'tool-call' || !part.toolCallId) {
        return
      }

      const candidate = storedTools.get(part.toolCallId)

      if (candidate && sameToolCall(candidate.part, part)) {
        match = { messageIndex, partIndex, storedIndex: candidate.index }
      }
    })
  })

  if (!match) {
    return null
  }

  const { messageIndex, partIndex, storedIndex } = match as {
    messageIndex: number
    partIndex: number
    storedIndex: number
  }
  const matchedMessage = local[messageIndex]
  const trailingParts = matchedMessage.parts.slice(partIndex + 1)
  const remainder = [
    ...(trailingParts.length ? [{ ...matchedMessage, parts: trailingParts }] : []),
    ...local.slice(messageIndex + 1)
  ]

  return trimLeadingCoveredNonToolParts(remainder, storedParts.slice(storedIndex + 1))
}
