import type { ChatMessage } from '@/lib/chat-messages'

import { persistedTurnsEquivalent } from './pending-turn-identity'

// Compile-time exhaustiveness guards. If a new field is added to ChatMessage
// or a new part type appears in the ChatMessagePart union (e.g. @assistant-ui
// ships one), these fail tsc until someone explicitly classifies it.
//
// COMPARED: fields whose change must trigger a re-render (setMessages).
// Durable identity changes must publish too: view-side refresh reconciliation
// must see an acknowledgement even when its visible text is unchanged.
// IGNORED:  fields that are intentionally not compared — display-only metadata
//           or reference identity the runtime already guarantees.
//   attachmentRefs — composer-side metadata; already reconciled in reconcileResumeMessages
//   serverRowSpan — backend rows the folded message covers; the older-page offset
//                   accounting reads it, the transcript never paints it
//   submissionIds — a batched prompt row's send ids; set with submissionId
//   afterSummary, resumesTurn — read off a freshly loaded page to find where a turn ends; never painted
//   slashSegments — set once with the row's text, which is compared
//   resolvedError — paint-only (error-cards.ts derives it at render); never in session state
//
// If your new field affects what the user sees in the transcript, add it to
// COMPARED. If it's metadata that shouldn't trigger a re-render, add it to
// IGNORED.
const _chatMessageFieldsExhaustive: {
  [K in Exclude<keyof ChatMessage, (typeof COMPARED_FIELDS)[number] | (typeof IGNORED_FIELDS)[number]>]: never
} = {}

const COMPARED_FIELDS = [
  'replyTo',
  'rowId',
  // A mid-turn bubble learns its send id only from the accepted reply: a refresh must not lose it.
  'submissionId',
  'messageUid',
  'persistedTurn',
  'durableComplete',
  'recovered',
  'scheduledReport',
  'asyncResult',
  'asyncResultKind',
  'legacyProcessNotice',
  'processNotice',
  'pluginCard',
  'id',
  'role',
  'pending',
  'error',
  // Structured failure layer — drives the error card's title and action row,
  // so a change (e.g. resume replay attaching the descriptor) must repaint.
  'errorSurface',
  // Safety-refused display block — drives the greyed notice, so attaching or
  // changing it (resume replay) must repaint, like errorSurface.
  'contentRefused',
  // A voice aside's row continues the voice turn: a refresh that learns the flag must reach the
  // voice speech and caption selectors that read it.
  'voiceAside',
  // The inline resend offer and its payload: a refresh that learns or loses it
  // changes whether the notice is actionable.
  'failedTurnRetry',
  'runtimeFooter',
  'hidden',
  'branchGroupId',
  'interim',
  'interrupted',
  // Hides the stopped mark of a reply the next turn went on with.
  'continued',
  // Starts a work-fold stretch, so the answer before it stays out of the fold.
  'afterHiddenPrompt',
  // Not painted, but the view's copy can seed session state again (resume
  // reads $messages), so a started queued turn must reach it.
  'queuedTurnStarted',
  'reactions',
  'reactionRowId',
  'timestamp',
  'completedAt',
  // Turn wall-clock duration — stamps the visible "⏱ 38s" badge, so a change
  // must re-render (set once at completion; stable afterwards).
  'durationS'
] as const

//   localOnly — marks a client-synthesized row (no backend row); transcript
//               retention reads it to keep such rows, nothing paints it
const IGNORED_FIELDS = [
  'afterSummary',
  'attachmentRefs',
  'localOnly',
  'parts',
  'resolvedError',
  'resumesTurn',
  'serverRowSpan',
  'slashSegments',
  'submissionIds'
] as const

// Compile-time check: every ChatMessagePart discriminant must be handled by
// chatPartsEquivalent. If @assistant-ui adds a new part type, this fails tsc.
//   text, reasoning      → compared by .text
//   tool-call             → compared by toolCallId/toolName, argsText, clarifyRequestId + result presence
//   source, image, file, data, generative-ui, audio, data-* → shallow primitive compare
const _chatMessagePartTypesExhaustive: {
  [T in Exclude<ChatMessage['parts'][number]['type'], (typeof HANDLED_PART_TYPES)[number]>]: never
} = {}

const HANDLED_PART_TYPES = [
  'text',
  'reasoning',
  'tool-call',
  'source',
  'image',
  'file',
  'data',
  'generative-ui',
  'audio'
] as const

// Structural compare WITHOUT JSON.stringify — the only consumer asks "did
// the transcript change, should I call setMessages?", so a slightly
// conservative compare (occasionally false-negative → one extra idempotent
// setMessages) is safe, but a false-POSITIVE (claiming equal when different)
// would skip a needed update.
export function chatPartsEquivalent(aPart: ChatMessage['parts'][number], bPart: ChatMessage['parts'][number]): boolean {
  // Reference equality fast-path
  if (aPart === bPart) {
    return true
  }

  if (aPart.type !== bPart.type) {
    return false
  }

  if (aPart.timestamp !== bPart.timestamp || aPart.completedAt !== bPart.completedAt) {
    return false
  }

  if (aPart.type === 'text' || aPart.type === 'reasoning') {
    if (aPart.sourceRowId !== bPart.sourceRowId || aPart.sourceMessageUid !== bPart.sourceMessageUid) {
      return false
    }

    return (aPart as { text: string }).text === (bPart as { text: string }).text
  }

  if (aPart.type === 'tool-call') {
    const aCall = aPart as { argsText?: string; toolCallId?: string; toolName?: string; result?: unknown }
    const bCall = bPart as { argsText?: string; toolCallId?: string; toolName?: string; result?: unknown }

    if (aCall.toolCallId !== bCall.toolCallId || aCall.toolName !== bCall.toolName) {
      return false
    }

    // A clarify re-arm changes only the row's args and its request binding;
    // a view that kept the old ones would never show the next card.
    if (aCall.argsText !== bCall.argsText || aPart.clarifyRequestId !== bPart.clarifyRequestId) {
      return false
    }

    // Compare whether result is present (undefined on both or defined on both)
    const aHasResult = aCall.result !== undefined
    const bHasResult = bCall.result !== undefined

    return aHasResult === bHasResult
  }

  // For all other handled part types (source, image, file, data, generative-ui,
  // audio, data-*), fall back to shallow primitive-key comparison — conservative:
  // if we're not sure, claim not-equal (one extra setMessages is harmless, but
  // skipping an update would break the UI).
  // SAFETY: both parts already narrowed by `type` to flat primitive part kinds;
  // the cast only exposes their keys for comparison, never reinterprets them.
  const aPrimitive = aPart as unknown as Record<string, unknown>
  // SAFETY: same narrowing as above; key comparison only.
  const bPrimitive = bPart as unknown as Record<string, unknown>
  const aKeys = Object.keys(aPrimitive).filter(k => typeof aPrimitive[k] !== 'object' || aPrimitive[k] === null)
  const bKeys = Object.keys(bPrimitive).filter(k => typeof bPrimitive[k] !== 'object' || bPrimitive[k] === null)

  if (aKeys.length !== bKeys.length) {
    return false
  }

  return aKeys.every(k => aPrimitive[k] === bPrimitive[k])
}

export function chatReactionsEquivalent(a: ChatMessage['reactions'], b: ChatMessage['reactions']): boolean {
  const aList = a ?? []
  const bList = b ?? []

  if (aList === bList) {
    return true
  }

  return (
    aList.length === bList.length &&
    aList.every((reaction, index) => reaction.emoji === bList[index].emoji && reaction.author === bList[index].author)
  )
}

// Optional flags, unset meaning false. `interim` gates the action footer, so
// flipping it must repaint (e.g. a previewed final settling onto a sealed
// interim bubble restores the bar); `queuedTurnStarted` must reach the view's
// copy because resume seeds session state from it; `continued` is set once, at
// the continuation's start, so a resume waiting meanwhile must keep it;
// `voiceAside` can reach a row only on a later refresh, and voice speech reads
// it to keep the unheard answer before that row; `afterHiddenPrompt` moves the work fold.
const FLAG_FIELDS = ['interim', 'queuedTurnStarted', 'continued', 'voiceAside', 'afterHiddenPrompt'] as const

const flagsDiffer = (a: ChatMessage, b: ChatMessage) =>
  a.pluginCard?.cardId !== b.pluginCard?.cardId ||
  FLAG_FIELDS.some(field => (a[field] ?? false) !== (b[field] ?? false))

// Structured display descriptors — the error card (errorSurface) and the
// safety-refused notice (contentRefused) each arrive as a fresh object per
// resume/replay, so identity comparison would repaint forever; both need a
// structural compare of their rendered fields. Kept out of the host comparator
// so its branch count stays within the ratchet.
const replyTargetsDiffer = (a: ChatMessage, b: ChatMessage) =>
  (a.replyTo?.author ?? null) !== (b.replyTo?.author ?? null) ||
  (a.replyTo?.excerpt ?? null) !== (b.replyTo?.excerpt ?? null) ||
  (a.replyTo?.messageId ?? null) !== (b.replyTo?.messageId ?? null) ||
  (a.replyTo?.rowId ?? null) !== (b.replyTo?.rowId ?? null)

const displayDescriptorsDiffer = (a: ChatMessage, b: ChatMessage) =>
  a.runtimeFooter !== b.runtimeFooter ||
  a.scheduledReport?.title !== b.scheduledReport?.title ||
  a.scheduledReport?.body !== b.scheduledReport?.body ||
  a.scheduledReport?.diagnostics !== b.scheduledReport?.diagnostics ||
  (a.errorSurface?.layer ?? null) !== (b.errorSurface?.layer ?? null) ||
  (a.errorSurface?.code ?? null) !== (b.errorSurface?.code ?? null) ||
  (a.errorSurface?.retryable ?? null) !== (b.errorSurface?.retryable ?? null) ||
  // Safety-refused block: compare presence and notice.
  Boolean(a.contentRefused) !== Boolean(b.contentRefused) ||
  (a.contentRefused?.notice ?? null) !== (b.contentRefused?.notice ?? null) ||
  // Quote header: hydration hydrates a fresh object per replay, so compare the
  // rendered fields structurally; a missing rowId matches a missing one.
  replyTargetsDiffer(a, b)

export function chatMessagesEquivalent(a: ChatMessage, b: ChatMessage): boolean {
  if (
    a.id !== b.id ||
    a.rowId !== b.rowId ||
    a.submissionId !== b.submissionId ||
    a.messageUid !== b.messageUid ||
    !persistedTurnsEquivalent(a.persistedTurn, b.persistedTurn) ||
    a.role !== b.role ||
    a.durableComplete !== b.durableComplete ||
    a.recovered !== b.recovered ||
    a.pending !== b.pending ||
    a.error !== b.error ||
    displayDescriptorsDiffer(a, b) ||
    a.hidden !== b.hidden ||
    a.branchGroupId !== b.branchGroupId ||
    a.timestamp !== b.timestamp ||
    a.completedAt !== b.completedAt ||
    flagsDiffer(a, b) ||
    a.reactionRowId !== b.reactionRowId ||
    !chatReactionsEquivalent(a.reactions, b.reactions)
  ) {
    return false
  }

  if (a.parts.length !== b.parts.length) {
    return false
  }

  return a.parts.every((part, index) => chatPartsEquivalent(part, b.parts[index]))
}

export function chatMessageArraysEquivalent(a: ChatMessage[], b: ChatMessage[]): boolean {
  // Array-level identity fast-path (same reference)
  if (a === b) {
    return true
  }

  return a.length === b.length && a.every((message, index) => chatMessagesEquivalent(message, b[index]))
}
