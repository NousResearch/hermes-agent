/**
 * Shared rewind/interrupt core for the prompt verbs — the ONE implementation
 * of the submit primitive + the pure message math behind cancel / reload /
 * restore / edit / branch-visibility. Both the primary chat (`index.ts`) and
 * session tiles (`session-tile-actions.ts`) build on these so the two surfaces
 * can't silently diverge (the tile's "sends only once" busy-ref bug was exactly
 * that class of drift). The functions here are PURE — planners compute from a
 * `ChatMessage[]`, optimistic transforms map a `ClientSessionState` to the next
 * — so each caller keeps its own state-write + error-handling wiring.
 */

import type { AppendMessage, ThreadMessage } from '@assistant-ui/react'
import { JsonRpcGatewayError, randomUuid } from '@hermes/shared'

import { agentOnlyNoteFor } from '@/app/chat/composer/contrib'
import type { ClientSessionState, ImageAttachResponse } from '@/app/types'
import { unquoteReferenceValue } from '@/components/assistant-ui/reference-kinds'
import { turnWorkFold, turnWorkRow } from '@/components/assistant-ui/thread/turn-work-fold'
import { PROMPT_SUBMIT_REQUEST_TIMEOUT_MS } from '@/hermes'
import {
  branchGroupForUser,
  type ChatMessage,
  type ChatMessagePart,
  chatMessageText,
  finalizeInterruptedMessages,
  hasUnresolvedToolCall,
  heldSubmissionIds,
  storedSubmissionIds,
  textPart,
  toChatMessages
} from '@/lib/chat-messages'
import { readDesktopFileDataUrl, readDesktopFileDataUrlLocalFirst } from '@/lib/desktop-fs'
import type { ComposerAttachment } from '@/store/composer'
import { serverOwnsComposerQueue } from '@/store/composer-queue'
import type { ConfirmRequest } from '@/store/confirm'
import { isSessionNotFoundError } from '@/store/session-gone-latch'
import type { SessionMessage } from '@/types/hermes'

import { localResendPaths, resendableRefs } from './resend-refs'
import { registerRecoveredRuntime } from './single-flight-resume'
import { captureSubmissionDestination } from './submission-destination'
import { uploadServerOwnedImage } from './upload-server-image'
import {
  agentOnlyTextParam,
  appendText,
  isAdmittedFailedTurn,
  isFailedUserTurn,
  isSessionBusyError,
  isVisibleUserMessage,
  readImageForRemoteAttach,
  submitWithAgentNoteFallback,
  visibleUserIndexAtOrdinal,
  visibleUserMessageIndices,
  visibleUserOrdinal,
  withSessionBusyRetry,
  withSessionNotFoundResume
} from './utils'

type RequestGateway = <T = unknown>(method: string, params?: Record<string, unknown>, timeoutMs?: number) => Promise<T>

/**
 * Post-rewrite durable identity information from a truncating `prompt.submit`.
 * New gateways return an old-to-new map for every surviving physical row;
 * older gateways return visible-user ids in ordinal order. A rewind's
 * `replace_messages` re-inserts the kept prefix as NEW SQLite rows, so every
 * cached rowId is stale the moment the rewind lands.
 */
export type SurvivorUserRowIds = (readonly (null | number)[] | Map<number, null | number>) & {
  /** The resubmitted turn's OWN durable row (the receipt's `user_row_id`). Without it the
   *  bubble keeps no rowId for its whole run, and read-aloud defers a turn it cannot name. */
  readonly resubmittedUserRowId?: number
}

interface PromptSubmitResult {
  status?: string
  survivor_user_row_ids?: unknown
  survivor_row_id_map?: unknown
  user_row_id?: unknown
}

/** Attach the receipt's `user_row_id`. A plain resubmit has no survivors: an EMPTY map carries
 *  it, because an empty ordinal list would clear every visible turn's rowId. */
function withResubmittedUserRowId(
  survivors: SurvivorUserRowIds | undefined,
  raw: unknown
): SurvivorUserRowIds | undefined {
  if (typeof raw !== 'number' || !Number.isSafeInteger(raw) || raw <= 0) {
    return survivors
  }

  return Object.assign(survivors ?? new Map<number, null | number>(), { resubmittedUserRowId: raw })
}

/** Give the resubmitted turn (the newest visible user bubble) its durable row, unless that
 *  bubble still owns another row or some bubble already holds this one. */
function bindResubmittedTurn(messages: ChatMessage[], rowId: number | undefined): ChatMessage[] {
  if (rowId === undefined || messages.some(message => message.rowId === rowId)) {
    return messages
  }

  let index = messages.length - 1

  while (index >= 0 && !isVisibleUserMessage(messages[index])) {
    index -= 1
  }

  if (index < 0 || messages[index].rowId !== undefined) {
    return messages
  }

  return messages.map((message, i) => (i === index ? { ...message, rowId } : message))
}

export function survivorRowIdsFrom(result: PromptSubmitResult | undefined): SurvivorUserRowIds | undefined {
  const rawMap = result?.survivor_row_id_map

  if (rawMap && typeof rawMap === 'object' && !Array.isArray(rawMap)) {
    const parsed = new Map<number, null | number>()

    for (const [oldId, newId] of Object.entries(rawMap)) {
      const previous = Number(oldId)

      if (Number.isInteger(previous)) {
        if (newId === null) {
          parsed.set(previous, null)
        } else if (typeof newId === 'number' && Number.isInteger(newId)) {
          parsed.set(previous, newId)
        }
      }
    }

    return parsed
  }

  const raw = result?.survivor_user_row_ids

  if (!Array.isArray(raw)) {
    return undefined
  }

  return raw.map(entry => (typeof entry === 'number' && Number.isInteger(entry) ? entry : null))
}

/**
 * Rebind the surviving visible user turns to their authoritative post-rewind
 * row ids (positional, same visible-user filter `visibleUserOrdinal` uses —
 * the exact parity truncate ordinals already rely on). Turns past the end of
 * the survivor list and `null` entries get their cached rowId cleared instead:
 * a stale id now addresses an archived row and would be refused with 4018.
 * The resubmitted turn then takes the receipt's `user_row_id` when the gateway
 * sent one (it persists the row before replying).
 */
export function rebindSurvivorRowIds(messages: ChatMessage[], survivorRowIds: SurvivorUserRowIds): ChatMessage[] {
  return bindResubmittedTurn(rebindSurvivors(messages, survivorRowIds), survivorRowIds.resubmittedUserRowId)
}

function rebindSurvivors(messages: ChatMessage[], survivorRowIds: SurvivorUserRowIds): ChatMessage[] {
  if (survivorRowIds instanceof Map) {
    return messages.map(message => {
      if (message.rowId === undefined) {
        return message
      }

      if (!survivorRowIds.has(message.rowId)) {
        // Requested rows outside the active tip (compacted/ancestor history)
        // were not rewritten and keep their durable identity.
        return message
      }

      const next = survivorRowIds.get(message.rowId)

      return next === null || next === undefined
        ? { ...message, rowId: undefined }
        : message.rowId === next
          ? message
          : { ...message, rowId: next }
    })
  }

  // Same ordinal space as the truncate math: visible AND persisted (failed
  // turns never reached the gateway, so they hold no survivor slot).
  const indices = new Set(visibleUserMessageIndices(messages))
  let ordinal = 0

  return messages.map((message, index) => {
    if (!indices.has(index)) {
      return message
    }

    const next = ordinal < survivorRowIds.length ? survivorRowIds[ordinal] : null
    ordinal += 1

    if (typeof next === 'number') {
      return message.rowId === next ? message : { ...message, rowId: next }
    }

    return message.rowId === undefined ? message : { ...message, rowId: undefined }
  })
}

export function durableRowIdsForRebind(messages: readonly ChatMessage[]): number[] {
  return [
    ...new Set(
      messages.flatMap(message =>
        typeof message.rowId === 'number' && Number.isInteger(message.rowId) ? [message.rowId] : []
      )
    )
  ]
}

/**
 * Renderer-synthetic message ids (`history-synthetic-…` or the positional
 * fallback from hydration, plus live `user-…` / `assistant-…` shapes). Gateway
 * history never carries them — only durable `row_id` / platform message_id.
 */
export function isSyntheticRendererId(messageId: string | undefined): boolean {
  return (
    typeof messageId === 'string' &&
    (messageId.startsWith('user-') ||
      messageId.startsWith('assistant-') ||
      messageId.includes('-synthetic-') ||
      /^\d+(?:\.\d+)?-\d+-(user|assistant|system|tools|failed-turn-error)\b/.test(messageId))
  )
}

/**
 * Build `prompt.submit` truncation params. `confirm_truncate` states that this
 * submit really is a rewind/edit/regenerate: the gateway drops history only for
 * a submit that says so, so a leftover ordinal riding along on an ordinary send
 * cannot delete the transcript. Ordinal 0 additionally truncates to an empty
 * transcript (restore/regenerate the first user turn), which the gateway gates
 * behind `confirm_empty_truncate` on top of that. A cut that archives later
 * user turns (restore/edit an older turn, confirmed deep regenerate) also
 * needs `confirm_deep_truncate` (#133716).
 */
export function truncateSubmitParams(
  truncateOrdinal: number | undefined,
  truncateMessageId?: string,
  truncateRowId?: number,
  confirmDeepTruncate = false
): Record<string, unknown> {
  const hasOrdinal = typeof truncateOrdinal === 'number' && Number.isInteger(truncateOrdinal) && truncateOrdinal >= 0
  const hasRowId = typeof truncateRowId === 'number' && Number.isInteger(truncateRowId)

  const hasMessageId =
    typeof truncateMessageId === 'string' && truncateMessageId.length > 0 && !isSyntheticRendererId(truncateMessageId)

  if (!hasOrdinal && !hasMessageId && !hasRowId) {
    return {}
  }

  return {
    confirm_truncate: true,
    ...(hasOrdinal ? { truncate_before_user_ordinal: truncateOrdinal } : {}),
    ...(hasMessageId ? { truncate_before_message_id: truncateMessageId } : {}),
    ...(hasRowId ? { truncate_before_row_id: truncateRowId } : {}),
    ...(truncateOrdinal === 0 ? { confirm_empty_truncate: true } : {}),
    ...(confirmDeepTruncate ? { confirm_deep_truncate: true } : {})
  }
}

/** A `session.history` row: the REST message shape, with the stored text under `text`. */
type DurableHistoryMessage = Omit<SessionMessage, 'content'>

const isStoredRowId = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value > 0

const promptWords = (message: ChatMessage | undefined) => (message ? chatMessageText(message).trim() : '')

/** The prompt a stored user row paints, so an expanded attachment block never counts as its words. */
const storedPromptWords = (row: DurableHistoryMessage) =>
  promptWords(toChatMessages([{ ...row, content: row.text ?? '' }]).find(message => message.role === 'user'))

/**
 * The stored row of the user turn at *index*, which this window has not learned yet, or undefined
 * when that cannot be proven. Never a guess: a wrong row archives somebody else's turns (#87059,
 * #177124).
 *
 * The send's own submission id decides when the row carries it. A row that also answers for other
 * sends (a batch run as one turn) is refused: cutting it would drop those too. Rows without ids
 * (older gateways) are matched by the words on screen, but only between the turn's nearest neighbours
 * whose rows are known, and only when that stretch stores as many copies as it shows. So an earlier
 * message with the same words is out of reach, also while the target itself is not stored yet.
 */
export function storedRowForTurn(
  history: readonly DurableHistoryMessage[],
  messages: readonly ChatMessage[],
  index: number
): number | undefined {
  const source = messages[index]
  const sends = heldSubmissionIds(source)
  const isUserRow = (row: DurableHistoryMessage) => row.role === 'user' && isStoredRowId(row.row_id)

  const own = history.filter(
    row => isUserRow(row) && storedSubmissionIds(row.display_metadata).some(id => sends.includes(id))
  )

  if (own.length) {
    const shared = storedSubmissionIds(own[0].display_metadata).some(id => !sends.includes(id))

    return own.length === 1 && !shared ? own[0].row_id : undefined
  }

  const position = new Map(history.map((row, at) => [row.row_id, at]))
  const known = (message: ChatMessage) => (message.rowId === undefined ? undefined : position.get(message.rowId))
  let from = index - 1
  let to = index + 1

  while (from >= 0 && known(messages[from]) === undefined) {
    from -= 1
  }

  while (to < messages.length && known(messages[to]) === undefined) {
    to += 1
  }

  const words = promptWords(source)
  const start = from < 0 ? 0 : known(messages[from])! + 1
  const end = to < messages.length ? known(messages[to]) : undefined

  const stored = history
    .slice(start, end)
    .filter(
      row =>
        isUserRow(row) &&
        (!row.display_kind || row.display_kind === 'skill_invocation') &&
        !storedSubmissionIds(row.display_metadata).length &&
        storedPromptWords(row) === words
    )

  const shown = visibleUserMessageIndices(messages).filter(
    at => at > from && at < to && promptWords(messages[at]) === words
  )

  return stored.length === shown.length ? stored[shown.indexOf(index)]?.row_id : undefined
}

interface RewindAddress {
  truncateMessageId?: string
  truncateOrdinal: number | undefined
  truncateRowId?: number
}

/** A cut with no durable address: the bubble never learned its row (its turn is still running, or the
 *  gateway sends no receipt). A failed turn asks for no cut at all. */
const isUnboundCut = (plan: RewindAddress) =>
  plan.truncateOrdinal !== undefined &&
  plan.truncateRowId === undefined &&
  (!plan.truncateMessageId || isSyntheticRendererId(plan.truncateMessageId))

/**
 * Give a rewind plan (edit, restore, regenerate) the stored row of the turn at *index*. Runs before
 * anything is interrupted, cleared or hidden: null means the turn could not be identified, so the
 * caller changes nothing and says so.
 */
export async function bindRewindTarget<P extends RewindAddress>(
  gateway: RewindGateway,
  messages: readonly ChatMessage[],
  index: number,
  plan: P
): Promise<null | P> {
  if (!isUnboundCut(plan)) {
    return plan
  }

  try {
    const { result } = await withSessionNotFoundResume(
      gateway.sessionId,
      gateway.storedSessionId,
      id => gateway.requestGateway<{ messages?: DurableHistoryMessage[] }>('session.history', { session_id: id }),
      {
        requestGateway: gateway.requestGateway,
        // The submit that follows reuses this runtime instead of resuming a second one.
        onRecovered: id => gateway.storedSessionId && registerRecoveredRuntime(gateway.storedSessionId, id)
      }
    )

    const row = storedRowForTurn(result?.messages ?? [], messages, index)

    return row === undefined ? null : { ...plan, truncateRowId: row }
  } catch {
    return null
  }
}

/** The runtime a rewind is about to change. */
export interface RewindGateway {
  requestGateway: RequestGateway
  sessionId: string
  storedSessionId?: null | string
}

/**
 * Re-attach a source turn's original refs to its resubmitted prompt. File refs
 * ride the wire text exactly as the composer sends them (`buildContextText`);
 * image refs are staged separately so a persisted host path never reaches an
 * admission that only accepts its own image cache.
 */
function retryWireText(text: string, refs: readonly string[] | undefined, hasImage: boolean): string {
  return [refs?.join('\n'), text].filter(Boolean).join('\n\n') || (hasImage ? 'What do you see in this image?' : '')
}

/** Filesystem paths behind `@image:` refs. Inline previews (`blob:` / `data:`)
 *  carry no source the gateway can stage and are left out. */
function retryImagePaths(refs: readonly string[] | undefined): string[] {
  const paths: string[] = []

  for (const ref of refs ?? []) {
    if (!ref.startsWith('@image:')) {
      continue
    }

    const path = unquoteReferenceValue(ref.slice('@image:'.length).trim())

    if (path && !/^(?:blob|data):/i.test(path)) {
      paths.push(path)
    }
  }

  return paths
}

/** Canonical admission takes server-cached image paths in `attachments` (the
 *  authority refuses anything outside its image cache), so upload each original
 *  image through the same HTTP staging path the composer uses. */
async function uploadRetryImages(
  requestGateway: RequestGateway,
  sessionId: string,
  storedSessionId: null | string | undefined,
  paths: readonly string[],
  localPaths: ReadonlySet<string> = new Set()
): Promise<{ mime: string; path: string }[]> {
  if (!paths.length) {
    return []
  }

  const destination = captureSubmissionDestination(storedSessionId ?? sessionId, requestGateway, undefined, {
    ambient: true
  })
  // This path reads the image from its owner's filesystem before POSTing its
  // bytes. An unresolved SSH owner must fail here, not read this machine's
  // copy and upload it to the ambient local backend (HADESK-1362).
  const resolvedOwner = await destination.assertResolved('image.attach', sessionId)
  const owner =
    typeof resolvedOwner === 'object' && resolvedOwner
      ? {
          connectionId: resolvedOwner.connectionId || undefined,
          profile: resolvedOwner.targetProfile || resolvedOwner.profile || undefined
        }
      : typeof resolvedOwner === 'string'
        ? { profile: resolvedOwner }
        : undefined
  const attachments: { mime: string; path: string }[] = []

  for (const path of paths) {
    const label = path.split(/[\\/]/).pop() || path
    // A remote canonical owner stages bytes over HTTP: read through the session's
    // own FS route (local bridge or `/api/fs/read-data-url`) instead of assuming
    // this client can see the path. A dropped file whose upload never staged it is
    // on this machine: read it here first.
    const previewUrl = localPaths.has(path)
      ? await readDesktopFileDataUrlLocalFirst(path)
      : await readDesktopFileDataUrl(path, { owner, sessionId })
    const attachment = { id: `retry-image:${path}`, kind: 'image', label, path, previewUrl } as ComposerAttachment
    const staged = await uploadServerOwnedImage(attachment, destination, path, label, sessionId, false, sessionId)

    if (!staged.path || !staged.mime) {
      throw new Error(`Could not attach ${label}`)
    }

    attachments.push({ mime: staged.mime, path: staged.path })
  }

  return attachments
}

/** Legacy `prompt.submit` has no `attachments` field: stage into the session's
 *  pending-image queue instead, letting the directive text reference it. A
 *  local path is tried first; a remote gateway needs the bytes uploaded. */
async function stageLegacyImage(requestGateway: RequestGateway, sessionId: string, path: string): Promise<void> {
  try {
    const attached = await requestGateway<ImageAttachResponse>('image.attach', { path, session_id: sessionId })

    if (attached?.attached) {
      return
    }
  } catch (error) {
    // Let the caller's withSessionNotFoundResume recover a stale runtime
    // instead of masking it as an unreadable local file.
    if (isSessionNotFoundError(error)) {
      throw error
    }

    // A remote gateway cannot see a desktop-local path; upload bytes below.
  }

  const label = path.split(/[\\/]/).pop() || path
  const payload = await readImageForRemoteAttach(path)

  if (!payload) {
    throw new Error(`Could not attach ${label}`)
  }

  const attached = await requestGateway<ImageAttachResponse>('image.attach_bytes', {
    session_id: sessionId,
    content_base64: payload.contentBase64,
    filename: payload.filename
  })

  if (!attached?.attached) {
    throw new Error(attached?.message || `Could not attach ${label}`)
  }
}

/** Which canonical-only field a legacy contract rejected before its handler
 *  ran (4000 extra="forbid"), or null for any other failure. */
function rejectedPreAdmissionField(
  error: unknown,
  params: Record<string, unknown>
): 'attachments' | 'confirm_deep_truncate' | 'submission_id' | null {
  if (!(error instanceof JsonRpcGatewayError) || error.code !== 4000) {
    return null
  }

  if ('submission_id' in params && error.message.startsWith('invalid params for prompt.submit: submission_id:')) {
    return 'submission_id'
  }

  if ('attachments' in params && error.message.startsWith('invalid params for prompt.submit: attachments:')) {
    return 'attachments'
  }

  if (
    'confirm_deep_truncate' in params &&
    error.message.startsWith('invalid params for prompt.submit: confirm_deep_truncate:')
  ) {
    return 'confirm_deep_truncate'
  }

  return null
}

/** `true`: stop the live turn first. `false`: only once the gateway answers "session busy". `never`: a
 *  regenerate, which is offered on an idle chat only. A busy answer then means this window missed a
 *  turn that is running, and nobody asked to stop that one (#176205). */
export type RewindInterrupt = 'never' | boolean

/**
 * Rewind a turn: `prompt.submit` with an optional `truncate_before_user_ordinal`
 * / `truncate_before_message_id` / `truncate_before_row_id` (drops that user turn + everything after).
 * Idle rewinds submit directly; live/stuck turns interrupt first, and a raced
 * "session busy" response interrupts + retries through the shared busy gate
 * (`never`: it only retries, see `RewindInterrupt`).
 *
 * Resolves with the gateway's post-rewrite survivor row ids (see
 * `SurvivorUserRowIds`) so the caller can rebind surviving bubbles, or
 * undefined when the submit didn't truncate a durable transcript.
 */
export async function runRewindSubmit(
  requestGateway: RequestGateway,
  sessionId: string,
  text: string,
  truncateOrdinal: number | undefined,
  truncateMessageId: string | undefined,
  interruptFirst: RewindInterrupt,
  recovery?: { storedSessionId?: null | string; onSessionRecovered?: (sessionId: string) => void },
  truncateRowId?: number,
  rebindRowIds?: readonly number[],
  // Omitted never means confirmed: restore/edit (explicit target) and a
  // confirmed deep regenerate pass true; tail regenerate passes false (#133716).
  confirmDeepTruncate?: boolean,
  submissionId?: string,
  attachmentRefs?: readonly string[]
): Promise<SurvivorUserRowIds | undefined> {
  // Recovery may rebind the live id mid-flight; interrupt/submit must both
  // follow it rather than pinning the dead one.
  let liveSessionId = sessionId
  // Refs are split: files stay in the wire text, images must never expose a
  // persisted host path to admission. Canonical takes server-cached paths in
  // `attachments`; legacy stages into its pending-image queue and references it
  // inline. `legacyWire` also flips if a real legacy peer rejects the canonical
  // fields at admission (version skew), so the retry matches its contract.
  const allRefs = resendableRefs(attachmentRefs)
  const fileRefs = allRefs.filter(ref => !ref.startsWith('@image:'))
  const imagePaths = retryImagePaths(allRefs)
  const hasImages = allRefs.some(ref => ref.startsWith('@image:'))
  let legacyWire = !serverOwnsComposerQueue(recovery?.storedSessionId ?? sessionId)
  let canonicalImagesStaged = false
  let legacyImagesStagedFor: string | null = null
  let imageAttachments: { mime: string; path: string }[] = []

  const stageImages = async (targetId: string) => {
    if (legacyWire) {
      if (legacyImagesStagedFor === targetId) {
        return
      }

      for (const path of imagePaths) {
        await stageLegacyImage(requestGateway, targetId, path)
      }

      // A recovered runtime is a different pending-image queue: staging once
      // for the dead id would leave the retry's prompt without its images.
      legacyImagesStagedFor = targetId

      return
    }

    if (canonicalImagesStaged) {
      return
    }

    imageAttachments = await uploadRetryImages(
      requestGateway,
      targetId,
      recovery?.storedSessionId,
      imagePaths,
      localResendPaths(attachmentRefs)
    )
    canonicalImagesStaged = true
  }

  let resolvedRowId = truncateRowId
  let resolvedOrdinal = truncateOrdinal
  let resolvedMessageId = truncateMessageId

  const wantsTruncation =
    typeof truncateOrdinal === 'number' ||
    typeof truncateRowId === 'number' ||
    (typeof truncateMessageId === 'string' && truncateMessageId.length > 0 && !isSyntheticRendererId(truncateMessageId))

  const hasDurableAddress =
    typeof truncateRowId === 'number' ||
    (typeof truncateMessageId === 'string' && truncateMessageId.length > 0 && !isSyntheticRendererId(truncateMessageId))

  if (wantsTruncation && hasDurableAddress) {
    // A durable row or platform-message id is globally stable, while the
    // rendered ordinal can be relative to a paged transcript tail. Do not
    // cross-check those different spaces; the gateway still validates the
    // durable address against its full transcript.
    resolvedOrdinal = undefined

    if (typeof resolvedRowId === 'number' && Number.isInteger(resolvedRowId)) {
      resolvedMessageId = undefined
    }
  }

  // A cut without a durable address is the #87059 shape: callers bind one first (bindRewindTarget).
  // Neither guess from the client's ordinal nor append the text as a new turn.
  if (wantsTruncation && !hasDurableAddress) {
    throw new Error('rewind target has no stored row')
  }

  const interrupt = async () => {
    try {
      await requestGateway('session.interrupt', { session_id: liveSessionId })
    } catch {
      // Best-effort. The submit path still gates on the gateway state.
    }
  }

  // Set once a backend rejected confirm_deep_truncate: the later sends of this submit (busy retries,
  // a resumed runtime) leave it out instead of paying a rejected round trip each.
  let deepConfirmUnsupported = false
  // A legacy peer refuses `submission_id` at contract admission (4000, handler
  // never ran). The retry drops it — and the canonical image fields with it.
  let submissionIdUnsupported = false

  // The resent text is what the chat shows; agent-only context (Bot Mode's @-mention note) is
  // resolved again, as the composer did on the first send.
  const agentNote = await agentOnlyNoteFor(text)

  const submitTo = async (targetId: string) => {
    for (;;) {
      // Staging precedes admission, so a stale runtime id fails here first and
      // the surrounding withSessionNotFoundResume recovers before retrying.
      await stageImages(targetId)

      const textRefs = legacyWire ? allRefs : fileRefs
      const params = {
        session_id: targetId,
        ...(submissionId && !submissionIdUnsupported ? { submission_id: submissionId } : {}),
        text: retryWireText(text, textRefs, hasImages),
        ...agentOnlyTextParam(retryWireText(text, textRefs, hasImages), { agentNote }),
        ...(imageAttachments.length && !legacyWire ? { attachments: imageAttachments } : {}),
        ...truncateSubmitParams(
          resolvedOrdinal,
          resolvedMessageId,
          resolvedRowId,
          confirmDeepTruncate && !deepConfirmUnsupported
        ),
        // A first-turn rewind resolves to an empty transcript, which the
        // gateway additionally gates behind confirm_empty_truncate. In
        // resolved-row-id mode the tail-local ordinal was dropped (see
        // above). The durable target is authoritative, so explicitly allow a
        // first-active-tip cut; the gateway ignores this when the prefix is
        // non-empty.
        ...(resolvedOrdinal === undefined && (resolvedRowId !== undefined || truncateOrdinal === 0)
          ? { confirm_empty_truncate: true }
          : {}),
        ...(rebindRowIds?.length ? { rebind_survivor_row_ids: [...new Set(rebindRowIds.filter(Number.isInteger))] } : {})
      }

      try {
        return await submitWithAgentNoteFallback(params, sent =>
          requestGateway<PromptSubmitResult>('prompt.submit', sent, PROMPT_SUBMIT_REQUEST_TIMEOUT_MS)
        )
      } catch (error) {
        // Desktop and backend can update independently. A 4000 naming one of
        // these fields is contract admission (the handler never ran), so the
        // same prompt is safe to retry in the peer's own shape.
        const rejected = rejectedPreAdmissionField(error, params)

        if (rejected === 'submission_id') {
          submissionIdUnsupported = true
          legacyWire = true
          continue
        }

        if (rejected === 'attachments') {
          legacyWire = true
          continue
        }

        if (rejected === 'confirm_deep_truncate') {
          deepConfirmUnsupported = true
          continue
        }

        throw error
      }
    }
  }

  const submit = async () => {
    const { result, sessionId: usedId } = await withSessionNotFoundResume(
      liveSessionId,
      recovery?.storedSessionId,
      submitTo,
      {
        requestGateway,
        onRecovered: recoveredId => {
          liveSessionId = recoveredId
          recovery?.onSessionRecovered?.(recoveredId)
        }
      }
    )

    liveSessionId = usedId

    return withResubmittedUserRowId(survivorRowIdsFrom(result), result?.user_row_id)
  }

  if (interruptFirst === true) {
    await interrupt()
  }

  try {
    return await submit()
  } catch (err) {
    if (!isSessionBusyError(err)) {
      throw err
    }

    if (interruptFirst !== 'never') {
      await interrupt()
    }

    return await withSessionBusyRetry(submit)
  }
}

const markInterruptedToolCall = (part: ChatMessagePart): ChatMessagePart =>
  part.type === 'tool-call' && part.completedAt === undefined && part.result === undefined
    ? { ...part, interrupted: true }
    : part

/**
 * Stop/redirect finalize: like `finalizeInterruptedMessages`, but tool calls
 * still waiting on a result are marked interrupted, so they read as cut short
 * by the user rather than as a lost result (#116195). A result that still
 * arrives later takes precedence over the marker.
 */
export function finalizeUserInterruptedMessages(
  messages: ChatMessage[],
  streamId?: null | string,
  occurredAt = Date.now() / 1000
): ChatMessage[] {
  const marked = messages.map(message =>
    message.pending || message.id === streamId
      ? { ...message, parts: message.parts.map(markInterruptedToolCall) }
      : message
  )

  return finalizeInterruptedMessages(marked, streamId, occurredAt)
}

/** Stop finalize: the live reply is also flagged `interrupted` so it reads as cut short. */
export function finalizeStoppedMessages(
  messages: ChatMessage[],
  streamId?: null | string,
  occurredAt = Date.now() / 1000
): ChatMessage[] {
  const flagged = messages.map(message =>
    message.role === 'assistant' && (message.pending || message.id === streamId)
      ? { ...message, interrupted: true }
      : message
  )

  return finalizeUserInterruptedMessages(flagged, streamId, occurredAt)
}

/**
 * Arrival-ordered mid-turn user insert (#73793, #83151).
 *
 * A message typed while a turn streams must land AFTER every assistant row the
 * user had already watched arrive — never spliced above it. Seal the live
 * stream bubble in place (marked interim so the terminal completion settles
 * onto it or follows it instead of duplicating), append the new user bubble at
 * the live tail, and clear `streamId` so the turn's next delta seeds a fresh
 * assistant bubble BELOW the correction rather than mutating the sealed one
 * above it. Also retires the old insert-before-the-active-reply contract whose
 * `lastAssistantIndex` fallback could splice the bubble mid-thread when the
 * stream id was missing or stale (#83151).
 *
 * The correction also ends a regenerate's branch group. Output after it
 * answers the correction, not the regenerated prompt, so it must not join the
 * group: the runtime repository parents every group member to the group's
 * user row, which made the post-correction reply a sibling of the sealed
 * partial and dropped the partial and the correction from view (#119015).
 */
export function appendMidTurnUserMessage<State extends LiveStreamState>(state: State, message: ChatMessage): State {
  const sealed = sealLiveStream(state)

  return { ...sealed, messages: [...sealed.messages, message] }
}

interface LiveStreamState {
  interimBoundaryPending: boolean
  messages: ChatMessage[]
  pendingBranchGroup?: null | string
  streamId: null | string
}

/**
 * The seal half of `appendMidTurnUserMessage`, for a mid-turn arrival that is
 * rendered separately (a typed /steer's notice row).
 *
 * A steer interrupts nothing (`keepRunningTools`): the tool it waits on keeps
 * its live row in the sealed bubble, where its result still lands by call id.
 */
export function sealLiveStream<State extends LiveStreamState>(state: State, { keepRunningTools = false } = {}): State {
  const liveId = state.streamId

  const sealed = keepRunningTools
    ? sealKeepingRunningTools(state.messages, liveId)
    : finalizeUserInterruptedMessages(state.messages, liveId)

  const sealedLiveKept = liveId !== null && sealed.some(row => row.id === liveId)

  return {
    ...state,
    messages: sealedLiveKept ? sealed.map(row => (row.id === liveId ? { ...row, interim: true } : row)) : sealed,
    ...(state.pendingBranchGroup ? { pendingBranchGroup: null } : {}),
    streamId: null,
    interimBoundaryPending: state.interimBoundaryPending || sealedLiveKept
  }
}

/** `finalizeInterruptedMessages` minus the seal on tool calls still waiting for a result:
 *  their bubble stays pending (a tool row only renders running inside a running message)
 *  until the result lands by call id, or the turn's completion settles it. */
function sealKeepingRunningTools(messages: ChatMessage[], streamId: null | string): ChatMessage[] {
  return messages.flatMap(message =>
    (message.pending || message.id === streamId) && hasUnresolvedToolCall(message)
      ? [{ ...message, interim: true }]
      : finalizeInterruptedMessages([message], streamId)
  )
}

/** An accepted correction's reserved bubble becomes the arrival boundary: the
 *  output already on screen stays above it, everything after streams below. */
export function sealAcceptedCorrection<State extends LiveStreamState>(
  state: State,
  messageId: string | undefined,
  { keepRunningTools = false } = {}
): State {
  const index = state.messages.findIndex(candidate => candidate.id === messageId)

  // A newer reply may precede this ACK; it already owns its boundary.
  if (index < 0 || !state.streamId || state.messages.slice(index + 1).some(row => row.role === 'assistant')) {
    return state
  }

  const sealed = sealLiveStream(
    { ...state, messages: state.messages.filter(candidate => candidate.id !== messageId) },
    { keepRunningTools }
  )

  return { ...sealed, messages: [...sealed.messages, state.messages[index]] }
}

// ---------------------------------------------------------------------------
// Reload (regenerate)
// ---------------------------------------------------------------------------

export interface ReloadPlan {
  branchGroupId: string
  /** True only after the user confirmed a reload that archives later user turns. */
  confirmDeepTruncate: boolean
  /** New admission replacing a free-limit refusal, not another candidate answer. */
  replacesFailure: boolean
  submissionId?: string
  text: string
  /** The source user turn's `@file:` / `@image:` refs, resent with the prompt. */
  attachmentRefs?: string[]
  truncateOrdinal: number | undefined
  truncateMessageId?: string
  truncateRowId?: number
  userIndex: number
}

// A turn a delivered result started (a system notice carrying `asyncResult`) has no prompt
// of the user's to resend: the human prompt before it belongs to an earlier turn, and a resend of
// the result itself would be stored as the user's message. The controls are off (`answersDeliveredResult`).
function startsTurn(m: ChatMessage): boolean {
  return m.role === 'user' || (m.role === 'system' && m.asyncResult !== undefined)
}

/** A later turn a cut archives in front of the user: their own prompt's, or a delivered result's. */
const startsVisibleTurn = (m: ChatMessage): boolean => !m.hidden && startsTurn(m)

function userPromptAt(messages: ChatMessage[], index: number): ChatMessage | undefined {
  const message = messages[index]

  return message?.role === 'user' ? message : undefined
}

function reloadReplacesFailure(
  targetAssistant: ChatMessage | undefined,
  messages: ChatMessage[],
  userIndex: number,
  isFailedTurn: boolean
): boolean {
  return (
    (isFailedTurn && Boolean(messages[userIndex]?.submissionId)) ||
    targetAssistant?.errorSurface?.code === 'free_plan_limit' ||
    isAdmittedFailedTurn(messages, userIndex)
  )
}

function replacementSubmissionId(source: ChatMessage, replacesFailure = false): string | undefined {
  return replacesFailure || source.rowId !== undefined || source.submissionId ? randomUuid() : undefined
}

/** Keep the cut address on the plan. The replacement is a new send, even
 * when it has exactly the same text and attachments as the archived row. */
function replacementPrompt(source: ChatMessage, submissionId: string): ChatMessage {
  return {
    ...source,
    id: `user-${submissionId}`,
    messageUid: undefined,
    parts: source.parts.map(part => ({
      ...part,
      sourceRowArchived: undefined,
      sourceRowId: undefined,
      sourceSessionId: undefined
    })),
    rowId: undefined,
    submissionId,
    submissionIds: undefined
  }
}

export function planReload(messages: ChatMessage[], parentId: null | string): null | ReloadPlan {
  const parentIndex = parentId ? messages.findIndex(m => m.id === parentId) : messages.length - 1

  const userBack = parentIndex >= 0 ? [...messages.slice(0, parentIndex + 1)].reverse().findIndex(startsTurn) : -1

  if (userBack < 0) {
    return null
  }

  const userIndex = parentIndex - userBack
  const userMessage = userPromptAt(messages, userIndex)
  const text = userMessage ? chatMessageText(userMessage).trim() : ''
  const attachmentRefs = userMessage?.attachmentRefs ?? []

  if (!userMessage || (!text && !attachmentRefs.length)) {
    return null
  }

  const nextTurnOffset = messages.slice(userIndex + 1).findIndex(startsTurn)
  const turnEnd = nextTurnOffset >= 0 ? userIndex + 1 + nextTurnOffset : messages.length

  if (messages.slice(userIndex + 1, turnEnd).some(m => m.role === 'assistant' && m.errorSurface?.toolsMayHaveRun)) {
    return null
  }

  const targetAssistant =
    parentId && messages[parentIndex]?.role === 'assistant'
      ? messages[parentIndex]
      : messages.slice(userIndex + 1).find(m => m.role === 'assistant')

  // Failed turn: the user msg never reached the gateway, so any truncation
  // address would mis-aim (#86573/#86623) — resubmit plainly instead.
  const isFailedTurn = isFailedUserTurn(messages, userIndex)
  const replacesFailure = reloadReplacesFailure(targetAssistant, messages, userIndex, isFailedTurn)
  const submissionId = replacementSubmissionId(userMessage, replacesFailure)

  return {
    branchGroupId: targetAssistant?.branchGroupId ?? branchGroupForUser(userMessage),
    replacesFailure,
    confirmDeepTruncate: false,
    ...(submissionId ? { submissionId } : {}),
    text,
    ...(attachmentRefs.length ? { attachmentRefs } : {}),
    truncateOrdinal: isFailedTurn ? undefined : visibleUserOrdinal(messages, userIndex),
    truncateMessageId: isFailedTurn ? undefined : userMessage.id,
    truncateRowId: isFailedTurn ? undefined : userMessage.rowId,
    userIndex
  }
}

/** A deep cut (regenerate or edit of an older turn) reuses the restore checkpoint confirm copy. */
export const deepCutConfirmRequest = (copy: {
  restoreBody: string
  restoreConfirm: string
  restoreTitle: string
}): ConfirmRequest => ({
  confirmLabel: copy.restoreConfirm,
  description: copy.restoreBody,
  destructive: true,
  title: copy.restoreTitle
})

/**
 * Regenerate's target comes from the bound message scope, which can go stale
 * and name a turn hours back — the planner trusted it and the submit silently
 * archived every later turn (#133716). A reload that would drop later user
 * turns goes through the same confirm restore uses; null when declined. The
 * tail regenerate (nothing after the target) is returned unchanged. *answered*: the user already
 * confirmed this cut, on the gateway's own refusal.
 */
export async function planConfirmedReload(
  messages: ChatMessage[],
  parentId: null | string,
  confirmDeep: () => Promise<boolean>,
  answered = false
): Promise<null | ReloadPlan> {
  const plan = planReload(messages, parentId)

  if (plan && answered) {
    return { ...plan, confirmDeepTruncate: true }
  }

  return plan && confirmIfDeepCut(messages, plan, plan.userIndex, confirmDeep)
}

/**
 * A cut at *anchorIndex* with a later turn after it archives that turn: ask first and mark the plan
 * confirmed, or null when declined. A plan with no truncation address (failed turn) cuts nothing.
 */
async function confirmIfDeepCut<P extends { truncateOrdinal: number | undefined }>(
  messages: ChatMessage[],
  plan: P,
  anchorIndex: number,
  confirmDeep: () => Promise<boolean>
): Promise<null | (P & { confirmDeepTruncate: boolean })> {
  if (plan.truncateOrdinal === undefined || !messages.some((m, i) => i > anchorIndex && startsVisibleTurn(m))) {
    return { ...plan, confirmDeepTruncate: false }
  }

  return (await confirmDeep()) ? { ...plan, confirmDeepTruncate: true } : null
}

/** A prompt sent again, dated from the resend: without a measured length, "Worked for" counts from its timestamp. */
const resentAt = (prompt: ChatMessage, startedAtMs: number): ChatMessage => ({
  ...prompt,
  timestamp: startedAtMs / 1000
})

/** The replaced replies of `prompt`, the last one keeping the length its row shows: without a measured one, the row
 *  counts from the prompt, which the rerun is about to date anew. */
function withShownLength(replies: ChatMessage[], prompt: ChatMessage): ChatMessage[] {
  const hiddenTurn = replies.findIndex(reply => reply.afterHiddenPrompt)
  const own = replies.slice(0, hiddenTurn < 0 ? undefined : hiddenTurn)
  const at = own.findLastIndex(reply => reply.role === 'assistant' && !reply.hidden)

  const rows = own
    .filter(reply => reply.role === 'assistant' && !reply.hidden)
    .map(({ completedAt, durationS, id, parts, timestamp }) =>
      turnWorkRow(id, parts, { durationS, timelineCompletedAt: completedAt, timelineTimestamp: timestamp })
    )

  const durationS = turnWorkFold(rows, prompt.timestamp)?.durationS

  return at < 0 || durationS === undefined ? replies : replies.with(at, { ...replies[at], durationS })
}

/** Optimistic reload state: keep the user turn, hide the branch's assistants. Later turns, a delivered
 *  result's included, leave with the backend cut. */
export function applyReloadOptimistic(state: ClientSessionState, plan: ReloadPlan): ClientSessionState {
  const nextTurnIndex = state.messages.findIndex((m, i) => i > plan.userIndex && startsTurn(m))
  const end = nextTurnIndex < 0 ? state.messages.length : nextTurnIndex
  const messages = state.messages.slice(0, plan.userIndex + 1)

  if (plan.submissionId) {
    messages[plan.userIndex] = replacementPrompt(messages[plan.userIndex], plan.submissionId)
  }

  if (!plan.replacesFailure) {
    const target = state.messages[plan.userIndex]
    const replies = state.messages.slice(plan.userIndex + 1, end)

    for (const m of target ? withShownLength(replies, target) : replies) {
      messages.push(m.role === 'assistant' ? { ...m, branchGroupId: plan.branchGroupId, hidden: true } : m)
    }
  }

  const turnStartedAt = Date.now()

  if (messages[plan.userIndex]) {
    messages[plan.userIndex] = resentAt(messages[plan.userIndex], turnStartedAt)
  }

  return {
    ...state,
    awaitingResponse: true,
    busy: true,
    interrupted: false,
    messages,
    pendingBranchGroup: plan.replacesFailure ? null : plan.branchGroupId,
    sawAssistantPayload: false,
    // Arm the turn clock with the optimistic busy. The clock is what bounds
    // the no-payload settle gate's pre-start hold (#86795): an armed turn
    // with no clock is settled by the first running=false heartbeat, so a
    // regenerate racing a heartbeat would lose its spinner mid-flight.
    turnLive: false,
    turnStartedAt
  }
}

// ---------------------------------------------------------------------------
// Restore (rewind checkpoint)
// ---------------------------------------------------------------------------

export interface RestoreTarget {
  text?: string
  userOrdinal?: null | number
}

export interface RestorePlan {
  /** The turn's `@file:` / `@image:` refs, resent with its text (an image is staged again). */
  attachmentRefs?: string[]
  restoredMessage?: ChatMessage
  sourceIndex: number
  sourceText: string
  submissionId?: string
  text: string
  truncateOrdinal: number | undefined
  truncateMessageId?: string
  truncateRowId?: number
}

/** A re-run user turn's attachment refs, carried so the resend includes them. */
const sourceAttachmentRefs = ({ attachmentRefs }: ChatMessage): { attachmentRefs?: string[] } =>
  attachmentRefs?.length ? { attachmentRefs: [...attachmentRefs] } : {}

/** Resolve the user turn to rewind to; throws with a user-facing reason. */
export function planRestore(messages: ChatMessage[], messageId: string, target?: RestoreTarget): RestorePlan {
  const idIndex = messages.findIndex(m => m.id === messageId && m.role === 'user')

  const fallbackIndex =
    target?.userOrdinal === null || target?.userOrdinal === undefined
      ? -1
      : visibleUserIndexAtOrdinal(messages, target.userOrdinal)

  const sourceIndex = idIndex >= 0 ? idIndex : fallbackIndex
  const source = messages[sourceIndex]

  if (!source || source.role !== 'user') {
    throw new Error('Could not find the message to restore.')
  }

  const sourceText = chatMessageText(source).trim()
  const text = (sourceText || target?.text?.trim() || '').trim()

  // An attachment-only turn (an image with no caption) restores by resending its attachments.
  if (!text && !resendableRefs(source.attachmentRefs).length) {
    throw new Error('Cannot restore an empty message.')
  }

  // Failed turn: the target user msg never reached the gateway, so any
  // truncation address would mis-aim (#86573/#86623) — resubmit plainly.
  const isFailedTurn = isFailedUserTurn(messages, sourceIndex)

  const truncateOrdinal =
    target?.userOrdinal === null || target?.userOrdinal === undefined
      ? visibleUserOrdinal(messages, sourceIndex)
      : target.userOrdinal

  const submissionId = replacementSubmissionId(source)

  return {
    ...sourceAttachmentRefs(source),
    ...(submissionId ? { restoredMessage: replacementPrompt(source, submissionId), submissionId } : {}),
    sourceIndex,
    sourceText: sourceText || text,
    text,
    truncateOrdinal: isFailedTurn ? undefined : truncateOrdinal,
    truncateMessageId: isFailedTurn ? undefined : source.id,
    truncateRowId: isFailedTurn ? undefined : source.rowId
  }
}

/**
 * `planRestore` with its turn's stored row bound, and the transcript the plan is aimed at (a stream may
 * grow it during the lookup). Null when the turn cannot be identified, or a turn the user never agreed to
 * drop arrived behind it during the lookup: nothing may change then.
 */
export async function planBoundRestore(
  gateway: RewindGateway,
  current: () => ChatMessage[],
  messageId: string,
  target?: RestoreTarget
): Promise<null | { messages: ChatMessage[]; plan: RestorePlan }> {
  const planned = current()
  const plan = planRestore(planned, messageId, target)
  const bound = await bindRewindTarget(gateway, planned, plan.sourceIndex, plan)
  const messages = bound === plan ? planned : current()

  if (!bound || messages === planned) {
    return bound && { messages, plan: bound }
  }

  const at = turnAfterWait(planned, plan.sourceIndex, messages, bound.truncateRowId)

  return at < 0
    ? null
    : {
        messages,
        plan: { ...planRestore(messages, messages[at].id, { text: target?.text }), truncateRowId: bound.truncateRowId }
      }
}

// ---------------------------------------------------------------------------
// Edit (revert + resubmit with new text)
// ---------------------------------------------------------------------------

/** What an edit handler reports back: `false` when it was refused before anything was sent or changed,
 *  so the editor reopens with the typed text. */
export type EditOutcome = false | void

export interface EditPlan {
  /** The edited turn's `@file:` / `@image:` refs: an edit changes the text, not the attachments. */
  attachmentRefs?: string[]
  editedMessage: ChatMessage
  isFailedTurn: boolean
  sourceIndex: number
  submissionId?: string
  text: string
  truncateOrdinal: number | undefined
  truncateMessageId?: string
  truncateRowId?: number
}

/** Resolve the edited user turn, or null when nothing changed / invalid. */
export function planEdit(messages: ChatMessage[], edited: AppendMessage): EditPlan | null {
  const sourceId = edited.sourceId || edited.parentId
  const text = appendText(edited)

  if (!sourceId || edited.role !== 'user') {
    return null
  }

  const sourceIndex = messages.findIndex(m => m.id === sourceId)
  const source = messages[sourceIndex]

  if (!source || source.role !== 'user' || chatMessageText(source).trim() === text) {
    return null
  }

  // Clearing the text of a turn that carries attachments still resends them; with nothing to send it is no edit.
  if (!text && !resendableRefs(source.attachmentRefs).length) {
    return null
  }

  // Failed turn: the optimistic user msg never reached the gateway, so a
  // truncate-by-ordinal would 422 — resubmit plainly instead.
  const isFailedTurn = isFailedUserTurn(messages, sourceIndex)
  const submissionId = replacementSubmissionId(source)

  return {
    ...sourceAttachmentRefs(source),
    editedMessage: {
      ...(submissionId ? replacementPrompt(source, submissionId) : source),
      parts: [textPart(text)]
    },
    isFailedTurn,
    sourceIndex,
    ...(submissionId ? { submissionId } : {}),
    text,
    truncateOrdinal: isFailedTurn ? undefined : visibleUserOrdinal(messages, sourceIndex),
    truncateMessageId: isFailedTurn ? undefined : source.id,
    truncateRowId: isFailedTurn ? undefined : source.rowId
  }
}

/**
 * Edit is a rewind too: an edit of an older turn archives every later turn, which used to bypass the
 * server gate with an unconditional confirm flag (#133716 review). Ask first, exactly as regenerate
 * does; a tail edit (nothing after the source) and a failed turn need no confirm. Null when declined.
 */
export async function planConfirmedEdit(
  messages: ChatMessage[],
  edited: AppendMessage,
  confirmDeep: () => Promise<boolean>
): Promise<null | (EditPlan & { confirmDeepTruncate: boolean })> {
  const plan = planEdit(messages, edited)

  return plan && confirmIfDeepCut(messages, plan, plan.sourceIndex, confirmDeep)
}

/** Visible turns after *index*, a delivered result's included: what a cut there archives, and what a deep confirm covered. */
export const laterVisibleTurns = (messages: ChatMessage[], index: number) =>
  messages.filter((m, i) => i > index && startsVisibleTurn(m)).length

/** One turn seen twice: a stored copy that replaced the live bubble keeps its row or its send, not its id. */
const isSameTurn = (a: ChatMessage, b: ChatMessage | undefined) =>
  a.id === b?.id ||
  (a.rowId !== undefined && a.rowId === b?.rowId) ||
  (a.submissionId !== undefined && a.submissionId === b?.submissionId)

/**
 * Where the turn planned at *index* is in the transcript read after a wait, or -1 when it is gone, names
 * another row, or the turns behind it are no longer the ones a cut was planned to drop.
 */
function turnAfterWait(planned: ChatMessage[], index: number, current: ChatMessage[], rowId?: number): number {
  const source = { ...planned[index], rowId: rowId ?? planned[index].rowId }
  const at = current.findIndex(message => message.role === 'user' && isSameTurn(source, message))
  const later = (messages: ChatMessage[], from: number) => messages.slice(from + 1).filter(startsVisibleTurn)
  const now = later(current, at)
  const then = later(planned, index)

  return at >= 0 &&
    (current[at].rowId ?? source.rowId) === (source.rowId ?? current[at].rowId) &&
    now.length === then.length &&
    then.every((turn, i) => isSameTurn(turn, now[i]))
    ? at
    : -1
}

/**
 * After an awaited confirm, an edit plan still holds when the same turn is the target in the
 * current transcript. Streaming replaces the array on every delta, so identity is not the test:
 * re-plan and compare the turn's address. The re-planned index is the one to apply.
 */
export function revalidateEditPlan<P extends EditPlan>(
  plan: P,
  planned: ChatMessage[],
  current: ChatMessage[],
  edited: AppendMessage
): P | null {
  const at = turnAfterWait(planned, plan.sourceIndex, current, plan.truncateRowId)
  const fresh = at < 0 ? null : planEdit(current, { ...edited, sourceId: current[at].id })

  if (!fresh || fresh.truncateOrdinal !== plan.truncateOrdinal) {
    return null
  }

  return {
    ...plan,
    ...fresh,
    truncateRowId: plan.truncateRowId,
    confirmDeepTruncate: (plan as P & { confirmDeepTruncate?: boolean }).confirmDeepTruncate
  }
}

/**
 * Edit's plan step around the deep-cut confirm. Returns the plan and the transcript it is aimed at,
 * null when there is nothing to send (declined, nothing changed, or the confirm was answered after
 * the session switched away), or the copy key of the notice to show: the edited turn moved during a wait,
 * or its stored row could not be identified (`bindRewindTarget`). Only a returned plan may change anything.
 * *answeredFor* is the transcript an earlier answer already covers (a 4033 re-run, or a stale-target
 * retry whose refresh kept the same later turns): the deep cut is forced only while *planning* is
 * still exactly that transcript.
 */
export async function planEditAfterConfirm(opts: {
  answeredFor?: ChatMessage[]
  confirmDeep: () => Promise<boolean>
  current: () => ChatMessage[]
  edited: AppendMessage
  gateway: RewindGateway
  planning: ChatMessage[]
  stillOwned: () => boolean
}): Promise<
  'editFailed' | 'rewindTargetUnknown' | null | { messages: ChatMessage[]; plan: EditPlan & { confirmDeepTruncate: boolean } }
> {
  const { answeredFor, confirmDeep, current, edited, gateway, planning, stillOwned } = opts
  const forceDeep = answeredFor !== undefined && answeredFor === planning
  const planned = await planConfirmedEdit(planning, edited, forceDeep ? async () => true : confirmDeep)
  const forced = planned && forceDeep ? { ...planned, confirmDeepTruncate: true } : planned

  if (!forced || !stillOwned()) {
    return null
  }

  const bound = await bindRewindTarget(gateway, planning, forced.sourceIndex, forced)

  if (!stillOwned()) {
    return null
  }

  if (!bound) {
    return 'rewindTargetUnknown'
  }

  // Edit interrupts a live turn on purpose, so busy is fine; after a confirm or lookup wait the plan
  // is re-aimed at the current transcript (a stream may have grown it).
  const messages = forced.confirmDeepTruncate || bound !== forced ? current() : planning
  const plan = messages === planning ? bound : revalidateEditPlan(bound, planning, messages, edited)

  return plan ? { messages, plan } : 'editFailed'
}

/**
 * A stale-target retry re-addresses the same turn after a history refresh. The user's deep-cut
 * answer covers the later turns they saw; if the refresh shows more, the retry asks again.
 */
export function retryKeepsDeepConfirm(
  plan: EditPlan & { confirmDeepTruncate: boolean },
  planned: ChatMessage[],
  retryPlan: EditPlan | null,
  refreshed: ChatMessage[]
): boolean {
  return (
    plan.confirmDeepTruncate &&
    retryPlan !== null &&
    laterVisibleTurns(refreshed, retryPlan.sourceIndex) === laterVisibleTurns(planned, plan.sourceIndex)
  )
}

/** Optimistic rewind-to state for restore/edit: drop everything after the
 *  source turn and resend the edited or restored prompt. */
export function applyRewindOptimistic(
  state: ClientSessionState,
  sourceIndex: number,
  editedMessage?: ChatMessage
): ClientSessionState {
  const turnStartedAt = Date.now()
  const messages = state.messages.slice(0, sourceIndex)
  const prompt = editedMessage ?? state.messages[sourceIndex]

  if (prompt) {
    messages.push(resentAt(prompt, turnStartedAt))
  }

  return {
    ...state,
    awaitingResponse: true,
    busy: true,
    interrupted: false,
    messages,
    pendingBranchGroup: null,
    sawAssistantPayload: false,
    // Same as applyReloadOptimistic: seed the clock so the no-payload settle
    // gate holds through the submit round trip but never latches (#86795).
    turnLive: false,
    turnStartedAt
  }
}

// ---------------------------------------------------------------------------
// Branch visibility (assistant-ui hides non-active branches)
// ---------------------------------------------------------------------------

/**
 * Sync each assistant branch message's `hidden` to what the thread renders.
 *
 * Switching an earlier turn's answer hands back a path that ends at that turn,
 * so a later turn's answers are absent from it. That says nothing about the
 * later turn: only a group the path shows a member of changes its selection.
 */
export function applyBranchVisibility(state: ClientSessionState, next: readonly ThreadMessage[]): ClientSessionState {
  const visibleIds = new Set(next.map(m => m.id))
  const shownGroups = new Set(state.messages.flatMap(m => (visibleIds.has(m.id) ? (m.branchGroupId ?? []) : [])))
  let changed = false

  const messages = state.messages.map(message => {
    if (message.role !== 'assistant' || !message.branchGroupId || !shownGroups.has(message.branchGroupId)) {
      return message
    }

    const hidden = !visibleIds.has(message.id)

    if (message.hidden === hidden) {
      return message
    }

    changed = true

    return { ...message, hidden }
  })

  return changed ? { ...state, messages } : state
}
