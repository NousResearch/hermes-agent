import { ThreadPrimitive, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { type ComponentProps, createContext, Fragment, memo, type ReactNode, use, useCallback, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { ImageBubbleContext } from '@/hooks/use-media-image'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureStates, setToolDisclosureOpen } from '@/store/tool-view'
import { voiceTurnId, voiceTurnKey } from '@/store/voice-spoken-lines'

import { contentHasVisibleText, messageContentText } from './content'
import { ReviewNoteGroup } from './review-note-group'
import { receiptRows, renderedRowIds, responseKeys, TranscriptRowKeysContext } from './row-keys'
import { threadMessageIndex } from './thread-message-index'
import {
  finiteSeconds,
  type TurnWorkAction,
  type TurnWorkFold,
  turnWorkFold,
  TurnWorkFoldContext,
  type TurnWorkNotes,
  TurnWorkNotesContext,
  type TurnWorkRow,
  turnWorkRow,
  type TurnWorkRun,
  type TurnWorkSpan,
  TurnWorkSummary
} from './turn-work-fold'
import { VoiceSpokenLines } from './voice-spoken-lines'
import { FoldToggleContext } from './work-fold-anchor'

interface GroupMessage {
  role: string
  content: unknown
  metadata?: { custom?: Record<string, unknown> }
  status?: { type: string }
}

/** Background deliveries continue the response without becoming human prompts. */
export function responseMessageRole(message: GroupMessage): string {
  const custom = message.metadata?.custom

  // A row its producer declared a notice (hydrated to a system row) is a delivery; a user row only when
  // hydration flagged it as a process notice stored before that declaration existed.
  const background =
    message.role === 'system'
      ? Boolean(custom?.asyncResult || custom?.asyncResultKind)
      : message.role === 'user' && custom?.legacyProcessNotice === true

  return background ? 'background' : message.role
}

/**
 * Whether the reply `messageId` answers a delivered result rather than a prompt. That turn cannot be
 * re-run: a resend is stored as the user's own message (`planReload` plans nothing), so its re-run
 * controls are not offered. A legacy notice stored as a user row is still resent.
 */
export function answersDeliveredResult(
  messages: readonly (GroupMessage & { id: string })[],
  messageId: string
): boolean {
  for (let index = threadMessageIndex(messages, messageId) - 1; index >= 0; index -= 1) {
    const message = messages[index]!

    if (message.role === 'user') {
      return false
    }

    if (responseMessageRole(message) === 'background') {
      return true
    }
  }

  return false
}

/** The marker status.ts types a `review.summary` notice with (SystemMessage paints it). */
const REVIEW_NOTICE_RE = /^review:/

export const ResponseMessageIds = createContext<readonly string[]>([])

interface ResponseMessagesProps {
  components: ComponentProps<typeof ThreadPrimitive.MessageByIndex>['components']
  /** The turn's messages, by id. Ids, not positions: older history loading in front of a turn
   *  moves every position after it, and a row addressed by position was rebuilt on each load. */
  ids: readonly string[]
}

interface ResponseRow {
  id: string
  role: string
  hasText: boolean
  rows: number[]
  /** A self-improvement review notice (SystemMessage's `review:` row). */
  review?: boolean
  /** A prompt's voice turn id: the turn its spoken lines (`VoiceSpokenLines`) belong to. A
   *  voice-aside row's is its turn's, with `voiceAsides` counting it among that turn's asides. */
  voiceTurn?: string
  voiceAsides?: number
}

interface ResponseSection {
  key: string
  ids: string[]
  assistantIds: string[]
  /** The durable rows the section's messages stand for. */
  rows: number[]
  response: boolean
  /** The user row the response answers, which times its work. */
  promptId?: string
  /** A run of self-improvement review notices. */
  review?: boolean
  voiceTurn?: string
  voiceAsides?: number
}

type ThreadMessages = readonly (GroupMessage & { id: string })[]

const messagesById = new WeakMap<ThreadMessages, Map<string, ThreadMessages[number]>>()

/** One id index per message list, shared by every row that reads that list. */
function messageById(messages: ThreadMessages, id: string) {
  let index = messagesById.get(messages)

  if (!index) {
    index = new Map(messages.map(message => [message.id, message]))
    messagesById.set(messages, index)
  }

  return index.get(id)
}

const isVoiceAside = (message: GroupMessage) => message.role === 'user' && message.metadata?.custom?.voiceAside === true

/**
 * The voice turn a user row's spoken lines belong to: a prompt's own, or, for a voice-aside row
 * (words said to Voice Chat while a turn worked), the turn it was said into and how many of its
 * asides this one makes it (`VoiceSpokenLine.asides`). Walks back only from an aside row.
 */
function voiceSlot(messages: ThreadMessages, message: ThreadMessages[number]) {
  if (!isVoiceAside(message)) {
    return { voiceTurn: voiceTurnId(message.id, message.metadata?.custom?.submissionId) }
  }

  let asides = 0

  for (let index = messages.indexOf(message); index >= 0; index -= 1) {
    const row = messages[index]!

    if (row.role !== 'user') {
      continue
    }

    if (!isVoiceAside(row)) {
      return { voiceAsides: asides, voiceTurn: voiceTurnId(row.id, row.metadata?.custom?.submissionId) }
    }

    asides += 1
  }

  return {}
}

const sameIds = (a: readonly string[], b: readonly string[]) =>
  a === b || (a.length === b.length && a.every((id, index) => id === b[index]))

interface CachedResponseSignature {
  messages: readonly (ThreadMessages[number] | undefined)[]
  receipted: readonly (readonly number[] | undefined)[]
  signature: string
}

const responseSignatureCache = new WeakMap<readonly string[], CachedResponseSignature>()

const sameArrayRefs = <T,>(a: readonly T[], b: readonly T[]): boolean =>
  a.length === b.length && a.every((item, index) => item === b[index])

/**
 * Keep message runtimes intact; only their visual container and footer are shared.
 *
 * memo() on the ids themselves: the list rebuilds its groups whenever the transcript changes
 * shape, and a turn whose own messages did not change must not re-render for it. With rows
 * addressed by position, every older page loading in front remounted each loaded reply (their keys
 * were positions), a freeze that grew with the transcript: 1s at 240 messages, 4s at 1,200.
 */
export const ResponseMessages = memo(
  function ResponseMessages({ components, ids }: ResponseMessagesProps) {
    // Captions are kept per chat (a branch shares its parent's prompt ids, not its stored id).
    const chatId = useStore(useSessionView().$transcriptStoredId)
    const rowKeys = use(TranscriptRowKeysContext)
    const signature = useAuiState(s => {
      const receipted = receiptRows(s.thread.messages, message => responseMessageRole(message) === 'user')
      const resolved = ids.map(id => messageById(s.thread.messages, id))
      const rowReceipts = ids.map(id => receipted.get(id))
      const hasVoiceAside = resolved.some(message => message !== undefined && isVoiceAside(message))
      const cached = !hasVoiceAside ? responseSignatureCache.get(ids) : undefined

      if (cached && sameArrayRefs(cached.messages, resolved) && sameArrayRefs(cached.receipted, rowReceipts)) {
        return cached.signature
      }

      const next = JSON.stringify(
        ids.flatMap((id, index) => {
          const message = resolved[index]

          // A history replacement can notify this row before its parent updates ids.
          return message
            ? [
                {
                  id,
                  role: responseMessageRole(message),
                  hasText: contentHasVisibleText(message.content),
                  rows: [...renderedRowIds(message), ...(rowReceipts[index] ?? [])],
                  ...(message.role === 'system' &&
                    REVIEW_NOTICE_RE.test(messageContentText(message.content)) && { review: true }),
                  ...(message.role === 'user' && voiceSlot(s.thread.messages, message))
                }
              ]
            : []
        })
      )

      if (!hasVoiceAside) {
        responseSignatureCache.set(ids, { messages: resolved, receipted: rowReceipts, signature: next })
      }

      return next
    })

    const sections = useMemo(() => {
      const rows = JSON.parse(signature) as ResponseRow[]
      const result: ResponseSection[] = []
      let promptId: string | undefined

      for (const row of rows) {
        if (row.role === 'user') {
          promptId = row.id
        }

        const response = row.role === 'assistant' || row.role === 'background'
        const previous = result.at(-1)

        // Back-to-back review notices share one line (ReviewNoteGroup), like responses share a section.
        const section: ResponseSection =
          (response && previous?.response) || (row.review && previous?.review)
            ? previous!
            : {
                key: row.id,
                ids: [],
                assistantIds: [],
                rows: [],
                response,
                promptId,
                review: row.review,
                voiceAsides: row.voiceAsides,
                voiceTurn: row.voiceTurn
              }

        if (section !== previous) {
          result.push(section)
        }

        section.ids.push(row.id)
        section.rows.push(...row.rows)

        if (row.role === 'assistant' && row.hasText) {
          section.assistantIds.push(row.id)
        }
      }

      return result
    }, [signature])

    // Voice Chat's spoken lines (not its answer) sit under the prompt (or the voice aside) they
    // followed, and the ones said after the answer close the turn.
    const voiceTurnOf = (section: ResponseSection) =>
      section.voiceTurn && chatId ? voiceTurnKey(chatId, section.voiceTurn) : null

    const voiceTurns = sections.flatMap(section => {
      const turn = voiceTurnOf(section)

      return turn ? [{ asides: section.voiceAsides, turn }] : []
    })

    return [
      ...sections.map(section =>
        section.response ? (
          <ResponseMessageIds.Provider key={section.key} value={section.assistantIds}>
            <TurnWorkSection ids={section.ids} promptId={section.promptId} rows={section.rows}>
              {section.ids.map(id => (
                <ImageBubbleContext key={id} value={rowKeys.keyFor(id)}>
                  <ThreadPrimitive.Unstable_MessageById components={components} messageId={id} />
                </ImageBubbleContext>
              ))}
            </TurnWorkSection>
          </ResponseMessageIds.Provider>
        ) : section.review && section.ids.length > 1 ? (
          <ReviewNoteGroup components={components} ids={section.ids} key={section.key} />
        ) : (
          <Fragment key={section.key}>
            <ThreadPrimitive.Unstable_MessageById components={components} messageId={section.ids[0]!} />
            {voiceTurnOf(section) && (
              <VoiceSpokenLines asides={section.voiceAsides} placement="work" turnId={voiceTurnOf(section)!} />
            )}
          </Fragment>
        )
      ),
      ...voiceTurns.map(({ asides, turn }) => (
        <VoiceSpokenLines asides={asides} key={`voice-after:${turn}:${asides ?? 0}`} placement="after" turnId={turn} />
      ))
    ]
  },
  (previous, next) => previous.components === next.components && sameIds(previous.ids, next.ids)
)

/** One turn's fold inside a response section. */
export interface StretchWorkFold extends TurnWorkFold {
  /** The turn's place in the section, counting every turn with rows: its open state's lasting identity. Live
   *  bubbles and the stored rows that replace them carry different ids, but the same turns in order. */
  ordinal: number
}

/** The "Worked for" line of one run that made calls. */
interface WorkLine {
  /** The run's only piece of work, which its line then names. With notes or thoughts around it, it reads "Worked for". */
  action?: TurnWorkAction
  /** The reader's open state: the response, the turn in it, the line in that turn. Live and stored rows agree on all three. */
  disclosureId: string
  run: TurnWorkRun
}

function workLines(folds: readonly StretchWorkFold[], responseId: string): WorkLine[] {
  return folds.flatMap((fold, index) => {
    // The first line keeps the response's own id (an earlier open state still applies).
    const turnId = index ? `${responseId}:turn-${fold.ordinal}` : responseId
    let calls = 0

    return fold.runs
      .filter(run => run.calls > 0)
      .map((run, nth) => {
        const [action, ...others] = fold.actions.slice(calls, (calls += run.calls))

        return {
          ...(others.length || run.mixed ? {} : { action }),
          disclosureId: nth ? `${turnId}:run-${nth}` : turnId,
          run
        }
      })
  })
}

/** The notes those lines hold. A run without calls has no line, so what was written in it stays in view. */
function lineNotes(folds: readonly StretchWorkFold[]): TurnWorkNotes {
  const notes: Record<string, number[]> = {}

  for (const run of folds.flatMap(fold => fold.runs).filter(({ calls }) => calls > 0)) {
    for (const [id, at] of Object.entries(run.notes)) {
      ;(notes[id] ??= []).push(...at)
    }
  }

  return notes
}

interface CachedTurnWorkRow {
  content: GroupMessage['content']
  custom: NonNullable<GroupMessage['metadata']>['custom']
  id: string
  row: TurnWorkRow
}

// Settled assistant messages keep their object identity while later turns stream tokens;
// caching their extracted work row avoids recomputing tool summaries and delegate rows on
// every token tick for every prior response in the transcript.
const settledWorkRowCache = new WeakMap<GroupMessage, CachedTurnWorkRow>()

function cachedTurnWorkRow(id: string, message: GroupMessage): TurnWorkRow {
  const custom = message.metadata?.custom
  const cached = settledWorkRowCache.get(message)

  if (cached && cached.id === id && cached.content === message.content && cached.custom === custom) {
    return cached.row
  }

  const row = turnWorkRow(id, Array.isArray(message.content) ? message.content : [], custom)
  settledWorkRowCache.set(message, { content: message.content, custom, id, row })

  return row
}
/**
 * A response section's folds, one per turn, as a JSON signature ('' when nothing
 * folds). Pure, so the hook below and its tests read the same rule.
 *
 * A background delivery (an async delegation result, a background process
 * notice) joins the section, but the turn it wakes is new work. Each stretch
 * between deliveries folds on its own and gets its own "Worked for" lines where
 * its work was, so the answer written before a delivery stays visible, and a
 * woken turn stopped before it wrote anything (a message sent to interrupt it)
 * still shows the work it did. A reply behind a hidden prompt
 * (ChatMessage.afterHiddenPrompt) starts a stretch the same way: its prompt
 * draws no row, but it is another turn.
 */
export function responseTurnWorkFoldSignature(
  messages: ThreadMessages,
  ids: readonly string[],
  promptId?: string,
  tail?: string
): string {
  const stretches: { rows: TurnWorkRow[]; start?: GroupMessage }[] = [
    { rows: [], start: promptId ? messageById(messages, promptId) : undefined }
  ]

  for (const id of ids) {
    const message = messageById(messages, id)

    if (message && responseMessageRole(message) === 'background') {
      stretches.push({ rows: [], start: message })

      continue
    }

    if (!message || message.role !== 'assistant') {
      continue
    }

    // Live, nothing folds: every thought and tool call stays its own row.
    if (id === tail || message.status?.type === 'running') {
      return ''
    }

    // A delivery row already opened this turn's stretch (stored history draws the wake's notice).
    if (message.metadata?.custom?.afterHiddenPrompt === true && stretches.at(-1)!.rows.length) {
      stretches.push({ rows: [], start: message })
    }

    stretches.at(-1)!.rows.push(cachedTurnWorkRow(id, message))

    // Only the settled reply carries a receipt. Even a viewer that missed the next
    // message.start must not fold this answer into the next turn's work.
    if (Array.isArray(message.metadata?.custom?.turnRowIds)) {
      stretches.push({ rows: [] })
    }
  }

  // Only turns with rows count: back-to-back deliveries open empty stretches live and stored history
  // need not draw alike.
  const folds: StretchWorkFold[] = stretches
    .filter(({ rows }) => rows.length)
    .flatMap(({ rows, start }, ordinal) => {
      const fold = turnWorkFold(rows, finiteSeconds(start?.metadata?.custom?.timelineTimestamp))

      return fold ? [{ ...fold, ordinal }] : []
    })

  return folds.length ? JSON.stringify(folds) : ''
}

/**
 * Where a response's finished work ends, as one value that changes only when
 * the fold would: the turn settling, a part arriving, a time landing. Its own
 * subscription, so a turn settling re-renders this container and never the
 * messages inside it (their elements come from the parent, unchanged).
 */
interface CachedFoldSignature {
  messages: readonly (ThreadMessages[number] | undefined)[]
  promptId: string | undefined
  promptMessage: ThreadMessages[number] | undefined
  signature: string
  tailInGroup: string | undefined
}

const foldSignatureCache = new WeakMap<readonly string[], CachedFoldSignature>()

/**
 * How many of a live response's messages, from its first, belong to turns that are over; 0 when none of it is
 * live, as the fold then reads it whole. A turn is over once it has its receipt or the next one began, at the
 * boundaries `responseTurnWorkFoldSignature` starts a stretch on. The turn being written never counts, however
 * finished its last text looks. Reads flags, never content: the count holds while tokens stream.
 */
function endedTurnMessages(messages: ThreadMessages, ids: readonly string[], tail?: string): number {
  let ended = 0

  for (const [index, id] of ids.entries()) {
    const message = messageById(messages, id)

    if (message && responseMessageRole(message) === 'background') {
      ended = index
    }

    if (message?.role !== 'assistant') {
      continue
    }

    const custom = message.metadata?.custom
    const receipted = Array.isArray(custom?.turnRowIds)

    if (custom?.afterHiddenPrompt === true) {
      ended = index
    }

    // Until a woken turn has a bubble, the answer before it is still the running thread's tail.
    if (message.status?.type === 'running' || (id === tail && !receipted)) {
      return ended
    }

    if (receipted) {
      ended = index + 1
    }
  }

  return tail === undefined ? 0 : ended
}

function useEndedTurnIds(ids: readonly string[]): readonly string[] {
  const count = useAuiState(s => {
    const tail = s.thread.isRunning ? s.thread.messages.at(-1)?.id : undefined

    return endedTurnMessages(s.thread.messages, ids, tail && ids.includes(tail) ? tail : undefined)
  })

  return useMemo(() => ids.slice(0, count), [count, ids])
}

/** `ended`: every turn of `ids` is over, even if its last message is still the running thread's tail. */
function useTurnWorkFolds(ids: readonly string[], promptId?: string, ended = false): readonly StretchWorkFold[] {
  const signature = useAuiState(s => {
    const runningTail = s.thread.isRunning && !ended ? s.thread.messages.at(-1)?.id : undefined
    const tailInGroup = runningTail && ids.includes(runningTail) ? runningTail : undefined
    const promptMessage = promptId ? messageById(s.thread.messages, promptId) : undefined
    const resolved = ids.map(id => messageById(s.thread.messages, id))
    const cached = foldSignatureCache.get(ids)

    if (
      cached &&
      cached.promptId === promptId &&
      cached.promptMessage === promptMessage &&
      cached.tailInGroup === tailInGroup &&
      sameArrayRefs(cached.messages, resolved)
    ) {
      return cached.signature
    }

    const next = responseTurnWorkFoldSignature(s.thread.messages, ids, promptId, tailInGroup)
    foldSignatureCache.set(ids, { messages: resolved, promptId, promptMessage, signature: next, tailInGroup })

    return next
  })

  return useMemo(() => (signature ? (JSON.parse(signature) as StretchWorkFold[]) : NO_FOLDS), [signature])
}

const NO_FOLDS: readonly StretchWorkFold[] = []

const BoundTurnWorkSummary = memo(function BoundTurnWorkSummary({
  line: { action, disclosureId, run },
  open
}: {
  line: WorkLine
  open: boolean
}) {
  const onFoldToggle = use(FoldToggleContext)

  const onToggle = useCallback(() => {
    onFoldToggle(!open)
    setToolDisclosureOpen(disclosureId, !open)
  }, [disclosureId, onFoldToggle, open])

  return (
    <TurnWorkSummary
      action={action}
      durationS={run.durationS}
      onToggle={onToggle}
      open={open}
      serviceToolNames={run.serviceToolNames}
      userDevice={run.userDevice}
    />
  )
})
/** Which of the given disclosures the reader opened, as one string that changes only when one of them does. */
function useOpenDisclosures(ids: readonly string[]): string {
  const key = ids.join('\n')
  const $open = useMemo(
    () =>
      computed($toolDisclosureStates, states =>
        key
          .split('\n')
          .map(id => (states[id] ? '1' : '0'))
          .join('')
      ),
    [key]
  )

  return useStore($open)
}

/** A response's container, and the lines its turns' finished work folds into (`turn-work-fold.tsx`). */
function TurnWorkSection({
  children,
  ids,
  promptId,
  rows
}: {
  /** One element per id, in order. */
  children: readonly ReactNode[]
  ids: readonly string[]
  promptId?: string
  rows: readonly number[]
}) {
  // The work log is the tool feed: with `display.tool_progress` off there is no
  // log to fold, and the calls the user still has to see stay where they are.
  const showToolActivity = useStore($showToolActivity)
  const workFolds = useTurnWorkFolds(ids, promptId)
  const folds = showToolActivity ? workFolds : NO_FOLDS
  // Nothing folds while a later turn of this response runs, but the answers before it are still answers.
  const endedFolds = useTurnWorkFolds(useEndedTurnIds(ids), promptId, true)
  const notes = useMemo(() => lineNotes(workFolds.length ? workFolds : endedFolds), [endedFolds, workFolds])
  // An opened fold stays open while the turn is re-read under other ids and
  // bubbles (`ResponseKeys`) and while the stored chat's runtime attaches: the
  // key is the response's lasting identity in the chat's stored session, plus
  // the line's place in it (`WorkLine`).
  const rowKeys = use(TranscriptRowKeysContext)
  const view = useSessionView()
  const transcriptStoredId = useStore(view.$transcriptStoredId)
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  // The selection names the stored chat before its runtime attaches; the transcript's own id after.
  const scope = transcriptStoredId || storedId || runtimeId || ''
  const responseId = `turn-work:${scope}:${responseKeys.key(
    scope,
    ids.map(id => rowKeys.keyFor(id)),
    rows
  )}`
  const lines = useMemo(() => workLines(folds, responseId), [folds, responseId])
  const open = useOpenDisclosures(useMemo(() => lines.map(line => line.disclosureId), [lines]))

  const summaryOwned = useMemo(
    () =>
      new Set(
        lines.flatMap(({ action }) => (action?.toolName === 'delegate_task' && action.tasks?.length ? [action.id] : []))
      ),
    [lines]
  )

  const { above, context } = useMemo(() => {
    const above = new Map<string, ReactNode>()
    const inside: Record<string, Record<number, ReactNode>> = {}
    const shown: Record<string, TurnWorkSpan[]> = {}
    const opened = new Set(lines.filter((_, index) => open[index] === '1').map(line => line.run))

    for (const run of folds.flatMap(fold => fold.runs)) {
      if (!run.calls || opened.has(run)) {
        for (const [id, span] of Object.entries(run.spans)) {
          ;(shown[id] ??= []).push(span)
        }
      }
    }

    for (const line of lines) {
      const { at, id, inside: between } = line.run
      const summary = <BoundTurnWorkSummary key={`turn-work-summary:${id}`} line={line} open={opened.has(line.run)} />

      // A run that opens its bubble draws above it: a bubble of nothing but folded work is hidden whole.
      if (between) {
        ;(inside[id] ??= {})[at] = summary
      } else {
        above.set(id, summary)
      }
    }

    return {
      above,
      context: folds.length
        ? {
            cutoffs: Object.assign({}, ...folds.map(fold => fold.cutoffs)),
            folded: opened.size < lines.length,
            lateAfter: Object.assign({}, ...folds.map(fold => fold.lateAfter)),
            lines: inside,
            notes,
            shown,
            summaryOwned
          }
        : null
    }
  }, [folds, lines, notes, open, summaryOwned])

  return (
    <TurnWorkNotesContext.Provider value={notes}>
      <TurnWorkFoldContext.Provider value={context}>
        <div className="flex min-w-0 flex-col gap-(--scaffold-block-gap)" data-slot="aui_response-group">
          {/* Keyed siblings, never wrappers: a line appearing beside a message must not remount it. */}
          {ids.flatMap((id, index) => [above.get(id), children[index]])}
        </div>
      </TurnWorkFoldContext.Provider>
    </TurnWorkNotesContext.Provider>
  )
}
