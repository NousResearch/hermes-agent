import { ThreadPrimitive, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type ComponentProps, createContext, Fragment, memo, type ReactNode, use, useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { documentPathKey, writtenDocumentPaths } from '@/lib/chat-messages/document-previews'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureOpen, setToolDisclosureOpen } from '@/store/tool-view'
import { voiceTurnId, voiceTurnKey } from '@/store/voice-spoken-lines'

import { contentHasVisibleText, messageContentText, PROCESS_NOTIFICATION_RE } from './content'
import { ReviewNoteGroup } from './review-note-group'
import { receiptRows, renderedRowIds, responseKeys, TranscriptRowKeysContext } from './row-keys'
import {
  finiteSeconds,
  type TurnWorkFold,
  turnWorkFold,
  TurnWorkFoldContext,
  type TurnWorkRow,
  turnWorkRow,
  TurnWorkSummary
} from './turn-work-fold'
import { VoiceSpokenLines } from './voice-spoken-lines'

interface GroupMessage {
  role: string
  content: unknown
  metadata?: { custom?: Record<string, unknown> }
  status?: { type: string }
}

/** Background deliveries continue the response without becoming human prompts. */
export function responseMessageRole(message: GroupMessage): string {
  const custom = message.metadata?.custom

  const background =
    message.role === 'system'
      ? Boolean(custom?.asyncResult || custom?.asyncResultKind)
      : message.role === 'user' && PROCESS_NOTIFICATION_RE.test(messageContentText(message.content))

  return background ? 'background' : message.role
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
    const signature = useAuiState(s => {
      const receipted = receiptRows(s.thread.messages, message => responseMessageRole(message) === 'user')

      return JSON.stringify(
        ids.flatMap(id => {
          const message = messageById(s.thread.messages, id)

          // A history replacement can notify this row before its parent updates ids.
          return message
            ? [
                {
                  id,
                  role: responseMessageRole(message),
                  hasText: contentHasVisibleText(message.content),
                  rows: [...renderedRowIds(message), ...(receipted.get(id) ?? [])],
                  ...(message.role === 'system' &&
                    REVIEW_NOTICE_RE.test(messageContentText(message.content)) && { review: true }),
                  ...(message.role === 'user' && voiceSlot(s.thread.messages, message))
                }
              ]
            : []
        })
      )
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
                <ThreadPrimitive.Unstable_MessageById components={components} key={id} messageId={id} />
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

/**
 * A response section's fold, as a JSON signature ('' when nothing folds). Pure,
 * so the hook below and its tests read the same rule.
 *
 * A background delivery (an async delegation result, a background process
 * notice) joins the section, but the turn it wakes is new work. Each stretch
 * between deliveries folds on its own, so the answer written before a delivery
 * stays visible, and the stretches share the section's one "Worked for" line.
 * A reply behind a hidden prompt (ChatMessage.afterHiddenPrompt) starts a
 * stretch the same way: its prompt draws no row, but it is another turn.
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

    if (message.metadata?.custom?.afterHiddenPrompt === true) {
      stretches.push({ rows: [], start: message })
    }

    stretches
      .at(-1)!
      .rows.push(turnWorkRow(id, Array.isArray(message.content) ? message.content : [], message.metadata?.custom))
  }

  const folds = stretches.flatMap(({ rows, start }) => {
    const fold = turnWorkFold(rows, finiteSeconds(start?.metadata?.custom?.timelineTimestamp))

    return fold ? [fold] : []
  })

  if (!folds.length) {
    return ''
  }

  const durations = folds.flatMap(fold => (fold.durationS === undefined ? [] : [fold.durationS]))

  const fold: TurnWorkFold = {
    cutoffs: Object.assign({}, ...folds.map(f => f.cutoffs)),
    lateAfter: Object.assign({}, ...folds.map(f => f.lateAfter)),
    userDevice: folds.some(f => f.userDevice),
    ...(durations.length ? { durationS: durations.reduce((sum, s) => sum + s, 0) } : {})
  }

  return JSON.stringify(fold)
}

/**
 * Where a response's finished work ends, as one value that changes only when
 * the fold would: the turn settling, a part arriving, a time landing. Its own
 * subscription, so a turn settling re-renders this container and never the
 * messages inside it (their elements come from the parent, unchanged).
 */
function useTurnWorkFold(ids: readonly string[], promptId?: string): null | TurnWorkFold {
  const signature = useAuiState(s =>
    responseTurnWorkFoldSignature(
      s.thread.messages,
      ids,
      promptId,
      s.thread.isRunning ? s.thread.messages.at(-1)?.id : undefined
    )
  )

  return useMemo(() => (signature ? (JSON.parse(signature) as TurnWorkFold) : null), [signature])
}

/** Keep the cards outside the work fold, where they stay available on older replies. */
function TurnDocumentPreviews({ ids }: { ids: readonly string[] }) {
  const signature = useAuiState(s => {
    if (s.thread.isRunning && ids.includes(s.thread.messages.at(-1)?.id ?? '')) {
      return ''
    }

    const paths = new Map<string, string>()
    for (const id of ids) {
      const message = messageById(s.thread.messages, id)
      if (message?.status?.type === 'running') {
        return ''
      }
      if (message?.role === 'assistant' && Array.isArray(message.content)) {
        for (const path of writtenDocumentPaths(message.content)) {
          paths.set(documentPathKey(path), path)
        }
      }
    }
    return paths.size ? JSON.stringify([...paths.values()]) : ''
  })
  const paths = useMemo(() => (signature ? (JSON.parse(signature) as string[]) : []), [signature])

  return paths.length ? (
    <div className="flex flex-wrap gap-2">
      {paths.map(path => (
        <PreviewAttachment document key={path} target={path} />
      ))}
    </div>
  ) : null
}

/** A response's container, and the line its finished work folds into (`turn-work-fold.tsx`). */
function TurnWorkSection({
  children,
  ids,
  promptId,
  rows
}: {
  children: ReactNode
  ids: readonly string[]
  promptId?: string
  rows: readonly number[]
}) {
  // The work log is the tool feed: with `display.tool_progress` off there is no
  // log to fold, and the calls the user still has to see stay where they are.
  const showToolActivity = useStore($showToolActivity)
  const workFold = useTurnWorkFold(ids, promptId)
  const fold = showToolActivity ? workFold : null
  // An opened fold stays open while the turn is re-read under other ids and
  // bubbles (`ResponseKeys`) and while the stored chat's runtime attaches: the
  // key is the response's lasting identity in the chat's stored session.
  const rowKeys = use(TranscriptRowKeysContext)
  const view = useSessionView()
  const transcriptStoredId = useStore(view.$transcriptStoredId)
  const storedId = useStore(view.$storedId)
  const runtimeId = useStore(view.$runtimeId)
  // The selection names the stored chat before its runtime attaches; the transcript's own id after.
  const scope = transcriptStoredId || storedId || runtimeId || ''
  const disclosureId = `turn-work:${scope}:${responseKeys.key(
    scope,
    ids.map(id => rowKeys.keyFor(id)),
    rows
  )}`
  const open = useStore($toolDisclosureOpen(disclosureId)) ?? false
  const folded = Boolean(fold) && !open

  const context = useMemo(
    () => (fold ? { cutoffs: fold.cutoffs, folded, lateAfter: fold.lateAfter } : null),
    [fold, folded]
  )

  return (
    <TurnWorkFoldContext.Provider value={context}>
      <div className="flex min-w-0 flex-col gap-(--scaffold-block-gap)" data-slot="aui_response-group">
        {fold && (
          <TurnWorkSummary
            durationS={fold.durationS}
            onToggle={() => setToolDisclosureOpen(disclosureId, !open)}
            open={open}
            userDevice={fold.userDevice}
          />
        )}
        {children}
        <TurnDocumentPreviews ids={ids} />
      </div>
    </TurnWorkFoldContext.Provider>
  )
}
