import { ThreadPrimitive, useAuiState, useThreadRuntime } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import {
  type ComponentProps,
  createContext,
  memo,
  type ReactNode,
  use,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { useSessionView } from '@/app/chat/session-view'
import {
  type ActivityFilter,
  type ActivityTraceStep,
  buildActivityTraceMarkdown,
  buildActivityTraceStep,
  mergeTurnActivityOverviews
} from '@/components/assistant-ui/tool/activity-stages'
import type { ToolPart } from '@/components/assistant-ui/tool/fallback-model'
import { writeClipboardText } from '@/lib/clipboard'
import { isSilentTool } from '@/lib/tool-render-class'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureOpen, setToolDisclosureOpen } from '@/store/tool-view'

import { contentHasVisibleText, messageContentText, PROCESS_NOTIFICATION_RE } from './content'
import { receiptRows, renderedRowIds, responseKeys, TranscriptRowKeysContext } from './row-keys'
import {
  ActivityControlContext,
  finiteSeconds,
  type TurnWorkFold,
  turnWorkFold,
  TurnWorkFoldContext,
  type TurnWorkRow,
  turnWorkRow,
  TurnWorkSummary
} from './turn-work-fold'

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
                  rows: [...renderedRowIds(message), ...(receipted.get(id) ?? [])]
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

        const section: ResponseSection =
          response && previous?.response
            ? previous
            : { key: row.id, ids: [], assistantIds: [], rows: [], response, promptId }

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

    return sections.map(section =>
      section.response ? (
        <ResponseMessageIds.Provider key={section.key} value={section.assistantIds}>
          <TurnWorkSection ids={section.ids} promptId={section.promptId} rows={section.rows}>
            {section.ids.map(id => (
              <ThreadPrimitive.Unstable_MessageById components={components} key={id} messageId={id} />
            ))}
          </TurnWorkSection>
        </ResponseMessageIds.Provider>
      ) : (
        <ThreadPrimitive.Unstable_MessageById components={components} key={section.key} messageId={section.ids[0]!} />
      )
    )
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
  const overviews = folds.flatMap(fold => (fold.overview ? [fold.overview] : []))
  const mergedOverview = mergeTurnActivityOverviews(overviews)

  const fold: TurnWorkFold = {
    cutoffs: Object.assign({}, ...folds.map(f => f.cutoffs)),
    lateAfter: Object.assign({}, ...folds.map(f => f.lateAfter)),
    ...(mergedOverview ? { overview: mergedOverview } : {}),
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
  const [activeFilter, setActiveFilter] = useState<ActivityFilter | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchMatchCount, setSearchMatchCount] = useState<number | undefined>(undefined)
  const [stagesCommand, setStagesCommand] = useState<{ open: boolean; seq: number } | null>(null)
  const allStagesCollapsed = Boolean(stagesCommand && !stagesCommand.open)
  const groupRef = useRef<HTMLDivElement>(null)
  const effectiveFilter = fold && open ? activeFilter : null
  const effectiveQuery = fold && open ? searchQuery : ''
  const folded = Boolean(fold) && !open

  useEffect(() => {
    if (!effectiveQuery.trim()) {
      setSearchMatchCount(undefined)

      return
    }

    const container = groupRef.current

    if (!container) {
      return
    }

    setSearchMatchCount(container.querySelectorAll('[data-tool-row], [data-slot="aui_thinking-disclosure"]').length)
  }, [effectiveQuery, effectiveFilter, open])

  const context = useMemo(
    () => (fold ? { cutoffs: fold.cutoffs, folded, lateAfter: fold.lateAfter } : null),
    [fold, folded]
  )

  const activityControl = useMemo(
    () => ({ filter: effectiveFilter, query: effectiveQuery, stagesCommand }),
    [effectiveFilter, effectiveQuery, stagesCommand]
  )

  const handleToggleAllStages = useCallback(() => {
    setStagesCommand(cmd => ({ open: cmd ? !cmd.open : false, seq: (cmd?.seq ?? 0) + 1 }))
  }, [])

  const handleToggleSummary = useCallback(() => {
    if (open) {
      setActiveFilter(null)
      setSearchQuery('')
    }

    setToolDisclosureOpen(disclosureId, !open)
  }, [disclosureId, open])

  const threadRuntime = useThreadRuntime()
  const handleCopyTrace = useCallback(async () => {
    const messages = threadRuntime.getState().messages
    const steps: ActivityTraceStep[] = []

    for (const id of ids) {
      const message = messageById(messages, id)

      if (!message || message.role !== 'assistant' || !Array.isArray(message.content)) {
        continue
      }

      for (const part of message.content) {
        if (part?.type === 'tool-call' && !isSilentTool(part.toolName ?? '')) {
          steps.push(buildActivityTraceStep(part as ToolPart))
        }
      }
    }

    const markdown = buildActivityTraceMarkdown(fold?.durationS, fold?.overview, steps)

    await writeClipboardText(markdown)
  }, [fold?.durationS, fold?.overview, ids, threadRuntime])

  return (
    <TurnWorkFoldContext.Provider value={context}>
      <ActivityControlContext.Provider value={activityControl}>
        <div
          className="flex min-w-0 flex-col gap-(--scaffold-block-gap)"
          data-activity-expanded={fold && open ? '' : undefined}
          data-slot="aui_response-group"
          ref={groupRef}
        >
          {fold && (
            <TurnWorkSummary
              activeFilter={effectiveFilter}
              allStagesCollapsed={allStagesCollapsed}
              durationS={fold.durationS}
              onCopyTrace={handleCopyTrace}
              onFilterChange={setActiveFilter}
              onSearchChange={setSearchQuery}
              onToggle={handleToggleSummary}
              onToggleAllStages={fold.overview?.hasSubgroups ? handleToggleAllStages : undefined}
              open={open}
              overview={fold.overview}
              searchMatchCount={searchMatchCount}
              searchQuery={effectiveQuery}
              userDevice={fold.userDevice}
            />
          )}
          {Boolean(effectiveQuery.trim()) && searchMatchCount === 0 && (
            <div className="activity-log-empty-search" data-slot="activity-empty-search">
              <span>No steps match &ldquo;{effectiveQuery.trim()}&rdquo;</span>
              <button className="activity-log-filter-clear" onClick={() => setSearchQuery('')} type="button">
                Clear
              </button>
            </div>
          )}
          {children}
        </div>
      </ActivityControlContext.Provider>
    </TurnWorkFoldContext.Provider>
  )
}
