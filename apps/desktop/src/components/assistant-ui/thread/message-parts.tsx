import {
  type ReasoningMessagePartComponent,
  type TextMessagePartProps,
  type ToolCallMessagePartProps,
  useAui,
  useAuiState,
  useMessagePartReasoning,
  useMessagePartText
} from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type ComponentProps, type CSSProperties, type FC, type ReactNode, use, useEffect, useMemo, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { CatalogInstallTool } from '@/components/assistant-ui/catalog-install-tool'
import { ClarifyTool } from '@/components/assistant-ui/clarify'
import { ConnectorExecution, ConnectorTool } from '@/components/assistant-ui/connector-tool'
import { MarkdownText, MarkdownTextContent } from '@/components/assistant-ui/markdown-text'
import { McpSetupTool } from '@/components/assistant-ui/mcp-setup-tool'
import { SetupBeatTool } from '@/components/assistant-ui/setup-beat/setup-beat-tool'
import { setThemeCall } from '@/components/assistant-ui/theme-picker/args'
import { ThemeTool } from '@/components/assistant-ui/theme-picker/theme-tool'
import { AgentDeliveryNotice, deliveryTargetFromCommand } from '@/components/assistant-ui/thread/agent-delivery'
import { rememberDisclosure, rememberedDisclosure } from '@/components/assistant-ui/thread/reasoning-disclosure-memory'
import { TranscriptRowKeysContext } from '@/components/assistant-ui/thread/row-keys'
import { TimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { noteFolded, partFolded, TurnWorkFoldContext, workLineAt } from '@/components/assistant-ui/thread/turn-work-fold'
import { DelegateTool } from '@/components/assistant-ui/tool/delegate'
import { ToolFallback, ToolGroupSlot } from '@/components/assistant-ui/tool/fallback'
import { parseMaybeObject, toolCallBlocked, toolCallFailed } from '@/components/assistant-ui/tool/fallback-model'
import { formatElapsed, useElapsedSeconds, useMeasuredDuration } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { GeneratedImage } from '@/components/chat/generated-image-result'
import { SCAFFOLD_LABEL_CLASS, SCAFFOLD_META_CLASS, ScaffoldRow } from '@/components/chat/scaffold-row'
import { useI18n } from '@/i18n'
import { mcpTargets, toolLabels } from '@/lib/connector-tools'
import { generatedImageFromResult } from '@/lib/generated-images'
import { hasReadableReasoning, reasoningDisplayText } from '@/lib/reasoning-blocks'
import { isTodoToolName } from '@/lib/todos'
import { type CardToolName, isCardTool, isCardToolName } from '@/lib/tool-render-class'
import { useEnterAnimation } from '@/lib/use-enter-animation'
import { cn } from '@/lib/utils'
import { onboardingChatStore } from '@/store/onboarding-session'
import { $reasoningCollapsedByDefault, $showReasoning } from '@/store/reasoning-disclosure'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { useForcedTextDirection } from '@/store/text-direction'
import { $showToolActivity } from '@/store/tool-activity'

type TimelineToolCallProps = ToolCallMessagePartProps & { completedAt?: number; timestamp?: number }

// A call sealed without a result (turn stopped, completion event lost) is
// neither pending nor successful; only the generic row can say so.
const settledWithoutResult = ({ completedAt, result }: TimelineToolCallProps): boolean =>
  result === undefined && completedAt !== undefined

// HyperX Sun: each letter rides its own loop. Durations and delays are a fixed
// function of the letter index — never re-randomized — so a re-render resumes
// the same phase instead of flickering. Rendered under the One Dark theme's
// `.od-sun` keyframes; other themes leave the class inert.
const sunLetters = (label: string) =>
  Array.from(label).map((letter, index) => (
    <span
      aria-hidden="true"
      key={`${index}-${letter}`}
      style={
        {
          '--delay': `-${((index % 8) * 0.25).toFixed(2)}s`,
          '--d': `${(1.6 + (index % 8) * 0.19).toFixed(2)}s`
        } as CSSProperties
      }
    >
      {letter}
    </span>
  ))

const ImageGenerateTool: FC<TimelineToolCallProps> = props => {
  const { args, completedAt, result, timestamp } = props
  const aspectRatio = typeof args?.aspect_ratio === 'string' ? args.aspect_ratio : undefined

  // The image card owns successful generations. Failed or malformed results
  // still need the normal tool row: it extracts the error text and gives the
  // user an honest, expandable failure rather than silently dropping the call.
  if (settledWithoutResult(props) || (result !== undefined && !generatedImageFromResult(result))) {
    return <ToolFallback {...props} />
  }

  return (
    <div className="mt-1.5">
      <TimelineTimestamp className="mb-0.5 block" completedAt={completedAt} timestamp={timestamp} />
      <GeneratedImage aspectRatio={aspectRatio} result={result} />
    </div>
  )
}

const DelegateToolPart: FC<TimelineToolCallProps> = props => {
  // A call that failed outright dispatched nothing — there are no children to
  // list, only an error. The generic row extracts and expands it properly.
  //
  // The gateway carries that failure inside `result` (a rejected batch answers
  // `{"error": ...}`, never the top-level error that sets isError), so the body
  // has to be read too. Without it a rejected batch still listed one row per
  // goal it was handed — rows a sibling retry's live children then matched by
  // goal text, so the same subagents painted twice.
  if (toolCallFailed(props) || settledWithoutResult(props)) {
    return <ToolFallback {...props} />
  }

  return (
    <>
      <TimelineTimestamp className="mb-0.5 block" completedAt={props.completedAt} timestamp={props.timestamp} />
      <DelegateTool args={props.args} result={props.result} toolCallId={props.toolCallId} />
    </>
  )
}

const ClarifyToolPart: FC<TimelineToolCallProps> = props => {
  // Stopped on this question, never answered: history. ClarifyTool reads
  // the session's live clarify request, so a later turn's question would
  // otherwise paint onto this row as a second live card.
  if (settledWithoutResult(props)) {
    return <ToolFallback {...props} />
  }

  return (
    <>
      <TimelineTimestamp className="mb-0.5 block" completedAt={props.completedAt} timestamp={props.timestamp} />
      <ClarifyTool {...props} />
    </>
  )
}

const ThemeToolPart: FC<TimelineToolCallProps> = props => {
  if (settledWithoutResult(props)) {
    return <ToolFallback {...props} />
  }

  return (
    <>
      <TimelineTimestamp className="mb-0.5 block" completedAt={props.completedAt} timestamp={props.timestamp} />
      <ThemeTool {...props} />
    </>
  )
}

const SetupBeatToolPart: FC<TimelineToolCallProps> = props => {
  if (settledWithoutResult(props)) {
    return <ToolFallback {...props} />
  }

  return <SetupBeatTool {...props} />
}

const ConnectionsToolPart: FC<TimelineToolCallProps> = props =>
  mcpTargets(props.toolName, props.args).length > 0 ? <McpSetupTool {...props} /> : <ConnectorTool {...props} />

const TOOL_CARDS: Record<CardToolName, FC<TimelineToolCallProps>> = {
  clarify: ClarifyToolPart,
  delegate_task: DelegateToolPart,
  image_generate: ImageGenerateTool,
  manage_catalog: CatalogInstallTool,
  manage_connections: ConnectionsToolPart,
  set_theme: ThemeToolPart,
  setup_beat: SetupBeatToolPart
}

// A failure the user still has to see. The gateway's tool.complete carries the
// failure inside `result`, never as the top-level error that sets isError, so
// this reads the body like the run summary does. A non-zero exit_code counts
// too, matching the gateway's _tool_result_needs_user, which forwards terminal
// {output, exit_code: 1, error: null} even with display.tool_progress off. A
// refused call is not a failure (it never ran), but the user still has to read
// that it did not run, and a refused execute_code carries no exit_code.
const failedCallNeedsUser = (part: TimelineToolCallProps): boolean => {
  const exitCode = parseMaybeObject(part.result).exit_code

  return toolCallFailed(part) || toolCallBlocked(part) || (typeof exitCode === 'number' && exitCode !== 0)
}

const ChainToolFallback: FC<TimelineToolCallProps> = props => {
  const showToolActivity = useStore($showToolActivity)
  const summaryOwned = use(TurnWorkFoldContext)?.summaryOwned

  // A settled delegation is drawn by the turn's work summary, task by task.
  // The original card would list the same children a second time beside the
  // answer, so opening the summary never reveals it (`custom: true` in the
  // summary's own model).
  if (props.toolName === 'delegate_task' && summaryOwned?.has(props.toolCallId ?? '')) {
    return null
  }

  // todo parts are hoisted to a dedicated panel above the message content.
  if (isTodoToolName(props.toolName)) {
    return null
  }

  // An inter-agent delivery run through the terminal tool renders as the
  // compact "Messaged X" / "Message from X" notices, not a transcript row
  // (Grok-bots parity; the receiving side already renders notices via
  // AGENT_MESSAGE_RE). Non-delivery terminal calls fall through unchanged.
  if (props.toolName === 'terminal' && !props.isError && !settledWithoutResult(props)) {
    const command = typeof props.args?.command === 'string' ? props.args.command : ''

    if (deliveryTargetFromCommand(command)) {
      return <AgentDeliveryNotice {...props} />
    }
  }

  // A reaction's UI is the emoji landing on the bubble (message.reaction
  // event) — a "React To Message" tool block next to it would be the agent
  // narrating its own tapback. Failures still render so they're debuggable.
  if (props.toolName === 'react_to_message' && !props.isError) {
    return null
  }

  if (isCardToolName(props.toolName)) {
    const ToolCard = TOOL_CARDS[props.toolName]

    return <ToolCard {...props} />
  }

  // A reloaded transcript holds the model's own call: set_theme reached through the tool_call bridge.
  if (setThemeCall(props.toolName, props.args)) {
    return <ThemeToolPart {...props} />
  }

  if (toolLabels(props.args).length > 0) {
    return <ConnectorExecution {...props} />
  }

  // The tool feed (reads, searches, commands) follows display.tool_progress,
  // never show_reasoning. Cards, approvals, and failed calls the user must act
  // on remain regardless.
  if (!showToolActivity && !failedCallNeedsUser(props) && !isCardTool(props.toolName)) {
    return null
  }

  return <ToolFallback {...props} />
}

// Match the compact terminal/log viewers rather than the full thread's slack.
const PREVIEW_RELOCK_THRESHOLD_PX = 24

type TimelineTextPartProps = TextMessagePartProps & { completedAt?: number; timestamp?: number }

// Quoting is prose-only: the markdown surface carries the reply-content marker, not the message
// container that also wraps tool drawers, reasoning accordions and stopped/error notices.
const REPLY_CONTENT_CONTAINER_PROPS = { 'data-reply-content': '' } as ComponentProps<'div'>

const TimelineMarkdownText: FC<TimelineTextPartProps> = ({ completedAt, timestamp }) => {
  const { text } = useMessagePartText()
  const { query } = useAui().part
  const index = query && 'index' in query ? Number(query.index) : -1
  const messageId = useAuiState(s => s.message.id)
  const fold = use(TurnWorkFoldContext)
  // A run of work that opens with this note draws its "Worked for" line here.
  const line = workLineAt(fold, messageId, index, index)

  // assistant-ui adds an empty continuation after a tool starts. It is not
  // prose yet and must not create paragraph spacing above pending approvals.
  // A note written between steps folds with them once the turn settles; the
  // turn's final message never does (turn-work-fold.tsx).
  if (!text.trim() || noteFolded(fold, messageId, index)) {
    return line
  }

  return (
    <>
      {line}
      <TimelineTimestamp className="mb-0.5 block" completedAt={completedAt} timestamp={timestamp} />
      <MarkdownText containerProps={REPLY_CONTENT_CONTAINER_PROPS} />
    </>
  )
}

const ThinkingDisclosure: FC<{
  children: ReactNode
  completedAt?: number
  messageRunning?: boolean
  pending?: boolean
  /** One line of the thought itself, trailing the label so the row says what is being thought about. */
  snippet?: string
  timestamp?: number
  // Required: the block's duration is remembered against this key, so a
  // component that mounts after the block finished can still report it.
  timerKey: string
}> = ({ children, completedAt, messageRunning = false, pending = false, snippet, timestamp, timerKey }) => {
  const { t } = useI18n()
  const setupGuide = useStore($setupGuideOnboarding)
  const sessionId = useStore(useSessionView().$runtimeId)
  const onboardingChat = useStore(useMemo(() => onboardingChatStore(sessionId), [sessionId]))
  // Classic setup rests reasoning collapsed; redesigned chat follows the user's preference.
  const reasoningCollapsedByDefault = useStore($reasoningCollapsedByDefault) || (!setupGuide && onboardingChat)
  // `null` = no explicit user toggle yet. Live reasoning remains visible by
  // default, unless the user opts into the low-jitter collapsed presentation.
  const [userOpen, setUserOpenState] = useState<boolean | null>(() => rememberedDisclosure(timerKey).userOpen)
  const elapsed = useElapsedSeconds(pending, timerKey)
  const thoughtFor = useMeasuredDuration(pending, timerKey)
  const scrollRef = useRef<HTMLDivElement | null>(null)
  const contentRef = useRef<HTMLDivElement | null>(null)
  const enterRef = useEnterAnimation(messageRunning, timerKey)
  // A live preview that later settles must not unmount its body — that is the
  // "turn settled and everything jumped" shift. Latch that we showed one so
  // the clip stays. Groups that mount already complete (earlier thoughts in
  // a still-running turn) never latch, so they stay collapsed. The latch and
  // the reader's own toggle outlive a remount (the turn re-read under its
  // stored ids as it settles) through the block key.
  const [sawLivePreview, setSawLivePreview] = useState(() => rememberedDisclosure(timerKey).sawLivePreview)

  // Not while collapsed: a block that never showed a preview must not open when the preference lifts.
  if (pending && !sawLivePreview && !reasoningCollapsedByDefault) {
    setSawLivePreview(true)
  }

  useEffect(() => {
    if (sawLivePreview) {
      rememberDisclosure(timerKey, { sawLivePreview: true })
    }
  }, [sawLivePreview, timerKey])

  // The collapsed-by-default preference outranks the latch: it opts out of
  // live previews entirely, so there is nothing to hold open.
  const showPreview = !reasoningCollapsedByDefault && (pending || sawLivePreview)
  const open = userOpen ?? showPreview
  const isPreview = userOpen === null && showPreview

  const setUserOpen = (value: boolean) => {
    rememberDisclosure(timerKey, { userOpen: value })
    setUserOpenState(value)
  }

  // Three ways a finished block can report itself. With a measured duration it
  // says so, unless the timer's whole seconds round it to "0s" — accurate and
  // useless — in which case it just says it was quick. With no duration at all
  // it still has to read as finished; a turn that ended must not go on saying
  // "Thinking".
  let thoughtLabel = t.assistant.thread.thinking

  if (!pending) {
    if (thoughtFor === null) {
      thoughtLabel = t.assistant.thread.thought
    } else if (thoughtFor < 1) {
      thoughtLabel = t.assistant.thread.thoughtBriefly
    } else {
      thoughtLabel = t.assistant.thread.thoughtFor(formatElapsed(thoughtFor))
    }
  }

  // Follow new tokens until the user scrolls up to read earlier reasoning.
  useEffect(() => {
    if (!isPreview) {
      return
    }

    const el = scrollRef.current
    const content = contentRef.current

    if (!el || !content) {
      return
    }

    // Height-gated: the observer also fires when the container's WIDTH changes
    // (sidebar sash drag resizes every message), and pinning there forces a
    // scrollHeight read+write per preview per frame. Only actual content
    // growth needs the pin; the height rides the RO entry, reflow-free.
    let lastHeight = -1
    let following = true

    const trackScroll = () => {
      following = el.scrollHeight - el.scrollTop - el.clientHeight < PREVIEW_RELOCK_THRESHOLD_PX
    }

    const pin = (entries: readonly ResizeObserverEntry[]) => {
      const height = entries[entries.length - 1]?.borderBoxSize?.[0]?.blockSize ?? -1
      const grew = height < 0 || height > lastHeight
      lastHeight = height

      if (grew && following) {
        el.scrollTop = el.scrollHeight
      }
    }

    // No sync pin(): the observer's guaranteed initial delivery runs it with
    // layout already clean (still before paint), avoiding a forced reflow.
    const observer = new ResizeObserver(pin)
    observer.observe(content)
    el.addEventListener('scroll', trackScroll, { passive: true })

    return () => {
      observer.disconnect()
      el.removeEventListener('scroll', trackScroll)
    }
    // Re-run when the disclosure toggles so the observer attaches to the new
    // DOM after expand/collapse (refs are conditionally rendered on `open`).
  }, [isPreview, open])

  return (
    <div
      className="text-[length:var(--conversation-tool-font-size)] text-(--ui-text-tertiary)"
      data-conversation-scaffold=""
      data-slot="aui_thinking-disclosure"
      ref={enterRef}
    >
      <ScaffoldRow
        onToggle={() => setUserOpen(!open)}
        open={open}
        trailing={
          <span className="flex shrink-0 items-center gap-1.5">
            <TimelineTimestamp className={SCAFFOLD_META_CLASS} completedAt={completedAt} timestamp={timestamp} />
            {pending && <ActivityTimerText className={SCAFFOLD_META_CLASS} seconds={elapsed} />}
          </span>
        }
      >
        <span aria-label={thoughtLabel} className={cn(SCAFFOLD_LABEL_CLASS, 'shrink-0', pending && 'shimmer od-sun')}>
          {pending ? sunLetters(thoughtLabel) : thoughtLabel}
        </span>
        {snippet && !open && <ThinkingSnippet live={pending} snippet={snippet} />}
      </ScaffoldRow>
      {open && (
        <div
          className={cn(
            // Body sits flush with the "Thinking" header — no left indent —
            // and inherits the disclosure-level opacity fade defined in
            // styles.css (~0.67 at rest, 1 on hover/focus). overflow-auto so
            // the max-h-40 preview is a real scroller, not a clip.
            // Even a body that fits must hand vertical input to the thread.
            'mt-0.5 w-full min-w-0 max-w-full overflow-auto overscroll-x-contain overscroll-y-auto wrap-anywhere pb-1',
            isPreview && 'max-h-40'
          )}
          data-slot="aui_thinking-body"
          ref={scrollRef}
        >
          <div ref={contentRef}>{children}</div>
        </div>
      )}
    </div>
  )
}

// Live, the snippet is the newest words: clip the row's START, not its end, so a narrow pane still
// shows the tokens that just arrived (rtl box, ltr-isolated text).
const ThinkingSnippet: FC<{ live: boolean; snippet: string }> = ({ live, snippet }) => (
  <span
    className={cn(SCAFFOLD_LABEL_CLASS, 'min-w-0 truncate')}
    data-slot="aui_thinking-snippet"
    dir={live ? 'rtl' : undefined}
  >
    {live ? <bdi dir="ltr">{snippet}</bdi> : snippet}
  </span>
)

// Self-gate "Thinking…" on this message's own reasoning parts. Reading
// `thread.isRunning` directly would flicker shimmer/timer on every old
// assistant whenever the external-store runtime clears+reimports its
// repository (one ref-identity bump per streaming delta).
const ReasoningAccordionGroup: FC<{ children?: ReactNode; endIndex: number; startIndex: number }> = ({
  children,
  endIndex,
  startIndex
}) => {
  const showReasoning = useStore($showReasoning)
  const messageId = useAuiState(s => s.message.id)
  // The turn's list key, not its id: settling re-reads the turn under its stored
  // ids, and the block's measured duration and played entrance must carry over.
  const messageKey = use(TranscriptRowKeysContext).keyFor(messageId)
  // Row ids are per profile database, so the block's registries key on the session too.
  const runtimeId = useStore(useSessionView().$runtimeId)
  const messageRunning = useAuiState(s => s.message.status?.type === 'running')

  const pending = useAuiState(
    s =>
      s.thread.isRunning &&
      s.message.status?.type === 'running' &&
      s.message.parts
        .slice(Math.max(0, startIndex), endIndex + 1)
        .some(p => p?.type === 'reasoning' && p.status?.type !== 'complete')
  )

  // A reasoning group with no readable text is pure noise — drop the whole
  // "Thinking" disclosure rather than leave an empty header eating a row. This
  // applies live too: encrypted/spinner-coerced reasoning (Opus reasoning max)
  // never carries visible text, and the bottom-of-thread loader already signals
  // "thinking", so an empty header is never wanted. Real reasoning surfaces the
  // instant its first token lands. Readable is what the body renders: a part
  // holding only `<think>` tags or zero-width characters would expand to nothing.
  const [readReasoning] = useState(createReasoningReader)
  const hasContent = useAuiState(s => readReasoning(s.message.parts, startIndex, endIndex).readable)

  const timestamp = useAuiState(s =>
    s.message.parts.slice(Math.max(0, startIndex), endIndex + 1).reduce<number | undefined>((earliest, part) => {
      const value = part.type === 'reasoning' ? (part as { timestamp?: number }).timestamp : undefined

      return value === undefined ? earliest : earliest === undefined ? value : Math.min(earliest, value)
    }, undefined)
  )

  const completedAt = useAuiState(s =>
    s.message.parts.slice(Math.max(0, startIndex), endIndex + 1).reduce<number | undefined>((latest, part) => {
      const value = part.type === 'reasoning' ? (part as { completedAt?: number }).completedAt : undefined

      return value === undefined ? latest : latest === undefined ? value : Math.max(latest, value)
    }, undefined)
  )

  // Live, the newest line of the thought; settled, its opening line.
  const snippet = useAuiState(s => readReasoning(s.message.parts, startIndex, endIndex).snippet(pending))

  const fold = use(TurnWorkFoldContext)
  // A run of work that opens with this thought draws its "Worked for" line here.
  const line = workLineAt(fold, messageId, startIndex, endIndex)

  if (!hasContent || !showReasoning || partFolded(fold, messageId, startIndex)) {
    return line
  }

  return (
    <>
      {line}
      {/* Keyed per block, not per message: the timer registry hands every caller
          of a key the same origin, so a turn that thinks three separate times used
          to measure the second and third blocks from the first one's start and
          report the running total as each block's duration. */}
      <ThinkingDisclosure
        completedAt={completedAt}
        messageRunning={messageRunning}
        pending={pending}
        snippet={snippet}
        timerKey={`reasoning:${runtimeId ?? ''}:${messageKey}:${startIndex}`}
        timestamp={timestamp}
      >
        {children}
      </ThinkingDisclosure>
    </>
  )
}

const SNIPPET_MAX_CHARS = 160

const graphemes = new Intl.Segmenter(undefined, { granularity: 'grapheme' })

// At most `max` UTF-16 units from one end, cut between graphemes: a plain slice can split a
// surrogate pair (an emoji, a rare CJK character) and leave a lone half in the snippet. Only a
// window a little wider than the cut is segmented, never the whole line: this runs per streamed
// token. The window's far edge may split a cluster, but that piece always lies past the cut.
const CLIP_WINDOW_SLACK = 32

function clipGraphemes(text: string, max: number, end: 'head' | 'tail'): string {
  if (end === 'head') {
    let cut = 0

    for (const { index, segment } of graphemes.segment(text.slice(0, max + CLIP_WINDOW_SLACK))) {
      if (index + segment.length > max) {
        break
      }

      cut = index + segment.length
    }

    return text.slice(0, cut)
  }

  const window = text.slice(Math.max(0, text.length - max - CLIP_WINDOW_SLACK))

  for (const { index } of graphemes.segment(window)) {
    if (window.length - index <= max) {
      return window.slice(index)
    }
  }

  return ''
}


/** One readable line of reasoning: markdown markers stripped. Settled, the opening of its first
 *  line; live, the TAIL of its newest line, so a model reasoning in one long paragraph visibly
 *  moves as tokens stream instead of freezing on that paragraph's first words. */
export function reasoningSnippet(text: string, live: boolean): string {
  const lines = text
    .split('\n')
    .map(line =>
      line
        .replace(/^[\s#>*\-•]+/, '')
        .replace(/[*_`]+/g, '')
        .trim()
    )
    .filter(hasReadableReasoning)

  const line = (live ? lines.at(-1) : lines[0]) ?? ''

  if (line.length <= SNIPPET_MAX_CHARS) {
    return line
  }

  if (!live) {
    return `${clipGraphemes(line, SNIPPET_MAX_CHARS, 'head')}…`
  }

  // Start the tail on a word boundary when one is near, never mid-word.
  const tail = clipGraphemes(line, SNIPPET_MAX_CHARS, 'tail')
  const boundary = tail.search(/\s\S/)

  return `…${boundary >= 0 && boundary < 24 ? tail.slice(boundary + 1) : tail}`
}

interface ReasoningSummary {
  readable: boolean
  snippet: (live: boolean) => string
}

function summarizeReasoning(texts: readonly string[]): ReasoningSummary {
  const display = texts.map(reasoningDisplayText)
  const snippets = new Map<boolean, string>()

  return {
    readable: texts.some(hasReadableReasoning),
    snippet: live => {
      const known = snippets.get(live)

      if (known !== undefined) {
        return known
      }

      const made = reasoningSnippet(display.join('\n'), live)
      snippets.set(live, made)

      return made
    }
  }
}

/** One group's reasoning summary, redone only when one of its texts changes. Every mounted group's
 *  selectors run on every thread store update (a reply's tool row, a model switch, a draft write),
 *  so redoing the cleaning and grapheme clipping there grew each update with the scrollback. The
 *  text is the key, not the part object: the runtime may hand out a new part for unchanged text. */
export function createReasoningReader() {
  let texts: string[] = []
  let summary = summarizeReasoning(texts)

  return (
    parts: readonly { readonly text?: unknown; readonly type?: string }[],
    startIndex: number,
    endIndex: number
  ): ReasoningSummary => {
    const next = parts
      .slice(Math.max(0, startIndex), endIndex + 1)
      .map(part => (part?.type === 'reasoning' && typeof part.text === 'string' ? part.text : ''))

    if (next.length !== texts.length || next.some((text, index) => text !== texts[index])) {
      texts = next
      summary = summarizeReasoning(next)
    }

    return summary
  }
}

// Read the part from context, same contract as MarkdownText's
// useMessagePartText — the reasoning-only smoothing wrapper (removed) stalled
// the char-reveal at empty, blanking the widget.
const ReasoningTextPart: ReasoningMessagePartComponent = () => {
  const { status, text } = useMessagePartReasoning()
  const messageRunning = useAuiState(s => s.message.status?.type === 'running')

  // The group above already hides grouped parts; this covers a Reasoning part
  // rendered without a ReasoningGroup wrapper (assistant-ui drops the group
  // when a ChainOfThought component is registered).
  const showReasoning = useStore($showReasoning)
  const textDirection = useForcedTextDirection()

  if (!showReasoning) {
    return null
  }

  return (
    <MarkdownTextContent
      containerClassName="text-xs leading-snug text-muted-foreground/85"
      containerProps={{ 'data-slot': 'aui_reasoning-text' } as ComponentProps<'div'>}
      isRunning={status.type === 'running' || messageRunning}
      scratchpad
      text={reasoningDisplayText(text)}
      textDirection={textDirection}
    />
  )
}

// Module-level constant so the `components` prop on `MessagePrimitive.Parts`
// has a stable identity across renders. Without this every AssistantMessage
// render would create a fresh `components` object, invalidating the memo on
// `MessagePrimitivePartByIndex` and forcing every tool/reasoning child to
// re-render on every streaming delta. Memo invalidation alone doesn't
// remount, but combined with the previous ToolFallback group-swap it was a
// big chunk of the per-delta work.
export const MESSAGE_PARTS_COMPONENTS = {
  Reasoning: ReasoningTextPart,
  ReasoningGroup: ReasoningAccordionGroup,
  Text: TimelineMarkdownText,
  ToolGroup: ToolGroupSlot,
  tools: { Fallback: ChainToolFallback }
} as const
