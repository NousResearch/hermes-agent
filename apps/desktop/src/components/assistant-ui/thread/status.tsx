import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, useEffect, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import {
  activitySignature,
  lastPartIsSettledTool,
  resolveWaitStatus,
  tailContent,
  TOOL_QUIET_S,
  toolNarratesWait,
  toolsAbove,
  TURN_QUIET_S,
  type WaitPhaseKind
} from '@/components/assistant-ui/thread/turn-activity'
import { toolDraftingLabel } from '@/components/assistant-ui/tool/run-summary'
import { useElapsedSeconds } from '@/components/chat/activity-timer'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { SCAFFOLD_LABEL_CLASS } from '@/components/chat/scaffold-row'
import { Codicon } from '@/components/ui/codicon'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import { Skeleton } from '@/components/ui/skeleton'
import { StatusPulse } from '@/components/ui/status-pulse'
import { getLocalModelsStatus } from '@/hermes'
import { type Translations, useI18n } from '@/i18n'
import { displayModelName } from '@/lib/model-status-label'
import { cn } from '@/lib/utils'
import { sessionBackgroundResume } from '@/store/background-delegation'
import { sessionCompacting } from '@/store/compaction'
import { $hudMode } from '@/store/hud'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { sessionAwaitingInput, sessionComputerUseApprovalPending } from '@/store/prompts'
import {
  parseModelLoadWait,
  parseNetworkWait,
  sessionFinishing,
  sessionModelThinking,
  sessionProviderWait
} from '@/store/provider-wait'
import { $showReasoning } from '@/store/reasoning-disclosure'
import { $currentModel, $currentProvider } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import { DRAFT_START_GRACE_MS, type DraftingTool, sessionDraftingTool } from '@/store/tool-drafting'
import type { LocalModelLoadProgress } from '@/types/hermes'

// A status line is scaffolding like any other — "Preparing edit…" while the model
// drafts a call is the same kind of line as "Explored 3 files" once it has run,
// and reads as one continuous column only if it shares their type and colour.
const StatusRow: FC<{ children: ReactNode; label: string } & React.ComponentPropsWithoutRef<'div'>> = ({
  children,
  label,
  className,
  ...rest
}) => (
  <div
    aria-label={label}
    aria-live="polite"
    className={cn(
      'flex min-w-0 max-w-full items-center gap-1.5 self-start leading-(--conversation-line-height)',
      'text-(--conversation-scaffold-text)',
      className
    )}
    data-conversation-scaffold=""
    role="status"
    {...rest}
  >
    {children}
  </div>
)

// Fixed label while auto-compaction runs — decoupled from backend status text.
const COMPACTION_LABEL = 'Summarizing thread'

const HintText: FC<{ children: ReactNode; wrap?: boolean }> = ({ children, wrap = false }) => (
  <span className={cn(SCAFFOLD_LABEL_CLASS, 'aui-wait-label min-w-0', wrap ? 'whitespace-normal' : 'truncate')}>
    {children}
  </span>
)

/** What a wait frame reads as here: the network wait in the user's language, every other frame as sent. */
function hintLabel(copy: Translations['assistant']['thread'], hint: string): string {
  const host = parseNetworkWait(hint)

  return host ? copy.waitingForNetwork(host) : hint
}

const WaitGlyph: FC<{ portal: boolean; prolonged: boolean }> = ({ portal, prolonged }) =>
  portal ? (
    <span aria-hidden="true" className="aui-wait-glyph-cell" data-slot="aui_wait-glyph">
      <PortalStatusGlyph className="aui-wait-glyph" state={prolonged ? 'delegating' : 'working'} />
    </span>
  ) : (
    <StatusPulse
      aria-hidden="true"
      className="dither inline-block size-3 rounded-[2px] text-midground/80"
      kind="opacity"
    />
  )

function useSessionModelName(): string {
  const view = useSessionView()
  const model = useStore(view.$model)

  return useMemo(() => (model.trim() ? displayModelName(model) : ''), [model])
}

// Provider slug of the managed local server (inventory.py's _local_runtime_row).
const LOCAL_PROVIDER_SLUG = 'llamacpp'

/** Renderer-side load synthesis: poll the local-models status while a turn
 * is busy with NO progress frame from the backend. The backend's wait loop
 * only narrates the MAIN chat request — a model load triggered while the
 * gateway is still initializing, or one consumed by a parallel auxiliary
 * call (title generation autoloads the same model), never gets a frame,
 * and the load looked like nothing was happening. The status route reads
 * the same SSE snapshot, so this bar carries the identical percent. */
function useLocalModelLoad(active: boolean): (LocalModelLoadProgress & { model: string }) | null {
  const model = useStore($currentModel)
  const provider = useStore($currentProvider)
  const [progress, setProgress] = useState<(LocalModelLoadProgress & { model: string }) | null>(null)

  // Behind the --local launch flag, and only while the managed local server
  // is the current provider: a remote model never waits on a local load, so
  // busy turns on it must not poll.
  const enabled = $localModelsEnabled.get() && provider === LOCAL_PROVIDER_SLUG

  useEffect(() => {
    if (!enabled || !active || !model) {
      setProgress(null)

      return
    }

    let cancelled = false
    let timer: number | undefined

    const tick = async () => {
      try {
        const status = await getLocalModelsStatus()
        const entry = status.loading?.[model]

        if (!cancelled) {
          setProgress(entry ? { ...entry, model } : null)
        }
      } catch {
        if (!cancelled) {
          setProgress(null)
        }
      }

      if (!cancelled) {
        timer = window.setTimeout(() => void tick(), 1_500)
      }
    }

    void tick()

    return () => {
      cancelled = true

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }
    }
  }, [enabled, active, model])

  return progress
}

/** Wait hint with a real progress bar for managed-local model loads and
 * prompt processing. The percents come from llama-server itself (per-tensor
 * load callback / live prefill counter, via the gateway's wait frames), so a
 * determinate bar is honest — a 40s cold load or a long prefill reads as
 * visible progress instead of an alarming stall. */
const WaitHint: FC<{ hint: string }> = ({ hint }) => {
  const { t } = useI18n()
  const load = parseModelLoadWait(hint)

  if (!load) {
    // The network wait says what to do about it, so it wraps on a narrow chat instead of losing its end.
    return <HintText wrap={parseNetworkWait(hint) !== null}>{hintLabel(t.assistant.thread, hint)}</HintText>
  }

  const label =
    load.kind === 'load' ? t.assistant.thread.loadingLocalModel(load.model) : t.assistant.thread.processingPrompt

  return <ProgressHint label={label} percent={load.percent} />
}

const ProgressHint: FC<{ label: string; percent: null | number }> = ({ label, percent }) => (
  <span className="flex min-w-0 flex-1 items-center gap-2">
    <span className={cn(SCAFFOLD_LABEL_CLASS, 'min-w-0 shrink truncate')}>{label}</span>
    {percent !== null && (
      <>
        <span className="h-1 w-24 shrink-0 overflow-hidden rounded-full bg-(--ui-bg-tertiary)">
          <span
            className="block h-full rounded-full bg-primary transition-[width] duration-500"
            style={{ width: `${Math.max(2, percent)}%` }}
          />
        </span>
        <span className={cn(SCAFFOLD_LABEL_CLASS, 'shrink-0 tabular-nums')}>{percent}%</span>
      </>
    )}
  </span>
)

/** These indicators render inside whichever transcript mounted them, so every
 *  session-scoped signal comes from that surface's view — a tile must never
 *  show the primary chat's compaction, prompt-wait, or turn timer. */
function useThreadSessionStatus() {
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  // The same turn-busy the composer's arc border and Stop button read. The
  // message-level `running` flag is a weaker signal: it goes false in the gaps
  // between bubbles (a sealed interim row, a settled turn the backend hasn't
  // finished with), which is exactly when the transcript used to fall silent
  // while the app still said it was working.
  const busy = useStore(view.$busy)
  const turnStartedAt = useStore(view.$turnStartedAt)
  const compacting = useStore(useMemo(() => sessionCompacting(sessionId), [sessionId]))
  const drafting = useStore(useMemo(() => sessionDraftingTool(sessionId), [sessionId]))
  const providerWait = useStore(useMemo(() => sessionProviderWait(sessionId), [sessionId]))
  const modelThinking = useStore(useMemo(() => sessionModelThinking(sessionId), [sessionId]))
  const finishing = useStore(useMemo(() => sessionFinishing(sessionId), [sessionId]))
  // A pending clarify / approval / sudo / secret means the turn is paused on the
  // user, not working — so don't resurrect the "thinking" timer while they
  // decide (matches the pet's awaitingInput pose taking priority over busy).
  const awaitingInput = useStore(useMemo(() => sessionAwaitingInput(sessionId), [sessionId]))

  return {
    awaitingInput,
    busy,
    compacting,
    drafting,
    finishing,
    modelThinking,
    providerWait,
    // Epoch ms this surface's turn began, or undefined between turns. The
    // origin for anything measuring the WHOLE turn rather than one phase of
    // it — including the first seconds of a brand-new chat, where the value is
    // seeded at submit and there is no runtime session to key off yet.
    turnStartedAt: turnStartedAt ?? undefined
  }
}

// Long enough that a tool whose arguments arrive in a few frames never gets to
// strobe a label, short enough that a real wait is named almost immediately.
const DRAFTING_REVEAL_MS = 200

/**
 * What to call the wait, if it deserves a name. Compaction outranks a draft —
 * it's rarer, slower, and explains a transcript that looks like it reset.
 */
function useStatusHint(compacting: boolean, drafting: DraftingTool | null, providerWait: string): string {
  // The draft each timer fired for, not a flag: another draft, or another chat's, starts from neither.
  const [revealed, setRevealed] = useState<DraftingTool['since']>()
  const [abandoned, setAbandoned] = useState<DraftingTool['closedAt']>()
  const { closedAt, name = '', since } = drafting ?? {}

  useEffect(() => {
    if (!name) {
      return
    }

    const id = window.setTimeout(() => setRevealed(since), DRAFTING_REVEAL_MS)

    return () => {
      window.clearTimeout(id)
      setRevealed(undefined)
    }
  }, [name, since])

  // Its reply ended and the tool did not start: the call was dropped, so stop saying it is being written.
  useEffect(() => {
    if (closedAt === undefined) {
      return
    }

    const left = closedAt + DRAFT_START_GRACE_MS - Date.now()
    const id = window.setTimeout(() => setAbandoned(closedAt), Math.max(0, left))

    return () => window.clearTimeout(id)
  }, [closedAt])

  if (compacting) {
    return COMPACTION_LABEL
  }

  if (providerWait) {
    return providerWait
  }

  const live = revealed === since && (closedAt === undefined || abandoned !== closedAt)

  return live && name ? toolDraftingLabel(name) : ''
}

// A prompt and its answer, twice: the shape of the tail about to land.
const PLACEHOLDER_TURNS = [
  ['w-11/12', 'w-4/5', 'w-2/5'],
  ['w-full', 'w-10/12', 'w-11/12', 'w-1/2']
]

/**
 * The routed chat's transcript is on its way. It stands where the newest messages will: same column, resting on the
 * composer. Painted from the first frame of a switch, so the pane goes old chat → placeholder → chat and never blank.
 */
export const TranscriptPlaceholder: FC<{ clampToComposer: boolean }> = ({ clampToComposer }) => {
  const { t } = useI18n()

  return (
    <div
      aria-label={t.assistant.thread.loadingSession}
      className="pointer-events-none absolute inset-x-0 top-0 z-1 flex flex-col justify-end overflow-hidden"
      data-slot="transcript-placeholder"
      role="status"
      style={{
        height: clampToComposer ? 'var(--thread-viewport-height)' : '100%',
        paddingBottom: clampToComposer ? 'var(--thread-last-message-clearance)' : '2rem'
      }}
    >
      <div
        aria-hidden="true"
        className="mx-auto flex w-full max-w-(--composer-width) flex-col gap-3 px-6"
        data-slot="transcript-placeholder-column"
      >
        {PLACEHOLDER_TURNS.map((lines, turn) => (
          <div className="flex flex-col gap-3 pt-4" key={turn}>
            <Skeleton className="mb-3 h-8 w-2/5 self-end opacity-60" />
            {lines.map((width, line) => (
              <Skeleton className={cn('h-3 opacity-60', width)} key={line} />
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}

/** The wait before a reply has anything to show. In the HUD a computer-use card can come first, with no
 *  model running: no row under it, and the wait after it is timed from the answer. */
export const ResponseLoadingIndicator: FC<{ thinking?: boolean; toolsEndedAt?: number }> = ({
  thinking = false,
  toolsEndedAt = 0
}) => {
  const turn = useThreadSessionStatus().turnStartedAt
  const turnStartedAt = turn && Math.max(turn, toolsEndedAt)
  const sessionId = useStore(useSessionView().$runtimeId)
  const cardPending = useStore(useMemo(() => sessionComputerUseApprovalPending(sessionId), [sessionId]))
  const onCard = useStore($hudMode) && cardPending
  const [since, setSince] = useState(turnStartedAt)

  useHandBackQuiet(onCard, turnStartedAt, setSince)

  return onCard ? null : <ResponseLoadingRow since={since} thinking={thinking} />
}

/** The empty reply under a message sent mid-turn. A tool still running above carries its own timer, and the
 *  model is only waited on from that tool's end. */
export const PendingReplyIndicator: FC = () => {
  const tools = useAuiState(s => toolsAbove(s.thread.messages))
  const sessionId = useStore(useSessionView().$runtimeId)
  const compacting = useStore(useMemo(() => sessionCompacting(sessionId), [sessionId]))

  if (tools === 'running') {
    // The running tool carries ordinary wait time, but not the compaction phase.
    return compacting ? <TurnActivityIndicator /> : null
  }

  return <ResponseLoadingIndicator toolsEndedAt={tools} />
}

const ResponseLoadingRow: FC<{ since: number | undefined; thinking: boolean }> = ({ since, thinking: hiddenText }) => {
  const { t } = useI18n()
  const portal = usePortalShell()
  const modelName = useSessionModelName()
  const { compacting, drafting, finishing, modelThinking, providerWait } = useThreadSessionStatus()
  const thinking = hiddenText || modelThinking
  const elapsed = useElapsedSeconds(true, undefined, since)
  // Track when hidden reasoning started separately from the wait's start so a long
  // pre-first-token wait does not immediately label fresh reasoning "Still thinking".
  const [thinkingState, setThinkingState] = useState<{ active: boolean; since: number | undefined }>(() => ({
    active: thinking,
    since: thinking ? Date.now() : undefined
  }))

  if (thinkingState.active !== thinking) {
    setThinkingState({ active: thinking, since: thinking ? Date.now() : undefined })
  }

  const thinkingElapsed = useElapsedSeconds(thinking, undefined, thinkingState.since)
  const hint = useStatusHint(compacting, drafting, providerWait)
  // Renderer-synthesized load bar: covers loads the backend's wait loop
  // can't narrate (gateway still initializing, or an auxiliary call — not
  // the main request — triggered the autoload). A real wait frame wins.
  const localLoad = useLocalModelLoad(!hint)
  const waitStatus = resolveWaitStatus({
    copy: t.assistant.thread,
    elapsed: thinking ? thinkingElapsed : elapsed,
    kind: finishing ? 'finishing' : thinking ? 'hidden-thinking' : 'ttft',
    modelName
  })

  return (
    <StatusRow
      data-prolonged={waitStatus.prolonged ? 'true' : undefined}
      data-slot="aui_response-loading"
      label={hintLabel(t.assistant.thread, hint) || waitStatus.label}
    >
      <WaitGlyph portal={portal} prolonged={!hint && !localLoad && waitStatus.prolonged} />
      {hint ? (
        <WaitHint hint={hint} />
      ) : localLoad ? (
        <ProgressHint label={t.assistant.thread.loadingLocalModel(localLoad.model)} percent={localLoad.percent} />
      ) : (
        <span
          className={cn(SCAFFOLD_LABEL_CLASS, 'aui-wait-label min-w-0 truncate')}
          data-slot="aui_wait-label"
          key={waitStatus.label}
        >
          {waitStatus.label}
        </span>
      )}
      <ActivityTimerText aria-hidden={true} seconds={elapsed} />
    </StatusRow>
  )
}

// The parent is idle while its delegated children work. Name that wait rather
// than echoing the child's CLI thinking spinner as if this thread were running.
export const BackgroundResumeNotice: FC = () => {
  const { t } = useI18n()
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const busy = useStore(view.$busy)
  const resume = useStore(useMemo(() => sessionBackgroundResume(sessionId), [sessionId]))

  if (busy || !resume) {
    return null
  }

  const label = t.assistant.thread.resumeWhenBackgroundDone(resume.count)

  return (
    <StatusRow className="pl-(--message-text-indent)" data-slot="aui_background-resume" label={label}>
      <Codicon name="sync" size="0.875rem" />
      <span className={cn(SCAFFOLD_LABEL_CLASS, 'min-w-0 truncate')}>{label}</span>
    </StatusRow>
  )
}

// Hands a turn back from the user, re-arming the quiet mark: see the call site.
function useHandBackQuiet(
  awaitingInput: boolean,
  turnStartedAt: number | undefined,
  setQuietSince: (since: number) => void
) {
  const [handBack, setHandBack] = useState({ awaitingInput, turnStartedAt })

  if (handBack.awaitingInput !== awaitingInput || handBack.turnStartedAt !== turnStartedAt) {
    setHandBack({ awaitingInput, turnStartedAt })

    if (turnStartedAt !== undefined && turnStartedAt !== handBack.turnStartedAt) {
      setQuietSince(turnStartedAt)
    } else if (handBack.awaitingInput && !awaitingInput) {
      setQuietSince(Date.now())
    }
  }
}

interface TurnActivityRowProps {
  active: boolean
  elapsed: number
  hint: string
  localLoad: ReturnType<typeof useLocalModelLoad>
  modelName: string
  waitKind: WaitPhaseKind
}

const TurnActivityRow: FC<TurnActivityRowProps> = ({ active, elapsed, hint, localLoad, modelName, waitKind }) => {
  const { t } = useI18n()
  const portal = usePortalShell()
  const waitStatus = resolveWaitStatus({
    copy: t.assistant.thread,
    elapsed,
    kind: waitKind,
    modelName
  })

  return (
    <StatusRow
      className={cn(!active && 'sr-only')}
      data-prolonged={active && !hint && !localLoad && waitStatus.prolonged ? 'true' : undefined}
      data-slot="aui_turn-activity"
      data-state={active ? 'active' : 'idle'}
      label={active ? hintLabel(t.assistant.thread, hint) || waitStatus.label : ''}
    >
      {active && (
        <>
          <WaitGlyph portal={portal} prolonged={!hint && !localLoad && waitStatus.prolonged} />
          {hint ? (
            <WaitHint hint={hint} />
          ) : localLoad ? (
            <ProgressHint label={t.assistant.thread.loadingLocalModel(localLoad.model)} percent={localLoad.percent} />
          ) : (
            <span
              className={cn(SCAFFOLD_LABEL_CLASS, 'aui-wait-label min-w-0 truncate')}
              data-slot="aui_wait-label"
              key={waitStatus.label}
            >
              {waitStatus.label}
            </span>
          )}
          <ActivityTimerText aria-hidden={true} seconds={elapsed} />
        </>
      )}
    </StatusRow>
  )
}

const gapKind = (finishing: boolean, modelThinking: boolean, afterTool: boolean): WaitPhaseKind =>
  finishing ? 'finishing' : modelThinking ? 'hidden-thinking' : afterTool ? 'after-tool' : 'gap'

// Tail activity row. The pre-first-token spinner goes away once content flows,
// but a turn keeps working through gaps it produces nothing during — between
// one tool result landing and the next call arriving, while the provider
// thinks, while a sealed bubble waits on the next one. The composer's arc
// border and Stop button are lit through all of it; the transcript used to be
// silent for most of it, and those seconds went uncounted.
//
// So this row follows the SAME busy signal the composer does, and times every
// gap from the moment the turn last showed something rather than from its own
// mount. What it doesn't do is double-narrate: a tool call in flight already
// carries its own row and timer.
//
// Subscribes to the activity signal ITSELF (rather than taking it as a prop)
// so that per-token updates re-render only this leaf, not the whole
// AssistantMessage subtree.
export const TurnActivityIndicator: FC<{ thinking?: boolean }> = ({ thinking = false }) => {
  // Same rule the reasoning disclosure renders by (message-parts.tsx).
  const showReasoning = useStore($showReasoning)
  const modelName = useSessionModelName()
  const activity = useAuiState(s => activitySignature(tailContent(s.thread.messages), showReasoning))
  const afterTool = useAuiState(s => lastPartIsSettledTool(tailContent(s.thread.messages)))
  // Timestamp of the last visible progress, held from the moment the quiet
  // spell qualifies. Holding the timestamp (not a boolean) is what lets the
  // timer read "quiet for 12s" rather than the age of this component, which is
  // the whole turn so far.
  const [quietSince, setQuietSince] = useState<number | undefined>(undefined)
  const { awaitingInput, busy, compacting, drafting, finishing, modelThinking, providerWait, turnStartedAt } =
    useThreadSessionStatus()

  const hint = useStatusHint(compacting, drafting, providerWait)

  // A tool run at the tail already narrates the wait — its summary counts the
  // calls, its ticker names the current one, and it carries its own timer. A
  // second spinner under that adds a line and says nothing new. Silent tools
  // (`todo`, reactions) render nothing, so they narrate nothing.
  const toolNarrating = useAuiState(s => toolNarratesWait(tailContent(s.thread.messages)))

  // Streaming can lead busy by one view flush on the first turn of a fresh
  // chat. Honor that lead only while this session still has an armed turn
  // clock: a pending bubble can outlive the backend's busy=false settle and
  // must not keep its tail timer running after the turn ends.
  const messageRunning = useAuiState(s => s.message.status?.type === 'running')
  const working = busy || (messageRunning && turnStartedAt !== undefined)

  // Renderer-synthesized load bar (see ResponseLoadingIndicator).
  const localLoad = useLocalModelLoad(working && !hint && !toolNarrating)

  useEffect(() => {
    setQuietSince(undefined)
    const seenAt = Date.now()
    const id = window.setTimeout(() => setQuietSince(seenAt), (afterTool ? TOOL_QUIET_S : TURN_QUIET_S) * 1000)

    return () => window.clearTimeout(id)
  }, [activity, afterTool])

  // The user handing the turn back is progress too: a hidden setup prompt
  // starts a fresh turn under the card it answers, and an answered question
  // card resumes the turn it paused. Neither is a gap between two quick calls,
  // so the wait after it shows at once, timed from that moment, the way a
  // normal send's row does.
  useHandBackQuiet(awaitingInput, turnStartedAt, setQuietSince)

  // Every second the app claims to be working belongs to something. A named
  // wait says what it is straight away; an unnamed gap has to go quiet first
  // (TOOL_QUIET_S after a tool, else TURN_QUIET_S), or a run of quick calls
  // would strobe a row between each one. The two exemptions are waits already accounted for elsewhere: a
  // question the user is answering, and a tool call carrying its own timer.
  // A live local-model load is a named wait too — it must not wait out the
  // quiet window (the load IS the story from second one).
  const active =
    working &&
    (!awaitingInput || compacting) &&
    (!toolNarrating || compacting) &&
    (Boolean(hint) || localLoad !== null || quietSince !== undefined)

  // Compaction owns the whole turn, so it keeps counting from the turn's start;
  // anything else counts from the moment the turn last produced something — the
  // gap's own mark, or the draft's, whichever named the wait first.
  const elapsed = useElapsedSeconds(
    active,
    undefined,
    compacting ? turnStartedAt : (quietSince ?? drafting?.since ?? turnStartedAt)
  )

  // Once the row has been shown, keep its live region mounted across
  // quiet/working flips: remounting a role="status" node makes screen readers
  // re-announce it on every gap (#46225). While idle it is visually hidden
  // (sr-only, not display:none, so it stays in the accessibility tree) and
  // empty and unlabelled — the pulse and timer only mount while active, so an idle window
  // holds no pulse beat.
  const [everActive, setEverActive] = useState(false)

  if (active && !everActive) {
    setEverActive(true)
  }

  // A reply that has only thought so far, with the thinking not drawn, has
  // still put nothing on screen: it keeps the pre-first-token row.
  if (thinking && !showReasoning) {
    return <ResponseLoadingIndicator thinking />
  }

  if (!active && !everActive) {
    return null
  }

  return (
    <TurnActivityRow
      active={active}
      elapsed={elapsed}
      hint={hint}
      localLoad={localLoad}
      modelName={modelName}
      waitKind={gapKind(finishing, modelThinking, afterTool)}
    />
  )
}
