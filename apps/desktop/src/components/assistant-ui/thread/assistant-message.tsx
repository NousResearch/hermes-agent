import { useActionBarReload } from '@assistant-ui/core/react'
import {
  ActionBarPrimitive,
  BranchPickerPrimitive,
  ErrorPrimitive,
  MessagePrimitive,
  useAui,
  useAuiState,
  useMessageRuntime,
  useThreadRuntime
} from '@assistant-ui/react'
import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type FC, type ReactNode, use, useCallback, useContext, useEffect, useId, useMemo, useRef, useState } from 'react'
import { useInRouterContext, useNavigate } from 'react-router'

import { getApiRequestProfile } from '@/api/client'
import {
  type ComposerTarget,
  requestComposerInsert,
  requestComposerSubmit,
  requestModelMenuToggle
} from '@/app/chat/composer/focus'
import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { SETTINGS_ROUTE } from '@/app/routes'
import { useBillingApi } from '@/app/settings/billing/api'
import { settingsOwnerElsewhere } from '@/app/settings/profile-scope'
import { providerSettingsRoute } from '@/app/settings/provider-settings-route'
import { dispatchedTo } from '@/components/assistant-ui/thread/agent-delivery'
import { useBranchTip } from '@/components/assistant-ui/thread/branch-tip'
import { ChangedFilesCard } from '@/components/assistant-ui/thread/changed-files-card'
import {
  contentHasVisibleText,
  messageContentText,
  pickPrimaryPreviewTarget
} from '@/components/assistant-ui/thread/content'
import { MessageHoverTime } from '@/components/assistant-ui/thread/message-hover-time'
import { MESSAGE_PARTS_COMPONENTS } from '@/components/assistant-ui/thread/message-parts'
import { ReactionPicker } from '@/components/assistant-ui/thread/message-reactions'
import { answersDeliveredResult, ResponseMessageIds } from '@/components/assistant-ui/thread/response-group'
import { useResponseHover } from '@/components/assistant-ui/thread/response-hover'
import { PendingReplyIndicator, TurnActivityIndicator } from '@/components/assistant-ui/thread/status'
import { threadMessageIndex } from '@/components/assistant-ui/thread/thread-message-index'
import { MessageTimelineTimestamp } from '@/components/assistant-ui/thread/timeline-timestamp'
import { tailReply } from '@/components/assistant-ui/thread/turn-activity'
import { FoldedMessageMark, noteFolded, TurnWorkFoldContext } from '@/components/assistant-ui/thread/turn-work-fold'
import { useMessageReactions, useTapbackDoubleClick } from '@/components/assistant-ui/thread/use-message-reactions'
import { AGENT_MESSAGE_RE } from '@/components/assistant-ui/thread/user-message'
import { startReplyToMessage } from '@/components/assistant-ui/thread/user-reply-header'
import { isApprovalActivity, isCurrentTurnMessage } from '@/components/assistant-ui/tool/approval-activity'
import { CronUndoOnReply } from '@/components/assistant-ui/tool/cron-undo'
import { ToolDrawerAutoRetract } from '@/components/assistant-ui/tool/tool-step'
import { TooltipIconButton } from '@/components/assistant-ui/tooltip-icon-button'
import { formatElapsed } from '@/components/chat/activity-timer'
import { PreviewAttachment } from '@/components/chat/preview-attachment'
import { FreePlanLimitCard } from '@/components/free-tier/plan-limit'
import { ActionsMenu, renderActionItem } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { SquareAlertIcon } from '@/components/ui/square-alert'
import { useI18n } from '@/i18n'
import type { Translations } from '@/i18n/types'
import { branchableAt } from '@/lib/chat-messages'
import {
  ERROR_SETUP_GUIDE_URLS,
  type ErrorActionId,
  errorCardActions,
  errorCardSeverity,
  errorCardShowsDiagnostics,
  type ErrorSurface,
  formatCountdown,
  formatErrorDiagnostics,
  formatResetClock,
  isOAuthReauthSurface,
  providerSettingsUrl,
  resolveAuthErrorSurface,
  scheduledRetryDelayMs,
  type UsageLimitSuggestion
} from '@/lib/error-surface'
import { errorCardText, errorProviderName } from '@/lib/error-surface-copy'
import { openExternalLink } from '@/lib/external-link'
import { triggerHaptic } from '@/lib/haptics'
import {
  AudioLines,
  CheckCircle2,
  GitForkIcon,
  Loader2Icon,
  MoreHorizontal,
  RefreshCwIcon,
  SmilePlusIcon,
  VolumeXIcon,
  XIcon
} from '@/lib/icons'
import { extractPreviewTargets } from '@/lib/preview-targets'
import { markAssistantIdSpoken } from '@/lib/spoken-reply'
import { $touchPointer } from '@/lib/touch-interaction'
import { useEnterAnimation } from '@/lib/use-enter-animation'
import { cn } from '@/lib/utils'
import { playSpeechText, stopVoicePlayback } from '@/lib/voice-playback'
import { requestBillingSettings, runBillingRecovery, sessionBillingBlock } from '@/store/billing-block'
import { $connectionsRegistry, registryConnectionKind } from '@/store/connection-registry-state'
import { DESKTOP_BUTTON_ACTIONS, recordAction } from '@/store/desktop-metrics'
import { openFreeTierSignIn } from '@/store/free-tier-sign-in'
import { notifyError } from '@/store/notifications'
import { startManualOnboarding, startManualProviderOAuth } from '@/store/onboarding'
import { useReplyAwaitingContinuation } from '@/store/paused-replies'
import { $activeGatewayProfile, normalizeProfileKey, requestFreshSession } from '@/store/profile'
import { sessionCommandApprovalPending } from '@/store/prompts'
import { replyExcerpt } from '@/store/reply-target'
import { requestSendDiagnostics } from '@/store/send-diagnostics'
import { $connection, $currentModel, setModelPickerOpen } from '@/store/session'
import { sessionTileDelegate } from '@/store/session-states'
import { notifyThreadEditOpen } from '@/store/thread-scroll'
import { $voicePlayback } from '@/store/voice-playback'
import { isWatchWindow } from '@/store/windows'

// Stable empty identity for the settled-parts selector — a fresh [] per render
// would re-derive the changed-files card on every message re-render.
const EMPTY_PARTS: readonly never[] = []

// PERF: hoisted to module scope so the element OBJECT is identical on every
// render of every assistant message. React bails out of re-rendering a child
// whose element identity is unchanged, so a status flip on the message root
// (pending -> complete and back, N rows per stream flush) can no longer
// descend into the parts subtree at all. Its props were already the module
// constant MESSAGE_PARTS_COMPONENTS, so nothing per-message is captured here.
const MESSAGE_PARTS = <MessagePrimitive.Parts components={MESSAGE_PARTS_COMPONENTS} />

interface MessageActionProps {
  messageId: string
  /** Lazy accessor — reads the live message text at action time. Passing the
   *  text itself as a prop forces the whole footer to re-render on every
   *  streaming delta flush (the text changes ~30×/s), which profiling showed
   *  was a large slice of per-token script time on long transcripts. */
  getMessageText: () => string
  /** Lazy accessor for the whole response group's blank-line-joined text — the
   *  explicit full-response copy/read-aloud scope (#118864). Identical to
   *  `getMessageText` on a solo reply. */
  getFullResponseText: () => string
  /** True when the response group carries more than one text-bearing reply, so
   *  the current-reply and full-response scopes actually differ. */
  fullResponseAvailable: boolean
  onBranchInNewChat?: (messageId: string) => void
}

interface AssistantMessageProps {
  onBranchInNewChat?: (messageId: string) => void
  onDismissError?: (messageId: string) => void
}

export const AssistantMessage: FC<AssistantMessageProps> = props => {
  // A reply to an inter-agent delivery is part of that exchange, not part of
  // the human conversation — collapse it under a compact notice ("Reply to
  // <sender>", expandable), mirroring the sender-side notice the previous
  // user message already renders as. Grok-bots parity: the transcript shows
  // events; the texts are one click away. Detection: the immediately
  // preceding user message matches AGENT_MESSAGE_RE — UNLESS that delivery
  // answers a `message_agent` dispatch this bot itself sent to the sender
  // earlier in the thread. Seen from the dispatching bot, the inbound row is
  // the teammate's answer and the next assistant message is the report to
  // the human (#114629); folding it hid the substance of the turn behind a
  // "Replied to" row nothing was ever sent through.
  const interAgentSender = useAuiState(s => {
    const messages = s.thread.messages

    // Shared id->index map: a per-row scan for its own position was
    // mounted-rows x transcript-length on every streamed chunk (#126486).
    for (let j = threadMessageIndex(messages, s.message.id) - 1; j >= 0; j--) {
      const prev = messages[j] as { content?: unknown; role?: string }

      if (prev.role === 'assistant') {
        return null
      }

      if (prev.role === 'user') {
        const match = AGENT_MESSAGE_RE.exec(messageContentText(prev.content as never).trim())

        if (!match) {
          return null
        }

        const sender = (match[1] || match[3] || 'agent').trim()

        return dispatchedTo(messages.slice(0, j), [match[1], match[2], match[3]]) ? null : sender
      }
    }

    return null
  })

  // The collapse gate below needs the LIVE running status, but only an
  // inter-agent reply can ever be collapsed. Dispatching on that first keeps
  // the status subscription out of the standard path entirely — the standard
  // message root now re-renders for content, never for a pending flip.
  return interAgentSender ? (
    <InterAgentAssistantMessage {...props} sender={interAgentSender} />
  ) : (
    <AssistantMessageBody {...props} />
  )
}

/** The compact stand-in a settled inter-agent reply collapses to (Grok-bots
 *  parity — the transcript shows the event; the text is one click away). */
const InterAgentCollapsedNotice: FC<{ sender: string }> = ({ sender }) => (
  <div className="flex max-w-[min(86%,44rem)] flex-col gap-0.5 self-center px-2 py-0.5 text-xs leading-5 text-muted-foreground">
    <span className="flex items-center justify-center gap-1.5">
      <Codicon className="shrink-0 text-muted-foreground" name="arrow-small-right" size="0.8125rem" />
      <span className="wrap-anywhere">Replied to {sender}</span>
    </span>
    <details className="self-center">
      <summary className="cursor-pointer select-none text-center text-muted-foreground hover:text-foreground">
        show reply
      </summary>
      <div className="mt-1 max-w-[36rem] rounded-lg border border-(--ui-stroke-tertiary) px-3 py-2 text-left text-[0.75rem] leading-5 text-foreground/85">
        {MESSAGE_PARTS}
      </div>
    </details>
  </div>
)

/**
 * An assistant reply that answers an inter-agent delivery. Owns the only
 * root-level `isRunning` subscription left in this file, and it is confined to
 * the rare inter-agent case: the reply renders collapsed once it settles, so
 * the gate genuinely needs live status. Never collapse while streaming — the
 * user should see progress.
 *
 * The collapse is expressed as a CHILD of the normal body, not as a competing
 * root. Returning a bare MessagePrimitive.Root here for the settled case put a
 * different element type in this position than the running case
 * (AssistantMessageBody), so settling unmounted the whole row and mounted a
 * fresh one — throwing away the DOM the scroll anchor was holding, which can
 * jump the transcript under the reader. One component, one root, children
 * vary: settling is now a prop change React applies in place.
 */
const InterAgentAssistantMessage: FC<AssistantMessageProps & { sender: string }> = ({ sender, ...props }) => {
  const isRunning = useAuiState(s => s.message.status?.type === 'running')

  return (
    <AssistantMessageBody
      {...props}
      collapsedNotice={isRunning ? null : <InterAgentCollapsedNotice sender={sender} />}
    />
  )
}

const AssistantMessageBody: FC<AssistantMessageProps & { collapsedNotice?: null | ReactNode }> = ({
  collapsedNotice = null,
  onBranchInNewChat,
  onDismissError
}) => {
  const messageId = useAuiState(s => s.message.id)
  const scope = useComposerScope()
  const replyRowId = useAuiState(s => s.message.metadata?.custom?.rowId as number | undefined)
  // Tool drawers retract when this message's agent moves on, and a message
  // mounted out of history rests with every drawer closed (HADESK-328).
  // Subscribed in a leaf so status/step flips never re-render this root.
  const messageRuntime = useMessageRuntime()
  const threadRuntime = useThreadRuntime()
  const responseIds = useContext(ResponseMessageIds)
  const responseTail = responseIds.length === 0 || responseIds.at(-1) === messageId
  const { t } = useI18n()

  // PERF: this component must NOT subscribe to the streaming text, and no
  // longer subscribes to the streaming STATUS either. Every selector here
  // returns a value that stays referentially stable across token flushes
  // (booleans, '' while running), so the 30 Hz delta stream only re-renders
  // the markdown part and the tiny status leaves — not the footer, the
  // preview block, or this root.
  const hasVisibleText = useAuiState(s => contentHasVisibleText(s.message.content))
  const sessionId = useStore(useSessionView().$runtimeId)
  // A folder or site card never collapses the turn's terminal rows.
  const approval = useStore(useMemo(() => sessionCommandApprovalPending(sessionId), [sessionId]))

  const activityOnly = useAuiState(
    state =>
      isCurrentTurnMessage(state.thread.messages, state.message.id) &&
      state.message.content.some(part => part.type === 'tool-call' && isApprovalActivity(part)) &&
      state.message.content.every(
        part => (part.type === 'tool-call' && isApprovalActivity(part)) || (part.type === 'text' && !part.text.trim())
      )
  )

  // Sealed mid-turn commentary keeps its text but not the footer, so a
  // tool-heavy turn doesn't grow a copy/refresh bar per paragraph (see
  // ChatMessage.interim).
  const isInterim = useAuiState(s => s.message.metadata?.custom?.interim === true)
  // A pre-compression reply shown from display history (archived in place, or an ancestor
  // segment of a rotated chat) has no row the authority can branch through, so it offers no
  // Branch (it would only be refused).
  const branchTip = useBranchTip()
  const branchable = useAuiState(s =>
    branchableAt((s.message.metadata?.custom?.branchRowSessions as string[] | undefined) ?? null, branchTip)
  )

  // Whole-turn wall-clock seconds (set once at completion — referentially
  // stable across the 30 Hz delta stream, so this adds no per-token renders).
  const turnDurationS = useAuiState(s => s.message.metadata?.custom?.durationS as number | undefined)

  // Response-scope text accessors (#118864). The DEFAULT copy/read-aloud reads
  // only THIS message's text: joining the whole response group mixed sealed
  // interim narration and mid-turn commentary into the final reply's clipboard
  // and speech. The whole-turn semantic survives as an explicit second scope
  // (Copy full response / Shift-click Read aloud) — the live-view counterpart
  // of the rehydrated single bubble for the background-continuation grouping
  // 3bdd4cc5fd delivered.
  const getMessageText = useCallback(() => messageContentText(messageRuntime.getState().content), [messageRuntime])

  // Watch windows spectate; an empty/tool-only reply has no quotable line. Such
  // a message is not a reply target and offers no Reply action.
  const readOnly = isWatchWindow()
  const canReply =
    !readOnly && Boolean(scope.sessionKey) && Boolean(replyExcerpt(messageContentText(messageRuntime.getState().content)))

  const getFullResponseText = useCallback(
    () =>
      responseIds.length
        ? responseIds
            .map(id => messageContentText(threadRuntime.getMessageById(id).getState().content))
            .filter(Boolean)
            .join('\n\n')
        : messageContentText(messageRuntime.getState().content),
    [messageRuntime, responseIds, threadRuntime]
  )

  const fullResponseAvailable = responseIds.length > 1

  // useEnterAnimation consults `enabled` ONLY when its callback ref fires,
  // i.e. at mount: the hook parks the value in a ref and returns a
  // useCallback([]) identity, and its own contract is "`enabled` is captured
  // at mount-time only — flipping it later doesn't suddenly play the animation
  // on existing nodes" (see lib/use-enter-animation.ts). So a live
  // subscription here would re-render this root on every pending flip to feed
  // a value the hook already ignores. Capture it once, off the runtime, with
  // no subscription at all.
  const [initiallyRunning] = useState(() => messageRuntime.getState().status?.type === 'running')
  const enterRef = useEnterAnimation(initiallyRunning, `assistant-message:${messageId}`)

  // Double-click the reply to heart it (iMessage). Undefined while reactions
  // are off, so the root carries no listener at all.
  const onDoubleClick = useTapbackDoubleClick(messageId, 'assistant')

  return (
    <MessagePrimitive.Root
      className={cn(
        'flex w-full min-w-0 max-w-full flex-col gap-0 self-start overflow-hidden',
        collapsedNotice && 'pb-(--conversation-turn-gap)'
      )}
      data-approval-activity-only={approval && activityOnly ? '' : undefined}
      data-message-id={messageId}
      {...(canReply
        ? {
            'data-reply-message-id': messageId,
            'data-reply-role': 'assistant',
            'data-reply-session-key': scope.sessionKey ?? undefined
          }
        : {})}
      data-reply-row-id={replyRowId !== undefined ? String(replyRowId) : undefined}
      data-role="assistant"
      data-slot="aui_assistant-message-root"
      // Collapsed inter-agent rows never carried the tapback listener; keeping
      // that exact truth table means gating it on the notice rather than on
      // whether the hook returned a handler.
      onDoubleClick={collapsedNotice ? undefined : onDoubleClick}
      ref={enterRef}
    >
      <ToolDrawerAutoRetract messageId={messageId} />
      {collapsedNotice ?? (
        <>
          <div
            className="wrap-anywhere min-w-0 max-w-full overflow-hidden text-pretty text-[length:var(--conversation-text-font-size)] leading-(--dt-line-height) text-foreground"
            data-slot="aui_assistant-message-content"
          >
            {/* Todos render in the composer status stack now, not inline. */}
            {MESSAGE_PARTS}
            <StoppedNotice />
            <RuntimeFooter />
            <AssistantStatusSlot />
            <AssistantPreviewEmbeds />
            <ReplyCronUndo />
            <MessagePrimitive.Error>
              <ErrorCard onDismiss={onDismissError ? () => onDismissError(messageId) : undefined} />
            </MessagePrimitive.Error>
            <ResolvedErrorNote />
          </div>
          <MessageTimelineTimestamp className="px-(--message-text-indent) pt-0.5" suppressIfDuplicatePart />
          {/* Sealed interims skip the footer so a tool-heavy turn doesn't grow a
              copy bar per paragraph (72dd01c553) — EXCEPT when the interim is the
              group's last text-bearing row (the turn ended on a tool-only bubble):
              without the bar that turn has no copy/branch affordance at all
              (#118864). */}
          {hasVisibleText &&
          responseTail &&
          (!isInterim || (responseIds.length > 0 && responseIds.at(-1) === messageId)) ? (
            <AssistantFooter
              durationS={turnDurationS}
              fullResponseAvailable={fullResponseAvailable}
              getFullResponseText={getFullResponseText}
              getMessageText={getMessageText}
              messageId={messageId}
              onBranchInNewChat={branchable ? onBranchInNewChat : undefined}
            />
          ) : (
            <LandedReactions messageId={messageId} />
          )}
          {/* Last thing in the turn — under the action bar, the way Cursor ends a
          turn on its summary rather than burying it above the controls. */}
          <SettledChangedFiles />
          <StreamingMarker />
          <FoldedMessageMark />
        </>
      )}
    </MessagePrimitive.Root>
  )
}

const StoppedNotice: FC = () => {
  const { t } = useI18n()
  const view = useSessionView()
  // The chat's newest reply was stopped only to be continued (store/paused-replies.ts): it goes on by itself.
  const paused = useReplyAwaitingContinuation(useStore(view.$storedId), useStore(view.$runtimeId))

  const mark = useAuiState(s => {
    if (s.message.status?.type === 'running') {
      return null
    }

    if (paused && s.thread.messages.findLast(message => message.role === 'assistant')?.id === s.message.id) {
      return 'continuing'
    }

    return s.message.metadata?.custom?.interrupted === true ? 'stopped' : null
  })

  if (!mark) {
    return null
  }

  return (
    <div
      className="flex items-center gap-1 px-(--message-text-indent) pt-1 text-xs text-(--ui-text-tertiary)"
      data-slot={mark === 'stopped' ? 'aui_assistant-message-stopped' : 'aui_assistant-message-continuing'}
    >
      {mark === 'stopped' ? (
        <Codicon className="size-3" name="debug-stop" />
      ) : (
        <Loader2Icon aria-hidden className="size-3 animate-spin motion-reduce:animate-none" />
      )}
      {mark === 'stopped' ? t.assistant.thread.responseStopped : t.assistant.thread.responseContinuing}
    </div>
  )
}

/** `display.runtime_footer` (model, context, folder) under the reply it belongs to. */
const RuntimeFooter: FC = () => {
  const footer = useAuiState(s => s.message.metadata?.custom?.runtimeFooter as string | undefined)

  return footer ? (
    <div
      className="px-(--message-text-indent) pt-1 text-xs text-(--ui-text-tertiary)"
      data-slot="aui_assistant-message-runtime-footer"
    >
      {footer}
    </div>
  ) : null
}

/**
 * PERF leaf: the only subscriber to this message's streaming status inside the
 * message content. Previously `messageStatus` / `isPlaceholder` /
 * `isLastMessage` were read by AssistantMessage itself, so every pending flip
 * re-rendered the whole message subtree — at stream breadth N, N subtrees in a
 * single commit, which is what widened the recalc scope. Reading them here
 * confines the flip to this leaf; the sibling parts subtree is a hoisted
 * constant element and bails out.
 *
 * Behaviour is byte-identical to the old inline expression, including the
 * TAIL-ONLY rule: the activity row belongs to the tail of the thread, period.
 * A stale pending bubble mid-transcript (a turn that ended without its settle
 * event, a steer race) must never show one — a spinner above a later user
 * message reads as the agent answering out of order.
 *
 * The activity row is mounted by the TAIL of the thread and decides for itself
 * whether the turn owes the user a line, so there is deliberately no
 * `isRunning` gate on the mount here. Gating it on this bubble's own `running`
 * status was the hole: a turn that seals a bubble mid-flight (message.interim)
 * or finishes one while the agent keeps going leaves a settled message at the
 * tail, so the row unmounted and the seconds went uncounted while the
 * composer's arc border and Stop button said work was still happening.
 * TurnActivityIndicator subscribes to the status it needs internally, so it is
 * itself a leaf and this stays off the message root either way.
 */
const AssistantStatusSlot: FC = () => {
  // ONE subscription, not one per input. Each useAuiState is a separate store
  // subscription with its own equality check and its own chance to schedule a
  // render, and these inputs always move together on a status flip — so
  // reading them separately just multiplies the wake-ups for a single logical
  // change. The selector collapses them to one stable string, which bails out
  // on every flush that does not actually change what this slot renders.
  const slot = useAuiState(s => {
    if (s.thread.messages[s.thread.messages.length - 1]?.id !== s.message.id) {
      return 'none'
    }

    if (s.message.status?.type !== 'running') {
      return 'activity'
    }

    if (s.message.content.length === 0) {
      // Under a mid-turn notice, the reply above it is still the one being worked on.
      return tailReply(s.thread.messages) ? 'activity' : 'placeholder'
    }

    return s.message.content.every(part => part.type === 'reasoning') ? 'thinking' : 'activity'
  })

  if (slot === 'none') {
    return null
  }

  return slot === 'placeholder' ? (
    <PendingReplyIndicator />
  ) : (
    <TurnActivityIndicator thinking={slot === 'thinking'} />
  )
}

/**
 * PERF leaf: owns the settled-text selector that feeds the link previews.
 *
 * This was the last status-dependent read at the message root, and the most
 * expensive one: the selector flips between '' while running and the full
 * `messageContentText(content)` join once settled, so every running <-> settled
 * transition re-ran the join for the whole message AND re-rendered the root.
 * At stream breadth N that is N joins plus N root re-renders per flip. Reading
 * it here confines both to this leaf, which renders nothing at all in the
 * common case.
 *
 * The streaming-side optimization is unchanged and still the point of the ''
 * branch: preview targets only materialize once the turn completes, so while
 * running the selector returns a stable '' and per-token flushes skip the
 * regex scan and the re-render it would cause.
 *
 * Renders exactly what the root used to render at this position — the same
 * wrapper div with the same classes, or nothing when there are no targets —
 * so the DOM is byte-identical either way. A component boundary adds no node
 * of its own, so unlike StreamingMarker this needs no placement care.
 */
const AssistantPreviewEmbeds: FC = () => {
  const fold = use(TurnWorkFoldContext)

  // A folded note takes its links' previews with it, in a bubble of its own or in history's one.
  const completedText = useAuiState(s =>
    s.message.status?.type === 'running'
      ? ''
      : messageContentText(s.message.content.filter((_, index) => !noteFolded(fold, s.message.id, index)))
  )

  const previewTargets = useMemo(() => {
    if (!completedText || !/(https?:\/\/|file:\/\/)/i.test(completedText)) {
      return []
    }

    return pickPrimaryPreviewTarget(extractPreviewTargets(completedText))
  }, [completedText])

  if (previewTargets.length === 0) {
    return null
  }

  return (
    <div className="mt-3 flex flex-wrap gap-2">
      {previewTargets.map(target => (
        <PreviewAttachment key={target} target={target} />
      ))}
    </div>
  )
}

/**
 * PERF leaf: owns the `settledParts` selector so the tail's settle stops
 * re-rendering the message root. This is the one status-derived selector that
 * returns an OBJECT (`s.message.parts`) rather than a primitive, so it cannot
 * bail out on identity churn — keeping it at the root meant every settle
 * re-rendered the root and everything under it.
 *
 * Cursor's changed-files card only appears once the turn settles: while the
 * agent is still editing, the tool rows narrate each patch and a card that
 * grew a row per write would thrash the transcript. `EMPTY_PARTS` while
 * running keeps this selector referentially stable across the 30 Hz delta
 * stream.
 *
 * It also only rides the LAST turn. The card is a "here's what just landed"
 * summary, not a per-turn artifact: leaving one behind on every reply would
 * stack a wall of stale cards down the transcript. Sending the next message
 * retires it — the working tree it describes is already history by then.
 */
/** Each job this reply saved, with its link and Undo, under its text: the tool rows fold away. */
const ReplyCronUndo: FC = () => {
  // Keep `EMPTY_PARTS` referentially stable while text streams so replies
  // without cron tool calls do not re-render `CronUndoOnReply` on every flush.
  const parts = useAuiState(s =>
    s.message.content.some(
      part =>
        part.type === 'tool-call' &&
        (part.toolName === 'cronjob' || part.toolName === 'cronjob_manage' || part.toolName === 'tool_call')
    )
      ? s.message.content
      : EMPTY_PARTS
  )

  return parts.length ? <CronUndoOnReply parts={parts} /> : null
}

const SettledChangedFiles: FC = () => {
  const settledParts = useAuiState(s => {
    const isLastMessage = s.thread.messages[s.thread.messages.length - 1]?.id === s.message.id

    return s.message.status?.type === 'running' || !isLastMessage ? EMPTY_PARTS : s.message.parts
  })

  return settledParts.length ? <ChangedFilesCard parts={settledParts} /> : null
}

/**
 * Carries the streaming flag that used to sit on the message root as
 * `data-streaming`.
 *
 * The flag has no CSS behind it (every `[data-streaming='true']` rule targets
 * `[data-slot='code-card']`), but it is not dead: it is the settled-row signal
 * for the short-session hang repro, which derives the settled count by
 * subtracting the number of `[data-message-streaming='true']` markers from the
 * number of message roots, and gates the assistant-response wait on that count
 * growing. At most one marker per row carries the attribute, which is what
 * makes the subtraction exact.
 *
 * Deliberately NOT named `data-streaming`: shiki-highlighter.tsx puts that
 * exact attribute on a deferred `[data-slot='code-card']`, which is a
 * descendant of this root. Once the repro matches on a descendant rather than
 * the root's own attribute, a shared name would make any message holding a
 * still-deferred code card read as "still streaming". A distinct name keeps
 * the signal about the MESSAGE and immune to how deep it sits.
 *
 * On the root it was a per-flip attribute write on the element that owns the
 * whole message subtree, which is the invalidation this prong exists to remove.
 * Three properties make this placement cheap and behaviour-neutral:
 *
 *  - A ROOT-LEVEL sibling, not a child of the message content. The
 *    `:first-child` / `:last-child` margin rules in styles.css match blocks
 *    *inside* `[data-slot='aui_assistant-message-content']`; a node added
 *    there would steal `:last-child` from the status indicator and silently
 *    change the gap between bubbles mid-stream. No rule selects message-root
 *    children by position, so this slot is inert.
 *  - PERMANENTLY MOUNTED, toggling only the attribute. Mounting/unmounting per
 *    flip would be a DOM structure change and dirty its siblings; an attribute
 *    write on a childless node invalidates exactly one element.
 *  - `display: none`, so it costs no layout or paint. `querySelectorAll` and
 *    `:has()` still match it — they read the DOM, not the box tree.
 *
 * Tracks plain `isRunning` (not tail-only), exactly like the old root
 * attribute, so the repro's row accounting is unchanged.
 */
const StreamingMarker: FC = () => {
  const isRunning = useAuiState(s => s.message.status?.type === 'running')

  return (
    <span
      aria-hidden="true"
      className="hidden"
      data-message-streaming={isRunning ? 'true' : undefined}
      data-slot="aui_message-streaming-marker"
    />
  )
}

// ── Layered error card pieces ────────────────────────────────────────────
//
// The gateway stamps failed turns with a structured {layer, code, retryable}
// descriptor (metadata.custom.errorSurface — see agent/error_surface.py).
// These leaves render a plain-language headline + recovery actions, both
// resolved from ONE table keyed on the failure code (lib/error-surface.ts,
// i18n `assistant.thread.errorCodes`); the raw provider/gateway text moves to
// a collapsed "Details" line. Older backends never send the descriptor: the
// headline falls back to a generic title and the action row still offers
// Retry / Open logs / Copy error details, so nothing regresses on version skew.

const useErrorSurface = () => useAuiState(s => s.message.metadata?.custom?.errorSurface as ErrorSurface | undefined)

const useErrorText = () =>
  useAuiState(s => {
    const status = s.message.status as { error?: unknown; type?: string } | undefined

    return status?.type === 'incomplete' && typeof status.error === 'string' ? status.error : ''
  })

// When the failure was recorded: the settled bubble's completion (the terminal frame's time), else the
// row's own timestamp for a hydrated card. Never `createdAt`, whose fallback is render time.
const useErrorFailedAt = () =>
  useAuiState(s => {
    const custom = s.message.metadata?.custom as { timelineCompletedAt?: unknown; timelineTimestamp?: unknown }
    const at = custom?.timelineCompletedAt ?? custom?.timelineTimestamp

    return typeof at === 'number' && Number.isFinite(at) && at > 0 ? at : undefined
  })

// Isolated because useNavigate() THROWS outside a <Router> (bare test
// harnesses, embedded panes render threads router-free). The parent gates
// these children's mount on useInRouterContext(), which is safe anywhere.
// `owner` is the agent and machine the chat runs on: a key or account added there unblocks this chat, whatever
// the window or the settings scope last pointed at.
const ProviderSettingsAction: FC<{
  className: string
  keyName?: string
  label: string
  owner: Pick<ErrorActionContext, 'namedProfile' | 'ownerConnectionId' | 'ownerProfile'>
  view?: 'keys'
}> = ({ className, keyName, label, owner, view }) => {
  const navigate = useNavigate()

  const open = () =>
    void navigate(
      owner.ownerProfile
        ? providerSettingsRoute(
            {
              connectionId: owner.ownerConnectionId,
              profile: owner.ownerConnectionId ? owner.namedProfile : owner.ownerProfile
            },
            { key: keyName, view }
          )
        : `${SETTINGS_ROUTE}?tab=providers${view ? `&pview=${view}` : ''}`
    )

  return (
    <button className={className} onClick={open} type="button">
      {label}
    </button>
  )
}

// "Switch provider" for a provider/endpoint/auth/billing failure: opens the
// composer pill's LIVE model menu, whose picks go through `model.switch` on
// this session (use-model-menu-controller.ts) — the same menu the
// `composer.modelPicker` hotkey toggles. Settings → Models only changes the
// default for NEW sessions, so it is the fallback for when no chat surface is
// on screen (requestModelMenuToggle returns false), not the first stop.
// Targeting follows requestModelMenuToggle: the pane under the pointer, else
// the active composer — a click on this card puts the pointer in its own pane.
const SwitchProviderAction: FC<{ className: string; label: string }> = ({ className, label }) => {
  const navigate = useNavigate()

  const switchProvider = useCallback(() => {
    triggerHaptic('selection')

    if (!requestModelMenuToggle()) {
      void navigate(`${SETTINGS_ROUTE}?tab=config:model`)
    }
  }, [navigate])

  return (
    <button className={className} onClick={switchProvider} type="button">
      {label}
    </button>
  )
}

// "Edit message" for a safety refusal: opens the preceding user message in
// the edit composer, the same runtime call the bubble's own click performs
// (user-message.tsx ActionBarPrimitive.Edit). Retry would reproduce the
// refusal; changing the words is the only way forward.
const EditPreviousMessageAction: FC<{ className: string; label: string }> = ({ className, label }) => {
  const threadRuntime = useThreadRuntime()

  const previousUserMessageId = useAuiState(s => {
    const messages = s.thread.messages
    const index = messages.findIndex(message => message.id === s.message.id)

    for (let i = index - 1; i >= 0; i--) {
      if (messages[i].role === 'user') {
        return messages[i].id
      }
    }

    return null
  })

  const beginEdit = useCallback(() => {
    if (!previousUserMessageId) {
      return
    }

    triggerHaptic('selection')
    notifyThreadEditOpen()
    threadRuntime.getMessageById(previousUserMessageId).composer.beginEdit()
  }, [previousUserMessageId, threadRuntime])

  if (!previousUserMessageId) {
    return null
  }

  return (
    <button className={className} onClick={beginEdit} type="button">
      {label}
    </button>
  )
}

// "Compress conversation" for a context overflow: runs /compress against the
// failed turn's OWN session through the app's slash pipeline (the same
// session.compress RPC path the typed command takes — slash.ts `compress`),
// so it inherits the stale-runtime recovery, transcript replacement and
// progress notice instead of re-implementing them here.
const CompressConversationAction: FC<{ className: string; label: string }> = ({ className, label }) => {
  const { t } = useI18n()
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)

  const compress = useCallback(() => {
    const delegate = sessionTileDelegate()

    if (!sessionId || !delegate) {
      notifyError(new Error('slash delegate unavailable'), t.assistant.thread.errorCompressFailed)

      return
    }

    triggerHaptic('submit')
    // A button, not a typed command: kept out of the slash-command usage count.
    void delegate.executeSlash('/compress', sessionId, { typed: false }).catch(error => {
      notifyError(error, t.assistant.thread.errorCompressFailed)
    })
  }, [sessionId, t.assistant.thread.errorCompressFailed])

  return (
    <button className={className} onClick={compress} type="button">
      {label}
    </button>
  )
}

// usage_window: "Switch to Model A" — the plan's recommended model that
// still works past the limit (agent/plan_limits.py picked it). Switches THIS
// session (session.info repaints the composer), then re-runs the refused turn
// only once the switch applied: a guarded target waits for the user's answer,
// and keeping the current model re-runs nothing. Session-only on purpose: the
// user's default stays put.
const SwitchToModelAction: FC<{ className: string; suggestion: UsageLimitSuggestion; suppressReload?: boolean }> = ({
  className,
  suggestion,
  suppressReload = false
}) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const aui = useAui()
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  const [busy, setBusy] = useState(false)

  const switchAndRetry = useCallback(async () => {
    const switchSessionModel = sessionTileDelegate()?.switchSessionModel

    if (!sessionId || !switchSessionModel) {
      notifyError(new Error('session delegate unavailable'), copy.errorSwitchModelFailed)

      return
    }

    triggerHaptic('submit')
    setBusy(true)

    try {
      if (await switchSessionModel(sessionId, suggestion.model, suggestion.provider) && !suppressReload) {
        aui.message().reload()
      }
    } catch (error) {
      notifyError(error, copy.errorSwitchModelFailed)
    } finally {
      setBusy(false)
    }
  }, [aui, copy.errorSwitchModelFailed, sessionId, suggestion.model, suggestion.provider, suppressReload])

  return (
    <button className={className} disabled={busy} onClick={() => void switchAndRetry()} type="button">
      {busy && <Loader2Icon className="size-3 animate-spin" />}
      {copy.errorSwitchToModel(suggestion.label, suggestion.note)}
    </button>
  )
}

// usage_window, Keep going off with a balance: "Use credits" turns the account
// setting on (the same call as Settings → Billing's switch), then re-runs the
// turn. A refusal (remote spending not allowed yet, step-up) opens Billing, which
// explains and fixes it.
const UseCreditsAction: FC<{ className: string; suppressReload?: boolean }> = ({
  className,
  suppressReload = false
}) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const aui = useAui()
  const api = useBillingApi()
  const [busy, setBusy] = useState(false)

  const turnOnCredits = useCallback(async () => {
    triggerHaptic('submit')
    setBusy(true)

    try {
      const result = await api.updateKeepGoingOnCredits(true)

      if (result.ok) {
        if (!suppressReload) {
          aui.message().reload()
        }
      } else {
        requestBillingSettings()
      }
    } catch (error) {
      notifyError(error, copy.errorUseCreditsFailed)
    } finally {
      setBusy(false)
    }
  }, [api, aui, copy.errorUseCreditsFailed, suppressReload])

  return (
    <button className={className} disabled={busy} onClick={() => void turnOnCredits()} type="button">
      {busy && <Loader2Icon className="size-3 animate-spin" />}
      {copy.errorUseCredits}
    </button>
  )
}

// One client-side retry of THIS turn at the provider's own reset moment (#98852,
// option B): arm → visible countdown + Cancel → fires `message().reload()` — the
// exact call behind the Retry button — exactly once. Nothing persists: closing
// the app, switching sessions or unmounting the card drops the timer, and a
// retry that 429s again just shows the card (and this button) again.
const ScheduledRetryAction: FC<{ className: string; resetsAt: number }> = ({ className, resetsAt }) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const aui = useAui()

  // Armed once the user clicks; `fireAt` is the wall-clock ms the timer targets.
  const [fireAt, setFireAt] = useState<null | number>(null)
  const [now, setNow] = useState(() => Date.now())

  // A manual Retry, a new message, or a later turn all make firing wrong: the
  // reload would regenerate a message that is no longer the tail. Same gate
  // `useActionBarReload` applies to the Retry button itself.
  const stale = useAuiState(s => s.thread.isRunning || s.thread.isDisabled || !s.message.isLast)

  useEffect(() => {
    if (fireAt === null || stale) {
      return
    }

    const timer = window.setTimeout(
      () => {
        setFireAt(null)
        aui.message().reload()
      },
      Math.max(0, fireAt - Date.now())
    )

    const tick = window.setInterval(() => setNow(Date.now()), 1000)

    return () => {
      window.clearTimeout(timer)
      window.clearInterval(tick)
    }
  }, [aui, fireAt, stale])

  useEffect(() => {
    if (stale) {
      setFireAt(null)
    }
  }, [stale])

  const delay = scheduledRetryDelayMs(resetsAt, now)

  if (fireAt !== null) {
    return (
      <span className="inline-flex items-center gap-1.5" data-testid="error-retry-scheduled">
        <span className="px-1 text-xs text-muted-foreground">
          {copy.errorRetryScheduled(formatResetClock(resetsAt), formatCountdown(fireAt - now))}
        </span>
        <button className="aui-error-btn aui-error-btn-ghost" onClick={() => setFireAt(null)} type="button">
          {copy.errorRetryScheduledCancel}
        </button>
      </span>
    )
  }

  if (delay === null || stale) {
    return null
  }

  return (
    <button
      className={className}
      onClick={() => {
        triggerHaptic('submit')
        setNow(Date.now())
        setFireAt(resetsAt * 1000)
      }}
      type="button"
    >
      {copy.errorRetryAtResetShort(formatResetClock(resetsAt))}
    </button>
  )
}

// One error card (Error System Overhaul, Figma "Error handling" frame): icon + title +
// body, then one row with the single action on the left and the details toggle on the
// right. The details open into a dark block with the raw error and the diagnostics as
// text links. Severity changes only the tint, the icon colour and the button fill.
const withHaptic = (fn: () => void) => () => {
  triggerHaptic('submit')
  fn()
}

// The profile whose Hermes home this chat runs in (a Bot chat owns its own).
function useOwnerProfile(): string | null | undefined {
  const gatewayProfile = useStore($activeGatewayProfile)

  return useComposerScope().profile || gatewayProfile
}

/** Whether `ownerConnectionId`'s gateway runs on another machine. The chat's own
 *  connection decides (a Bot or a unified Sessions row can differ from the
 *  window's), falling back to the window's mode when the roster hasn't named it. */
function ownerRunsRemotely(
  ownerConnectionId: null | string | undefined,
  ambientMode: 'local' | 'remote' | undefined
): boolean {
  const id = String(ownerConnectionId ?? '').trim()
  const kind = id ? registryConnectionKind(id) : undefined

  if (kind) {
    return kind !== 'local'
  }

  // A tagged source other than `local` is not this computer even before its
  // roster row resolves; an untagged row rides the window's primary backend.
  return id ? id !== LOCAL_CONNECTION_ID : ambientMode === 'remote'
}

/** Remote-ness of the chat this card belongs to, live: a roster that arrives
 *  after the card mounts still gates the local-only actions. */
function useOwnerRemote(): boolean {
  const { connectionId } = useComposerScope()
  const ambientMode = useStore($connection)?.mode

  useStore($connectionsRegistry)

  return ownerRunsRemotely(connectionId, ambientMode)
}

// Open a folder under the profile's Hermes home in the OS file manager (via its logs root).
// A chat owned by another machine's gateway has no such folder on this disk, and opening a
// same-named local one would point the user at the wrong disk.
async function openProfileDir(
  profile: string | null | undefined,
  resolve: (logsRoot: string) => string,
  failedMessage: string,
  remote: boolean
): Promise<void> {
  if (remote) {
    return
  }

  try {
    const root = await window.hermesDesktop?.logsRoot?.(normalizeProfileKey(profile))

    if (!root) {
      notifyError(new Error('logs root unavailable'), failedMessage)

      return
    }

    const result = await window.hermesDesktop?.openDir?.(resolve(root))

    if (result && !result.ok) {
      notifyError(new Error(result.error || 'open failed'), failedMessage)
    }
  } catch (error) {
    notifyError(error, failedMessage)
  }
}

const ErrorCard: FC<{ onDismiss?: () => void }> = ({ onDismiss }) => {
  const surface = useErrorSurface()

  return surface?.code === 'free_plan_limit' ? (
    <FreePlanLimitCard surface={surface} />
  ) : (
    <TurnErrorCard onDismiss={onDismiss} surface={surface} />
  )
}

// A failure a later reply in this chat already got past (lib/chat-messages/error-cards.ts):
// kept as one muted history line with the card's own title, never the live card's
// alert role, Retry or dismiss.
const ResolvedErrorNote: FC = () => {
  const { t } = useI18n()
  const resolved = useAuiState(
    s => s.message.metadata?.custom?.resolvedError as { error: string; surface?: ErrorSurface } | undefined
  )

  if (!resolved) {
    return null
  }

  const { title } = errorCardText(t.assistant.thread, resolveAuthErrorSurface(resolved.surface, resolved.error))

  return (
    <div
      className="flex items-center gap-1.5 px-(--message-text-indent) py-1 text-xs text-muted-foreground"
      data-slot="aui_error-resolved"
    >
      <CheckCircle2 aria-hidden className="size-3.5 shrink-0" />
      <span>{t.assistant.thread.errorResolvedNote(title)}</span>
    </div>
  )
}

const TurnErrorCard: FC<{ onDismiss?: () => void; surface?: ErrorSurface }> = ({ onDismiss, surface }) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const errorText = useErrorText()
  const effectiveSurface = resolveAuthErrorSurface(surface, errorText)
  const [detailsOpen, setDetailsOpen] = useState(false)
  const detailsId = useId()
  const { body, title } = errorCardText(copy, effectiveSurface)
  const severity = errorCardSeverity(effectiveSurface)
  const deferred = effectiveSurface?.code === 'compression_deferred'
  const diagnostics = errorCardShowsDiagnostics(effectiveSurface)

  return (
    <ErrorPrimitive.Root
      className="aui-error-card"
      data-severity={severity}
      data-slot="aui_error-card"
      role={deferred ? 'status' : 'alert'}
    >
      <div className="aui-error-card-head">
        {deferred ? (
          <Codicon aria-hidden className="aui-error-card-icon" name="info" />
        ) : (
          <SquareAlertIcon className="aui-error-card-icon" />
        )}
        <div className="aui-error-card-text">
          <div className="aui-error-card-title">{title}</div>
          <div className="aui-error-card-body">{body}</div>
        </div>
      </div>
      <div className="aui-error-card-row">
        <ErrorCardActionRow surface={effectiveSurface} />
        {diagnostics && (
          <button
            aria-controls={detailsId}
            aria-expanded={detailsOpen}
            className="aui-error-card-toggle"
            onClick={() => setDetailsOpen(open => !open)}
            type="button"
          >
            {detailsOpen ? copy.errorHideDetails : copy.errorDetails}
          </button>
        )}
      </div>
      {diagnostics && (
        <ErrorDetailsBlock errorText={errorText} hidden={!detailsOpen} id={detailsId} surface={effectiveSurface} />
      )}
      {severity === 'degraded' && onDismiss && (
        <button aria-label={copy.dismissError} className="aui-error-card-close" onClick={onDismiss} type="button">
          <XIcon aria-hidden className="size-4" />
        </button>
      )}
    </ErrorPrimitive.Root>
  )
}

// Dark block: the raw error, then Copy / Open logs / Send diagnostics as text links.
const ErrorDetailsBlock: FC<{ errorText: string; hidden: boolean; id: string; surface?: ErrorSurface }> = ({
  errorText,
  hidden,
  id,
  surface
}) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const model = useStore($currentModel)
  const connection = useStore($connection)
  const ownerProfile = useOwnerProfile()
  const remoteConnection = connection?.mode === 'remote'

  const failedAt = useErrorFailedAt()

  const diagnosticsText = useCallback(
    () => formatErrorDiagnostics({ errorText, failedAt, model: model || undefined, surface }),
    [errorText, failedAt, model, surface]
  )

  return (
    <div className="aui-error-details" data-slot="aui_error-details" hidden={hidden} id={id}>
      {/* Nous DS Copy (portal /ds/components/copy, CommandBlock): the raw error on
          the dark code slab with the copy glyph at its end. */}
      {errorText && (
        <div className="aui-error-details-slab">
          <code className="aui-error-details-raw" data-selectable-text="true">
            {errorText}
          </code>
          <CopyButton appearance="icon" className="aui-error-copy-glyph" label={copy.errorCopyRaw} text={errorText} />
        </div>
      )}
      <div className="aui-error-details-links">
        <CopyButton
          appearance="inline"
          className="aui-error-details-link"
          iconClassName="hidden"
          label={copy.errorDetailsCopy}
          text={diagnosticsText}
        />
        {window.hermesDesktop?.logsRoot && (
          <button
            className="aui-error-details-link"
            // These are THIS desktop's log files, always on this machine even
            // when the chat itself runs on a remote gateway.
            onClick={() => void openProfileDir(ownerProfile, root => root, copy.errorOpenLogsFailed, false)}
            type="button"
          >
            {remoteConnection ? copy.errorOpenDesktopLogs : copy.errorOpenLogs}
          </button>
        )}
        <button
          className="aui-error-details-link"
          onClick={() => requestSendDiagnostics(diagnosticsText())}
          type="button"
        >
          {copy.errorSendDiagnostics}
        </button>
      </div>
    </div>
  )
}

/** False on a reply to a delivered result: its turn has no prompt of the user's to resend. */
const useCanRerunTurn = () => useAuiState(s => !answersDeliveredResult(s.thread.messages, s.message.id))

const ErrorCardActionRow: FC<{ surface?: ErrorSurface }> = ({ surface }) => {
  const inRouter = useInRouterContext()
  const remote = useOwnerRemote()
  const canRerun = useCanRerunTurn()
  const actions = errorCardActions(surface, canRerun)
  // A remote disk has no folder on this machine to open: Retry is the action
  // left once the user frees space there, so it takes the primary slot.
  const folderActionHidden = remote && actions.primary === 'open_hermes_folder'
  const retryFallback = canRerun && !surface?.toolsMayHaveRun ? 'retry' : null
  const primary = folderActionHidden ? (actions.secondary ?? retryFallback) : actions.primary
  const secondary = folderActionHidden ? undefined : actions.secondary

  return (
    <div className="aui-error-card-actions">
      {primary && <ErrorActionControl action={primary} inRouter={inRouter} surface={surface} variant="primary" />}
      {secondary && <ErrorActionControl action={secondary} inRouter={inRouter} surface={surface} variant="link" />}
    </div>
  )
}

interface ErrorActionContext {
  className: string
  copy: Translations['assistant']['thread']
  inRouter: boolean
  link: boolean
  ownerConnectionId?: null | string
  ownerProfile: string | null | undefined
  /** The agent the chat itself names; empty when `ownerProfile` is only the window's current one. */
  namedProfile?: null | string
  /** The chat's gateway is another machine: no local folder actions. */
  remote: boolean
  surface?: ErrorSurface
  target: ComposerTarget
}

// Continue a cut-off reply: send "continue" through this chat's composer as if typed. When no
// composer can take a submit right now, leave the word in the input for the user to send.
function continueCutOffReply(target: ComposerTarget) {
  if (!requestComposerSubmit('continue', { target })) {
    requestComposerInsert('continue', { target })
  }
}

const textButton = (className: string, onClick: () => void, label: ReactNode) => (
  <button className={className} onClick={withHaptic(onClick)} type="button">
    {label}
  </button>
)

// Out of credits runs the same recovery as the banner and toast: the failing provider's own
// billing page (Nous → Settings → Billing). A plan limit is Nous billing. Without this chat's
// billing descriptor Hermes doesn't know where a third-party provider bills, so no button.
const sameProvider = (a?: string | null, b?: string | null) =>
  Boolean(a && b && a.trim().toLowerCase() === b.trim().toLowerCase())

const OpenBillingAction: FC<{ className: string; label: string; surface?: ErrorSurface }> = ({
  className,
  label,
  surface
}) => {
  const runtimeId = useStore(useSessionView().$runtimeId)
  const wall = useStore(useMemo(() => sessionBillingBlock(runtimeId), [runtimeId]))

  // This chat's wall, and only for the provider this card failed on: a later wall from another
  // provider in the same chat must not retarget an older card.
  const block =
    surface?.code !== 'usage_window' &&
    wall &&
    sameProvider(wall.block.provider, surface?.provider)
      ? wall.block
      : null

  const nousBilling = surface?.code === 'usage_window' || (surface?.provider || 'nous').toLowerCase() === 'nous'

  if (!block && !nousBilling) {
    return null
  }

  return textButton(className, () => (block ? runBillingRecovery(block) : requestBillingSettings()), label)
}

/** The agent and machine a chat belongs to, as provider setup takes them. */
function chatOwnerScope({
  namedProfile,
  ownerConnectionId: connectionId,
  ownerProfile
}: Pick<ErrorActionContext, 'namedProfile' | 'ownerConnectionId' | 'ownerProfile'>) {
  // A chat that names no agent runs on the one its backend was started for, which may not be `default`.
  if (connectionId !== undefined) {
    return { connectionId, profile: namedProfile ? normalizeProfileKey(namedProfile) : null }
  }

  const key = normalizeProfileKey(ownerProfile)
  const profile = key === 'default' ? undefined : key

  // With no machine known, `undefined` means "the agent this window is on", which may not be the default one.
  return profile ?? (namedProfile ? key : undefined)
}

/** The free sign-in dialog runs for the window's agent; any other chat's signs in through provider setup. */
function signInFreeTier(owner: Parameters<typeof chatOwnerScope>[0]) {
  const { namedProfile, ownerConnectionId } = owner

  const elsewhere =
    (ownerConnectionId && settingsOwnerElsewhere({ connectionId: ownerConnectionId, profile: namedProfile ?? '' })) ||
    (namedProfile && normalizeProfileKey(namedProfile) !== normalizeProfileKey(getApiRequestProfile()))

  if (elsewhere) {
    startManualProviderOAuth('nous', chatOwnerScope(owner))
  } else {
    openFreeTierSignIn()
  }
}

// One renderer per action (Error System Overhaul action table → the app's existing handlers).
const ERROR_ACTION_RENDERERS: Record<ErrorActionId, (ctx: ErrorActionContext) => ReactNode> = {
  switch_to_model: ({ className, surface }) => {
    const suggestion = surface?.usageLimit?.suggestions[0]

    return suggestion ? (
      <SwitchToModelAction
        className={className}
        suggestion={suggestion}
        suppressReload={surface?.toolsMayHaveRun === true}
      />
    ) : null
  },
  use_credits: ({ className, surface }) => (
    <UseCreditsAction className={className} suppressReload={surface?.toolsMayHaveRun === true} />
  ),
  upgrade_plan: ({ className, copy }) => textButton(className, requestBillingSettings, copy.errorUpgradePlan),
  open_billing: ({ className, copy, surface }) => (
    <OpenBillingAction className={className} label={copy.errorOpenBillingSettings} surface={surface} />
  ),
  retry: ({ className, copy }) => (
    <ActionBarPrimitive.Reload asChild>
      <button
        className={className}
        onClick={() => {
          triggerHaptic('submit')
          recordAction(DESKTOP_BUTTON_ACTIONS.messageRetry, 'click')
        }}
        type="button"
      >
        {copy.errorRetry}
      </button>
    </ActionBarPrimitive.Reload>
  ),
  retry_at_reset: ({ className, surface }) =>
    surface?.resetsAt !== undefined ? <ScheduledRetryAction className={className} resetsAt={surface.resetsAt} /> : null,
  // Older backends omit `api_key_env`; the API-keys list alone is still the right place.
  update_api_key: ({ className, copy, inRouter, surface, ...owner }) =>
    inRouter ? (
      <ProviderSettingsAction
        className={className}
        keyName={surface?.apiKeyEnv}
        label={copy.errorUpdateApiKey}
        owner={owner}
        view="keys"
      />
    ) : null,
  set_up_provider: ({ className, copy, ...owner }) =>
    textButton(
      className,
      () => startManualOnboarding(null, chatOwnerScope(owner)),
      copy.errorProviderMissing.action
    ),
  sign_in_again: ({ className, copy, surface, ...owner }) =>
    isOAuthReauthSurface(surface)
      ? textButton(
          className,
          () => startManualProviderOAuth(surface.provider, chatOwnerScope(owner)),
          copy.errorSignInAgain(surface.providerLabel || surface.provider)
        )
      : null,
  sign_in_free_tier: ({ className, copy, ...owner }) =>
    textButton(className, () => signInFreeTier(owner), copy.errorSignInFreeTier),
  connect_provider: ({ className, copy, inRouter, ...owner }) =>
    inRouter ? <ProviderSettingsAction className={className} label={copy.errorConnectProvider} owner={owner} /> : null,
  switch_provider: ({ className, copy, inRouter }) =>
    inRouter ? <SwitchProviderAction className={className} label={copy.errorSwitchProvider} /> : null,
  open_model_settings: ({ className, copy, inRouter }) =>
    inRouter ? <SwitchProviderAction className={className} label={copy.errorOpenModelSettings} /> : null,
  choose_model: ({ className, copy, link }) =>
    textButton(className, () => setModelPickerOpen(true), link ? copy.errorChooseModelLink : copy.errorChooseModel),
  compress: ({ className, copy }) => (
    <CompressConversationAction className={className} label={copy.errorCompressConversation} />
  ),
  start_new_session: ({ className, copy, link }) =>
    textButton(className, requestFreshSession, link ? copy.errorStartNewChatLink : copy.errorStartNewSession),
  edit_message: ({ className, copy }) => <EditPreviousMessageAction className={className} label={copy.editMessage} />,
  open_hermes_folder: ({ className, copy, ownerProfile, remote }) =>
    // The owner's Hermes home lives on the gateway's disk, not this one.
    remote || !window.hermesDesktop?.logsRoot
      ? null
      : textButton(
          className,
          () =>
            void openProfileDir(
              ownerProfile,
              root => root.replace(/[\\/]+logs[\\/]*$/, ''),
              copy.errorOpenHermesFolderFailed,
              remote
            ),
          copy.errorOpenHermesFolder
        ),
  continue: ({ className, copy, target }) =>
    textButton(className, () => continueCutOffReply(target), copy.errorContinue),
  open_provider_settings: ({ className, copy, surface }) => {
    const url = providerSettingsUrl(surface)

    return url
      ? textButton(
          className,
          () => openExternalLink(url),
          copy.errorOpenProviderSettings(errorProviderName(copy, surface))
        )
      : null
  },
  open_setup_guide_tls: ({ className, copy, link }) =>
    textButton(
      className,
      () => openExternalLink(ERROR_SETUP_GUIDE_URLS.tls),
      link ? copy.errorSetupGuideLink : copy.errorOpenSetupGuide
    ),
  open_setup_guide_local: ({ className, copy, link }) =>
    textButton(
      className,
      () => openExternalLink(ERROR_SETUP_GUIDE_URLS.local),
      link ? copy.errorSetupGuideLink : copy.errorOpenSetupGuide
    )
}

const ErrorActionControl: FC<{
  action: ErrorActionId
  inRouter: boolean
  surface?: ErrorSurface
  variant: 'link' | 'primary'
}> = ({ action, inRouter, surface, variant }) => {
  const { t } = useI18n()
  const { connectionId: ownerConnectionId, profile: namedProfile, target } = useComposerScope()
  const ownerProfile = useOwnerProfile()
  const remote = useOwnerRemote()
  const link = variant === 'link'

  return ERROR_ACTION_RENDERERS[action]({
    // Nous DS Button (portal /ds/components/button): the one action is `secondary`,
    // the optional second one is `ghost`.
    className: link ? 'aui-error-btn aui-error-btn-ghost' : 'aui-error-btn aui-error-btn-secondary',
    copy: t.assistant.thread,
    inRouter,
    link,
    ownerConnectionId,
    ownerProfile,
    namedProfile,
    remote,
    surface,
    target
  })
}

interface ReadAloudActionState {
  disabled: boolean
  isPreparing: boolean
  isSpeaking: boolean
  menuLabel: string
  onActivate: (event?: { shiftKey?: boolean }) => void
  tooltip: string
}

function useReadAloudAction({
  fullResponseAvailable,
  getFullText,
  getText,
  messageId
}: {
  fullResponseAvailable: boolean
  getFullText: () => string
  getText: () => string
  messageId: string
}): ReadAloudActionState {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const voicePlayback = useStore($voicePlayback)
  const view = useSessionView()
  const sessionId = useStore(view.$runtimeId)
  // A Bot chat's session owns its own (connection, profile) → its own TTS voice.
  const { connectionId, profile } = useComposerScope()

  const readAloudStatus =
    voicePlayback.source === 'read-aloud' && voicePlayback.messageId === messageId ? voicePlayback.status : 'idle'

  const isPreparing = readAloudStatus === 'preparing'
  const isSpeaking = readAloudStatus === 'speaking'
  const anyPlaybackActive = voicePlayback.status !== 'idle'

  // Default reads the current reply's answer only; Shift-click reads the whole response
  // group, notes included (#118864, #178467).
  const read = useCallback(
    async (full: boolean) => {
      const text = full ? getFullText() : getText()

      if (!text || $voicePlayback.get().status !== 'idle') {
        return
      }

      try {
        await playSpeechText(text, { connectionId, messageId, profile, source: 'read-aloud' })
        markAssistantIdSpoken(sessionId, view.$messages.get(), messageId)
      } catch (error) {
        notifyError(error, copy.readAloudFailed)
      }
    },
    [connectionId, copy.readAloudFailed, getFullText, getText, messageId, profile, sessionId, view.$messages]
  )

  const onActivate = useCallback(
    (event?: { shiftKey?: boolean }) => {
      triggerHaptic('selection')
      void (isSpeaking ? stopVoicePlayback() : read(Boolean(event?.shiftKey)))
    },
    [isSpeaking, read]
  )

  return {
    disabled: isPreparing || (!isSpeaking && anyPlaybackActive),
    isPreparing,
    isSpeaking,
    menuLabel: isSpeaking ? copy.stopReading : copy.readAloud,
    onActivate,
    tooltip: isPreparing
      ? copy.preparingAudio
      : isSpeaking
        ? copy.stopReading
        : fullResponseAvailable
          ? `${copy.readAloud} (${copy.readAloudFullResponseHint})`
          : copy.readAloud
  }
}

const AssistantActionBar: FC<MessageActionProps & { durationS?: number }> = ({
  durationS,
  fullResponseAvailable,
  getFullResponseText,
  messageId,
  getMessageText,
  onBranchInNewChat
}) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const scope = useComposerScope()
  const readOnly = isWatchWindow()
  // Read lazily at action time; the same gate decides whether Reply is offered
  // at all (an empty/tool-only reply has no quotable line).
  const canReply = !readOnly && Boolean(scope.sessionKey) && Boolean(replyExcerpt(getMessageText()))
  const replyRowId = useAuiState(state => state.message.metadata?.custom?.rowId as number | undefined)
  const surface = useErrorSurface()
  const { reload: reloadMessage, disabled: actionBarReloadDisabled } = useActionBarReload()
  const canRerun = useCanRerunTurn()
  const reloadDisabled = actionBarReloadDisabled || !canRerun || surface?.toolsMayHaveRun === true
  const touch = useStore($touchPointer)

  const startReply = () => {
    startReplyToMessage({
      author: 'assistant',
      messageId,
      readOnly,
      rowId: replyRowId,
      scopeKey: scope.sessionKey,
      target: scope.target,
      text: getMessageText()
    })
  }

  // Read aloud says the answer: the notes a "Worked for" line holds are left to Shift-click, whether
  // or not the reader opened that line. A reply that is nothing but notes is read as it is.
  const messageRuntime = useMessageRuntime()
  const notes = use(TurnWorkFoldContext)?.notes?.[messageId]

  const getSpokenText = useCallback(
    () =>
      messageContentText(messageRuntime.getState().content.filter((_, index) => !notes?.includes(index))) ||
      getMessageText(),
    [getMessageText, messageRuntime, notes]
  )

  const readAloud = useReadAloudAction({
    fullResponseAvailable: fullResponseAvailable || Boolean(notes?.length),
    getFullText: getFullResponseText,
    getText: getSpokenText,
    messageId
  })

  const reload = useCallback(() => {
    if (reloadDisabled) {
      return
    }

    triggerHaptic('submit')
    recordAction(DESKTOP_BUTTON_ACTIONS.messageRetry, 'click')
    reloadMessage()
  }, [reloadDisabled, reloadMessage])

  const branchInNewChat = onBranchInNewChat
    ? () => {
        triggerHaptic('selection')
        onBranchInNewChat(messageId)
      }
    : undefined

  const copyButton = (
    <CopyButton
      appearance="icon"
      buttonSize="icon"
      label={copy.copy}
      onCopied={() => recordAction(DESKTOP_BUTTON_ACTIONS.messageCopy, 'click')}
      text={getMessageText}
    />
  )

  return (
    <div className="relative flex w-full shrink-0 items-center justify-end gap-1.5">
      {durationS !== undefined && (
        <span
          className="mr-auto select-none px-0.5 text-xs leading-5 tabular-nums text-muted-foreground"
          data-slot="aui_turn-duration"
          title={t.assistant.thread.turnDuration(formatElapsed(durationS))}
        >
          ⏱ {formatElapsed(durationS)}
        </span>
      )}
      <ActionBarPrimitive.Root
        className={
          // NOTE: intentionally NOT `hideWhenRunning`. That prop unmounts the
          // bar while the thread streams, which collapses every completed
          // assistant message's footer by this bar's height and shifts the
          // whole conversation when the turn resolves. The bar is already
          // invisible by default (opacity-0 + pointer-events-none, reveals on
          // hover), so keeping it mounted reserves stable layout height with
          // no visual change during streaming. The footer carries the hover
          // state (response-hover.ts), not a `group` on the whole turn.
          'relative flex flex-row items-center justify-end gap-1.5 py-1.5 opacity-0 pointer-events-none in-data-response-hover:pointer-events-auto in-data-response-hover:opacity-100 focus-within:pointer-events-auto focus-within:opacity-100'
        }
        data-slot="aui_msg-actions"
      >
        <div className="aui-message-actions-desktop flex items-center justify-end gap-1.5">
          {canReply && (
            <TooltipIconButton onClick={startReply} tooltip={copy.reply}>
              <Codicon name="reply" size="0.875rem" />
            </TooltipIconButton>
          )}
          <MessageHoverTime className="mr-1 px-0.5" />
          {branchInNewChat && (
            <TooltipIconButton onClick={branchInNewChat} tooltip={copy.branchNewChat}>
              <GitForkIcon className="size-3.5" />
            </TooltipIconButton>
          )}
          {copyButton}
          {fullResponseAvailable && (
            <CopyButton appearance="icon" buttonSize="icon" label={copy.copyFullResponse} text={getFullResponseText} />
          )}
          <ReadAloudButton action={readAloud} />
          <TooltipIconButton disabled={reloadDisabled} onClick={reload} tooltip={copy.refresh}>
            <RefreshCwIcon className="size-3.5" />
          </TooltipIconButton>
        </div>
        {/* Mounted only on touch: each Radix menu root adds a document key
            listener, and the CSS already hides this cluster everywhere else. */}
        {touch && (
          <div className="aui-message-actions-touch items-center justify-end gap-1">
            {copyButton}
            <ActionsMenu
              ariaLabel={copy.moreActions}
              items={kit => (
                <>
                  {canReply &&
                    renderActionItem(kit, { icon: 'reply', key: 'reply', label: copy.reply, onSelect: startReply })}
                  {branchInNewChat &&
                    renderActionItem(kit, {
                      icon: 'git-branch',
                      key: 'branch',
                      label: copy.branchNewChat,
                      onSelect: branchInNewChat
                    })}
                  {fullResponseAvailable && (
                    <CopyButton
                      appearance={kit.copyAppearance}
                      label={copy.copyFullResponse}
                      text={getFullResponseText}
                    />
                  )}
                  {renderActionItem(kit, {
                    iconNode: <AudioLines className="size-3.5" />,
                    key: 'read-aloud',
                    label: readAloud.menuLabel,
                    onSelect: () => readAloud.onActivate(),
                    disabled: readAloud.disabled
                  })}
                  {renderActionItem(kit, {
                    iconNode: <RefreshCwIcon className="size-3.5" />,
                    key: 'refresh',
                    label: copy.refresh,
                    disabled: reloadDisabled,
                    onSelect: reload
                  })}
                </>
              )}
            >
              <Button aria-label={copy.moreActions} size="icon" type="button" variant="ghost">
                <MoreHorizontal className="size-3.5" />
              </Button>
            </ActionsMenu>
          </div>
        )}
      </ActionBarPrimitive.Root>
      <ReactionSlot messageId={messageId} />
    </div>
  )
}

/**
 * ONE slot, Slack-style: the picker trigger and the landed reaction are
 * the same element, so reacting never shifts layout. Empty → ☺, hidden
 * until hover like its action-bar neighbors (state lives in styles.css
 * — the aui_msg-reactions rules outweigh Tailwind utilities here).
 * Reacted → the emoji itself, always visible at full strength, and
 * clicking it reopens the picker to switch or retract. Outside
 * ActionBarPrimitive.Root so a landed reaction doesn't ride the bar's
 * hover opacity.
 */
const ReactionSlot: FC<{ messageId: string }> = ({ messageId }) => {
  const { t } = useI18n()
  const [pickerOpen, setPickerOpen] = useState(false)
  const { enabled: reactionsEnabled, react, reactions: shownReactions } = useMessageReactions(messageId, 'assistant')

  const pickEmoji = useCallback(
    (emoji: null | string) => {
      setPickerOpen(false)
      react(emoji)
    },
    [react]
  )

  if (!reactionsEnabled && !shownReactions.length) {
    return null
  }

  return (
    <ReactionPicker
      onOpenChange={setPickerOpen}
      onSelect={pickEmoji}
      open={pickerOpen}
      selected={shownReactions.find(reaction => reaction.author === 'user')?.emoji}
    >
      <TooltipIconButton
        data-reacted={shownReactions.length > 0 || undefined}
        data-slot="aui_msg-reactions"
        data-state={pickerOpen ? 'open' : undefined}
        onClick={reactionsEnabled ? () => setPickerOpen(open => !open) : undefined}
        tooltip={t.assistant.thread.react}
      >
        {shownReactions.length > 0 ? (
          <span className="flex items-center gap-0.5 text-[0.8125rem] leading-none">
            {shownReactions.map(reaction => (
              <span className="reaction-pop" key={`${reaction.author}-${reaction.emoji}`}>
                {reaction.emoji}
              </span>
            ))}
          </span>
        ) : (
          <SmilePlusIcon className="size-3.5" />
        )}
      </TooltipIconButton>
    </ReactionPicker>
  )
}

/**
 * The landed reaction of a reply that has no footer of its own. Only the last reply of a response
 * keeps the footer, and a tapback the agent answers adds a reply below: without this the reaction
 * would vanish from the message at the moment it is acted on.
 */
const LandedReactions: FC<{ messageId: string }> = ({ messageId }) => {
  const { reactions } = useMessageReactions(messageId, 'assistant')

  return reactions.length > 0 ? (
    <div className="flex min-h-6 items-center justify-end px-(--message-text-indent)">
      <ReactionSlot messageId={messageId} />
    </div>
  ) : null
}

const ReadAloudButton: FC<{ action: ReadAloudActionState }> = ({ action }) => {
  const Icon = action.isPreparing ? Loader2Icon : action.isSpeaking ? VolumeXIcon : AudioLines

  return (
    <TooltipIconButton disabled={action.disabled} onClick={action.onActivate} tooltip={action.tooltip}>
      <Icon className={cn('size-3.5', action.isPreparing && 'animate-spin')} />
    </TooltipIconButton>
  )
}

const AssistantFooter: FC<MessageActionProps & { durationS?: number }> = ({ durationS, ...props }) => {
  const footerRef = useRef<HTMLDivElement>(null)
  useResponseHover(footerRef)

  return (
    <div
      className="flex min-h-6 flex-col items-end gap-1 pr-(--message-text-indent) pl-(--message-text-indent)"
      data-slot="aui_msg-footer"
      ref={footerRef}
    >
      <BranchPickerPrimitive.Root
        className="inline-flex h-6 items-center gap-1 text-xs text-muted-foreground"
        hideWhenSingleBranch
      >
        <BranchPickerPrimitive.Previous className="grid size-6 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-35">
          <Codicon name="chevron-left" size="0.875rem" />
        </BranchPickerPrimitive.Previous>
        <span className="tabular-nums">
          <BranchPickerPrimitive.Number /> / <BranchPickerPrimitive.Count />
        </span>
        <BranchPickerPrimitive.Next className="grid size-6 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:cursor-default disabled:opacity-35">
          <Codicon name="chevron-right" size="0.875rem" />
        </BranchPickerPrimitive.Next>
      </BranchPickerPrimitive.Root>
      <AssistantActionBar durationS={durationS} {...props} />
    </div>
  )
}