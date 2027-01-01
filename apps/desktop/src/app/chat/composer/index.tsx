import { ComposerPrimitive } from '@assistant-ui/react'
import { SLASH_COMMAND_RE } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import {
  type ClipboardEvent,
  type CompositionEvent,
  type FormEvent,
  type KeyboardEvent,
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef
} from 'react'

import { useTourMarker } from '@/app/chat/tour-marker'
import { useHudComposerDrag } from '@/app/hud/composer-drag'
import { ComposerSurfaceBacking } from '@/app/redesign/composer-surface-backing'
import { composerFloatingStrip, composerSurfaceRing } from '@/components/chat/composer-dock'
import { useSetupChatView } from '@/components/onboarding/first-run/assembly'
import { OnboardingSkip } from '@/components/onboarding/skip-setup'
import { Slot as ContribSlot } from '@/contrib/react/slot'
import { useI18n } from '@/i18n'
import { chatMessageText } from '@/lib/chat-messages'
import { sanitizeComposerInput } from '@/lib/composer-input-sanitize'
import { DATA_IMAGE_URL_RE } from '@/lib/embedded-images'
import { triggerHaptic } from '@/lib/haptics'
import { $touchPointer } from '@/lib/touch-interaction'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { sessionCompacting } from '@/store/compaction'
import { newSessionDraftAnnouncedFor } from '@/store/composer'
import { $composerAutopredict } from '@/store/composer-autopredict'
import { draftRetry } from '@/store/composer-draft-retry'
import {
  browseBackward,
  browseForward,
  deriveUserHistory,
  isBrowsingHistory,
  resetBrowseState
} from '@/store/composer-input-history'
import { POPOUT_WIDTH_REM } from '@/store/composer-popout'
import { $composerEnterSends } from '@/store/composer-prefs'
import { parkQueuedPrompts } from '@/store/composer-queue'
import { $hudMode } from '@/store/hud'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { useReplyPaused } from '@/store/paused-replies'
import { sessionBlockingPrompt } from '@/store/prompts'
import { $replyTargets, clearReplyTarget } from '@/store/reply-target'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { useEditorTextDirection } from '@/store/text-direction'
import { $threadScrolledUpBySession } from '@/store/thread-scroll'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import { useTheme } from '@/themes'

import { type ChatConnectionStatus, composerConnectionUnusable } from '../connection-status'

import { deriveBusySubmitState } from './busy-submit-state'
import { ComposerDockGlow, ComposerPopoutChrome, QueuedEditBanner } from './chat-bar-parts'
import { ComposerCodingStatus } from './coding-status'
import { useCompactControlsSheet } from './compact-controls-sheet'
import { ComposerTopSlot } from './composer-top-slot'
import {
  acceptsTriggerCompletion,
  composerInputWidthClass,
  composerSurfaceMode,
  implicitSlashAcceptIndex,
  liveComposerDraft,
  type QueueEditState,
  slashArgStage
} from './composer-utils'
import { ComposerConnectionNotice, ComposerStartingNotice } from './connection-notice'
import { ContextMenu } from './context-menu'
import { COMPOSER_AREAS } from './contrib'
import { ComposerControls } from './controls'
import { ComposerDirectiveActions } from './directive-actions'
import { COMPOSER_DROP_ACTIVE_CLASS, COMPOSER_DROP_FADE_CLASS } from './drop-affordance'
import { canSteerLiveDraft, resolveComposerEnterKeyIntent } from './enter-key-mode'
import { escapeHaltsTurn } from './escape-halts-turn'
import { markActiveComposer } from './focus'
import { HelpHint } from './help-hint'
import { HistoryGhost, useHistorySuggestion } from './history-ghost'
import { useAtCompletions } from './hooks/use-at-completions'
import { useCardWaitingSubmit } from './hooks/use-card-waiting-submit'
import { useComposerBusyInput } from './hooks/use-composer-busy-input'
import { useComposerComposing } from './hooks/use-composer-composing'
import { composerEnterGuard, controlsDisabled, useComposerConnection } from './hooks/use-composer-connection'
import { useComposerDraft } from './hooks/use-composer-draft'
import { useComposerDrop } from './hooks/use-composer-drop'
import { useComposerEditorFlush } from './hooks/use-composer-editor-flush'
import { useComposerEscCancel } from './hooks/use-composer-esc-cancel'
import { useComposerImageRequests } from './hooks/use-composer-image-requests'
import { useComposerMetrics } from './hooks/use-composer-metrics'
import { useComposerPlaceholder } from './hooks/use-composer-placeholder'
import { useComposerPopout } from './hooks/use-composer-popout'
import { useComposerQueue } from './hooks/use-composer-queue'
import { useComposerScreenshot } from './hooks/use-composer-screenshot'
import { useComposerSubmit } from './hooks/use-composer-submit'
import { useComposerSurfaceFocus } from './hooks/use-composer-surface-focus'
import { useComposerTextRequests } from './hooks/use-composer-text-requests'
import { triggerKeyUpHandler, triggerMouseUpHandler, useComposerTrigger } from './hooks/use-composer-trigger'
import { useComposerUndo } from './hooks/use-composer-undo'
import { useComposerUrlDialog } from './hooks/use-composer-url-dialog'
import { useComposerVoice } from './hooks/use-composer-voice'
import { useEmojiCompletions } from './hooks/use-emoji-completions'
import { useIdleCaret } from './hooks/use-idle-caret'
import { useComposerMicroActions } from './hooks/use-micro-actions'
import { useMiddlewareSubmit } from './hooks/use-middleware-submit'
import { usePromptSuggestion } from './hooks/use-prompt-suggestion'
import { useSlashCompletions } from './hooks/use-slash-completions'
import { useStatusDrawer } from './hooks/use-status-drawer'
import { useSessionStatusPresence } from './hooks/use-status-presence'
import { shouldConvertPasteToAttachment } from './large-paste'
import { ActionBadges } from './micro-actions'
import { chipPastedRefs, chipTypedPathOnSpace } from './path-refs'
import { pausedReplyControls, queueableReplyPause } from './paused-reply'
import { ClassicComposerBody } from './portal/classic-composer-body'
import { usePortalAnnouncer } from './portal/portal-announcer'
import { PortalComposerBelowCard, portalShellClass } from './portal/portal-composer-below-card'
import { PortalComposerHost } from './portal/portal-composer-host'
import { PortalProjectTab } from './portal/portal-project-tab'
import { PreparedImageRecovery } from './prepared-image-recovery'
import { PromptSuggestionHint } from './prompt-suggestion-hint'
import { renderComposerQueueSlot, useComposerQueueScopeKey } from './queue-slot'
import { ComposerReplyBar } from './reply-bar'
import { RestoredDraftNotice } from './restored-draft-notice'
import {
  beginComposerComposition,
  deleteChipBeforeCaret,
  deleteSelectionInEditor,
  insertComposerContentsAtCaret,
  RICH_INPUT_SLOT
} from './rich-editor'
import { useComposerScope, useComposerSurfaceId } from './scope'
import { SendTargetHint } from './send-target-hint'
import { ComposerStatusStack } from './status-stack'
import { SessionStatusDrawer, StatusDrawerToggle } from './status-stack/drawer'
import { useStatusBinding } from './status-stack/durable-status'
import { extractClipboardImageBlobs, openDirectiveScope } from './text-utils'
import { composerTextEntryProps, touchTapFocusHandlers } from './touch-text-entry'
import { ComposerTriggerPopover } from './trigger-popover'
import type { ChatBarProps } from './types'
import { isRedoShortcut, isUndoShortcut } from './undo-history'
import { UrlDialog } from './url-dialog'
import {
  chipTypedUrlOnSpace,
  markdownLinkFor,
  resolveExactLinkPaste,
  selectionLinkLabel
} from './url-refs'
import { VoiceActivity, VoicePlaybackActivity } from './voice-activity'



/** The composer's layout branch, kept out of ChatBar's own branch count. */
function composerInputWidthClassFor(redesigned: boolean, stacked: boolean) {
  return composerInputWidthClass(redesigned || stacked)
}

/** The shared scope key the two composer bodies use; one branch, outside ChatBar. */
function portalScopeKey(activeQueueSessionKey: string | null | undefined, freshDraftKey: string | undefined) {
  return activeQueueSessionKey ?? freshDraftKey ?? 'new'
}

/** The history ghost is off with the input, or when the user turns composer autopredict off. */
function historyGhostDisabled(inputDisabled: boolean, autopredict: boolean): boolean {
  return inputDisabled || !autopredict
}

/** Grid areas for the menu / input / controls row: one row when roomy, input
 *  above menu + controls when stacked, and one area per row once two touch-size
 *  controls no longer fit side by side. */
function controlRowGridClass(singleColumn: boolean, stacked: boolean): string {
  if (singleColumn) {
    return 'grid-cols-[minmax(0,1fr)] gap-(--composer-row-gap) [grid-template-areas:"input"_"menu"_"controls"]'
  }

  return stacked
    ? 'grid-cols-[auto_1fr] gap-(--composer-row-gap) [grid-template-areas:"input_input"_"menu_controls"]'
    : 'grid-cols-[auto_1fr_auto] items-center gap-(--composer-control-gap) [grid-template-areas:"menu_input_controls"]'
}

/** The "+" group. The redesign centres its children like the trailing group's,
 *  so "+" stays on the mic/Send axis even beside a taller contributed action;
 *  classic stays top-aligned with its optical nudge. */
/**
 * assistant-ui requires an Input for its composer-state binding (text, IME,
 * paste and form submit), while the visible editor is contentEditable.
 *
 * `asChild` avoids TextareaAutosize's synchronous scrollHeight measurement on
 * every value change: profiling 400-char typing found >900ms spent measuring
 * an invisible input. Keep the plain textarea hidden and out of tab order.
 */
function ComposerStateInput() {
  return (
    <ComposerPrimitive.Input asChild submitMode="ctrlEnter" tabIndex={-1} unstable_focusOnScrollToBottom={false}>
      <textarea
        aria-hidden
        autoCapitalize="off"
        autoComplete="off"
        autoCorrect="off"
        className="sr-only"
        spellCheck={false}
        tabIndex={-1}
      />
    </ComposerPrimitive.Input>
  )
}

/** Notice strip above the composer surface: send target, action badges, image recovery, onboarding skip. */
function ComposerAboveStrip({
  activeQueueSessionKey,
  busy,
  connection,
  disabled,
  hasComposerPayload,
  hasDraftText,
  onRestoreImage,
  requestBusyConfig,
  setupGuide,
  statusSessionId
}: {
  activeQueueSessionKey: string | null
  busy: boolean
  connection: ChatConnectionStatus | undefined
  disabled: boolean
  hasComposerPayload: boolean
  hasDraftText: boolean
  onRestoreImage: Parameters<typeof PreparedImageRecovery>[0]['onRestore']
  requestBusyConfig: Parameters<typeof PreparedImageRecovery>[0]['request']
  setupGuide: boolean
  statusSessionId: string | null
}) {
  return (
    <div className={cn(composerFloatingStrip, 'px-[5px] pb-1.5 empty:hidden')} data-slot="composer-above">
      {connection?.banner && (
        <ComposerConnectionNotice
          historySignIn={connection.historySignIn}
          machine={connection.connectionName}
          message={connection.banner}
          onRetry={connection.startGateway ?? (connection.gatewaySilent ? undefined : connection.retry)}
          reconnecting={connection.reconnecting}
          startsGateway={Boolean(connection.startGateway)}
        />
      )}
      <ComposerStartingNotice visible={!connection?.banner && hasDraftText && disabled} />
      <SendTargetHint />
      <ActionBadges sessionId={statusSessionId} />
      <PreparedImageRecovery
        occupied={hasComposerPayload || busy || disabled}
        onRestore={onRestoreImage}
        request={requestBusyConfig}
        sessionKey={activeQueueSessionKey}
      />
      {!setupGuide && <OnboardingSkip sessionId={statusSessionId} />}
    </div>
  )
}

function ComposerSurfaceBanners({
  activeQueueSessionKey,
  clearDraft,
  editingQueuedPrompt,
  exitQueuedEdit,
  queueEdit,
  sessionId,
  showVoiceActivity,
  syncDraftFromEditor,
  voiceActivityState
}: {
  activeQueueSessionKey: string | null
  clearDraft: () => void
  editingQueuedPrompt: boolean
  exitQueuedEdit: Parameters<typeof QueuedEditBanner>[0]['onExit']
  queueEdit: unknown
  sessionId: string | null | undefined
  showVoiceActivity: boolean
  syncDraftFromEditor: () => string
  voiceActivityState: Parameters<typeof VoiceActivity>[0]['state']
}) {
  return (
    <>
      <ComposerTopSlot sessionId={sessionId} />
      <RestoredDraftNotice
        freshDraft={activeQueueSessionKey === null}
        onUndone={clearDraft}
        readLiveText={syncDraftFromEditor}
      />
      {/* Portal draws dictation inside its own strip; read-aloud never has one, so its
          playback bar stays here for BOTH bodies (HADESK-378 #16). */}
      {showVoiceActivity && <VoiceActivity state={voiceActivityState} />}
      <VoicePlaybackActivity />
      {Boolean(queueEdit && editingQueuedPrompt) && <QueuedEditBanner onExit={exitQueuedEdit} />}
    </>
  )
}

function composerDockStyle(
  poppedOut: boolean,
  popoutPosition: { bottom: number; right: number }
): Record<string, string> | undefined {
  if (!poppedOut) {
    return undefined
  }

  return {
    bottom: `${popoutPosition.bottom}px`,
    right: `${popoutPosition.right}px`,
    // A compact one-sentence width when floating.
    '--composer-popout-width': `${POPOUT_WIDTH_REM}rem`
  }
}

/** Coordinates IME composition state and deferred trigger-list dismissal on blur. */
function useEditorBlurComposition({
  activeQueueSessionKey,
  clearComposing,
  closeTrigger,
  editorRevisionRef,
  endComposition,
  flushCompositionToDraft,
  inputDisabled,
  setComposing,
  voiceConversationActive
}: {
  activeQueueSessionKey: string | null
  clearComposing: () => void
  closeTrigger: () => void
  editorRevisionRef: { current: number }
  endComposition: (editor: HTMLElement) => void
  flushCompositionToDraft: (target: HTMLDivElement) => void
  inputDisabled: boolean
  setComposing: (next: boolean) => void
  voiceConversationActive: boolean
}) {
  // The blur-close timer must not outlive the composer: an unmounted editor's
  // deferred closeTrigger() would setState after teardown (vitest reported it as
  // an unhandled "window is not defined" from paste-url-is-text.test.tsx).
  const blurCloseTimer = useRef<number | null>(null)

  useEffect(
    () => () => {
      if (blurCloseTimer.current !== null) {
        window.clearTimeout(blurCloseTimer.current)
      }
    },
    []
  )

  // A session switch swaps the draft under the editor; any preedit from the old
  // session is gone, so a flag left true would hide the Portal headline forever.
  useEffect(() => {
    clearComposing()
  }, [activeQueueSessionKey, clearComposing])

  // The editor is replaced for a voice conversation and cannot own a
  // composition while disabled; either way any live preedit is gone.
  useEffect(() => {
    if (inputDisabled || voiceConversationActive) {
      clearComposing()
    }
  }, [clearComposing, inputDisabled, voiceConversationActive])

  return {
    onBlur: () => {
      // A composition never survives focus loss (Chromium commits the
      // preedit and fires compositionend on blur) — but if that event is
      // missed, the wedged flag would block the Send button's form-submit
      // guard forever (#44135). Clear unconditionally: by the time blur
      // runs there is nothing left composing in this editor.
      clearComposing()

      if (blurCloseTimer.current !== null) {
        window.clearTimeout(blurCloseTimer.current)
      }

      blurCloseTimer.current = window.setTimeout(() => {
        blurCloseTimer.current = null
        closeTrigger()
      }, 80)
    },
    onCompositionEnd: (event: CompositionEvent<HTMLDivElement>) => {
      endComposition(event.currentTarget)
      if (event.data) {
        editorRevisionRef.current += 1
      }

      // The input events fired *during* composition were skipped (they
      // carried uncommitted preedit text), and Chromium does NOT reliably
      // emit a trailing input event after compositionend on Windows IMEs.
      // Without flushing here, committed multi-character IME input (e.g.
      // Chinese "你好", Japanese, Korean) never reaches composer state, so
      // `hasComposerPayload` stays false and the send button stays hidden
      // until an unrelated edit forces a sync (#39614).
      flushCompositionToDraft(event.currentTarget)
    },
    onCompositionStart: (event: FormEvent<HTMLDivElement>) => {
      setComposing(true)

      // Input events are skipped for the rest of the composition, so
      // nothing else would clear the empty marker until it ends — and the
      // hint would sit behind the preedit text the whole time (#75960).
      beginComposerComposition(event.currentTarget)
    }
  }
}

function canDrainQueuedShortcut(busy: boolean, sessionLoading: boolean): boolean {
  return !busy && !sessionLoading
}

function canBrowseSentHistory(
  sessionLoading: boolean,
  currentDraft: string,
  sessionId: null | string | undefined
): boolean {
  return !sessionLoading && (!currentDraft.trim() || isBrowsingHistory(sessionId))
}

function canBrowseForwardHistory(sessionLoading: boolean, sessionId: null | string | undefined): boolean {
  return !sessionLoading && isBrowsingHistory(sessionId)
}

function handleComposerEscape(event: KeyboardEvent<HTMLDivElement>, state: {
  awaitingInput: boolean
  busy: boolean
  exitQueuedEdit: (action: 'cancel' | 'save') => boolean
  haltRun: () => unknown
  pendingReply: boolean
  queueEdit: boolean
  replySessionKey: null | string | undefined
  sessionLoading: boolean
  takeBackSend: () => boolean
}): void {
  // Editing a queued turn → Esc cancels the edit, restoring the prior draft.
  if (state.queueEdit) {
    event.preventDefault()
    state.exitQueuedEdit('cancel')

    return
  }

  // A pending quote is the nearest thing Escape can cancel: drop it instead of stopping the
  // running turn it was about to quote. The global chat handler covers focus outside the editor.
  if (state.pendingReply) {
    event.preventDefault()
    clearReplyTarget(state.replySessionKey)

    return
  }

  // Otherwise Esc interrupts the running turn (Stop-button parity) — unless the turn is parked
  // waiting on the user, where Esc must not discard the pending prompt. An explicit halt parks
  // the queue too.
  if (!state.sessionLoading && escapeHaltsTurn(state.awaitingInput, state.busy)) {
    event.preventDefault()
    triggerHaptic('cancel')
    void Promise.resolve(state.haltRun())
  } else if (state.takeBackSend()) {
    event.preventDefault()
    triggerHaptic('cancel')
  }
}

function activeSwitchBusy(busy: boolean, sessionLoading: boolean): boolean {
  return busy && !sessionLoading
}

function activePausedReply(replyPaused: boolean, sessionLoading: boolean): boolean {
  return replyPaused && !sessionLoading
}

// health: allow CC -- HADESK-378: the classic and portal composer bodies are extracted into own modules; the remaining count is the one redesign switch
// health: allow FUNC_LINES -- HADESK-378: bodies extracted; what stays is the shared state engine plus the two-body branch
export const ChatBar = memo(function ChatBar({
  busy,
  connection,
  cwd,
  disabled: gatewayDisabled,
  focusKey,
  freshDraftKey,
  gateway,
  landing,
  profile,
  queueSessionKey,
  sessionId,
  sessionLoading = false,
  state,
  onCancel,
  onChangeCwd,
  onAddUrl,
  onAttachDroppedItems,
  onAttachImageBlob,
  onAttachPastedText,
  onPasteClipboardImage,
  onPickFiles,
  onPickFilesOrPhotos,
  onPickFolders,
  onPickImages,
  onRemoveAttachment,
  onSteer,
  onSteerHidden,
  onStartVoiceChat,
  onSubmit: onSubmitProp,
  onTranscribeAudio
}: ChatBarProps) {
  const hudMode = useStore($hudMode)
  const redesigned = usePortalShell()
  const compactSheet = useCompactControlsSheet(redesigned, hudMode)
  // Behaviour, not looks: the classic first run's composer rules follow the window-independent
  // preference, so a HUD (classic look) never runs them while the redesign is preferred.
  const setupGuide = useStore($setupGuideOnboarding)
  const touchPointer = useStore($touchPointer)
  const tapFocus = useMemo(() => (touchPointer ? touchTapFocusHandlers() : undefined), [touchPointer])
  const hudWindowing = window.hermesDesktop?.hud?.windowing
  const hudNativeDrag = hudMode && hudWindowing?.nativeDrag === true

  const { grabbing: hudGrabbing, onPointerDown: onHudDragPointerDown } = useHudComposerDrag(hudMode && !hudNativeDrag, {
    controlDrag: hudWindowing?.controlDrag === true,
    workspaceTransfer: hudWindowing?.workspaceTransfer === true
  })

  // Voice-stop interception + contributed middleware wrap every send.
  const { onSubmit, voiceStopRef } = useMiddlewareSubmit(onSubmitProp)

  // Which live composer this instance IS (main | tile) — its attachment set,
  // focus-bus key, and awaiting-input edge. Main scope = the legacy globals.
  const scope = useComposerScope()
  const attachments = useStore(scope.attachments.$attachments)
  const compacting = useStore(useMemo(() => sessionCompacting(sessionId ?? null), [sessionId]))
  const surfaceId = useComposerSurfaceId()
  const scrollSessionId = sessionId ?? surfaceId

  const autoSpeak = useStore($autoSpeakReplies)
  const textDirection = useEditorTextDirection()
  // The turn is parked on the user (clarify / approval / sudo / secret). Esc must
  // not interrupt it — there's nothing actively running to stop, and stopping
  // would discard a question the user may want to come back to. The blocking
  // prompt owns its own dismissal (Skip, Reject, dialog close).
  const awaitingInput = useStore(scope.$awaitingInput)
  const blockingPrompt = useStore(useMemo(() => sessionBlockingPrompt(sessionId ?? null), [sessionId]))
  const activeQueueSessionKey = useComposerQueueScopeKey(queueSessionKey, sessionId, freshDraftKey)
  // Same durable key the transcript's message actions file a pending reply under.
  const replySessionKey = scope.sessionKey
  const pendingReply = useStoreSelector($replyTargets, targets =>
    Boolean(replySessionKey && targets[replySessionKey])
  )
  const guidedChat = useSetupChatView()
  const statusDrawer = useStatusDrawer(activeQueueSessionKey, { compact: compactSheet.enabled, setupChat: guidedChat })
  const { codingDrawerId, collapsed: statusDrawerCollapsed, statusDrawerId, toggle: toggleStatusDrawer } = statusDrawer

  const { busyInputMode, requestBusyConfig } = useComposerBusyInput({ gateway, queueSessionKey, sessionId })

  // Status items (subagents, background processes) are keyed by the RUNTIME
  // session id — gateway events and process.list both speak that id. Only the
  // queue uses the stored-session fallback key (prompts can queue pre-resume).
  const statusSessionId = sessionId ?? null

  const onboardingSolo = useStore($chatOnboardingSolo)
  const chatOnboardingSolo = !setupGuide && onboardingSolo

  const composerTourMarker = useTourMarker('composer')

  // Coarse edge: re-renders ChatBar only when the stack shows/hides, NOT on
  // every per-item status mutation or other sessions' churn (see the hook).
  const statusBinding = useStatusBinding(statusSessionId)
  const statusPresent = useSessionStatusPresence(statusBinding.displaySessionId, busy, queueSessionKey)

  // Publishes contributed micro actions for this session; the status stack
  // renders them as the pill strip at the top of the overlay lane.
  useComposerMicroActions(statusSessionId, busy)

  const composerRef = useRef<HTMLFormElement | null>(null)
  // The dock wraps the strips + status stack + composer; the thread's bottom
  // clearance measures this, while the pop-out drag still tracks the composer.
  const composerDockRef = useRef<HTMLDivElement | null>(null)
  const composerSurfaceRef = useRef<HTMLDivElement | null>(null)

  // The thread's "scrolled up" flag ghosts the composer chrome. It arrives as an
  // attribute, not a render: a scroll frame must not re-render the 160+ fibers
  // below this bar, and CSS (styles.css) owns the fade for the composer content
  // and the status stack. The overlay layer already observes the dock attribute.
  useLayoutEffect(() => {
    const sync = (map: Record<string, boolean>) => {
      const up = Boolean(scrollSessionId && map[scrollSessionId])

      // Sync on mount and on a session switch too: the next renderer may already
      // be parked above the bottom. CSS (styles.css) owns the fade itself.
      for (const element of [composerDockRef.current, composerRef.current]) {
        element?.toggleAttribute('data-thread-scrolled-up', up)
      }
    }

    return $threadScrolledUpBySession.subscribe(sync)
  }, [scrollSessionId])

  // Pop-out engine: docked↔floating state, dock/float/toggle, drag gestures, and
  // the on-screen re-clamp. Secondary windows can't pop out.
  const {
    dockProximity,
    dragging,
    handleComposerToggle,
    onComposerGesturePointerDown,
    popoutAllowed,
    popoutPosition,
    poppedOut
  } = useComposerPopout({ composerRef })

  // Coordinator-owned: the draft engine reads the live queue-edit snapshot off
  // this ref (to suppress its stash while editing a queued prompt) and the queue
  // engine writes it — an explicit shared handle, not a back-reference.
  const queueEditRef = useRef<QueueEditState | null>(null)
  const editorRevisionRef = useRef(0)
  // IME composition (CJK input): a ref for the sync guards, a reactive flag for the Portal hint.
  const { clearComposing, composing, composingRef, endComposition, setComposing } = useComposerComposing()

  const { availableThemes, themeName } = useTheme()
  const at = useAtCompletions({ gateway: gateway ?? null, sessionId: sessionId ?? null, cwd: cwd ?? null })

  const slash = useSlashCompletions({
    activeSkin: themeName,
    gateway: gateway ?? null,
    profile: profile ?? null,
    sessionId: sessionId ?? null,
    skinThemes: availableThemes
  })

  const emoji = useEmojiCompletions()
  const composerAutopredict = useStore($composerAutopredict)
  const historySuggest = useHistorySuggestion({ enabled: composerAutopredict, gateway, profile, sessionId })

  const { t } = useI18n()
  const connectionUnusable = composerConnectionUnusable(connection)
  const { backendTransition, disabled, inputDisabled, reconnecting } = useComposerConnection(
    gatewayDisabled, profile, connectionUnusable
  )
  // Runtime-bound controls (send, model/effort switch, queue actions) stay off
  // while the next chat's runtime is still coming up: the props beside them are
  // still the previous chat's. The input itself stays editable.
  const composerControlsDisabled = controlsDisabled(disabled, backendTransition, sessionLoading)

  // The draft engine — detached source of truth (DOM + draftRef + edge
  // selectors); typing never re-renders the chrome. ChatBar owns `queueEditRef`
  // and threads it in so the draft↔queue coupling is an explicit dep, not a tangle.
  const draft = useComposerDraft({ activeQueueSessionKey, focusKey, inputDisabled, queueEditRef, sessionId })

  const {
    activeQueueSessionKeyRef,
    attachEditor,
    clearDraft,
    draftScopeRef,
    draftRef,
    editorRef,
    focusInput,
    hasText,
    insertInlineRefs,
    insertText,
    isHelpHint,
    isSteerableText,
    landLate,
    loadIntoComposer,
    rememberDraftRetry,
    requestMainFocus,
    sessionIdRef,
    setComposerText,
    stashAt,
    syncDraftFromEditor,
    takeDraftRetry
  } = draft

  useIdleCaret(editorRef)
  useComposerScreenshot({ sessionKey: activeQueueSessionKey, focusKey, onAttachImageBlob })

  // Undo/redo. The rich editor bypasses Chromium's editing pipeline for speed,
  // which also bypasses its undo stack — so we own the stack and every edit
  // path below banks its pre-edit state through `recordUndoPoint`.
  const { recordUndoPoint, redo, resetUndoHistory, undo, withUndoPoint } = useComposerUndo({
    editorRef,
    syncDraftFromEditor
  })

  useComposerImageRequests(scope.target, onAttachImageBlob, activeQueueSessionKey)
  useComposerTextRequests(scope.target, onAttachPastedText, activeQueueSessionKey)

  // Prior history belongs to the draft that just left — undoing into another
  // conversation's text is worse than having none.
  useEffect(() => {
    resetUndoHistory()
  }, [activeQueueSessionKey, resetUndoHistory])

  // "Add URL" dialog — open/value state, autofocus, and submit (host onAddUrl or
  // an @url: directive into the draft).
  const { openUrlDialog, setUrlOpen, setUrlValue, submitUrl, urlInputRef, urlOpen, urlValue } = useComposerUrlDialog({
    insertText,
    onAddUrl
  })

  // The queue engine — queued turns, in-place editing, the shared drain lock,
  // and bounded auto-drain. Consumes the draft API and writes `queueEditRef`.
  const {
    beginQueuedEdit,
    deliverQueuedNow,
    drainNextQueued,
    editingQueuedPrompt,
    exitQueuedEdit: exitEdit,
    queueCurrentDraft,
    queueEdit,
    queueParked,
    queuedPrompts,
    sendQueuedNow,
    steerQueuedNow,
    stepQueuedEdit
  } = useComposerQueue({
    ...draft,
    activeQueueSessionKey,
    attachments,
    backendSwitching: backendTransition !== null,
    busy,
    busyInputMode,
    composingRef,
    editorRevisionRef,
    onCancel,
    onSteer,
    onSubmit,
    queueEditRef,
    queueSessionKey,
    sessionId,
    sessionLoading
  })

  const statusStackVisible = queuedPrompts.length > 0 || statusPresent

  // One polite live region for BOTH bodies, owned here so the Stop button and every Escape path
  // (editor handler + global chat handler) land on the same "Stopped" announcement.
  const { announce: announceComposer, region: composerLiveRegion } = usePortalAnnouncer()

  // Halt vs. reach-the-queue: every interrupt lands on onCancel, but only the
  // gestures that MEAN "stop working" (Stop button, Esc) go through this
  // wrapper, which parks the queue first — an explicit halt must not roll
  // straight into the next queued prompt (that read as Stop not working; the
  // queued text also seemed to vanish, since the collapsed panel row was its
  // only trace). Interrupts that exist to advance the queue (send-now-while-
  // busy) call the raw onCancel and keep draining on settle. Parked entries
  // stay in the panel until resumed, sent, edited, or deleted.
  // A live voice call's in-flight requests (set once the voice engine below is mounted).
  const cancelVoicePendingRef = useRef<(() => void) | undefined>(undefined)
  // Likewise an Enter still waiting for the busy policy (use-composer-submit).
  const dropHeldEnterRef = useRef<(() => void) | undefined>(undefined)

  const haltRun = useCallback(() => {
    if (sessionLoading) { return }

    // Every explicit halt says so once, whether it came from the Stop button or an Escape.
    announceComposer(t.composer.stopAnnouncement)
    parkQueuedPrompts(activeQueueSessionKeyRef.current)
    dropHeldEnterRef.current?.()
    // A steer or note the voice still has in flight is cancelled with the run (its refusal never
    // resubmits it), and its waiting requests are retired.
    cancelVoicePendingRef.current?.()

    return onCancel()
  }, [activeQueueSessionKeyRef, announceComposer, onCancel, sessionLoading, t.composer.stopAnnouncement])

  const { compactPill, foldVoice, minimal, stacked, singleColumn } = useComposerMetrics({
    composerDockRef,
    composerRef,
    composerSurfaceRef,
    editorRef,
    poppedOut,
    sessionKey: activeQueueSessionKey
  })

  const hasComposerPayload = hasText || attachments.length > 0
  const { cardWaiting } = useCardWaitingSubmit(sessionId ?? null, busy, hasComposerPayload)
  const replyPaused = queueableReplyPause(useReplyPaused(activeQueueSessionKey, sessionId), connectionUnusable, backendTransition)

  const { busyAction, canSteer, canSubmit } = deriveBusySubmitState({
    attachmentCount: attachments.length,
    blockingPrompt,
    busy,
    busyInputMode,
    compacting,
    hasComposerPayload,
    hasReplyTarget: pendingReply,
    hasSteerHandler: !!onSteer,
    isSteerableText
  })

  // Resting / reconnecting / starting placeholder text, re-rolled only on a real
  // conversation change.
  const { placeholder, sessionCreated } = useComposerPlaceholder({
    disabled,
    profile,
    reconnecting,
    scope: activeQueueSessionKey,
    sessionId
  })

  const drop = useComposerDrop({
    fileGeneration: draft.fileGeneration,
    cwd, inputDisabled, insertInlineRefs, onAttachDroppedItems, recordUndoPoint, requestMainFocus, sessionId,
    queueEntryId: queueEdit?.entryId,
    sessionKey: activeQueueSessionKey
  })
  const { dragActive, handleDragEnter, handleDragLeave, handleDragOver, handleDrop } = drop
  const { blockPendingPaste, handleFilePaste, handleInputDragOver, handleInputDrop } = drop
  const exitQueuedEdit = (action: 'cancel' | 'save') => (action === 'cancel' || !blockPendingPaste()) && exitEdit(action)

  const blockEnter = composerEnterGuard({
    blockPendingPaste, disabled, replyPaused, sessionLoading, placeholder,
    notice: connection?.notice, loading: t.assistant.thread.loadingSession, title: t.settings.quickEntry.sendFailed
  })

  const { dropHeldEnter, queueDraft, steerDraft, submitDraft } = useComposerSubmit({
    busyInputMode,
    compacting,
    activeQueueSessionKey,
    activeQueueSessionKeyRef,
    attachments,
    backendTransition,
    blockPendingPaste,
    connectionUnusable,
    hasPendingFiles: draft.hasPendingFiles,
    busy,
    clearDraft,
    disabled,
    draftScopeRef,
    draftRef,
    drainNextQueued,
    editorRef,
    exitQueuedEdit,
    focusInput,
    inputDisabled,
    loadIntoComposer,
    // The submit engine's only cancel call is the Stop-button branch (busy +
    // empty composer) — an explicit halt, so it parks the queue.
    onCancel: haltRun,
    onSteer,
    onSteerHidden,
    onSessionCreated: sessionCreated,
    onPromptSent: historySuggest.remember,
    onSubmit,
    queueCurrentDraft,
    queueEdit,
    queuedPrompts,
    sessionId,
    sessionLoading,
    setComposerText,
    stashAt,
    rememberDraftRetry,
    takeDraftRetry
  })

  dropHeldEnterRef.current = dropHeldEnter

  // Trigger / completion engine: @// detection, the adapter-driven item list,
  // popover selection, and chip insertion. The keydown nav block below consumes
  // this API; keyup uses triggerKeyConsumedRef to skip its refresh.
  const {
    argStageEmpty,
    ascendTriggerPath,
    closeTrigger,
    commitTypedSlashDirective,
    hoverTriggerActive,
    moveTriggerActive,
    refreshTrigger,
    replaceTriggerWithChip,
    slashFreeTextArgStage,
    completionList,
    trigger,
    triggerActive,
    triggerActiveExplicit,
    triggerItems,
    triggerKeyConsumedRef,
    triggerLoading
  } = useComposerTrigger({ at, draftRef, editorRef, emoji, recordUndoPoint, requestMainFocus, setComposerText, slash })

  // A completion popover or the "Add URL" dialog belongs to the session it was
  // opened on. ChatBar survives a chat switch (HADESK-620), so close them when
  // the composer's scope moves to another session.
  const closeTriggerRef = useRef(closeTrigger)
  closeTriggerRef.current = closeTrigger
  const browseSessionIdRef = useRef(sessionId)
  browseSessionIdRef.current = sessionId
  const closeCompactSheetRef = useRef(compactSheet.setOpen)
  closeCompactSheetRef.current = compactSheet.setOpen

  useEffect(() => {
    closeTriggerRef.current()
    closeCompactSheetRef.current(false)
    setUrlOpen(false)
    setUrlValue('')
    resetBrowseState(browseSessionIdRef.current)
  }, [activeQueueSessionKey, setUrlOpen, setUrlValue])

  const { flushCompositionToDraft, flushEditorToDraft, scheduleFlushEditorToDraft } = useComposerEditorFlush(
    syncDraftFromEditor,
    refreshTrigger,
    editorRevisionRef
  )

  const handleEditorInput = (event: FormEvent<HTMLDivElement>) => {
    // During IME composition the DOM contains uncommitted preedit text
    // mixed with real content.  Skip state writes — compositionend flushes
    // the finalized text (see onCompositionEnd).
    if (composingRef.current) {
      return
    }

    scheduleFlushEditorToDraft(event.currentTarget)
  }

  // Native typing/deleting mutates the DOM through Chromium's editing pipeline,
  // whose undo stack we've taken over — so bank the pre-edit state here, before
  // the change lands. `beforeinput` is the only hook that still sees the old
  // text. Consecutive keystrokes coalesce into one entry, so ⌘Z steps back by a
  // burst rather than a character.
  const handleEditorBeforeInput = (event: FormEvent<HTMLDivElement>) => {
    const inputType = (event.nativeEvent as InputEvent).inputType

    // Undo/redo are ours (handled in useComposerUndo + keydown), and IME preedit
    // is not a committed edit — compositionend is where that text becomes real.
    if (inputType === 'historyUndo' || inputType === 'historyRedo' || composingRef.current) {
      return
    }

    recordUndoPoint({ coalesce: inputType === 'insertText' || inputType === 'deleteContentBackward' })
  }

  // Cut never reaches the handler above: React's onBeforeInput is a
  // keypress/textInput polyfill and does not observe the native
  // `beforeinput` event, so Chromium's deleteByCut input type is invisible to
  // it. The native `cut` clipboard event still fires before the DOM mutation,
  // which is where the pre-edit snapshot has to be banked or ⌘Z skips the cut.
  const handleCut = () => {
    recordUndoPoint()
  }

  const handlePaste = (event: ClipboardEvent<HTMLDivElement>) => {
    if (handleFilePaste(event.clipboardData)) {
      event.preventDefault()

      return
    }

    const clipboardText = event.clipboardData.getData('text').trim()
    const imageBlobs = extractClipboardImageBlobs(event.clipboardData, clipboardText)

    if (imageBlobs.length > 0 && onAttachImageBlob) {
      triggerHaptic('selection')

      // Capture the surface and session this paste was aimed at. A paste can
      // yield the editor before its images finish saving; the remaining blobs
      // must not land in the composer of another session (or a dead editor).
      const editor = event.currentTarget
      const pastedSessionKey = activeQueueSessionKeyRef.current
      const isCurrent = () => editor.isConnected && activeQueueSessionKeyRef.current === pastedSessionKey

      // Serialize a multi-image paste so chips keep clipboard order: attach
      // writes the chip only after its bytes are saved, so firing the saves in
      // parallel lets whichever IPC settles first jump ahead. One refused
      // image must not drop the rest.
      void (async () => {
        for (const blob of imageBlobs) {
          if (!isCurrent()) {
            return
          }

          try {
            await onAttachImageBlob(blob, isCurrent)
          } catch {
            // The attach path reports its own failure; keep ingesting the batch.
          }
        }
      })()
    }

    // Trim surrounding whitespace so a copy that dragged along leading/trailing
    // blank lines (common when selecting from terminals, code blocks, web pages)
    // doesn't dump multiline padding into the composer. Internal newlines are
    // preserved — only the edges are cleaned up.
    const pastedText = sanitizeComposerInput(clipboardText)

    if (!pastedText) {
      event.preventDefault()

      if (imageBlobs.length > 0) {
        return
      }

      // Under WSL2/WSLg the Windows host clipboard doesn't bridge *images* to
      // the Linux clipboard the DOM paste event reads, so a host screenshot
      // arrives as an empty paste (no blobs, no text). Fall back to the main
      // process, which pulls the image straight off the Windows clipboard.
      // Silent so a genuinely-empty paste doesn't pop a "no image" warning.
      if (onPasteClipboardImage) {
        triggerHaptic('selection')
        void onPasteClipboardImage({ silent: true })
      }

      return
    }

    if (DATA_IMAGE_URL_RE.test(pastedText)) {
      event.preventDefault()

      return
    }

    event.preventDefault()

    // Pasting exactly one link while composer text is selected turns that text
    // into a markdown link instead of replacing it — the behavior every rich
    // editor ships (ported from block/buzz#6684). Selections that span chips
    // or lines fall through to the normal replace-with-chip path.
    const exactLink = resolveExactLinkPaste(pastedText)

    if (exactLink) {
      const label = selectionLinkLabel(event.currentTarget)

      if (label) {
        recordUndoPoint()
        insertComposerContentsAtCaret(event.currentTarget, markdownLinkFor(label, exactLink))
        scheduleFlushEditorToDraft(event.currentTarget)

        return
      }
    }

    // A paste past the large-paste threshold becomes a `.txt` attachment chip
    // instead of flooding the composer.
    // The instruction the user types stays in the input; the pasted source
    // material rides along as a file. Falls back to inline insertion if the
    // attachment can't be created (missing bridge, write failure) so the
    // paste is never lost; a paste rejected as too large is dropped after the
    // error toast rather than flooding the editor.
    if (onAttachPastedText && shouldConvertPasteToAttachment(pastedText)) {
      const editor = event.currentTarget
      const pastedSessionKey = activeQueueSessionKeyRef.current

      void Promise.resolve(onAttachPastedText(pastedText)).then(attached => {
        if (attached) {
          triggerHaptic('selection')

          return
        }

        if (!editor.isConnected || activeQueueSessionKeyRef.current !== pastedSessionKey) {
          return
        }

        recordUndoPoint()
        insertComposerContentsAtCaret(editor, chipPastedRefs(pastedText, editor), openDirectiveScope(editor))
        scheduleFlushEditorToDraft(editor)
      })

      return
    }

    // Links in the paste land as `@url:` chips rather than a wall of URL text —
    // the same reference the "Add URL" dialog inserts, parsed in place so a link
    // mid-sentence keeps its position. Bare `@path` tokens promote the same way.
    // A paste into an open `@url:`/`@file:` scope CONSUMES that scope instead of
    // stacking on it — the scope is the browse mode the user is pasting into,
    // not text they typed and want to keep (`@url:@url:\`https://…\``).
    const scope = openDirectiveScope(event.currentTarget)

    recordUndoPoint()
    insertComposerContentsAtCaret(event.currentTarget, chipPastedRefs(pastedText, event.currentTarget), scope)
    scheduleFlushEditorToDraft(event.currentTarget)
  }

  const handleEditorKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    // Self-heal a stale composition flag before the guard below reads it.
    // compositionend can be missed (focus jumps, input-source switches, or a
    // programmatic DOM swap mid-preedit abort the composition without the
    // event reaching us), and a wedged composingRef silently swallows every
    // Enter — and, via the form onSubmit guard, the Send button — until the
    // component remounts (#44135). Chromium stamps isComposing on every
    // keydown of a genuine composition, so when the native flag says we're
    // not composing, trust it and recover.
    if (composingRef.current && !event.nativeEvent.isComposing) {
      clearComposing()
    }

    // IME composition: Enter confirms composed text, not a message submission.
    // We check both composingRef (set by compositionstart/compositionend, robust
    // across browsers) and nativeEvent.isComposing (Chromium fallback).  Without
    // this guard, pressing Enter to finalise a Korean/Japanese/Chinese IME
    // preedit fires submitDraft() and splits the message mid-word.
    if (composingRef.current || event.nativeEvent.isComposing) {
      return
    }

    // PageUp/PageDown: the composer is a single-line contentEditable — these
    // keys have no text-editing purpose, and letting their default bubble to
    // the browser's scroll-the-nearest-scrollable-ancestor behavior breaks the
    // chat layout in the desktop pane tree (large blank area, sidebar pushed
    // off-screen — #49978). Swallow the default here; the global
    // conversation.scrollPageUp/Down keybind turns the intent into an
    // explicit, focused-transcript page instead.
    if (event.key === 'PageUp' || event.key === 'PageDown') {
      event.preventDefault()

      return
    }

    // macOS Chinese IME (and some 3rd-party IMEs on Windows) emit Enter with
    // keyCode 229 (legacy VK_PROCESSKEY) while isComposing is already false.
    // The compositionend has fired but the keydown still carries 229, signalling
    // "this Enter is an IME commit, not a user send".  If we let it through,
    // the message fires before the committed text is fully in the DOM.
    if (event.key === 'Enter' && event.keyCode === 229) {
      return
    }

    // Undo/redo before anything else — we own the stack (see useComposerUndo),
    // so these never reach Chromium's native history, which has no record of
    // the Range-based edits the rich editor makes.
    if (isUndoShortcut(event.nativeEvent)) {
      event.preventDefault()
      undo()

      return
    }

    if (isRedoShortcut(event.nativeEvent)) {
      event.preventDefault()
      redo()

      return
    }

    // Plain Backspace right after a directive chip: remove the chip + its
    // auto-inserted trailing space as one unit, so deleting a directive never
    // leaves an orphaned space. (Modified backspaces stay native.)
    if (
      event.key === 'Backspace' &&
      !event.metaKey &&
      !event.ctrlKey &&
      !event.altKey &&
      withUndoPoint(beforeEdit => deleteChipBeforeCaret(event.currentTarget, beforeEdit))
    ) {
      event.preventDefault()
      flushEditorToDraft(event.currentTarget)

      return
    }

    // Non-collapsed Backspace/Delete: native selection-delete is ~O(n²) on large
    // drafts (Ctrl+A → Delete froze ~1.3s). Collapsed carets fall through.
    if (
      (event.key === 'Backspace' || event.key === 'Delete') &&
      withUndoPoint(beforeEdit => deleteSelectionInEditor(event.currentTarget, beforeEdit))
    ) {
      event.preventDefault()
      flushEditorToDraft(event.currentTarget)

      return
    }

    // A typed link finished with a space chips like a pasted one — the space
    // itself rides along inside the insert. Same for a bare `@path` — a
    // hand-typed or Tab-descended path chips into the `@file:`/`@folder:` ref it
    // means, instead of submitting as plain text the backend never resolves.
    //
    // Both conversions only ever run on Space, and both bail before mutating
    // otherwise. One undo point covers the pair: the URL attempt does not mutate
    // on its false path, so the pre-edit state holds when the path attempt runs.
    if (
      event.key === ' ' &&
      withUndoPoint(beforeEdit => chipTypedUrlOnSpace(event, beforeEdit) || chipTypedPathOnSpace(event, beforeEdit))
    ) {
      event.preventDefault()
      flushEditorToDraft(event.currentTarget)

      return
    }

    // Cmd/Ctrl+Shift+K drains the next queued message. Plain Cmd/Ctrl+K is
    // reserved for the global command palette.
    if ((event.metaKey || event.ctrlKey) && !event.altKey && event.shiftKey && event.key.toLowerCase() === 'k') {
      event.preventDefault()

      if (canDrainQueuedShortcut(busy, composerControlsDisabled)) {
        void drainNextQueued()
      }

      return
    }

    // The popover is open but its items are still in flight (debounce + RPC).
    // Tab must not fall through to the browser — it would move focus out of
    // the composer mid-completion, which reads as the popover "eating" the
    // keypress. Swallow it; the refresh lands with the items.
    if (trigger && triggerLoading && triggerItems.length === 0 && event.key === 'Tab') {
      event.preventDefault()
      triggerKeyConsumedRef.current = true

      return
    }

    if (trigger && triggerItems.length > 0) {
      if (event.key === 'ArrowDown') {
        event.preventDefault()
        triggerKeyConsumedRef.current = true
        moveTriggerActive(1)

        return
      }

      if (event.key === 'ArrowUp') {
        event.preventDefault()
        triggerKeyConsumedRef.current = true
        moveTriggerActive(-1)

        return
      }

      // Accepting a completion: a no-arg command commits its directive chip,
      // an arg-taking command expands to its options step, and an arg option
      // commits the full `/cmd arg` chip. Space/Enter resolve the pick so a
      // leftover highlight does not replace a typed command; Tab still takes
      // the highlight.
      const accept = acceptsTriggerCompletion({
        activeExplicit: triggerActiveExplicit,
        freeTextArgStage: slashFreeTextArgStage,
        key: event.key,
        kind: trigger.kind,
        query: trigger.query
      })

      if (accept) {
        const itemTexts = triggerItems.map(item => {
          const meta = item.metadata as { command?: string; rawText?: string } | undefined

          return meta?.command || meta?.rawText || item.label
        })

        const item =
          trigger.kind === '/' && event.key !== 'Tab'
            ? triggerItems[
                implicitSlashAcceptIndex(trigger.query, itemTexts, triggerActive, triggerActiveExplicit) ?? -1
              ]
            : triggerItems[triggerActive]

        if (item) {
          event.preventDefault()
          triggerKeyConsumedRef.current = true
          // Tab means "go deeper" on a folder; Enter means "I want this one".
          replaceTriggerWithChip(item, { descend: event.key === 'Tab' })

          return
        }

        if (event.key === 'Tab') {
          event.preventDefault()
          triggerKeyConsumedRef.current = true

          return
        }
      }

      // Backspace climbs out of an `@` path one segment at a time, mirroring
      // Tab's one-key descent. Only when the caret sits at the end of the
      // token — mid-token editing keeps normal character deletion.
      if (event.key === 'Backspace' && !event.metaKey && !event.altKey && ascendTriggerPath()) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true

        return
      }

      if (event.key === 'Escape') {
        event.preventDefault()
        triggerKeyConsumedRef.current = true
        closeTrigger()

        return
      }
    }

    // Arg stage with nothing left to suggest — a fully-typed arg the backend
    // completer no longer echoes (it drops the exact match), e.g.
    // `/personality creative`. Space/Tab still commit what's typed as a single
    // directive chip; Enter falls through to submit (send it as-is).
    if (
      trigger?.kind === '/' &&
      !triggerItems.length &&
      (event.key === ' ' || event.key === 'Tab') &&
      slashArgStage(trigger.query) &&
      trigger.query.trim()
    ) {
      if (commitTypedSlashDirective()) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true

        return
      }
    }

    // ArrowUp/ArrowDown navigate, in priority order: the queue (edit entries in
    // place) then sent-message history. The history ring is derived from live
    // session messages each press — single source of truth, no mirror.
    if (event.key === 'ArrowUp') {
      // Decide from the live editor: the mirror is a frame behind typing or a
      // paste, and this branch can replace what the user just wrote.
      const currentDraft = liveComposerDraft(editorRef.current, draftRef.current)

      // Editing a queued turn → walk to the older entry.
      if (queueEdit && stepQueuedEdit(-1)) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true

        return
      }

      // Empty composer + a queued turn → open the newest queued entry for edit
      // (the row's pencil), not a text recall. Enter saves it back to the queue.
      if (!currentDraft.trim() && !queueEdit && queuedPrompts.length > 0) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true
        beginQueuedEdit(queuedPrompts[queuedPrompts.length - 1]!)

        return
      }

      if (!canBrowseSentHistory(sessionLoading, currentDraft, sessionId)) {
        return
      }

      event.preventDefault()
      triggerKeyConsumedRef.current = true

      // $messages is read imperatively (not subscribed) so the composer
      // doesn't re-render on every streaming delta flush.
      const history = deriveUserHistory(scope.$messages.get(), chatMessageText)
      const entry = browseBackward(sessionId, currentDraft, history)

      if (entry !== null) {
        loadIntoComposer(entry, scope.attachments.$attachments.get())
      }

      return
    }

    if (event.key === 'ArrowDown') {
      // Editing a queued turn → walk to the newer entry (past the newest exits).
      if (queueEdit) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true
        stepQueuedEdit(1)

        return
      }

      // Browsing sent history → step toward the present, restoring the draft.
      if (canBrowseForwardHistory(sessionLoading, sessionId)) {
        event.preventDefault()
        triggerKeyConsumedRef.current = true

        const history = deriveUserHistory(scope.$messages.get(), chatMessageText)
        const result = browseForward(sessionId, liveComposerDraft(editorRef.current, draftRef.current), history)

        if (result !== null) {
          loadIntoComposer(result.text, scope.attachments.$attachments.get())
        }
      }

      return
    }

    const syncLiveDraft = (editorText: string) => {
      // Adopt the live DOM text so a fast keypress never acts on a render-lagged draft.
      if (editorText !== draftRef.current) {
        draftRef.current = editorText
        setComposerText(editorText)
      }
    }

    const handleEnterKey = () => {
      // Resolve Enter from the live DOM, not render-derived composer state.
      // Default mode: Enter sends, Shift+Enter is the editor's newline,
      // Cmd/Ctrl+Enter sends when idle and queues while busy. Multiline-first
      // mode (desktop.composer.enter_sends = false): Enter inserts a newline,
      // Cmd/Ctrl+Enter sends/queues, Shift+Enter steers a text-only live turn.
      const editorText = liveComposerDraft(editorRef.current, draftRef.current)
      const trimmedEditorText = editorText.trim()
      const enterSends = $composerEnterSends.get()

      const enterIntent = resolveComposerEnterKeyIntent({
        busy,
        canSteer: canSteerLiveDraft({
          attachmentCount: attachments.length,
          blocked: composerControlsDisabled || compacting || !!blockingPrompt || !!queueEdit || !onSteer,
          busy,
          text: trimmedEditorText
        }),
        enterSends,
        key: event.key,
        modKey: event.metaKey || event.ctrlKey,
        shiftKey: event.shiftKey
      })

      if (enterIntent === 'native') {
        return
      }

      event.preventDefault()

      if (enterIntent === 'newline') {
        // The edit a native Shift+Enter makes (its beforeinput banks the undo
        // point). A Range-inserted <br> at the end of the draft is a trailing
        // placeholder Chromium types in front of, so the first line break vanished.
        event.currentTarget.ownerDocument.execCommand('insertLineBreak')
        flushEditorToDraft(event.currentTarget)
      } else if (enterIntent === 'queue') {
        queueFromEnter(editorText, trimmedEditorText, enterSends)
      } else if (enterIntent === 'steer') {
        syncLiveDraft(editorText)
        steerDraft()
      } else {
        submitFromEnter(trimmedEditorText)
      }
    }

    const queueFromEnter = (editorText: string, trimmedEditorText: string, enterSends: boolean) => {
      if (composerControlsDisabled) {
        return
      }

      syncLiveDraft(editorText)

      // In multiline mode Cmd/Ctrl+Enter is also the only submit chord, so
      // keep the composer's immediate slash-command path while a turn runs;
      // ordinary prompts and attachments still queue.
      if (!enterSends && attachments.length === 0 && SLASH_COMMAND_RE.test(trimmedEditorText)) {
        submitDraft()
      } else {
        queueDraft()
      }
    }

    const submitFromEnter = (trimmedEditorText: string) => {
      // Decide from the DOM, not React state. `hasComposerPayload` is derived
      // from the AUI composer state, which lags the latest keystroke by a
      // render, so on fast typing / IME the just-typed text isn't in state yet.
      // Without the live read, a real message typed while prompts are queued
      // would drain the queue instead of sending. submitDraft() re-syncs and
      // sends the live editor text.
      const hasLivePayload = trimmedEditorText.length > 0 || attachments.length > 0

      if (blockEnter(hasLivePayload)) {
        return
      }

      if (!busy && !hasLivePayload && queuedPrompts.length > 0) {
        void drainNextQueued()

        return
      }

      // Empty Enter while busy. With prompts queued this is the double-send:
      // the first Enter put the words in the queue, a second delivers them
      // now — steered into the live turn when a steer can carry them, else
      // promote + interrupt + drain on settle — mirroring the idle empty-Enter
      // drain above. With nothing queued it stays a no-op — interrupting is
      // explicit (Stop/Esc), never a stray Enter after sending. Gate on the live
      // DOM payload (not the render-lagged composer state) so a message typed
      // fast / via IME while busy still reaches submitDraft() and gets queued
      // instead of being mistaken for an empty Enter.
      if (busy && !hasLivePayload) {
        const head = queuedPrompts.find(entry => entry.id !== queueEdit?.entryId)

        if (head) {
          void deliverQueuedNow(head.id)
        }

        return
      }

      submitDraft()
    }

    if (event.key === 'Enter') {
      handleEnterKey()
    } else if (event.key === 'Escape') {
      handleComposerEscape(event, {
        awaitingInput,
        busy,
        exitQueuedEdit,
        haltRun,
        pendingReply,
        queueEdit: Boolean(queueEdit),
        replySessionKey,
        sessionLoading,
        takeBackSend
      })
    }
  }

  const handleEditorKeyUp = triggerKeyUpHandler(triggerKeyConsumedRef, refreshTrigger)

  const {
    cancelDictation,
    cancelVoicePending,
    conversation,
    dictate,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    stopAndSend,
    takeBackSend,
    voiceActivityState,
    voiceConversationActive,
    voiceStatus
  } = useComposerVoice({
    busy,
    busyInputMode,
    requestGateway: requestBusyConfig,
    clearDraft,
    disabled: composerControlsDisabled,
    focusInput: () => landLate(focusInput),
    insertText: text => landLate(() => insertText(text)),
    // Voice barge-in mid-generation halts the run like the Stop button.
    onInterrupt: haltRun,
    onSteer,
    onSteerHidden,
    onStartVoiceChat,
    onSubmit,
    onTranscribeAudio,
    // The dictation strip's ↑: the transcript lands in the draft and goes out as this turn. A
    // silent take sends only what the person already typed — never `submitDraft()` on an empty
    // draft, which mid-run cancels the turn and idle drains the queue.
    onTranscriptAndSend: text =>
      landLate(() => {
        const spoken = text.trim()

        if (spoken) {
          insertText(spoken)
        }

        if (spoken || hasComposerPayload) {
          submitDraft()
        }
      }),
    queueEditRef,
    sessionId,
    sessionKey: activeQueueSessionKey,
    // Snapshot during render: the draft engine's layout effect consumes the
    // announcement before the voice engine's effect runs, and only that
    // handoff (not a real chat switch) may keep voice running (HADESK-620).
    sessionHandoff: newSessionDraftAnnouncedFor(activeQueueSessionKey),
    target: scope.target
  })
  cancelVoicePendingRef.current = cancelVoicePending

  // Global Esc-to-cancel when the chat (not the composer input) has focus: the
  // Stop-button halt (parks the queue, ends a dictation).
  useComposerEscCancel({
    awaitingInput,
    busy: activeSwitchBusy(busy, sessionLoading),
    onCancel: haltRun,
    onCancelReply: () => clearReplyTarget(replySessionKey),
    pendingReply,
    target: scope.target,
    takeBackSend
  })

  // The newest finished turn's next-prompt guess, painted as the empty editor's placeholder.
  const promptSuggestion = usePromptSuggestion({
    attachmentCount: attachments.length,
    blocked: [
      awaitingInput,
      blockingPrompt,
      compacting,
      voiceStatus !== 'idle',
      inputDisabled,
      Boolean(queueEdit),
      sessionLoading,
      voiceConversationActive,
      !composerAutopredict
    ].some(Boolean),
    busy,
    draftRef,
    editorRef,
    insertText,
    menuOpen: Boolean(trigger),
    recordUndoPoint,
    sessionId
  })

  // Keep the typed-stop interceptor (see onSubmit above) in sync with the
  // live conversation state. Render-time ref assignment, same pattern as
  // dispatchSubmitRef — no effect needed for a plain mirror.
  voiceStopRef.current = { active: voiceConversationActive, end: endConversation }

  const contextMenu = (
    <ContextMenu
      onInsertText={insertText}
      onOpenUrlDialog={openUrlDialog}
      onPasteClipboardImage={onPasteClipboardImage}
      onPickFiles={onPickFiles}
      onPickFolders={onPickFolders}
      onPickImages={onPickImages}
      sessionKey={activeQueueSessionKey}
      state={state}
    />
  )

  const controls = (
    <ComposerControls
      autoSpeak={autoSpeak}
      busy={busy}
      {...pausedReplyControls(activePausedReply(replyPaused, sessionLoading), busyAction, canSteer ? () => steerDraft('steer') : undefined)}
      canSubmit={canSubmit}
      cardWaiting={cardWaiting}
      compactModelPill={poppedOut || compactPill}
      conversation={{
        active: voiceConversationActive,
        levelStore: conversation.levelStore,
        muted: conversation.muted,
        onEnd: endConversation,
        onStart: startConversation,
        onStopTurn: conversation.stopTurn,
        onToggleMute: conversation.toggleMute,
        status: conversation.status
      }}
      disabled={composerControlsDisabled}
      foldVoice={foldVoice}
      hasComposerPayload={hasComposerPayload}
      hideModelPill={guidedChat}
      minimal={minimal || chatOnboardingSolo}
      onDictate={dictate}
      onQueue={() => {
        // Queueing clears the draft too, so the list over it closes with it.
        closeTrigger()
        queueDraft()
      }}
      onToggleAutoSpeak={handleToggleAutoSpeak}
      redesigned={redesigned}
      state={state}
      voiceStatus={voiceStatus}
    />
  )

  const surfaceMode = composerSurfaceMode(redesigned, hudMode, {
    classic: t.composer.message,
    hermes: t.composer.messageHermes
  })
  const surfaceFocusHandlers = useComposerSurfaceFocus({
    dockRef: composerDockRef,
    portal: surfaceMode.portal,
    surfaceRef: composerSurfaceRef
  })
  const inputWidthClass = composerInputWidthClassFor(redesigned, stacked)
  const blurCompositionHandlers = useEditorBlurComposition({
    activeQueueSessionKey,
    clearComposing,
    closeTrigger,
    editorRevisionRef,
    endComposition,
    flushCompositionToDraft,
    inputDisabled,
    setComposing,
    voiceConversationActive
  })

  const input = (
    <div className={cn('relative', inputWidthClass)}>
      <div
        {...completionList.fieldProps}
        aria-disabled={inputDisabled ? true : undefined}
        aria-label={surfaceMode.label}
        aria-multiline
        aria-placeholder={surfaceMode.label}
        {...composerTextEntryProps(touchPointer)}
        {...tapFocus}
        className={cn(
          'min-h-[1.625rem] min-h-(--composer-input-min-height) max-h-(--composer-input-max-height) cursor-text overflow-y-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere] bg-transparent pb-1 pr-1 pt-1 leading-normal text-foreground outline-none disabled:cursor-not-allowed',
          '**:data-ref-text:cursor-default',
          stacked && !redesigned && 'pl-3',
          inputWidthClass,
          // Inside the native Wayland HUD drag region: a drag region swallows
          // the page's mouse input whole, so the input must opt back out (the
          // styles.css carve-out covers the bar's other controls).
          hudNativeDrag && '[-webkit-app-region:no-drag]'
        )}
        contentEditable={!inputDisabled}
        data-placeholder={placeholder}
        {...promptSuggestion.editorProps}
        data-slot={RICH_INPUT_SLOT}
        dir={textDirection}
        onBeforeInput={handleEditorBeforeInput}
        {...blurCompositionHandlers}
        onCut={handleCut}
        onDragOver={handleInputDragOver}
        onDrop={handleInputDrop}
        onFocus={() => markActiveComposer(scope.target)}
        onInput={handleEditorInput}
        onKeyDown={promptSuggestion.withKeys(handleEditorKeyDown)}
        onKeyUp={handleEditorKeyUp}
        onMouseUp={triggerMouseUpHandler(refreshTrigger)}
        onPaste={handlePaste}
        ref={attachEditor}
        role="textbox"
        suppressContentEditableWarning
      />
      <HistoryGhost
        candidates={historySuggest.candidates}
        disabled={historyGhostDisabled(inputDisabled, composerAutopredict)}
        editorRef={editorRef}
        onBeforeAccept={recordUndoPoint}
        trigger={trigger}
      />
      <PromptSuggestionHint editorRef={editorRef} suggestion={promptSuggestion} />
      <ComposerDirectiveActions editorRef={editorRef} />
      <ComposerStateInput />
    </div>
  )

  return (
    <>
      <ComposerDockGlow dockProximity={dockProximity} dragging={dragging} poppedOut={poppedOut} />
      <ComposerPrimitive.Unstable_TriggerPopoverRoot>
        {/* Dock column: owns the composer's POSITION and stacks, bottom-up,
            [micro actions] · [status stack] · [composer] · [underside].
            Anchored at the bottom, so in-flow children grow upward and still
            overlay the thread — no absolute lane needed.

            The strips are siblings of the composer, not children: the pop-out
            drag region is `absolute inset-0` INSIDE the composer, so anything
            rendered in there is inside the grab area by construction. Keeping
            them out here is what makes that impossible rather than excluded. */}
        <div
          className={cn(
            'group/composer-dock z-30 flex flex-col',
            poppedOut ? 'fixed max-w-[calc(100vw-1.5rem)]' : 'absolute bottom-0 left-1/2 max-w-full -translate-x-1/2'
          )}
          data-compact-composer={compactSheet.enabled && !surfaceMode.portal ? '' : undefined}
          data-popped-out={poppedOut ? '' : undefined}
          data-redesigned-composer={redesigned ? '' : undefined}
          data-slot="composer-dock"
          // Measured for the thread's bottom clearance: the dock is the box
          // that contains the strips, the status stack, AND the composer, so
          // one measurement covers everything the thread must clear.
          ref={composerDockRef}
          style={composerDockStyle(poppedOut, popoutPosition)}
        >
          {landing?.above}
          {/* Aligned to the composer SURFACE inside its 5px grab margin so both strips share one left edge. */}
          <ComposerAboveStrip
            activeQueueSessionKey={activeQueueSessionKey}
            busy={busy}
            connection={connection}
            disabled={disabled}
            hasComposerPayload={hasComposerPayload}
            hasDraftText={hasText}
            onRestoreImage={(text, restored, id) => {
              loadIntoComposer(text, restored)
              rememberDraftRetry(activeQueueSessionKey, draftRetry(id, text, restored))
            }}
            requestBusyConfig={requestBusyConfig}
            setupGuide={setupGuide}
            statusSessionId={statusSessionId}
          />
          {/* Session-scoped status stack (todos, subagents, background tasks,
              queue). An in-flow dock child: the dock is bottom-anchored, so it
              grows upward over the thread and the dock's own measurement covers
              it. Collapses to nothing when every status is empty. */}
          <SessionStatusDrawer collapsed={statusDrawerCollapsed} id={statusDrawerId} sessionId={statusSessionId}>
            <ComposerStatusStack
              onSubmit={onSubmit}
              queue={renderComposerQueueSlot({
                activeQueueSessionKey,
                beginQueuedEdit,
                busy,
                drainNextQueued,
                exitQueuedEdit,
                gateway,
                queueEdit,
                queueParked,
                queuedPrompts,
                sendQueuedNow,
                sessionId,
                sessionLoading,
                steerQueuedNow,
                t
              })}
              sessionId={statusSessionId}
            />
          </SessionStatusDrawer>
          <ComposerReplyBar sessionKey={replySessionKey} />
          <PortalProjectTab
            busy={busy}
            disabled={composerControlsDisabled}
            guidedChat={guidedChat}
            loading={sessionLoading}
            portal={surfaceMode.portal}
          />
          <ComposerPrimitive.Root
            className={cn(
              'group/composer relative w-full overflow-visible rounded-2xl',
              poppedOut && 'bg-transparent',
              dragging && 'cursor-grabbing select-none touch-none',
              // Native Wayland HUD: setBounds cannot position a top-level
              // surface, so the bar must ask the compositor to move it. X11
              // stays out of app-region mode so the renderer receives its
              // Ctrl+primary-button drag. pt-4 is the carved-out grab band.
              hudNativeDrag && 'hud-native-drag pt-4 [-webkit-app-region:drag]'
            )}
            data-drag-active={dragActive ? '' : undefined}
            data-hud-grabbing={hudGrabbing ? '' : undefined}
            data-popped-out={poppedOut ? '' : undefined}
            data-portal-composer={surfaceMode.portal ? '' : undefined}
            data-slot="composer-root"
            data-status-stack={statusStackVisible && !statusDrawerCollapsed ? '' : undefined}
            data-tip-region=""
            data-tour={composerTourMarker}
            onDragEnter={handleDragEnter}
            onDragLeave={handleDragLeave}
            onDragOver={handleDragOver}
            onDrop={handleDrop}
            onPointerDown={!hudMode && popoutAllowed ? onComposerGesturePointerDown : undefined}
            onPointerDownCapture={event => {
              if (hudMode) {
                onHudDragPointerDown(event)
              }

              // The Send button's `disabled` gate derives from AUI composer
              // state (`hasComposerPayload` → `canSubmit`), which lags the
              // contentEditable by the coalesced per-frame flush — the same
              // seam Enter guards against by reading the live DOM (#39630).
              // Chromium resolves a click's target from the press's
              // hit-test, and a disabled button (pointer-events-none) drops
              // the whole press: no mousedown, no click, no form submit, no
              // feedback. The button reads dead while Enter still sends, for
              // exactly as long as the flush is stalled — a frame on a fast
              // machine, seconds under main-thread pressure (#52950). Sync
              // the live editor into composer state at the top of the press
              // (React flushes discrete-event updates before the browser
              // dispatches mousedown), so the gate is open when the click
              // hit-tests. Mid-IME-composition the DOM holds uncommitted
              // preedit — compositionend owns that flush, so skip.
              if (composingRef.current) {
                return
              }

              syncDraftFromEditor()
            }}
            onSubmit={e => {
              e.preventDefault()

              if (composingRef.current) {
                return
              }

              // The send clears the text an open completion list was built
              // from; a list left open would take the next Enter or Tab.
              closeTrigger()
              submitDraft()
            }}
            ref={composerRef}
          >
            {isHelpHint && <HelpHint />}
            {trigger && !argStageEmpty && (
              <ComposerTriggerPopover
                activeIndex={triggerActive}
                items={triggerItems}
                kind={trigger.kind}
                listId={completionList.listId}
                loading={triggerLoading}
                onHover={hoverTriggerActive}
                onPick={replaceTriggerWithChip}
                scope={trigger.scope}
              />
            )}
            <ComposerPopoutChrome
              dragging={dragging}
              onToggle={handleComposerToggle}
              popoutAllowed={popoutAllowed}
              poppedOut={poppedOut}
            />
            <div className={cn('relative w-full rounded-[inherit]', portalShellClass(surfaceMode.portal))}>
              {!hudMode && !guidedChat && (
                <StatusDrawerToggle
                  collapsed={statusDrawerCollapsed}
                  controls={`${statusDrawerId} ${codingDrawerId}`}
                  onToggle={toggleStatusDrawer}
                />
              )}
              {hudMode && busy && <span aria-hidden className="arc-border arc-composer" />}
              <div
                className={cn(
                  // grid-cols-[minmax(0,1fr)]: the implicit `auto` column sized
                  // itself to its items' min-content, so a status row whose
                  // content out-measured a narrow pane silently widened the
                  // track past the surface — and every `w-full` child (the fade,
                  // the input/controls row) laid out against that phantom width
                  // and got clipped by overflow-hidden, send button first.
                  'group/composer-surface relative z-4 isolate grid grid-cols-[minmax(0,1fr)] grid-rows-[auto_1fr] overflow-hidden rounded-[inherit]',
                  composerSurfaceRing,
                  COMPOSER_DROP_FADE_CLASS,
                  dragActive && COMPOSER_DROP_ACTIVE_CLASS
                )}
                data-slot="composer-surface"
                {...surfaceFocusHandlers}
                ref={composerSurfaceRef}
              >
                <ComposerSurfaceBacking guidedChat={guidedChat} />
                <ComposerCodingStatus
                  clearDraft={clearDraft}
                  collapsed={statusDrawerCollapsed}
                  cwd={cwd}
                  draftRef={draftRef}
                  guidedChat={guidedChat}
                  id={codingDrawerId}
                  sessionId={sessionId}
                />
                <div
                  className="relative z-1 flex min-h-0 w-full flex-col gap-(--composer-row-gap) overflow-hidden rounded-[inherit] px-(--composer-surface-pad-x) py-(--composer-surface-pad-y) transition-opacity duration-200 ease-out"
                  data-slot="composer-fade"
                >
                  {/* Contribution seams: banners above, a row below, inline
                    additions beside the "+" menu and before the controls.
                    All four render nothing until something contributes. */}
                  <ComposerSurfaceBanners
                    activeQueueSessionKey={activeQueueSessionKey}
                    clearDraft={clearDraft}
                    editingQueuedPrompt={Boolean(editingQueuedPrompt)}
                    exitQueuedEdit={exitQueuedEdit}
                    queueEdit={queueEdit}
                    sessionId={sessionId}
                    showVoiceActivity={surfaceMode.showClassicVoiceActivity}
                    syncDraftFromEditor={syncDraftFromEditor}
                    voiceActivityState={voiceActivityState}
                  />
                  {surfaceMode.portal ? (
                    <PortalComposerHost
                      announce={announceComposer}
                      attachments={attachments}
                      autoSpeak={autoSpeak}
                      busy={busy}
                      cancelDictation={cancelDictation}
                      canSteer={canSteer}
                      canSubmit={canSubmit}
                      cardWaiting={cardWaiting}
                      composing={composing}
                      conversation={conversation}
                      conversationActive={voiceConversationActive}
                      dictate={dictate}
                      disabled={composerControlsDisabled}
                      editorRef={editorRef}
                      guidedChat={guidedChat}
                      hasComposerPayload={hasComposerPayload}
                      input={input}
                      model={state.model}
                      onEndConversation={endConversation}
                      onInsertText={insertText}
                      onOpenUrlDialog={openUrlDialog}
                      onPickFiles={onPickFiles}
                      onPickFilesOrPhotos={onPickFilesOrPhotos}
                      onPickFolders={onPickFolders}
                      onPickImages={onPickImages}
                      onQueue={() => {
                        closeTrigger()
                        queueDraft()
                      }}
                      onRemoveAttachment={onRemoveAttachment}
                      onStartConversation={startConversation}
                      onSteer={() => steerDraft('steer')}
                      onStop={haltRun}
                      onToggleAutoSpeak={handleToggleAutoSpeak}
                      profile={profile}
                      queuedOverlapsDrawer={!statusDrawerCollapsed}
                      queuedPrompts={queuedPrompts}
                      region={composerLiveRegion}
                      scopeKey={portalScopeKey(activeQueueSessionKey, freshDraftKey)}
                      stopAndSend={stopAndSend}
                      voiceActivityState={voiceActivityState}
                      voiceStatus={voiceStatus}
                    />
                  ) : (
                    <ClassicComposerBody
                      attachments={attachments}
                      busy={busy}
                      clearDraft={clearDraft}
                      compactDisabled={composerControlsDisabled}
                      compactSheet={compactSheet}
                      contextMenu={contextMenu}
                      controls={controls}
                      cwd={cwd}
                      disabled={composerControlsDisabled}
                      draftRef={draftRef}
                      guidedChat={guidedChat}
                      input={input}
                      inputRowClass={cn('composer-input-row grid w-full', controlRowGridClass(singleColumn, redesigned || stacked))}
                      model={state.model}
                      onChangeCwd={onChangeCwd}
                      onRemoveAttachment={onRemoveAttachment}
                      profile={profile}
                      redesigned={surfaceMode.portal}
                      sessionId={sessionId}
                    />
                  )}
                </div>
              </div>
              {/* The card is done: the voice glow is its SIBLING, so it is never clipped
                  by the card's overflow and the card itself stays a single 52–54px bar.
                  It is decided in the portal body, keeping this component's branch count flat. */}
              <PortalComposerBelowCard
                conversation={conversation}
                conversationActive={voiceConversationActive}
                disabled={controlsDisabled(disabled, backendTransition)}
                guidedChat={guidedChat}
                portal={surfaceMode.portal}
                profile={profile}
              />
            </div>
          </ComposerPrimitive.Root>
          {/* Underside: chrome-free strip BELOW the composer. Outside the root
              for the same reason as the micro actions — it must not fall inside
              the pop-out drag region. Same px as the strip above, so the two
              bracket the composer on one vertical line. */}
          <div className={cn(composerFloatingStrip, 'px-[5px] pt-1.5 empty:hidden')}>
            <ContribSlot area={COMPOSER_AREAS.underside} />
          </div>
        </div>
      </ComposerPrimitive.Unstable_TriggerPopoverRoot>

      <UrlDialog
        inputRef={urlInputRef}
        onChange={setUrlValue}
        onOpenChange={setUrlOpen}
        onSubmit={submitUrl}
        open={urlOpen}
        value={urlValue}
      />
    </>
  )
})

export { ChatBarFallback } from './chat-bar-fallback'
