import { ComposerPrimitive } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import {
  type ClipboardEvent,
  type FormEvent,
  type KeyboardEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { useTourMarker } from '@/app/chat/tour-marker'
import { useHudComposerDrag } from '@/app/hud/composer-drag'
import { ComposerSurfaceBacking } from '@/app/redesign/composer-surface-backing'
import { composerFloatingStrip, composerInputBacking, composerSurfaceRing } from '@/components/chat/composer-dock'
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
import { draftRetry } from '@/store/composer-draft-retry'
import {
  browseBackward,
  browseForward,
  deriveUserHistory,
  isBrowsingHistory,
  resetBrowseState
} from '@/store/composer-input-history'
import { POPOUT_WIDTH_REM } from '@/store/composer-popout'
import { parkQueuedPrompts } from '@/store/composer-queue'
import { $hudMode } from '@/store/hud'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { useReplyPaused } from '@/store/paused-replies'
import { sessionBlockingPrompt } from '@/store/prompts'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { useForcedTextDirection } from '@/store/text-direction'
import { $threadScrolledUpBySession } from '@/store/thread-scroll'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import { useTheme } from '@/themes'

import { deriveBusySubmitState } from './busy-submit-state'
import { ComposerDockGlow, ComposerPopoutChrome, QueuedEditBanner } from './chat-bar-parts'
import { ComposerCodingStatus } from './coding-status'
import { useCompactControlsSheet } from './compact-controls-sheet'
import { ComposerTopSlot } from './composer-top-slot'
import {
  acceptsTriggerCompletion,
  composerInputWidthClass,
  implicitSlashAcceptIndex,
  liveComposerDraft,
  type QueueEditState,
  slashArgStage
} from './composer-utils'
import { ContextMenu } from './context-menu'
import { COMPOSER_AREAS } from './contrib'
import { ComposerControls } from './controls'
import { ComposerDirectiveActions } from './directive-actions'
import { COMPOSER_DROP_ACTIVE_CLASS, COMPOSER_DROP_FADE_CLASS } from './drop-affordance'
import { resolveEnterIntent } from './enter-intent'
import { escapeHaltsTurn } from './escape-halts-turn'
import { markActiveComposer } from './focus'
import { HelpHint } from './help-hint'
import { useAtCompletions } from './hooks/use-at-completions'
import { useCardWaitingSubmit } from './hooks/use-card-waiting-submit'
import { useComposerBusyInput } from './hooks/use-composer-busy-input'
import { controlsDisabled, useComposerConnection } from './hooks/use-composer-connection'
import { useComposerDraft } from './hooks/use-composer-draft'
import { useComposerDrop } from './hooks/use-composer-drop'
import { useComposerEscCancel } from './hooks/use-composer-esc-cancel'
import { useComposerImageRequests } from './hooks/use-composer-image-requests'
import { useComposerMetrics } from './hooks/use-composer-metrics'
import { useComposerPlaceholder } from './hooks/use-composer-placeholder'
import { useComposerPopout } from './hooks/use-composer-popout'
import { useComposerQueue } from './hooks/use-composer-queue'
import { useComposerScreenshot } from './hooks/use-composer-screenshot'
import { useComposerSubmit } from './hooks/use-composer-submit'
import { triggerKeyUpHandler, useComposerTrigger } from './hooks/use-composer-trigger'
import { useComposerUndo } from './hooks/use-composer-undo'
import { useComposerUrlDialog } from './hooks/use-composer-url-dialog'
import { useComposerVoice } from './hooks/use-composer-voice'
import { useEmojiCompletions } from './hooks/use-emoji-completions'
import { useComposerMicroActions } from './hooks/use-micro-actions'
import { useMiddlewareSubmit } from './hooks/use-middleware-submit'
import { useSlashCompletions } from './hooks/use-slash-completions'
import { useStatusDrawer } from './hooks/use-status-drawer'
import { useSessionStatusPresence } from './hooks/use-status-presence'
import { shouldConvertPasteToAttachment } from './large-paste'
import { ActionBadges } from './micro-actions'
import { chipTypedPathOnSpace, pathifyRefs } from './path-refs'
import { enterLocked, pausedReplyControls } from './paused-reply'
import { ClassicComposerBody } from './portal/classic-composer-body'
import { usePortalAnnouncer } from './portal/portal-announcer'
import { PortalComposerBelowCard, portalShellClass } from './portal/portal-composer-below-card'
import { PortalComposerHost } from './portal/portal-composer-host'
import { PreparedImageRecovery } from './prepared-image-recovery'
import { renderComposerQueueSlot, useComposerQueueScopeKey } from './queue-slot'
import { RestoredDraftNotice } from './restored-draft-notice'
import {
  beginComposerComposition,
  deleteChipBeforeCaret,
  deleteSelectionInEditor,
  insertComposerContentsAtCaret,
  insertComposerLineBreak,
  RICH_INPUT_SLOT
} from './rich-editor'
import { useComposerScope, useComposerSurfaceId } from './scope'
import { SendTargetHint } from './send-target-hint'
import { ComposerStatusStack } from './status-stack'
import { SessionStatusDrawer, StatusDrawerToggle } from './status-stack/drawer'
import { extractClipboardImageBlobs, openDirectiveScope } from './text-utils'
import { createTouchImeBreak, type TouchImeBreak } from './touch-ime-break'
import { composerTextEntryProps, touchTapFocusHandlers } from './touch-text-entry'
import { ComposerTriggerPopover } from './trigger-popover'
import type { ChatBarProps } from './types'
import { isRedoShortcut, isUndoShortcut } from './undo-history'
import { UrlDialog } from './url-dialog'
import {
  chipTypedUrlOnSpace,
  linkifyUrls,
  markdownLinkFor,
  resolveExactLinkPaste,
  selectionLinkLabel
} from './url-refs'
import { VoiceActivity, VoicePlaybackActivity } from './voice-activity'



/** The Portal/Classic surface split (body, input a11y label, classic-only dictation banner), kept
 *  out of ChatBar's own branch count. `portal` is the simplified composer, not the HUD. */
function composerSurfaceMode(
  redesigned: boolean,
  hudMode: boolean,
  labels: { classic: string; hermes: string }
): { label: string; portal: boolean; showClassicVoiceActivity: boolean } {
  if (redesigned && !hudMode) {
    return { label: labels.hermes, portal: true, showClassicVoiceActivity: false }
  }

  return { label: labels.classic, portal: false, showClassicVoiceActivity: true }
}

/** The composer's layout branch, kept out of ChatBar's own branch count. */
function composerInputWidthClassFor(redesigned: boolean, stacked: boolean) {
  return composerInputWidthClass(redesigned || stacked)
}

/** The shared scope key the two composer bodies use; one branch, outside ChatBar. */
function portalScopeKey(activeQueueSessionKey: string | null | undefined, freshDraftKey: string | undefined) {
  return activeQueueSessionKey ?? freshDraftKey ?? 'new'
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

/** Floating notice strip above the composer surface (send target hint, action badges,
 *  prepared-image recovery, and onboarding skip). */
function ComposerAboveStrip({
  activeQueueSessionKey,
  busy,
  disabled,
  hasComposerPayload,
  onRestoreImage,
  requestBusyConfig,
  setupGuide,
  statusSessionId
}: {
  activeQueueSessionKey: string | null
  busy: boolean
  disabled: boolean
  hasComposerPayload: boolean
  onRestoreImage: Parameters<typeof PreparedImageRecovery>[0]['onRestore']
  requestBusyConfig: Parameters<typeof PreparedImageRecovery>[0]['request']
  setupGuide: boolean
  statusSessionId: string | null
}) {
  return (
    <div className={cn(composerFloatingStrip, 'px-[5px] pb-1.5 empty:hidden')}>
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
  composingRef,
  flushEditorToDraft,
  inputDisabled,
  recordUndoPoint,
  scheduleFlushEditorToDraft,
  setComposing,
  touchImeBreak,
  voiceConversationActive
}: {
  activeQueueSessionKey: string | null
  clearComposing: () => void
  closeTrigger: () => void
  composingRef: { current: boolean }
  flushEditorToDraft: (target: HTMLDivElement) => void
  inputDisabled: boolean
  /** A touch Return that arrived while the IME still held a word: the break lands
   *  on compositionend, once the buffer is empty, so it cannot split the word. */
  touchImeBreak: TouchImeBreak
  recordUndoPoint: () => void
  scheduleFlushEditorToDraft: (target: HTMLDivElement) => void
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
      touchImeBreak.cancel()

      if (blurCloseTimer.current !== null) {
        window.clearTimeout(blurCloseTimer.current)
      }

      blurCloseTimer.current = window.setTimeout(() => {
        blurCloseTimer.current = null
        closeTrigger()
      }, 80)
    },
    onCompositionEnd: (event: FormEvent<HTMLDivElement>) => {
      clearComposing()

      // The input events fired *during* composition were skipped (they
      // carried uncommitted preedit text), and Chromium does NOT reliably
      // emit a trailing input event after compositionend on Windows IMEs.
      // Without flushing here, committed multi-character IME input (e.g.
      // Chinese "你好", Japanese, Korean) never reaches composer state, so
      // `hasComposerPayload` stays false and the send button stays hidden
      // until an unrelated edit forces a sync (#39614).
      flushEditorToDraft(event.currentTarget)

      // The ↵ that committed this composition asked for a line break too; the
      // buffer is empty now, so it can land without splitting a word.
      if (touchImeBreak.pending > 0) {
        touchImeBreak.flush(() => {
          recordUndoPoint()
          insertComposerLineBreak(event.currentTarget)
          scheduleFlushEditorToDraft(event.currentTarget)
        })
      }
    },
    onCompositionStart: (event: FormEvent<HTMLDivElement>) => {
      composingRef.current = true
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

function isEnterBlocked(sessionLoading: boolean, disabled: boolean, replyPaused: boolean): boolean {
  return sessionLoading || enterLocked(disabled, replyPaused)
}

function canEscapeHaltTurn(
  sessionLoading: boolean,
  awaitingInput: boolean,
  busy: boolean,
  voiceStatus: 'idle' | 'recording' | 'transcribing'
): boolean {
  return !sessionLoading && escapeHaltsTurn(awaitingInput, busy, voiceStatus)
}

function activeSwitchBusy(busy: boolean, sessionLoading: boolean): boolean {
  return busy && !sessionLoading
}

function activePausedReply(replyPaused: boolean, sessionLoading: boolean): boolean {
  return replyPaused && !sessionLoading
}

// health: allow CC -- HADESK-378: the classic and portal composer bodies are extracted into own modules; the remaining count is the one redesign switch
// health: allow FUNC_LINES -- HADESK-378: bodies extracted; what stays is the shared state engine plus the two-body branch
export function ChatBar({
  busy,
  cwd,
  disabled: gatewayDisabled,
  focusKey,
  freshDraftKey,
  gateway,
  landing,
  maxRecordingSeconds = 120,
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

  const scrolledUp = useStoreSelector($threadScrolledUpBySession, map =>
    Boolean(scrollSessionId && map[scrollSessionId])
  )

  const autoSpeak = useStore($autoSpeakReplies)
  const textDirection = useForcedTextDirection()
  // The turn is parked on the user (clarify / approval / sudo / secret). Esc must
  // not interrupt it — there's nothing actively running to stop, and stopping
  // would discard a question the user may want to come back to. The blocking
  // prompt owns its own dismissal (Skip, Reject, dialog close).
  const awaitingInput = useStore(scope.$awaitingInput)
  const blockingPrompt = useStore(useMemo(() => sessionBlockingPrompt(sessionId ?? null), [sessionId]))
  const activeQueueSessionKey = useComposerQueueScopeKey(queueSessionKey, sessionId, freshDraftKey)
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
  const statusPresent = useSessionStatusPresence(statusSessionId, busy, queueSessionKey)

  // Publishes contributed micro actions for this session; the status stack
  // renders them as the pill strip at the top of the overlay lane.
  useComposerMicroActions(statusSessionId, busy)

  const composerRef = useRef<HTMLFormElement | null>(null)
  // The dock wraps the strips + status stack + composer; the thread's bottom
  // clearance measures this, while the pop-out drag still tracks the composer.
  const composerDockRef = useRef<HTMLDivElement | null>(null)
  const composerSurfaceRef = useRef<HTMLDivElement | null>(null)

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
  const composingRef = useRef(false) // true during IME composition (CJK input)
  // A phone keyboard's ↵ is also the IME's commit key: pressed while a word is
  // still in the composition buffer, it commits and the break we want would be
  // swallowed — the first press read as inert and only a second (empty-buffer)
  // press opened the line. `touchImeBreak` remembers the intent, compositionend
  // lands it, and its fallback covers IMEs that never close the buffer.
  const touchImeBreakRef = useRef<TouchImeBreak | null>(null)

  if (touchImeBreakRef.current === null) {
    touchImeBreakRef.current = createTouchImeBreak()
  }

  const touchImeBreak = touchImeBreakRef.current
  // Reactive mirror of `composingRef`: the Portal placeholder is a React
  // overlay, so only a state update can take it down.
  const [composing, setComposing] = useState(false)
  const clearComposing = useCallback(() => {
    composingRef.current = false
    setComposing(false)
  }, [])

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

  const { t } = useI18n()
  const { backendTransition, disabled, inputDisabled, reconnecting } = useComposerConnection(gatewayDisabled, profile)
  // Runtime-bound controls (send, model/effort switch, queue actions) stay off
  // while the next chat's runtime is still coming up: the props beside them are
  // still the previous chat's. The input itself stays editable.
  const composerControlsDisabled = controlsDisabled(disabled, backendTransition, sessionLoading)

  // The draft engine — detached source of truth (DOM + draftRef + edge
  // selectors); typing never re-renders the chrome. ChatBar owns `queueEditRef`
  // and threads it in so the draft↔queue coupling is an explicit dep, not a tangle.
  const {
    activeQueueSessionKeyRef,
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
    loadIntoComposer,
    rememberDraftRetry,
    requestMainFocus,
    sessionIdRef,
    setComposerText,
    stashAt,
    syncDraftFromEditor,
    takeDraftRetry
  } = useComposerDraft({ activeQueueSessionKey, focusKey, inputDisabled, queueEditRef, sessionId })

  // A coarse-pointer keyboard takes its action key from the field, and the default
  // there reads as "send" — the opposite of this composer's contract, where Enter
  // opens a line and only the button sends. `enterkeyhint` labels that key Return.
  // Set as an attribute rather than a JSX prop: React 19 has no `enterKeyHint` DOM
  // mapping, so the prop is dropped on the client without a warning.
  useEffect(() => {
    const editor = editorRef.current

    if (!editor) {
      return
    }

    if (touchPointer) {
      editor.setAttribute('enterkeyhint', 'enter')
    } else {
      editor.removeAttribute('enterkeyhint')
    }
  }, [editorRef, touchPointer])

  useComposerScreenshot({ sessionKey: activeQueueSessionKey, focusKey, onAttachImageBlob })

  // Undo/redo. The rich editor bypasses Chromium's editing pipeline for speed,
  // which also bypasses its undo stack — so we own the stack and every edit
  // path below banks its pre-edit state through `recordUndoPoint`.
  const { recordUndoPoint, redo, resetUndoHistory, undo, withUndoPoint } = useComposerUndo({
    editorRef,
    syncDraftFromEditor
  })

  useComposerImageRequests(scope.target, onAttachImageBlob, activeQueueSessionKey)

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
    exitQueuedEdit,
    queueCurrentDraft,
    queueEdit,
    queueParked,
    queuedPrompts,
    sendQueuedNow,
    steerQueuedNow,
    stepQueuedEdit
  } = useComposerQueue({
    activeQueueSessionKey,
    attachments,
    backendSwitching: backendTransition !== null,
    busy,
    clearDraft,
    draftRef,
    focusInput,
    loadIntoComposer,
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
  const haltRun = useCallback(() => {
    if (sessionLoading) {
      return
    }

    // Every explicit halt says so once, whether it came from the Stop button or an Escape.
    announceComposer(t.composer.stopAnnouncement)
    parkQueuedPrompts(activeQueueSessionKeyRef.current)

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
  const replyPaused = useReplyPaused(activeQueueSessionKey, sessionId)

  const { busyAction, canSteer, canSubmit } = deriveBusySubmitState({
    attachmentCount: attachments.length,
    blockingPrompt,
    busy,
    busyInputMode,
    compacting,
    hasComposerPayload,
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

  // The submit engine — the orchestration seam where draft + queue meet. Owns
  // the submit decision tree, the send-with-restore primitive, and steer.
  const { queueDraft, steerDraft, submitDraft } = useComposerSubmit({
    busyInputMode,
    activeQueueSessionKey,
    activeQueueSessionKeyRef,
    attachments,
    backendTransition,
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

  // Trigger / completion engine: @// detection, the adapter-driven item list,
  // popover selection, and chip insertion. The keydown nav block below consumes
  // this API; keyup uses triggerKeyConsumedRef to skip its refresh.
  const {
    argStageEmpty,
    ascendTriggerPath,
    closeTrigger,
    commitTypedSlashDirective,
    moveTriggerActive,
    refreshTrigger,
    replaceTriggerWithChip,
    setTriggerActive,
    slashFreeTextArgStage,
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

  // Pull the live contentEditable text into draftRef + the AUI composer state
  // (which drives `hasComposerPayload` → the send button). Shared by the input
  // and compositionend paths so committed IME text reaches state through either.
  // A pending coalesced flush (rAF id). `composerPlainText` serializes the whole
  // editor (O(n)), so running it on every event during a burst — holding a key,
  // or holding Cmd+V into a growing editor — is O(n²) across the burst. The
  // contentEditable DOM is the source of truth (submit + the compositionend /
  // keydown paths re-read it synchronously), so collapsing the input/paste
  // flushes to one per paint is lossless.
  const flushRafRef = useRef<number | undefined>(undefined)

  const flushEditorToDraft = (editor: HTMLDivElement, typing = false) => {
    if (flushRafRef.current !== undefined) {
      window.cancelAnimationFrame(flushRafRef.current)
      flushRafRef.current = undefined
    }

    syncDraftFromEditor(typing, editor)

    window.setTimeout(refreshTrigger, 0)
  }

  // Coalesce the high-frequency input/paste flushes to one per frame. Immediate
  // paths (compositionend, Enter/keydown, submit) keep calling
  // flushEditorToDraft directly, which cancels any pending coalesced run first.
  const scheduleFlushEditorToDraft = (editor: HTMLDivElement) => {
    if (flushRafRef.current !== undefined) {
      return
    }

    flushRafRef.current = window.requestAnimationFrame(() => {
      flushRafRef.current = undefined
      flushEditorToDraft(editor, true)
    })
  }

  useEffect(
    () => () => {
      if (flushRafRef.current !== undefined) {
        window.cancelAnimationFrame(flushRafRef.current)
      }
    },
    []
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
    const imageBlobs = extractClipboardImageBlobs(event.clipboardData)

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
    const pastedText = sanitizeComposerInput(event.clipboardData.getData('text').trim())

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
        insertComposerContentsAtCaret(editor, pathifyRefs(linkifyUrls(pastedText)), openDirectiveScope(editor))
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
    insertComposerContentsAtCaret(event.currentTarget, pathifyRefs(linkifyUrls(pastedText)), scope)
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

    // Touch: ↵ doubles as the IME's commit key. Pressed with a word still in the
    // composition buffer, the keydown arrives composing and the break would be
    // swallowed — which read as "the first press does nothing, the second opens
    // the line". Remember the intent; compositionend below lands the break.
    if (
      event.key === 'Enter' &&
      !event.shiftKey &&
      touchPointer &&
      (composingRef.current || event.nativeEvent.isComposing)
    ) {
      // Gboard can keep the composition open indefinitely, so waiting for
      // compositionend alone left the key looking dead: the fallback inside
      // `note` lands the break anyway. It does NOT touch `composingRef` — the
      // buffer may still be open, and clearing the guard would let the next
      // `input` of that same preedit flush half a word into the draft.
      touchImeBreak.note(() => {
        const editor = editorRef.current

        if (!editor) {
          return
        }

        recordUndoPoint()
        insertComposerLineBreak(editor)
        scheduleFlushEditorToDraft(editor)
      })

      return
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
      withUndoPoint(() => deleteChipBeforeCaret(event.currentTarget))
    ) {
      event.preventDefault()
      flushEditorToDraft(event.currentTarget)

      return
    }

    // Non-collapsed Backspace/Delete: native selection-delete is ~O(n²) on large
    // drafts (Ctrl+A → Delete froze ~1.3s). Collapsed carets fall through.
    if (
      (event.key === 'Backspace' || event.key === 'Delete') &&
      withUndoPoint(() => deleteSelectionInEditor(event.currentTarget))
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
    // otherwise. Taking an undo snapshot for every other key (the old shape)
    // meant cloning the draft's whole snapshot twice per keystroke for edits
    // that immediately returned false. One snapshot now covers the pair: the
    // URL attempt does not mutate on its false path, so the same pre-edit state
    // is still valid when the path attempt runs.
    if (event.key === ' ' && withUndoPoint(() => chipTypedUrlOnSpace(event) || chipTypedPathOnSpace(event))) {
      event.preventDefault()
      flushEditorToDraft(event.currentTarget)

      return
    }

    // Cmd/Ctrl+Shift+K drains the next queued message. Plain Cmd/Ctrl+K is
    // reserved for the global command palette.
    if ((event.metaKey || event.ctrlKey) && !event.altKey && event.shiftKey && event.key.toLowerCase() === 'k') {
      event.preventDefault()

      if (canDrainQueuedShortcut(busy, sessionLoading)) {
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
        const result = browseForward(sessionId, history)

        if (result !== null) {
          loadIntoComposer(result.text, scope.attachments.$attachments.get())
        }
      }

      return
    }

    // Enter ownership is one decision, not three conditions: Cmd/Ctrl+Enter
    // queues, a touch host always opens a line (plain or shifted Return), and a
    // desktop Return sends.
    const enterIntent = resolveEnterIntent({
      key: event.key,
      shiftKey: event.shiftKey,
      metaKey: event.metaKey,
      ctrlKey: event.ctrlKey,
      touch: touchPointer,
    })

    // Cmd/Ctrl+Enter queues a follow-up while a turn runs. Plain Enter steers
    // a text-only draft, so both live-turn actions stay reachable by keyboard.
    if (enterIntent === 'queue') {
      event.preventDefault()

      if (busy && !disabled) {
        // As with plain Enter, source the just-typed content from the DOM so a
        // fast keypress cannot queue a stale draft.
        const editorText = liveComposerDraft(editorRef.current, draftRef.current)

        if (editorText !== draftRef.current) {
          draftRef.current = editorText
          setComposerText(editorText)
        }

        queueDraft()
      }

      return
    }

    // Touch surfaces have no Shift to pair with Enter, so a phone keyboard's
    // only "line break" key is plain Enter — and hardware keyboards and IMEs on
    // the same host can deliver Shift+Enter, which must not fall through either.
    // Chromium's own break for it is a block wrapper that
    // normalizeComposerEditorDom strips as the phantom trailing line, so the key
    // read as inert — insert the break ourselves in the shape the renderer emits
    // ("\n" ⇒ <br>), which normalizes and round-trips through the draft.
    if (enterIntent === 'break') {
      event.preventDefault()

      const editor = editorRef.current

      if (editor) {
        recordUndoPoint()
        insertComposerLineBreak(editor)
        scheduleFlushEditorToDraft(editor)
      }

      return
    }

    if (enterIntent === 'send') {
      event.preventDefault()

      // Decide from the DOM, not React state. `hasComposerPayload` is derived
      // from the AUI composer state, which lags the latest keystroke by a
      // render, so on fast typing / IME the just-typed text isn't in state yet.
      // Without the live read, a real message typed while prompts are queued
      // would drain the queue instead of sending. submitDraft() re-syncs and
      // sends the live editor text.
      const editorText = liveComposerDraft(editorRef.current, draftRef.current)
      const hasLivePayload = editorText.trim().length > 0 || attachments.length > 0

      if (isEnterBlocked(sessionLoading, disabled, replyPaused)) {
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

      return
    }

    if (event.key === 'Escape') {
      // Editing a queued turn → Esc cancels the edit, restoring the prior draft.
      if (queueEdit) {
        event.preventDefault()
        exitQueuedEdit('cancel')

        return
      }

      // Otherwise Esc interrupts the running turn (Stop-button parity) — unless
      // the turn is parked waiting on the user, where Esc must not discard the
      // pending prompt. An explicit halt, so it parks the queue too.
      if (canEscapeHaltTurn(sessionLoading, awaitingInput, busy, voiceStatus)) {
        event.preventDefault()
        triggerHaptic('cancel')
        void Promise.resolve(haltRun())
      }
    }
  }

  const handleEditorKeyUp = triggerKeyUpHandler(triggerKeyConsumedRef, refreshTrigger)

  const {
    dragActive,
    handleDragEnter,
    handleDragLeave,
    handleDragOver,
    handleDrop,
    handleInputDragOver,
    handleInputDrop
  } = useComposerDrop({ cwd, insertInlineRefs, onAttachDroppedItems, recordUndoPoint, requestMainFocus, sessionId })

  const {
    cancelDictation,
    conversation,
    dictate,
    endConversation,
    handleToggleAutoSpeak,
    startConversation,
    stopAndSend,
    voiceActivityState,
    voiceConversationActive,
    voiceStatus
  } = useComposerVoice({
    busy,
    clearDraft,
    disabled: composerControlsDisabled,
    focusInput,
    insertText,
    maxRecordingSeconds,
    // Voice barge-in mid-generation halts the run like the Stop button.
    onInterrupt: haltRun,
    onSubmit,
    onTranscribeAudio,
    // The dictation strip's ↑: the transcript lands in the draft and goes out as this turn. A
    // silent take sends only what the person already typed — never `submitDraft()` on an empty
    // draft, which mid-run cancels the turn and idle drains the queue.
    onTranscriptAndSend: text => {
      const spoken = text.trim()

      if (spoken) {
        insertText(spoken)
        submitDraft()

        return
      }

      if (hasComposerPayload) {
        submitDraft()
      }
    },
    sessionId,
    sessionKey: activeQueueSessionKey,
    // Snapshot during render: the draft engine's layout effect consumes the
    // announcement before the voice engine's effect runs, and only that
    // handoff (not a real chat switch) may keep voice running (HADESK-620).
    sessionHandoff: newSessionDraftAnnouncedFor(activeQueueSessionKey),
    target: scope.target
  })

  // Global Esc-to-cancel when the chat (not the composer input) has focus. A recording
  // dictation owns Escape first; otherwise this is the Stop-button halt (parks the queue).
  useComposerEscCancel({
    awaitingInput,
    busy: activeSwitchBusy(busy, sessionLoading),
    dictating: voiceStatus !== 'idle',
    onCancel: haltRun,
    target: scope.target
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
  const inputWidthClass = composerInputWidthClassFor(redesigned, stacked)
  const blurCompositionHandlers = useEditorBlurComposition({
    activeQueueSessionKey,
    clearComposing,
    closeTrigger,
    composingRef,
    flushEditorToDraft,
    inputDisabled,
    touchImeBreak,
    recordUndoPoint,
    scheduleFlushEditorToDraft,
    setComposing,
    voiceConversationActive
  })

  const input = (
    <div className={cn('relative', inputWidthClass)}>
      <div
        aria-disabled={inputDisabled ? true : undefined}
        aria-label={surfaceMode.label}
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
        data-slot={RICH_INPUT_SLOT}
        dir={textDirection}
        onBeforeInput={handleEditorBeforeInput}
        {...blurCompositionHandlers}
        onCut={handleCut}
        onDragOver={handleInputDragOver}
        onDrop={handleInputDrop}
        onFocus={() => markActiveComposer(scope.target)}
        onInput={handleEditorInput}
        onKeyDown={handleEditorKeyDown}
        onKeyUp={handleEditorKeyUp}
        onMouseUp={refreshTrigger}
        onPaste={handlePaste}
        ref={editorRef}
        role="textbox"
        suppressContentEditableWarning
      />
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
          data-thread-scrolled-up={scrolledUp ? '' : undefined}
          // Measured for the thread's bottom clearance: the dock is the box
          // that contains the strips, the status stack, AND the composer, so
          // one measurement covers everything the thread must clear.
          ref={composerDockRef}
          style={composerDockStyle(poppedOut, popoutPosition)}
        >
          {landing?.above}
          {/* Aligned to the composer SURFACE, which sits inside the composer's
              5px transparent grab margin — so both strips carry the same inset
              and share one left edge with it. */}
          <ComposerAboveStrip
            activeQueueSessionKey={activeQueueSessionKey}
            busy={busy}
            disabled={disabled}
            hasComposerPayload={hasComposerPayload}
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
            data-thread-scrolled-up={scrolledUp ? '' : undefined}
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

              // A phone keyboard keeps the last word in its IME buffer, so
              // `composingRef` is still true when the Send is tapped — the guard
              // below then swallowed the send until the keyboard was dismissed
              // (the exact "I have to hide the keyboard first" report). The DOM
              // already holds the preedit characters, and submitDraft() reads the
              // editor directly, so on touch the composition is not a reason to
              // drop the message. Desktop/CJK keep the guard.
              if (composingRef.current && !touchPointer) {
                return
              }

              if (composingRef.current) {
                composingRef.current = false
                touchImeBreak.cancel()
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
                loading={triggerLoading}
                onHover={setTriggerActive}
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
                  className={cn(
                    'relative z-1 flex min-h-0 w-full flex-col gap-(--composer-row-gap) overflow-hidden rounded-[inherit] px-(--composer-surface-pad-x) py-(--composer-surface-pad-y) transition-opacity duration-200 ease-out',
                    scrolledUp
                      ? 'opacity-30 group-hover/composer-dock:opacity-100 group-focus-within/composer-dock:opacity-100'
                      : 'opacity-100'
                  )}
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
}

export function ChatBarFallback() {
  return (
    <div
      className={cn(
        'group/composer absolute bottom-0 left-1/2 z-30 w-[min(var(--composer-width),calc(100%-2rem))] max-w-full -translate-x-1/2 rounded-2xl pt-2 pb-[var(--composer-shell-pad-block-end)]',
        'bg-linear-to-b from-transparent to-background/55'
      )}
      data-slot="composer-root"
    >
      <div
        className={cn(
          'composer-fallback-surface relative isolate h-(--composer-fallback-height) w-full rounded-[inherit]',
          composerSurfaceRing
        )}
      >
        <div aria-hidden className={composerInputBacking} />
      </div>
    </div>
  )
}
