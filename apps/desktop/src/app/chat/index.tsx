import { type AppendMessage, AssistantRuntimeProvider, type ThreadMessage } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'
import type * as React from 'react'
import { memo, useCallback, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react'

import type { EditOutcome } from '@/app/session/hooks/use-prompt-actions/rewind'
import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { sessionShouldHaveTranscript } from '@/app/session/hooks/use-session-actions/utils'
import { Thread } from '@/components/assistant-ui/thread'
import { BranchTipProvider } from '@/components/assistant-ui/thread/branch-tip'
import { TranscriptWindowProvider } from '@/components/assistant-ui/thread/transcript-window'
import { FreePlanLimitProvider, useFreePlanLimitOwner } from '@/components/assistant-ui/thread/use-free-plan-limit'
import { Backdrop } from '@/components/Backdrop'
import { ChatIdentityChip } from '@/components/chat-identity-chip'
import { ComposerSlot } from '@/components/free-tier/trial-ended'
import { useSetupChatView } from '@/components/onboarding/first-run/assembly'
import { IntroCopy } from '@/components/onboarding/first-run/intro-copy'
import { usePaneGroup, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { $hoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { PromptOverlays } from '@/components/prompt-overlays'
import { type HermesGateway, type ResolvedOwner } from '@/hermes'
import { type ChatMessage, retireSupersededErrorCards, transcriptTipSession } from '@/lib/chat-messages'
import { useIncrementalExternalStoreRuntime } from '@/lib/incremental-external-store-runtime'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import type { VoiceAside } from '@/lib/voice-aside'
import { parkQueuedPrompts } from '@/store/composer-queue'
import { $introSplash } from '@/store/intro-splash'
import { $activeGatewayProfile, $gatewaySwapTarget, $hydrationSyncProfile } from '@/store/profile'
import { $profileSwitchFailure } from '@/store/profile-switch-state'
import {
  $connection,
  $freshDraftKey,
  $gatewayState,
  $introPersonality,
  $introSeed,
  $sessions,
  getSessionOwnerHint,
  resolveComposerSessionKey,
  sessionMatchesStoredId
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $sessionStates, sessionTileDelegate } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'
import { $transcriptTailBySessionId, transcriptTailState } from '@/store/transcript-tail'
import { isAuxiliaryWindow } from '@/store/windows'
import type { SessionInfo } from '@/types/hermes'

import { ChatDiscovery } from '../discovery/chat-discovery'
import { useIntroUnlessHeld } from '../discovery/held-exchange'
import { primaryRouteSelectedSessionId, routeSessionId } from '../routes'

import { ChatDropOverlay } from './chat-drop-overlay'
import { ChatHeader } from './chat-header'
import {
  composerAcceptsDrops,
  composerShowsEmpty,
  useDropOverlayKind,
  useShowChatBar
} from './chat-surface-state'
import { ChatSwitchIndicator } from './chat-switch-indicator'
import { ChatBar, ChatBarFallback } from './composer'
import { ComposerHeartField } from './composer/chat-bar-parts'
import { FloatingComposerSurface } from './composer/floating-surface'
import {
  ComposerScopeProvider,
  ComposerSurfaceProvider,
  useComposerScope,
  useComposerSurfaceId
} from './composer/scope'
import { useSwitchSendTarget } from './composer/send-target-hint'
import { composerSurfaceAttributes } from './composer/surface-attributes'
import { useChatConnectionStatus } from './connection-status'
import { whenWritable, writableActions } from './free-tier-composer'
import { useFreeTierChatSurface } from './free-tier-surface'
import { useHistoryWindow } from './history-window'
import { type DroppedFile } from './hooks/use-composer-actions'
import { useComposerScopeMigration } from './hooks/use-composer-scope-migration'
import { useConversationFileDrop } from './hooks/use-conversation-file-drop'
import { shouldShowIntro } from './intro-visibility'
import { useChatLanding, useChatPageAttributes, useClassicIntro, useComposerLanding, useLaunchDraft } from './landing'
import { ResumeExhaustedOverlay } from './resume-exhausted-overlay'
import { isRouteSessionMismatch } from './route-session-state'
import { useRuntimeMessageRepository } from './runtime-repository'
import { ScrollToBottomButton } from './scroll-to-bottom-button'
import { useSessionView } from './session-view'
import { routedSessionIsLoading, threadLoadingState } from './thread-loading'
import { transcriptAccess } from './transcript-access'
import {
  backfillOlderTranscriptPage,
  mergeOlderTranscriptPage,
  olderPageRows,
  transcriptBackfillAvailable
} from './transcript-backfill'
import { advanceSessionTranscriptWindow, type SessionWindowMemo } from './transcript-window'
import { useChatAgentScope, useResumedChatOwner } from './use-chat-agent-scope'
import { useChatBarState } from './use-chat-bar-state'
import { chatOwnerRoute } from './use-chat-owner'
import { useNotificationsSeen } from './use-notifications-seen'
import { useSurfaceLocation } from './use-surface-location'
import { useTranscriptRetention } from './use-transcript-retention'

interface ChatViewProps extends Omit<React.ComponentProps<'div'>, 'onSubmit'> {
  gateway: HermesGateway | null
  modelOptionsOwnerConnectionId?: string
  modelOptionsProfile?: string
  modelMenuContent?: React.ReactNode
  reasoningMenuContent?: React.ReactNode
  requestModelOptionsForOwner?: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
  onToggleSelectedPin: (session?: SessionInfo) => void
  onDeleteSelectedSession: () => void
  onCancel: (intent?: 'advance') => Promise<void> | void
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  onAddContextRef: (refText: string, label?: string, detail?: string) => void
  onAddUrl: (url: string) => void
  onBranchInNewChat?: (messageId: string, historyRowId?: null | number) => void
  onAttachImageBlob: (blob: Blob, isCurrent?: () => boolean) => Promise<boolean | void> | boolean | void
  onAttachDroppedItems: (candidates: DroppedFile[], isCurrent?: () => boolean) => Promise<boolean | void> | boolean | void
  onAttachPastedText?: (text: string) => Promise<boolean> | boolean
  onPasteClipboardImage: (opts?: { silent?: boolean }) => Promise<boolean> | void
  onPickFiles: () => void
  onPickFilesOrPhotos?: () => void
  onPickFolders: () => void
  onPickImages: () => void
  onRemoveAttachment: (id: string) => void
  onSteer: (text: string, mode?: 'interrupt' | 'steer', voiceAside?: VoiceAside) => Promise<boolean> | boolean
  onSteerHidden?: (text: string, voiceAside?: VoiceAside) => Promise<boolean> | boolean
  onStartVoiceChat?: (said: string) => Promise<null | string>
  onSubmit: (text: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  onThreadMessagesChange: (messages: readonly ThreadMessage[]) => void
  onEdit: (message: AppendMessage) => Promise<EditOutcome>
  onReload: (parentId: string | null) => Promise<void>
  onRestoreToMessage?: (messageId: string, target?: { text?: string; userOrdinal?: number | null }) => Promise<void>
  onRetryResume: (sessionId: string) => void
  onTranscribeAudio?: (audio: Blob, owner?: ResolvedOwner, handsFree?: boolean) => Promise<string>
  onDismissError?: (messageId: string) => void
  /** A painted tile's latched resume failure: the transcript stays mounted and the
   *  composer shows it inline instead of the pane collapsing into an error wall. */
  resumeError?: string
  resumePending?: boolean
}

interface ChatRuntimeBoundaryProps {
  busy: boolean
  children: React.ReactNode
  onCancel: () => Promise<void> | void
  onEdit: (message: AppendMessage) => Promise<EditOutcome>
  onReload: (parentId: string | null) => Promise<void>
  onThreadMessagesChange: (messages: readonly ThreadMessage[]) => void
  /** The owner the primary route names for the chat it mounts (absent: unknown). */
  routeOwner?: null | { connectionId: string; profile: string }
  /** A free-tier limit card owns this chat's composer: the transcript must not accept writes. */
  readOnly?: boolean
  /** Route points at an unloaded session — render empty until resume swaps in
   *  the new transcript, so the previous session's messages don't linger. */
  suppressMessages: boolean
  /** The durable chat key the composer/thread render under (queue scope). */
  sessionKey?: null | string
}

const NO_MESSAGES: ChatMessage[] = []
/** The chat key a composer and its transcript file presentation state under: the
 *  durable queue scope when the route has one, else the live runtime id. */
function composerSessionKey(queueKey: null | string | undefined, runtimeId: null | string): null | string {
  return queueKey ?? runtimeId
}


/**
 * The view's $messages, live only while this surface is the VISIBLE tab.
 *
 * Keep-alive keeps every ever-active tab MOUNTED (tree-group.tsx), so without
 * this gate a hidden tab re-renders its entire thread on every streaming
 * delta flush (~30×/s) — five busy tabs quintuple the per-token render cost
 * and the app crawls. Hidden tabs freeze their transcript instead (status
 * dots stay live through the separate status atoms) and catch up in one
 * commit on reveal.
 *
 * An external-store read, like every other atom the shell reads: copied through `setState` it committed one lane
 * after `$messagesEmpty` and the route did, so a switch painted a frame that was done loading and had no messages.
 */
function useMessagesWhileVisible($messages: ReadableAtom<ChatMessage[]>, enabled = true): ChatMessage[] {
  const visible = usePaneVisible()
  const live = visible && enabled
  const heldRef = useRef<ChatMessage[] | null>(null)

  const subscribe = useCallback(
    (onChange: () => void) => (live ? $messages.listen(onChange) : () => undefined),
    [$messages, live]
  )

  const read = useCallback(() => {
    if (live || heldRef.current === null) {
      heldRef.current = $messages.get()
    }

    return heldRef.current
  }, [$messages, live])

  return useSyncExternalStore(subscribe, read)
}

/**
 * The transcript as painted: superseded error cards retired against the session's own
 * route. `liveMessages` is the live store, whose tail holds the conversation's newest
 * prompt even when `messages` is an older history page.
 */
function usePaintedMessages(
  messages: ChatMessage[],
  liveMessages: ChatMessage[],
  runtimeId: null | string
): ChatMessage[] {
  const latestUser = useMemo(() => liveMessages.findLast(m => m.role === 'user' && !m.hidden), [liveMessages])
  // One string, so only a model/provider change in $sessionStates re-renders.
  const routeKey = useStoreSelector($sessionStates, states => {
    const state = runtimeId ? states[runtimeId] : undefined

    return state ? `${state.provider}\n${state.model}` : '\n'
  })

  return useMemo(() => {
    const [provider = '', model = ''] = routeKey.split('\n')

    return retireSupersededErrorCards(messages, { model, provider }, latestUser)
  }, [latestUser, messages, routeKey])
}

/**
 * Owns the $messages subscription and the assistant-ui external-store runtime.
 *
 * Isolated from ChatView so the per-token delta flush (which replaces the
 * $messages atom ~30×/s during streaming) only re-renders this component and
 * the runtime provider. The children (Thread, ChatBar) are created by
 * ChatView, whose render output is stable across flushes — so React bails out
 * of re-rendering them by element identity and the stream's render cost stays
 * confined to the streaming message's own subtree.
 */
export function ChatRuntimeBoundary({
  busy,
  children,
  onCancel,
  onEdit,
  onReload,
  onThreadMessagesChange,
  routeOwner,
  readOnly = false,
  sessionKey,
  suppressMessages
}: ChatRuntimeBoundaryProps) {
  const view = useSessionView()
  const runtimeId = useStore(view.$runtimeId)
  const storedId = useStore(view.$storedId)
  useNotificationsSeen(runtimeId, !suppressMessages)
  const connection = useStore($connection)
  const activeProfile = useStore($activeGatewayProfile)
  const connectionId = connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')

  const hintedOwner = storedId
    ? getSessionOwnerHint(storedId, connectionId ? { connectionId, profile: activeProfile } : undefined)
    : undefined

  // The route is the user's own navigation: when it names the session this
  // surface is mounting, its owner outranks list rows and hints. A chat opened
  // from another profile keeps the active gateway profile, and its row may not
  // be in the loaded page yet (or at all, for a hidden chat), so without this
  // the composer would keep naming the previously selected profile.
  const { connectionId: ownerConnection, profile: ownerProfile } = chatOwnerRoute(routeOwner, hintedOwner)

  const tailProfile = useMemo(
    () => (ownerProfile ? { connectionId: ownerConnection, profile: ownerProfile } : undefined),
    [ownerConnection, ownerProfile]
  )

  // A main-pane chat can keep the active profile while belonging to another
  // agent. Publish that chat's owner as a matched pair for naming and voice
  // playback; a tile's scope already names its owner and is kept as is.
  const parentScope = useComposerScope()
  const resumedOwner = useResumedChatOwner(runtimeId, storedId)

  const chatScope = useChatAgentScope(
    storedId,
    parentScope,
    { connectionId: ownerConnection, profile: ownerProfile },
    routeOwner ? undefined : resumedOwner
  )

  const composerScope = useMemo(
    () => (sessionKey ? { ...chatScope, sessionKey } : chatScope),
    [chatScope, sessionKey]
  )

  const history = useHistoryWindow({
    scopeKey: JSON.stringify([runtimeId, storedId, tailProfile, connectionId, activeProfile, suppressMessages]),
    storedId,
    scope: tailProfile ?? { connectionId: connectionId || undefined, profile: activeProfile },
    isCurrent: () => !suppressMessages && view.$storedId.get() === storedId && view.$runtimeId.get() === runtimeId
  })

  // History is a static display page. The live store continues streaming but
  // no delta subscribes/reconverts this historical runtime until return.
  const storeMessages = useMessagesWhileVisible(view.$messages, !history.page)
  const messages = suppressMessages ? NO_MESSAGES : storeMessages
  // The live tail's newest stored row names the chat's current segment; a history page never does.
  const branchTip = useMemo(() => transcriptTipSession(messages), [messages])

  const [windowPages, setWindowPages] = useState(1)
  const [windowSessionKey, setWindowSessionKey] = useState(runtimeId)
  // Per-session sticky-cut continuity (advanceSessionTranscriptWindow). A ref,
  // not state: it is derived from `messages` and must never trigger a render.
  // Keyed by runtime id so a warm switch back to a session whose transcript
  // is unchanged reuses the previous windowed slice BY REFERENCE — no window
  // re-index, no runtime-repository rebuild, no per-row re-parse/re-highlight
  // (#95595). Bounded internally (oldest session evicted).
  const windowStateRef = useRef(new Map<string, SessionWindowMemo>())
  // The memo below intentionally skips `runtimeId` in its deps (a switch
  // always changes the messages array too, which re-runs it), so the current
  // value must come from a ref rather than the stale render closure.
  const runtimeIdRef = useRef(runtimeId)
  runtimeIdRef.current = runtimeId

  // Reset the window on session swap during RENDER, so a large expand from the
  // previous chat can't leak into the next one's first paint (#55191). The
  // per-session map above keeps each session's own cut; only the page count
  // resets on a switch.
  if (windowSessionKey !== runtimeId) {
    setWindowSessionKey(runtimeId)
    setWindowPages(1)
  }

  const { messages: windowedMessages, windowed } = useMemo(() => {
    const next = advanceSessionTranscriptWindow(
      windowStateRef.current,
      // Draft state has no runtime id yet; a single shared slot is fine there
      // (mirrors the old single-slot behaviour for the no-runtime case).
      runtimeIdRef.current ?? '',
      messages,
      windowPages
    )

    return next.window
  }, [messages, windowPages])

  const currentMessages = history.page?.messages ?? windowedMessages
  const paintedMessages = usePaintedMessages(currentMessages, messages, runtimeId)
  // Release the store's paged-through history (persisted rows older than the
  // window) instead of retaining it for the window's lifetime (#77311). A
  // static history page is not the live store, and neither is a suppressed
  // transcript, so both opt out.
  useTranscriptRetention({
    anchorId: windowed ? (windowedMessages[0]?.id ?? null) : null,
    enabled: !suppressMessages && !history.page,
    profile: tailProfile,
    runtimeId,
    storedSessionId: storedId
  })
  const runtimeMessageRepository = useRuntimeMessageRepository(paintedMessages, history.liveScopeKey)
  // Subscribed (not read imperatively) so the "Show earlier" affordance
  // appears/retires as tail hydrations and backfill pages record their state.
  const transcriptTailStates = useStore($transcriptTailBySessionId)
  const tailState = storedId && transcriptTailStates ? transcriptTailState(storedId, tailProfile) : undefined
  const restBackfillAvailable = Boolean(tailState?.possiblyTruncated)

  const historyPage = history.page
  const revealOlder = history.revealOlder

  const expandWindow = useCallback(
    async (beforePrepend?: () => void) => {
      // A historical page is not the live tail: its older neighbours come from
      // the prompt range the rail already draws, never from store backfill.
      if (historyPage) {
        return revealOlder(beforePrepend)
      }

      // The materialized window hides older store rows: reveal them, no I/O.
      if (windowStateRef.current.get(runtimeIdRef.current ?? '')?.state.window.windowed) {
        beforePrepend?.()
        setWindowPages(pages => pages + 1)

        return true
      }

      // Older rows exist only on the server. The REST tail arms Show earlier
      // as soon as the first page lands, before session.resume binds the
      // runtime that receives older pages. Growing the window then publishes
      // nothing, and the list would wait for that commit forever, ignoring
      // every later click. Report no growth; the next click retries.
      if (!runtimeId || !storedId || !transcriptBackfillAvailable(storedId, tailProfile)) {
        return false
      }

      // Network latency is not scroll intent. Capture at arrival, immediately
      // before the store prepend, and only grow a window that has a page to show.
      let grew = false
      await backfillOlderTranscriptPage({
        storedSessionId: storedId,
        profile: tailProfile,
        // Stale-response guard: a session switch remounts/re-keys this view;
        // checking the live atoms (not captured props) discards a page that
        // resolves after the user moved on — same pattern as isCurrentResume.
        isCurrent: () => view.$storedId.get() === storedId && view.$runtimeId.get() === runtimeId,
        heldMessages: () => view.$messages.get(),
        limit: olderPageRows(view.$messages.get()),
        applyOlderPage: olderPage => {
          const current = view.$messages.get()

          if (mergeOlderTranscriptPage(current, olderPage) === current) {
            return false
          }

          beforePrepend?.()
          setWindowPages(pages => pages + 1)
          sessionTileDelegate()?.updateSession(runtimeId, state => {
            const merged = mergeOlderTranscriptPage(state.messages, olderPage)
            grew = merged !== state.messages

            return grew ? { ...state, messages: merged } : state
          })
        }
      })

      // Exhaustion and overlapping-only pages have no structural publication.
      // Do not leave the list waiting for a commit that will never arrive.
      return grew
    },
    [runtimeId, storedId, tailProfile, view, historyPage, revealOlder]
  )

  // An open history page carries its own reach: its first prompt is the anchor,
  // and the around window reports whether rows precede it. Reading that as
  // "nothing earlier" (the live-tail flags) retired every way back — the rail
  // still names older marks, so the entry point must stay live here too.
  const olderAvailable = history.page ? history.page.olderAvailable : windowed || restBackfillAvailable
  const isHistorical = Boolean(history.page)
  const freeLimit = useFreePlanLimitOwner({
    messages, busy, isHistorical,
    sessionId: runtimeId,
    storedId,
    view,
    reload: onReload
  })
  const newerAvailable = history.page?.newerAvailable ?? false
  const { revealNewer, revealRow, returnToLatest } = history
  const historicalMessages = history.page?.messages
  const boundedHistorical = Boolean(history.page?.slices)
  const leadingPromptRowId = history.page?.leadingPromptRowId ?? null
  const historyFailed = history.historyFailed

  const access = transcriptAccess(isHistorical, readOnly, busy)
  const transcriptWindow = useMemo(
    () => ({
      olderAvailable,
      expandWindow,
      expandNewerWindow: revealNewer,
      revealRow,
      returnToLatest,
      // Live navigation reads the session store. Broadcasting the changing
      // live tail here invalidates the entire transcript's navigation context.
      currentMessages: historicalMessages ?? [],
      boundedHistorical,
      leadingPromptRowId,
      historyFailed,
      isHistorical,
      newerAvailable
    }),
    [
      expandWindow,
      olderAvailable,
      revealNewer,
      revealRow,
      returnToLatest,
      historicalMessages,
      boundedHistorical,
      leadingPromptRowId,
      historyFailed,
      isHistorical,
      newerAvailable
    ]
  )

  // assistant-ui closes the inline editor as it sends. An edit refused before anything changed reopens
  // it with the typed text, unless the reader left the chat or already opened that editor again.
  async function submitEdit(message: AppendMessage): Promise<void> {
    const promptAt = (matches: (row: ThreadMessage) => boolean) =>
      runtime.thread.getState().messages.find(row => row.role === 'user' && matches(row))

    // The reply may end during the wait: the prompt's stored copy then has another id, and the same send.
    const sent = promptAt(row => row.id === message.sourceId)?.metadata.custom.submissionId
    const refused = (await onEdit(message)) === false

    if (!refused || view.$runtimeId.get() !== runtimeId || view.$storedId.get() !== storedId) {
      return
    }

    const prompt =
      promptAt(row => row.id === message.sourceId) ??
      promptAt(row => sent !== undefined && row.metadata.custom.submissionId === sent)

    const editor = prompt && runtime.thread.getMessageById(prompt.id).composer

    if (editor && !editor.getState().isEditing) {
      editor.beginEdit()
      editor.setText(message.content.map(part => ('text' in part ? part.text : '')).join(''))
    }
  }

  const runtime = useIncrementalExternalStoreRuntime<ThreadMessage>({
    messageRepository: runtimeMessageRepository,
    isRunning: access.running,
    isDisabled: access.disabled,
    setMessages: whenWritable(!access.disabled, onThreadMessagesChange),
    onNew: async () => {
      // Submission is handled explicitly by ChatBar.
      // Keeping this no-op avoids duplicate prompt.submit calls.
    },
    // Editing stays AVAILABLE on a history page. `isDisabled` above blocks
    // submit/reload/branch and keeps the page static, but the rail jump is
    // the only way into that page and it has no in-thread exit — so dropping
    // `onEdit` left the inline composer unopenable after ANY far rail jump
    // (the throw "Runtime does not support editing", infectious downward,
    // healed only by the floating jump button's returnToLatest). `editMessage`
    // already resolves its target against the live session store
    // (use-prompt-actions), never the display page, so the edit is correct;
    // sending one rewinds the live transcript and drops the page.
    onEdit: whenWritable(!readOnly, submitEdit),
    onCancel: isHistorical ? undefined : async () => onCancel(),
    onReload: whenWritable(!access.disabled, onReload)
  })

  return (
    <ComposerScopeProvider value={composerScope}>
      <TranscriptWindowProvider value={transcriptWindow}>
        <FreePlanLimitProvider value={freeLimit}>
          <BranchTipProvider value={branchTip}>
            <AssistantRuntimeProvider runtime={runtime}>{children}</AssistantRuntimeProvider>
          </BranchTipProvider>
        </FreePlanLimitProvider>
      </TranscriptWindowProvider>
    </ComposerScopeProvider>
  )
}

/** Vibe hearts are a classic-only flourish: the portal redesign never mounts the field. */
function ClassicComposerHeartField() {
  return usePortalShell() ? null : <ComposerHeartField />
}

// Memoized: the tile caller (session-tile.tsx) and the contrib surface re-render
// on idle ticks unrelated to the chat; with stable callback props (hoisted to
// useCallback at the call sites) memo() lets the whole chat shell skip those.
export const ChatView = memo(function ChatView(props: ChatViewProps) {
  const composerSurfaceId = useId()

  return (
    <ComposerSurfaceProvider value={composerSurfaceId}>
      <ChatViewContent {...props} />
    </ComposerSurfaceProvider>
  )
})

function awaitingRuntime(pending: boolean | undefined, routed: boolean, mismatch: boolean, empty: boolean, runtime: null | string) {
  return pending ?? (routed && !mismatch && !empty && !runtime)
}

function holdComposer(loading: boolean, awaitingBinding: boolean, unusable: boolean) {
  return loading || (awaitingBinding && unusable)
}

function sessionHasHistory(sessions: ReturnType<typeof $sessions.get>, id: null | string) {
  return Boolean(id && sessions.some(row => sessionMatchesStoredId(row, id) && sessionShouldHaveTranscript(row)))
}

/** How the pane reads at rest and under the pointer. A window with no pane group is never "hovered". */
const surfaceAttention = (groupId: null | string, focused: boolean, hovered: boolean) => ({
  'data-chat-hovered': groupId && hovered ? '' : undefined,
  'data-chat-unfocused': focused || hovered ? undefined : ''
})

const ChatViewContent = memo(function ChatViewContent({
  className,
  gateway,
  modelOptionsOwnerConnectionId,
  modelOptionsProfile,
  modelMenuContent,
  reasoningMenuContent,
  requestModelOptionsForOwner,
  onToggleSelectedPin,
  onDeleteSelectedSession,
  onCancel, onChangeCwd,
  onAddContextRef, onAddUrl,
  onAttachImageBlob,
  onAttachDroppedItems,
  onAttachPastedText,
  onBranchInNewChat,
  onPasteClipboardImage,
  onPickFiles, onPickFilesOrPhotos, onPickFolders, onPickImages,
  onRemoveAttachment,
  onSteer, onSteerHidden, onStartVoiceChat,
  onSubmit,
  onThreadMessagesChange,
  onEdit,
  onReload,
  onRestoreToMessage,
  onRetryResume,
  onTranscribeAudio,
  onDismissError,
  resumeError,
  resumePending
}: ChatViewProps) {
  // The view this surface renders: the primary route-driven session (global
  // atoms) or a tile's session slice — same component either way.
  const view = useSessionView()
  const composerScope = useComposerScope()
  const composerSurfaceId = useComposerSurfaceId()
  const isPrimary = view.kind === 'primary'
  const location = useSurfaceLocation(isPrimary)
  const { classicPrimary, guideStarted, introHoldsThread } = useClassicIntro(isPrimary)
  const activeSessionId = useStore(view.$runtimeId)
  const transcriptStoredSessionId = useStoreSelector($sessionStates, states =>
    activeSessionId ? (states[activeSessionId]?.storedSessionId ?? null) : null
  )

  const selectedSessionId = useStore(view.$storedId)
  const setupChat = useSetupChatView()
  // Multi-pane dimming: only the focused surface paints at full strength, so
  // two sessions side by side read as "this one, and that one over there".
  // A selector, not a plain useStore — the focused id changes on click, and a
  // boolean bails every other surface out of the re-render. Sole surface ⇒
  // always focused (the atom falls back to the primary's selection), so a
  // single-pane workspace never dims.
  const surfaceFocused = useStoreSelector($focusedStoredSessionId, focused => focused === selectedSessionId)
  const groupId = usePaneGroup()
  const surfaceHovered = useStoreSelector($hoveredTreeGroup, hovered => hovered === groupId)
  // Dock anchor for a session drop onto this surface: the workspace pane for the
  // primary, this tile's pane id for a tile. Read by the session-drop bridge.
  const sessionAnchor = isPrimary ? 'workspace' : `session-tile:${selectedSessionId ?? ''}`
  const awaitingResponse = useStore(view.$awaitingResponse)
  const busy = useStore(view.$busy)
  const activeGatewayProfile = useStore($activeGatewayProfile)
  // Per-session (SessionView) reads — a tile IS its session, so these come
  // from the view slice, not the global atoms (which track the primary only).
  const currentCwd = useStore(view.$cwd)
  const currentModel = useStore(view.$model)
  const currentProvider = useStore(view.$provider)
  const freshDraftKey = useStore($freshDraftKey)
  const gatewayState = useStore($gatewayState)
  const gatewaySwapTarget = useStore($gatewaySwapTarget)
  const hydrationSyncProfile = useStore($hydrationSyncProfile)
  const profileSwitchFailure = useStore($profileSwitchFailure)
  const switchTarget = useSwitchSendTarget()
  const gatewayOpen = gatewayState === 'open'
  const introPersonality = useStore($introPersonality)
  const introSeed = useStore($introSeed)
  const introSplash = useStore($introSplash)
  // PERF: ChatView must not subscribe to the view's $messages — the atom is
  // replaced on every streaming delta flush (~30×/s) and a subscription here
  // re-renders the entire chat shell (header, chat bar, thread wrapper) per
  // token. The runtime that DOES need the messages lives in
  // ChatRuntimeBoundary below; this component only needs streaming-stable
  // derivations.
  const messagesEmpty = useStore(view.$messagesEmpty)
  const lastVisibleIsUser = useStore(view.$lastVisibleIsUser)
  const { freshDraftReady, reopening } = useLaunchDraft({ activeSessionId, isPrimary, messagesEmpty, selectedSessionId })
  const sessions = useStore($sessions)

  // Durable composer/queue scope (lineage root) so auto-compression tip rotation
  // does not wipe an in-progress draft or orphan /queue entries. For the
  // primary view, the route is authoritative over the store selection — the
  // latter can be momentarily null/stale mid-switch, which used to leak into
  // the composer's scope key (#59305). A tile has no route, so it always uses
  // its own selection directly.
  const queueSessionKey = useMemo(() => {
    const effectiveSelectedSessionId = isPrimary
      ? primaryRouteSelectedSessionId(location.pathname, selectedSessionId)
      : selectedSessionId

    return resolveComposerSessionKey(effectiveSelectedSessionId, sessions)
  }, [isPrimary, location.pathname, selectedSessionId, sessions])

  // When the tip row arrives after compression, migrate any tip-keyed stash onto
  // the durable lineage key before the composer remounts onto that key.
  useComposerScopeMigration(selectedSessionId, queueSessionKey, sessions, activeSessionId)

  // Transcript-side stops (the streaming message's hover Stop, the runtime's
  // cancel) are explicit halts, same as the composer's Stop button: park any
  // queued turns so the interrupt doesn't roll straight into the next one.
  // ChatBar wraps its own onCancel internally — its send-now-while-busy path
  // needs the raw interrupt — so it still receives the unwrapped prop.
  const haltRun = useCallback(() => {
    parkQueuedPrompts(queueSessionKey || activeSessionId)

    return onCancel()
  }, [activeSessionId, onCancel, queueSessionKey])

  // A tile IS its session — no route involved, never "mismatched".
  const routedSessionId = isPrimary ? routeSessionId(location.pathname) : selectedSessionId
  const isRoutedSessionView = Boolean(routedSessionId)

  // The URL points at a session the store hasn't loaded yet (sidebar / cmd-K /
  // direct nav). Derived in render so the swap reads instantly: the same frame
  // the id changes we drop the old transcript and show the loader, instead of
  // waiting for the resume effect (which paints a frame later) to clear them.
  const routeSessionMismatch = isPrimary
    ? isRouteSessionMismatch(routedSessionId, selectedSessionId, sessions, {
        activeRuntimeId: activeSessionId,
        contextSwitching: Boolean(gatewaySwapTarget),
        messagesEmpty,
        transcriptStoredSessionId
      })
    : false

  // The compact new-session pop-out skips the wordmark/tagline intro — it's a
  // scratch window, not the full-height empty state. The Appearance toggle
  // turns it off everywhere else.
  const showIntro = shouldShowIntro({
    activeSessionId,
    auxiliaryWindow: isAuxiliaryWindow(),
    enabled: introSplash,
    freshDraftReady,
    messagesEmpty,
    primary: isPrimary,
    routedSessionView: isRoutedSessionView,
    selectedSessionId
  })

  // A visitor's message held until sign up takes the new chat's landing (held-exchange.tsx).
  const introShown = useIntroUnlessHeld(showIntro, { primary: isPrimary, routed: isRoutedSessionView })
  const landing = useChatLanding(introShown, introHoldsThread, setupChat, introPersonality, introSeed)
  const composerLanding = useComposerLanding(landing.centered, isPrimary, composerScope.target, gatewayOpen)

  const chatOwner = useFreeTierChatSurface(isPrimary, selectedSessionId, composerScope.connectionId)
  const { ownerConnectionId, readOnly: readOnlyByFreeTier, routeOwner, writable } = chatOwner
  const awaitingBinding = awaitingRuntime(resumePending, isRoutedSessionView, routeSessionMismatch, messagesEmpty, activeSessionId)
  const connection = useChatConnectionStatus({
    connectionId: composerScope.connectionId, hasPaintedTranscript: !messagesEmpty, isPrimary, onRetryResume,
    ownerConnectionId, ownerRoute: routeOwner, profile: composerScope.profile,
    resumeError, resumeId: routedSessionId, resumePending: awaitingBinding
  })

  const routedHasHistory = sessionHasHistory(sessions, routedSessionId)

  // Session is still loading if the route references a session we haven't
  // resumed yet. Brand-new routed drafts are empty on purpose once a runtime
  // is bound. A session the list already knows has history must keep the
  // loader up until a display-authoritative transcript arrives — including
  // the unproven warm-cache hold, where the runtime is bound but messages
  // are still suppressed.
  const loadingSession = routedSessionIsLoading({
    activeSessionId,
    knownHistory: routedHasHistory,
    messagesEmpty,
    resumeExhausted: connection.blocksFullPane,
    routeSessionMismatch,
    routedSessionView: isRoutedSessionView
  })

  const composerEmpty = composerShowsEmpty(messagesEmpty, routedHasHistory, loadingSession)
  const threadLoading = threadLoadingState(loadingSession, busy, awaitingResponse, lastVisibleIsUser, reopening)

  const showChatBar = useShowChatBar({ resumeExhausted: connection.blocksFullPane })
  const awaitingInput = useStore(composerScope.$awaitingInput)

  const threadKey = selectedSessionId || activeSessionId || (isRoutedSessionView ? location.pathname : 'new')

  const chatBarState = useChatBarState({
    activeGatewayProfile,
    activeSessionId,
    currentModel,
    currentProvider,
    gateway,
    gatewayOpen,
    modelMenuContent,
    modelOptionsOwnerConnectionId,
    modelOptionsProfile,
    reasoningMenuContent,
    requestModelOptionsForOwner
  })

  const { dragKind, dropHandlers } = useConversationFileDrop({
    cwd: currentCwd,
    enabled: composerAcceptsDrops(showChatBar, readOnlyByFreeTier),
    target: composerScope.target
  })

  // Edges and tab strips own the drag visual, so a surface subscribes only inside its hook.
  const overlayKind = useDropOverlayKind(dragKind)

  return (
    <div
      className={cn(
        'relative isolate flex h-full min-w-0 flex-col overflow-hidden bg-(--ui-chat-surface-background)',
        className
      )}
      {...useChatPageAttributes(landing.centered, composerEmpty, { primary: isPrimary, routed: isRoutedSessionView })}
      data-chat-surface=""
      {...surfaceAttention(groupId, surfaceFocused, surfaceHovered)}
      {...composerSurfaceAttributes(composerScope.target, composerSurfaceId, queueSessionKey)}
      data-guide-arrived={isPrimary && guideStarted ? '' : undefined}
      data-session-anchor={sessionAnchor}
      data-setup-chat={setupChat ? '' : undefined}
    >
      <Backdrop />
      <ChatIdentityChip />
      {/* Tiles get their chrome from the layout zone (chip strip); the modal
          prompt overlays stay active-session-scoped in the primary surface. */}
      {isPrimary && (
        <ChatHeader
          activeSessionId={activeSessionId}
          isRoutedSessionView={isRoutedSessionView}
          onDeleteSelectedSession={onDeleteSelectedSession}
          onToggleSelectedPin={onToggleSelectedPin}
          selectedSessionId={selectedSessionId}
        />
      )}

      {/* Profile switch status (rail picks, bot wakes, paint-first sync). In
          flow above the thread — never over it — and primary-only: a switch
          re-homes the primary surface; a tile keeps showing its own session. */}
      {isPrimary && (
        <ChatSwitchIndicator failure={profileSwitchFailure} syncing={hydrationSyncProfile} target={switchTarget} />
      )}

      {/* Mounted for the primary AND every tile, each scoped to its own session
          so a tiled/background session's blocking prompt surfaces instead of
          stalling to timeout. Sessionless prompts render in the window shell. */}
      <PromptOverlays sessionId={activeSessionId} />

      <ChatRuntimeBoundary
        busy={busy}
        onCancel={haltRun}
        onEdit={onEdit}
        onReload={onReload}
        onThreadMessagesChange={onThreadMessagesChange}
        readOnly={readOnlyByFreeTier || Boolean(connection.notice)}
        routeOwner={routeOwner}
        sessionKey={composerSessionKey(queueSessionKey, activeSessionId)}
        suppressMessages={routeSessionMismatch}
      >
        <div
          className="relative min-h-0 max-w-full flex-1 overflow-hidden bg-(--ui-chat-surface-background) contain-[style]"
          data-intro-holding={introHoldsThread ? '' : undefined}
          data-slot="composer-bounds"
          {...dropHandlers}
        >
          <Thread
            clampToComposer={showChatBar}
            cwd={currentCwd}
            gateway={gateway}
            intro={landing.intro}
            loading={threadLoading}
            {...writableActions(writable, { onBranchInNewChat, onRestoreToMessage, onRetryFailedTurn: onReload })}
            onCancel={haltRun}
            onDismissError={onDismissError}
            scrollProfile={modelOptionsProfile || activeGatewayProfile}
            sessionId={activeSessionId}
            sessionKey={threadKey}
          />
          {classicPrimary && <IntroCopy />}
          <ChatDiscovery primary={isPrimary} routedSessionId={routedSessionId} />
          {connection.blocksFullPane && routedSessionId && (
            <ResumeExhaustedOverlay historySignIn={connection.historySignIn} onRetryResume={onRetryResume} sessionId={routedSessionId} />
          )}
          {showChatBar && <ScrollToBottomButton sessionId={activeSessionId} />}
          <ClassicComposerHeartField />
          {/* A session drag hovering an EDGE hands the visual to the zone
              target; the link overlay shows only for the center region. */}
          <ChatDropOverlay kind={overlayKind} />
        </div>
        {/* The slot is the surface's own child, so a trial-ended notice is never clipped off-screen with the popped-out dock. */}
        {showChatBar && (
          <ComposerSlot awaitingInput={awaitingInput} busy={busy} empty={composerEmpty} fallback={<ChatBarFallback />} focused={surfaceFocused} onCancel={haltRun} ownerConnectionId={ownerConnectionId}>
            <FloatingComposerSurface
              overlay={{ busy, focused: surfaceFocused, landing: landing.centered, sessionId: activeSessionId }}
              suppressOverlay={routeSessionMismatch}
            >
              <ChatBar
                busy={busy}
                connection={connection}
                cwd={currentCwd}
                disabled={composerLanding.disabled}
                focusKey={activeSessionId}
                freshDraftKey={freshDraftKey}
                gateway={gateway}
                landing={composerLanding.around}
                onAddContextRef={onAddContextRef}
                onAddUrl={onAddUrl}
                onAttachDroppedItems={onAttachDroppedItems}
                onAttachImageBlob={onAttachImageBlob}
                onAttachPastedText={onAttachPastedText}
                onCancel={onCancel}
                onChangeCwd={onChangeCwd}
                onPasteClipboardImage={onPasteClipboardImage}
                onPickFiles={onPickFiles}
                onPickFilesOrPhotos={onPickFilesOrPhotos}
                onPickFolders={onPickFolders}
                onPickImages={onPickImages}
                onRemoveAttachment={onRemoveAttachment}
                onStartVoiceChat={onStartVoiceChat}
                onSteer={onSteer}
                onSteerHidden={onSteerHidden}
                onSubmit={onSubmit}
                onTranscribeAudio={onTranscribeAudio}
                profile={modelOptionsProfile || activeGatewayProfile}
                queueSessionKey={queueSessionKey}
                sessionId={activeSessionId}
                sessionLoading={holdComposer(loadingSession, awaitingBinding, connection.connectionUnusable)}
                state={chatBarState}
              />
            </FloatingComposerSurface>
          </ComposerSlot>
        )}
      </ChatRuntimeBoundary>
    </div>
  )
})
