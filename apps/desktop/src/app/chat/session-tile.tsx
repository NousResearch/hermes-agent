/**
 * SESSION TILES — a stored session rendered as a layout-tree pane BESIDE the
 * main thread (multi-session tiling). A tile IS the real chat surface: the
 * same ChatView/ChatBar/Thread tree the primary session renders, mounted
 * under a tile `SessionView` (its session's slice of `$sessionStates`) and a
 * tile `ComposerScope` (own attachment chips, own focus-bus key). Actions
 * (submit/slash/steer/edit/reload/restore/stop) come from
 * `useSessionTileActions`, all writing through the wiring cache.
 *
 * Lifecycle: `openSessionTile(storedId)` -> `watchSessionTiles` registers a
 * pane contribution docked right of the main zone -> tree adoption lands it
 * -> the pane mounts and asks the delegate for a live runtime id. Closing
 * the pane (tab Close) removes the tile + its zone; tiles persist across
 * restarts and re-resume on boot.
 */

import { useStore } from '@nanostores/react'
import { useQueryClient } from '@tanstack/react-query'
import { atom, computed, type ReadableAtom } from 'nanostores'
import { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from 'react'

import { useGatewayRequest } from '@/app/gateway/hooks/use-gateway-request'
import { isPortalZoneStripless } from '@/app/redesign/portal-zone-stripless'
import { $workspaceIsPage } from '@/app/routes'
import { useModelControls } from '@/app/session/hooks/use-model-controls'
import { MAX_RESUME_STALL_ATTEMPTS, resumeStallDelayMs } from '@/app/session/hooks/use-resume-reattach'
import { probeStoredSession, resolveStoredSession } from '@/app/session/hooks/use-session-actions/utils'
import { ModelMenuPanel } from '@/app/shell/model-menu-panel'
import { ReasoningMenuPanel } from '@/app/shell/reasoning-menu-panel'
import { formatRefValue } from '@/components/assistant-ui/directive-text'
import { BotChatTabLead, botChatTabMenuItems, useCanonicalBotChatSession } from '@/components/chat-agent-tab'
import { $layoutEditRevealsHidden } from '@/components/pane-shell/edit-mode'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { findGroupOfPane } from '@/components/pane-shell/tree/model'
import { tabStripPinnedForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome, type TabActionsMenu, type TabActionsMenuProps } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  closeTreePane,
  moveTreePane,
  setTreeGroupTabStrip,
  stripZoneNow
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import {
  $workspaceMode,
  $workspaceOwnerChats,
  $workspaceOwnerKey,
  $workspaceOwnerLabels,
  workspaceOwnerTitle,
  workspaceSessionRenameable
} from '@/components/pane-shell/workspace-scope'
import { type MenuKit } from '@/components/ui/actions-menu'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { $registryVersion } from '@/contrib/registry'
import { runtimeTranslations, useI18n } from '@/i18n'
import { subscribeRuntimeI18nLocale } from '@/i18n/runtime'
import type { ChatMessage } from '@/lib/chat-messages'
import { NEW_SESSION_TITLE, sessionTitle } from '@/lib/chat-runtime'
import { useStoresSelector } from '@/lib/use-session-slice'
import { createComposerAttachmentScope, draftTitleFor, takeSessionDraft } from '@/store/composer'
import { $primaryGatewayRoute } from '@/store/gateway-primary-route'
import { $gatewaySwitching } from '@/store/gateway-switch'
import { $pinnedSessionIds, pinSession } from '@/store/layout'
import { useMachineState } from '@/store/machine-status'
import { $mainBoundOwner, openTabChat, ownTabRow } from '@/store/open-tab-chat'
import { $activeGatewayProfile, $gatewaySwapTarget, $profiles } from '@/store/profile'
import { $projectTree } from '@/store/projects'
import { sessionAwaitingInput } from '@/store/prompts'
import { $releasedTranscripts, clearTranscriptReleased } from '@/store/released-transcripts'
import {
  $activeSessionId,
  $connection,
  $cronSessions,
  $gatewayState,
  $messagingSessions,
  $selectedStoredSessionId,
  $sessionOwnerHintsVersion,
  $sessionResumeRequest,
  $sessions,
  $unlistedSessionOwnerRows,
  ownerLookupSessionRows,
  sessionMatchesStoredId,
  sessionPinId
} from '@/store/session'
import { sessionNeedsInput } from '@/store/session-card-wait'
import { unpinSessionDurable } from '@/store/session-pin-sync'
import { isSessionRemovalPending } from '@/store/session-removal'
import { requestForSessionProfile, type SessionOwnerRoute } from '@/store/session-request-router'
import { sessionRowForOwner, sessionRowMatchesOwner } from '@/store/session-row-owner'
import {
  $botChatScopes,
  $sessionStates,
  $sessionTileDelegateRevision,
  $sessionTiles,
  closeSessionTile,
  discardObsoleteTile,
  dropSessionState,
  patchSessionTile,
  type SessionTile,
  sessionTileDelegate,
  tileOpenedElsewhere,
  unbindTileRuntime
} from '@/store/session-states'
import { $sessionListSpansProfiles } from '@/store/shell-policy'
import { $portalShell, usePortalShell } from '@/store/shell-variant'
import { $provisionalTileMessages, clearProvisionalTileMessages } from '@/store/tile-provisional-transcript'
import type { SessionInfo } from '@/types/hermes'

import type { SessionDragPayload } from './composer/inline-refs'
import { type ComposerScope, ComposerScopeProvider } from './composer/scope'
import { transcribeVoiceClip } from './composer/transcribe-voice-clip'
import { useComposerActions } from './hooks/use-composer-actions'
import { paneMirror } from './pane-mirror'
import { SessionDraftTitle } from './session-draft-title'
import { startSessionDrag } from './session-drag'
import { SessionStatusDot } from './session-status-dot'
import { useSessionTileActions } from './session-tile-actions'
import { tileOwnerRoute } from './session-tile-owner'
import { chatCwd, reasoningEffortPending, type SessionView, SessionViewProvider } from './session-view'
import { PortalChatTabMark, PortalChatTabStatus } from './sidebar/portal/portal-live-mark'
import { SessionActionsMenu, SessionContextMenu } from './sidebar/session-actions-menu'
import { runOnTabChat } from './tab-chat-actions'
import { lastVisibleMessageIsUser } from './thread-loading'

import { ChatView } from '.'

const NO_MESSAGES: ChatMessage[] = []

export const WRONG_BACKEND_TILE_ERROR =
  'Wrong backend — this session lives on another connection. Reconnect to that backend to open it.'

export function sessionTileResumeFailure(
  message: string,
  durableSessionFound: boolean | undefined,
  tileStillUnbound: boolean,
  backendIdentityChanged = false
): string | undefined {
  if (!tileStillUnbound) {
    return undefined
  }

  if (!/session not found|\b404\b/i.test(message)) {
    return message
  }

  if (backendIdentityChanged) {
    return WRONG_BACKEND_TILE_ERROR
  }

  if (durableSessionFound) {
    return 'Session is still available — retry resuming it.'
  }

  return 'Session unavailable — you can retry resuming it.'
}

/** True when a persisted tile's owner is a different backend than the one that
 *  just became active. An unqualified local boot (no connectionId, mode local)
 *  counts as the local identity — that is the post-update empty backend. */
export function tileBackendIdentityChanged(
  ownerConnectionId: string | null | undefined,
  activeConnection: { connectionId?: string | null; mode?: string | null } | null | undefined
): boolean {
  const owner = String(ownerConnectionId || '').trim()

  if (!owner || !activeConnection) {
    return false
  }

  const active =
    String(activeConnection.connectionId || '').trim() || (activeConnection.mode === 'local' ? 'local' : '')

  return Boolean(active) && owner !== active
}

export function unbindTilesForBackendIdentityChange<
  T extends { error?: string; ownerRoute?: { connectionId?: string }; runtimeId?: string }
>(
  tiles: readonly T[],
  activeConnection: { connectionId?: string | null; mode?: string | null } | null | undefined
): T[] {
  let changed = false

  const next = tiles.map(tile => {
    if (!tileBackendIdentityChanged(tile.ownerRoute?.connectionId, activeConnection)) {
      return tile
    }

    if (!tile.runtimeId && tile.error === WRONG_BACKEND_TILE_ERROR) {
      return tile
    }

    changed = true
    const unbound = { ...tile, error: WRONG_BACKEND_TILE_ERROR }
    delete unbound.runtimeId

    return unbound
  })

  return changed ? next : (tiles as T[])
}

/** Should this tile dispatch a `session.resume`?
 *
 *  - The gateway must be OPEN: persisted tiles mount at boot while it is still
 *    connecting, and an ungated resume rejected there latched every restored
 *    tile into the error card.
 *  - A bound runtime, a latched error, or an in-flight attempt means there is
 *    nothing to do.
 *  - A removal-pending session is skipped for the same reason the primary's
 *    `resumeSession` skips it: a 4001 racing a delete unbinds this tile's
 *    runtime and re-arms the effect against an id that is already gone. The
 *    resume would 404 and latch an error card for a chat the user deleted;
 *    `closeSessionTile` lands moments later. */
export function shouldResumeSessionTile(opts: {
  gatewayOpen: boolean
  removalPending: boolean
  resuming: boolean
  runtimeId: null | string | undefined
  tileError: string | undefined
  /** The bound chat's history was dropped to save memory and the tab is on screen. */
  transcriptReleased?: boolean
}): boolean {
  return (
    !opts.removalPending &&
    opts.gatewayOpen &&
    (!opts.runtimeId || Boolean(opts.transcriptReleased)) &&
    !opts.tileError &&
    !opts.resuming
  )
}

export type SessionTileContent = { kind: 'chat'; runtimeId: null | string } | { error: string; kind: 'error' }

/** What a mounted tile paints.
 *
 *  A tile that has EVER bound a runtime keeps its chat (transcript + composer)
 *  mounted while the binding is cleared for a reconnect or the owning machine
 *  drops offline: `paintedRuntimeId` holds the last binding, so the pane never
 *  falls back to the cold loader and the typed draft in the composer survives.
 *  A first open mounts the same chat unbound (its thread shows the loading
 *  placeholder); only a first open that FAILED uses the full-pane error wall. */
// Retry requests for tiles whose resume stopped answering, keyed by stored id.
// A bump makes the pane start a FRESH resume (never joining the hung request)
// and drop whatever the superseded attempt answers later.
// `manual` counts the user's clicks, so the stall timer restarts its schedule
// from a click instead of firing an old timer on top of it.
const $tileResumeRetries = atom<Record<string, { manual: number; requests: number }>>({})

export function requestTileResumeRetry(storedSessionId: string, options?: { manual?: boolean }): void {
  const current = $tileResumeRetries.get()
  const entry = current[storedSessionId] ?? { manual: 0, requests: 0 }

  $tileResumeRetries.set({
    ...current,
    [storedSessionId]: { manual: entry.manual + (options?.manual ? 1 : 0), requests: entry.requests + 1 }
  })
}

/** The full-pane error card's Retry: clear the error and start a fresh
 *  resume even when an earlier request is still hanging. */
function retryTileFromCard(storedSessionId: string): void {
  patchSessionTile(storedSessionId, { error: undefined })
  const bound = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId

  if (bound) {
    unbindTileRuntime(bound)
  }

  requestTileResumeRetry(storedSessionId, { manual: true })
}

/** A closed tile pane drops its retry entry: ids are never reused for a new
 *  conversation, but the map must not grow for the life of the window. */
function forgetTileResumeRetries(storedSessionId: string): void {
  const current = $tileResumeRetries.get()

  if (storedSessionId in current) {
    const { [storedSessionId]: _dropped, ...rest } = current
    $tileResumeRetries.set(rest)
  }
}

export function sessionTileContent(
  boundRuntimeId: null | string | undefined,
  paintedRuntimeId: null | string | undefined,
  error: string | undefined,
  hasMessages: boolean
): SessionTileContent {
  const runtimeId = boundRuntimeId || paintedRuntimeId

  // A wrong-backend latch, a first-open failure and an empty tile with no
  // painted rows all own the full-pane card (there is no transcript to keep
  // readable). Only a chat with rows keeps its chat mounted behind the strip.
  if (error && (!runtimeId || !hasMessages || error === WRONG_BACKEND_TILE_ERROR)) {
    return { error, kind: 'error' }
  }

  // No runtime yet is still this chat: its own surface holds the loading state, so the backdrop, header and
  // composer are there from the first frame instead of arriving with the binding.
  return { kind: 'chat', runtimeId: runtimeId || null }
}

/** The tile's SessionView: the same atom shape the primary chat renders
 *  from, computed from this session's slice of `$sessionStates`. *$heldRuntimeId*
 *  is the last binding this pane painted, used while a fresh resume is in flight. */
export function buildTileView(storedSessionId: string, $heldRuntimeId: ReadableAtom<null | string>): SessionView {
  const $boundRuntimeId = computed(
    $sessionTiles,
    tiles => tiles.find(t => t.storedSessionId === storedSessionId)?.runtimeId ?? null
  )
  const $runtimeId = computed(
    [$boundRuntimeId, $heldRuntimeId],
    (boundRuntimeId, heldRuntimeId) => boundRuntimeId ?? heldRuntimeId
  )

  const $state = computed([$runtimeId, $sessionStates], (runtimeId, states) => {
    const state = runtimeId ? states[runtimeId] : undefined

    // A respawned backend can recycle a runtime id; never paint another chat's
    // transcript under this tile's stored id.
    return !state || state.storedSessionId === storedSessionId ? state : undefined
  })

  const $messages = computed(
    [$state, $provisionalTileMessages],
    (state, provisional) => state?.messages ?? provisional[storedSessionId] ?? NO_MESSAGES
  )

  // Constant for the tile's lifetime — a plain atom, not a computed.
  const $storedId = atom(storedSessionId)

  return {
    kind: 'tile',
    $awaitingResponse: computed($state, state => Boolean(state?.awaitingResponse)),
    $busy: computed($state, state => Boolean(state?.busy)),
    $cwd: chatCwd($state, $storedId),
    $fast: computed($state, state => Boolean(state?.fast)),
    $serviceTier: computed($state, state => state?.serviceTier ?? ''),
    $lastVisibleIsUser: computed($messages, lastVisibleMessageIsUser),
    $messages,
    $messagesEmpty: computed($messages, messages => messages.length === 0),
    $model: computed($state, state => state?.model ?? ''),
    $provider: computed($state, state => state?.provider ?? ''),
    $reasoningEffort: computed($state, state => state?.reasoningEffort ?? ''),
    // No slice yet means the tile's resume is still in flight.
    $reasoningEffortPending: computed($state, state => (state ? reasoningEffortPending(state) : true)),
    $reasoningEffortWire: computed($state, state => state?.reasoningEffortWire ?? ''),
    $runtimeId,
    $storedId,
    $transcriptStoredId: atom(storedSessionId),
    $turnStartedAt: computed($state, state => state?.turnStartedAt ?? null)
  }
}

// Module-level constants so these ChatView props are referentially stable —
// transcription needs no per-tile state.
const noop = () => undefined

/** Toggle pin for a tile's session, keyed on the durable lineage-root id —
 *  the same identity rule as the tab menu (`useTileMenuRow`) and the primary
 *  chat (`toggleSelectedPin` in wiring.tsx). Exported so the tile title/header
 *  menu and the tab context menu share one implementation and cannot drift. */
export function toggleTilePin(storedSessionId: string): void {
  const stored = tileStoredRow(storedSessionId)
  const pinId = stored ? sessionPinId(stored) : storedSessionId

  if (stored?.pinned === true || $pinnedSessionIds.get().includes(pinId)) {
    unpinSessionDurable(pinId, stored)
  } else {
    pinSession(pinId)
  }
}

function TileChat({
  resumeError,
  runtimeId,
  storedSessionId,
  view
}: {
  resumeError?: string
  /** Null until this tile's first resume binds; the composer holds sends for that long. */
  runtimeId: null | string
  storedSessionId: string
  view: SessionView
}) {
  const { gateway, requestGateway } = useGatewayRequest()
  const queryClient = useQueryClient()

  // Owner ladder, same as useSessionTileActions (session-tile-actions.ts:99-103).
  // Recomputed when the tile store or any owner-bearing session list changes,
  // NOT on every render: this component re-renders per streamed token, and the
  // lookup spreads three arrays before scanning them.
  const tiles = useStore($sessionTiles)
  const sessionRows = useStore($sessions)
  const cronRows = useStore($cronSessions)
  const messagingRows = useStore($messagingSessions)

  const ownerRoute = useMemo(() => {
    const rows = cronRows.length || messagingRows.length ? [...sessionRows, ...cronRows, ...messagingRows] : sessionRows

    return tileOwnerRoute(tiles, rows, storedSessionId)
  }, [cronRows, messagingRows, sessionRows, storedSessionId, tiles])

  const requestTileGateway = useCallback(
    <T,>(method: string, params?: Record<string, unknown>, timeoutMs?: number, signal?: AbortSignal): Promise<T> =>
      requestForSessionProfile<T>(ownerRoute, requestGateway, method, params, timeoutMs, signal),
    [ownerRoute, requestGateway]
  )

  const { selectModel } = useModelControls({
    cacheOwnerConnectionId: ownerRoute?.connectionId || undefined,
    setupProfile: ownerRoute?.profile,
    cacheProfile: ownerRoute?.targetProfile || ownerRoute?.profile || undefined,
    queryClient,
    requestGateway: requestTileGateway
  })

  const activeGatewayProfile = useStore($activeGatewayProfile)
  const cwd = useStore(view.$cwd)
  const painted = !useStore(view.$messagesEmpty)
  const gatewayOpen = useStore($gatewayState) === 'open'

  // One attachment set + focus key per tile, stable for the tile's lifetime.
  const attachments = useRef(createComposerAttachmentScope()).current

  const scope = useMemo<ComposerScope>(
    () => ({
      $awaitingInput: sessionAwaitingInput(runtimeId),
      $messages: view.$messages,
      attachments,
      connectionId: ownerRoute?.connectionId || undefined,
      profile: ownerRoute?.targetProfile || ownerRoute?.profile || undefined,
      target: `tile:${storedSessionId}`
    }),
    [
      attachments,
      ownerRoute?.connectionId,
      ownerRoute?.profile,
      ownerRoute?.targetProfile,
      runtimeId,
      storedSessionId,
      view.$messages
    ]
  )

  // Tile actions must keep the persisted owner route. The ambient gateway hook
  // follows foreground focus and can point at another backend during restore or
  // reconnect, which turns a recoverable stale runtime into "session not found".
  const actions = useSessionTileActions({
    requestGateway: requestTileGateway,
    runtimeId: runtimeId ?? '',
    scope,
    storedSessionId
  })

  // One object for the tile's lifetime: every attach, paste and pick callback is keyed on it, so
  // a fresh one per render rebuilt them all and redrew the hidden tab's whole chat with them.
  const actionsScope = useMemo(
    () => ({
      add: attachments.add,
      remove: attachments.remove,
      target: scope.target,
      update: attachments.update,
      updateIfCurrent: attachments.updateIfCurrent
    }),
    [attachments, scope.target]
  )

  // The same attach/pick/paste/drop pipeline the primary composer uses,
  // pointed at this tile's chips + session.
  const composer = useComposerActions({
    activeSessionId: runtimeId,
    currentCwd: cwd,
    requestGateway: requestTileGateway,
    scope: actionsScope,
    storedSessionId
  })

  // ChatView is memo()d — every callback prop must be referentially stable or
  // the memo never holds and each tile-level render (idle ticks, unrelated
  // store updates) re-renders the whole chat shell. The individual composer
  // functions are useCallback'd inside useComposerActions, so hoisting these
  // wrappers onto them keeps identity stable across renders.
  const { addContextRefAttachment, pasteClipboardImage, pickContextPaths, pickImages, removeAttachment } = composer

  const onAddUrl = useCallback(
    (url: string) => addContextRefAttachment(`@url:${formatRefValue(url)}`, url),
    [addContextRefAttachment]
  )

  const onPasteClipboardImage = useCallback(
    (opts?: { silent?: boolean }) => pasteClipboardImage(opts),
    [pasteClipboardImage]
  )

  const onPickFiles = useCallback(() => void pickContextPaths('file'), [pickContextPaths])
  const onPickFilesOrPhotos = useCallback(
    () => void pickContextPaths('file', { attachImages: true }),
    [pickContextPaths]
  )
  const onPickFolders = useCallback(() => void pickContextPaths('folder'), [pickContextPaths])
  const onPickImages = useCallback(() => void pickImages(), [pickImages])
  const onRemoveAttachment = useCallback((id: string) => void removeAttachment(id), [removeAttachment])
  const onRetryResume = useCallback(() => {
    patchSessionTile(storedSessionId, { error: undefined })
    const bound = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId

    // A dropped chat keeps its binding so the retry merges the full history again.
    if (bound && !$releasedTranscripts.get().has(bound)) {
      unbindTileRuntime(bound)
    }

    // A stalled tile has no binding and no error to clear: replace its pending
    // resume on the same open connection.
    requestTileResumeRetry(storedSessionId, { manual: true })
  }, [storedSessionId])

  // Pin toggle for the tile's title/header menu — shares the implementation
  // with the tab context menu so both agree on pinned state and pin identity.
  const onToggleTilePin = useCallback(() => toggleTilePin(storedSessionId), [storedSessionId])

  // Per-tile model menu — rendered under this tile's SessionView so the pill
  // + switch target THIS runtime, not the primary (which may be mid-turn).
  const modelMenuContent = useMemo(
    () =>
      gatewayOpen ? (
        <ModelMenuPanel
          onSelectModel={selectModel}
          ownerConnectionId={ownerRoute?.connectionId || undefined}
          profile={ownerRoute?.targetProfile || ownerRoute?.profile || activeGatewayProfile}
          requestGateway={requestTileGateway}
          setupProfile={ownerRoute?.profile}
        />
      ) : null,
    [
      activeGatewayProfile,
      gatewayOpen,
      ownerRoute?.connectionId,
      ownerRoute?.profile,
      ownerRoute?.targetProfile,
      requestTileGateway,
      selectModel
    ]
  )

  const reasoningMenuContent = useMemo(
    () =>
      gatewayOpen ? (
        <ReasoningMenuPanel
          onSelectModel={selectModel}
          ownerConnectionId={ownerRoute?.connectionId || undefined}
          profile={ownerRoute?.targetProfile || ownerRoute?.profile || activeGatewayProfile}
          requestGateway={requestTileGateway}
        />
      ) : null,
    [
      activeGatewayProfile,
      gatewayOpen,
      ownerRoute?.connectionId,
      ownerRoute?.profile,
      ownerRoute?.targetProfile,
      requestTileGateway,
      selectModel
    ]
  )

  return (
    <SessionViewProvider value={view}>
      <ComposerScopeProvider value={scope}>
        <ChatView
          gateway={gateway}
          modelMenuContent={modelMenuContent}
          modelOptionsOwnerConnectionId={ownerRoute?.connectionId || undefined}
          modelOptionsProfile={ownerRoute?.targetProfile || ownerRoute?.profile || activeGatewayProfile}
          onAddContextRef={addContextRefAttachment}
          onAddUrl={onAddUrl}
          onAttachDroppedItems={composer.attachDroppedItems}
          onAttachImageBlob={composer.attachImageBlob}
          onAttachPastedText={composer.attachPastedText}
          onBranchInNewChat={actions.branchInNewChat}
          onCancel={actions.cancelRun}
          onDeleteSelectedSession={noop}
          onDismissError={actions.dismissError}
          onEdit={actions.editMessage}
          onPasteClipboardImage={onPasteClipboardImage}
          onPickFiles={onPickFiles}
          onPickFilesOrPhotos={onPickFilesOrPhotos}
          onPickFolders={onPickFolders}
          onPickImages={onPickImages}
          onReload={actions.reloadFromMessage}
          onRemoveAttachment={onRemoveAttachment}
          onRestoreToMessage={actions.restoreToMessage}
          onRetryResume={onRetryResume}
          onSteer={actions.steerPrompt}
          onSteerHidden={actions.injectHiddenPrompt}
          onSubmit={actions.submitText}
          onThreadMessagesChange={actions.handleThreadMessagesChange}
          onToggleSelectedPin={onToggleTilePin}
          onTranscribeAudio={transcribeVoiceClip}
          reasoningMenuContent={reasoningMenuContent}
          requestModelOptionsForOwner={requestTileGateway}
          resumeError={resumeError}
          // A first open is loading, not reconnecting: only a painted chat waits on a re-attach.
          resumePending={painted && !tiles.some(tile => tile.storedSessionId === storedSessionId && tile.runtimeId)}
        />
      </ComposerScopeProvider>
    </SessionViewProvider>
  )
}

/** The tile twin of useResumeStallReattach: a tile whose resume neither binds
 *  nor fails while its own machine is open re-attaches on a fresh request
 *  after 15 s, 30 s and 60 s, then reports that it could not reconnect (the
 *  pane's Retry card) instead of staying "reconnecting" with no end. It never
 *  redials the machine and never sends. */
function useTileResumeStallRecovery(
  storedSessionId: string,
  machineOpen: boolean,
  runtimeId: null | string,
  error: string | undefined,
  manualRetries: number
): void {
  const { t } = useI18n()
  const [tick, setTick] = useState(0)
  const attemptsRef = useRef(0)
  const handledManualRef = useRef(manualRetries)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- attempt counter, not an atom mirror
  useEffect(() => {
    // A manual Retry starts the whole 15/30/60 s schedule over from the click.
    if (manualRetries !== handledManualRef.current) {
      handledManualRef.current = manualRetries
      attemptsRef.current = 0
    }

    if (runtimeId || error) {
      // Bound, or a reported failure whose Retry starts a fresh cycle.
      attemptsRef.current = 0

      return
    }

    if (!machineOpen) {
      return
    }

    const timer = setTimeout(() => {
      if ($sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.runtimeId) {
        return
      }

      if (attemptsRef.current >= MAX_RESUME_STALL_ATTEMPTS) {
        attemptsRef.current = 0
        patchSessionTile(storedSessionId, { error: t.desktop.sessionReconnectFailed })

        return
      }

      attemptsRef.current += 1
      requestTileResumeRetry(storedSessionId)
      setTick(value => value + 1)
    }, resumeStallDelayMs(attemptsRef.current))

    return () => clearTimeout(timer)
  }, [error, machineOpen, manualRetries, runtimeId, storedSessionId, t, tick])
}

export function SessionTilePane({ storedSessionId }: { storedSessionId: string }) {
  const { t } = useI18n()
  const portal = usePortalShell()
  const tiles = useStore($sessionTiles)
  const tile = tiles.find(t => t.storedSessionId === storedSessionId)
  const ownerRoute = tile?.ownerRoute
  const runtimeId = tile?.runtimeId ?? null
  const machine = useMachineState(ownerRoute?.connectionId ?? null)
  const machineOpen = machine === 'open'
  // A secondary with no socket or roster report needs its first resume to dial.
  const canResume = machineOpen || (machine === 'idle' && Boolean(ownerRoute?.connectionId))
  const delegateRevision = useStore($sessionTileDelegateRevision)
  const resumingRef = useRef(false)
  const retryEntry = useStore($tileResumeRetries)[storedSessionId]
  const retryRequest = retryEntry?.requests ?? 0
  const handledRetryRef = useRef(retryRequest)
  // Each resume attempt's identity: only the newest may bind or report.
  const resumeGenerationRef = useRef(0)
  // The last runtime this pane painted. `resetTileRuntimeBindings` clears the
  // tile's binding on a reconnect and the resume effect re-binds a fresh id;
  // until that lands the pane keeps reading the old runtime's slice so the
  // transcript and composer stay mounted (and the draft in the editor survives)
  // instead of collapsing into the cold loader.
  const $heldRuntimeId = useRef(atom<null | string>(runtimeId)).current
  const paintedRuntimeId = useStore($heldRuntimeId)
  const heldSessionRef = useRef(storedSessionId)

  // Reset the held binding when this pane is reused for another session (a
  // respawned backend can recycle runtime ids).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- pane identity, not an atom mirror
  useEffect(() => {
    if (heldSessionRef.current !== storedSessionId) {
      heldSessionRef.current = storedSessionId
      $heldRuntimeId.set(runtimeId)
    }
  }, [$heldRuntimeId, runtimeId, storedSessionId])

  useEffect(() => {
    if (!runtimeId) {
      return
    }

    const previous = $heldRuntimeId.get()
    $heldRuntimeId.set(runtimeId)
    clearProvisionalTileMessages(storedSessionId)

    // The replacement bound after a reclaim: retire the stale slice the pane
    // kept readable, unless something else still shows it.
    if (previous && previous !== runtimeId) {
      const stillBound = $sessionTiles.get().some(tile => tile.runtimeId === previous)

      if (!stillBound && previous !== $activeSessionId.get()) {
        dropSessionState(previous)
      }
    }
  }, [$heldRuntimeId, runtimeId, storedSessionId])

  useEffect(() => () => clearProvisionalTileMessages(storedSessionId), [storedSessionId])

  // A pane closed before its replacement bound must not strand the slice the
  // reclaim handler kept for it.
  useEffect(
    () => () => {
      const held = $heldRuntimeId.get()
      const stillBound = $sessionTiles.get().some(tile => tile.runtimeId === held)

      if (held && !stillBound && held !== $activeSessionId.get()) {
        dropSessionState(held)
      }
    },
    [$heldRuntimeId]
  )

  const view = useMemo(() => buildTileView(storedSessionId, $heldRuntimeId), [$heldRuntimeId, storedSessionId])

  // Another machine's copy of the id is not this tab's chat: its own row still has to be read.
  const storedSessionStillExists = useCallback(
    () =>
      $sessions
        .get()
        .some(s => sessionMatchesStoredId(s, storedSessionId) && sessionRowMatchesOwner(s, ownerRoute)),
    [ownerRoute, storedSessionId]
  )

  // A tab-strip "+"/⌘T tab is created UNLISTED — its session stays out of
  // $sessions (no sidebar clutter) until it's actually used, so the tab shows
  // "New session". The moment this tile has a message, pull its row into
  // $sessions via the lightweight by-id lookup so the tab (and a sidebar row)
  // resolve the real title. `resolveStoredSession` no-ops when it's already
  // listed, and 404s harmlessly for an in-memory draft that hasn't persisted a
  // turn yet — so we retry across that brief persist lag and stop as soon as it
  // lands (a global turn-complete refresh may beat us to it).
  const hasMessages = useStore(view.$messagesEmpty) === false
  const paneVisible = usePaneVisible()

  // The binding outlives a dropped transcript (close prompts, approval cards and
  // preview requests all find the chat by it), so reload while the tab is shown
  // and no turn is writing into it.
  const $boundBusy = useMemo(
    () => computed($sessionStates, states => Boolean(runtimeId && states[runtimeId]?.busy)),
    [runtimeId]
  )

  const boundBusy = useStore($boundBusy)
  const releasedTranscripts = useStore($releasedTranscripts)
  const transcriptReleased = Boolean(runtimeId && releasedTranscripts.has(runtimeId)) && paneVisible && !boundBusy

  useEffect(() => {
    const alreadyListed = storedSessionStillExists

    if (!runtimeId || !hasMessages || alreadyListed()) {
      return
    }

    let cancelled = false
    let timer: number | undefined

    const attempt = (remaining: number) => {
      if (cancelled || alreadyListed()) {
        return
      }

      void resolveStoredSession(storedSessionId, ownerRoute)
        .then(resolved => {
          if (cancelled || resolved || remaining <= 0) {
            return
          }

          timer = window.setTimeout(() => attempt(remaining - 1), 500)
        })
        .catch(() => undefined)
    }

    attempt(6)

    return () => {
      cancelled = true

      if (timer !== undefined) {
        window.clearTimeout(timer)
      }
    }
  }, [hasMessages, ownerRoute, runtimeId, storedSessionId, storedSessionStillExists])

  // Gating lives in shouldResumeSessionTile (unit-tested there).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    // Retry (manual or the stall timer below) supersedes the attempt in flight.
    const fresh = retryRequest !== handledRetryRef.current

    if (fresh) {
      handledRetryRef.current = retryRequest
      resumingRef.current = false
    }

    if (
      !shouldResumeSessionTile({
        gatewayOpen: canResume,
        removalPending: isSessionRemovalPending(storedSessionId),
        resuming: resumingRef.current,
        runtimeId,
        tileError: tile?.error,
        transcriptReleased
      })
    ) {
      return
    }

    const delegate = sessionTileDelegate()

    if (!delegate) {
      return
    }

    resumingRef.current = true
    const generation = ++resumeGenerationRef.current
    const isCurrentAttempt = () => generation === resumeGenerationRef.current

    // A reload after eviction must merge the full history over whatever later events rebuilt.
    const releasedRuntimeId = transcriptReleased ? runtimeId : null

    const options = {
      ...(fresh ? { fresh: true } : {}),
      ...(hasMessages || releasedRuntimeId ? { requireTranscript: true } : {}),
      ...(releasedRuntimeId ? { refreshTranscript: true } : {})
    }
    const resume = Object.keys(options).length
      ? delegate.resumeTile(storedSessionId, options)
      : delegate.resumeTile(storedSessionId)

    resume
      .then(id => {
        if (isCurrentAttempt()) {
          // The reload cleared the live mark before publishing; a later eviction
          // may have re-marked it. Only a retired runtime's mark is dropped here.
          if (releasedRuntimeId && id !== releasedRuntimeId) {
            clearTranscriptReleased(releasedRuntimeId)
          }

          patchSessionTile(storedSessionId, { error: undefined, runtimeId: id })
        }
      })
      .catch(async (err: unknown) => {
        if (!isCurrentAttempt()) {
          return
        }

        const message = err instanceof Error ? err.message : String(err)

        if (!/session not found|\b404\b/i.test(message)) {
          patchSessionTile(storedSessionId, { error: message })

          return
        }

        // A recents page is not authoritative, and resolveStoredSession()
        // intentionally treats transient probe failures like a miss. Await it
        // before releasing this resume attempt, then fail safe: a tile may be
        // retried by the user, but must never be deleted on an inconclusive
        // reconnect-time lookup.
        const durableSession = await resolveStoredSession(storedSessionId, ownerRoute).catch(() => undefined)
        const current = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)
        const identityChanged = tileBackendIdentityChanged(ownerRoute?.connectionId, $connection.get())

        const error = sessionTileResumeFailure(
          message,
          Boolean(durableSession),
          Boolean(current && (!current.runtimeId || current.runtimeId === releasedRuntimeId)),
          identityChanged
        )

        if (error && isCurrentAttempt()) {
          patchSessionTile(storedSessionId, { error })
        }
      })
      .finally(() => {
        if (isCurrentAttempt()) {
          resumingRef.current = false
        }
      })
  }, [
    canResume,
    delegateRevision,
    hasMessages,
    ownerRoute,
    retryRequest,
    runtimeId,
    storedSessionId,
    tile?.error,
    transcriptReleased
  ])

  useTileResumeStallRecovery(storedSessionId, machineOpen, runtimeId, tile?.error, retryEntry?.manual ?? 0)

  // A closed (or reused) pane retires its attempts: a late answer must not
  // bind a tab reopened for this chat, which starts its own resume.
  useEffect(
    () => () => {
      resumeGenerationRef.current += 1
      resumingRef.current = false
      forgetTileResumeRetries(storedSessionId)
    },
    [storedSessionId]
  )

  // The gateway (re)opening invalidates any latched error — it likely came
  // from a not-yet-open gateway or the previous connection. Clearing it
  // retriggers the resume effect: one bounded auto-retry per (re)connect,
  // mirroring the primary path's became-open resync.
  useEffect(() => {
    if (machineOpen && tile?.error && tile.error !== WRONG_BACKEND_TILE_ERROR) {
      patchSessionTile(storedSessionId, { error: undefined })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [machineOpen, storedSessionId])

  const content = sessionTileContent(runtimeId, paintedRuntimeId, tile?.error, hasMessages)

  if (content.kind === 'error') {
    return (
      <div className="grid h-full place-items-center p-4">
        <div className="max-w-[24rem] space-y-2 text-center font-mono text-[11px]">
          {/* Classic keeps its fixed English; the redesign speaks the app's language. */}
          <div className="text-(--ui-danger,#f87171)">
            {portal ? t.desktop.sessionOpenFailed : "Couldn't open this session"}
          </div>
          <div className="break-words text-(--ui-text-quaternary)">{content.error}</div>
          <Button onClick={() => retryTileFromCard(storedSessionId)} size="sm" variant="outline">
            {portal ? t.common.retry : 'Retry'}
          </Button>
        </div>
      </div>
    )
  }

  return (
    <TileChat
      resumeError={tile?.error}
      runtimeId={content.runtimeId}
      storedSessionId={storedSessionId}
      view={view}
    />
  )
}

// ---------------------------------------------------------------------------
// Tile -> pane contribution sync (call once from the app root).
// ---------------------------------------------------------------------------

/** Resolve a tile's stored row: every loaded sidebar slice first, then the
 *  project tree. A session opened as a tab from a project group is often older
 *  than the paginated recents page, so it has no `$sessions` row at all until
 *  new activity lands it there — resolving through the tree keeps its tab
 *  titled and tinted instead of a grey "Session" placeholder.
 *
 *  A tile whose route names an owner only ever resolves that owner's row: another machine's
 *  same-id copy is a different chat, and handing it over sent the tile's pin write there (#148392).
 *
 *  The slice scan is `ownerLookupSessionRows`, not `$sessions`: the sidebar
 *  fetch splits its rows three ways, and a telegram/discord/cron conversation
 *  is listed ONLY in `$messagingSessions` / `$cronSessions` — recents excludes
 *  those sources outright. Searching recents alone made every such tab read
 *  "New session" forever, since the row it needed was one atom over and no
 *  amount of activity would ever move it into recents. */
export function tileStoredRow(storedSessionId: string): SessionInfo | undefined {
  const match = (s: SessionInfo) => sessionMatchesStoredId(s, storedSessionId)
  const rows = ownerLookupSessionRows()
  // The tile's own owner decides between same-id rows (a copied profile, or the same chat listed
  // from two connections): taking the first match let its pin write target the wrong copy.
  const owner = tileOwnerRoute($sessionTiles.get(), rows, storedSessionId)
  const projectRows = $projectTree
    .get()
    .flatMap(p => [
      ...p.repos.flatMap(r => r.groups.flatMap(g => g.sessions)),
      ...(p.previewSessions ?? []),
      ...(p.shelfSessions ?? [])
    ])
  const owned = sessionRowForOwner(storedSessionId, owner)

  if (owned) {
    return owned
  }

  // A tile routed to another owner takes no same-id copy of another machine or profile — not from
  // the slices and not from the tree: that lookup is how a pin write reached the wrong copy (#148392).
  if (owner) {
    return projectRows.find(candidate => match(candidate) && sessionRowMatchesOwner(candidate, owner))
  }

  return rows.find(match) ?? projectRows.find(match)
}

/** What `tileStoredRow` reads. A tab only re-renders for its own changes, so a part of it that
 *  shows the stored row has to hear about the row itself. */
const TILE_ROW_STORES = [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows, $projectTree]

/** What decides whose chat a tab shows (`openTabChat`). */
const TAB_OWNER_STORES = [
  $sessionTiles,
  $selectedStoredSessionId,
  $mainBoundOwner,
  $sessionOwnerHintsVersion,
  $sessionResumeRequest,
  $primaryGatewayRoute
]

/** One-shot by-id title fill for restored tiles that never mount (#94167).
 *  A restored background tab has no runtimeId and does not mount its pane, so
 *  the resolution effect above never runs; when its row is outside the recents
 *  page and project tree, `tileTitle()` reads "New session" until first click.
 *  The probe upserts a found row into `$sessions`, which the tab strip already
 *  watches. A tile whose id every profile answered 404 for is retired
 *  (#125678): left alone it is re-probed on every launch and never heals. */
export function startUnrestoredTileTitleBackfill(lookup = probeStoredSession): () => void {
  // Only tiles restored from a previous run can be retired: a draft opened in
  // this run before the gateway answers has no durable row yet either.
  const restored = new Set($sessionTiles.get().flatMap(tile => (tile.runtimeId ? [] : [tile.storedSessionId])))
  let stopped = false

  const run = () => {
    if ($gatewayState.get() !== 'open') {
      return
    }

    off()

    // Absence is only authoritative in calm conditions — the same inputs as
    // `goneSessionVerdict`, plus any scope change while the probes are out
    // (a profile A→B→A lands the 404s on a backend that never owned the id).
    let calm = !$gatewaySwitching.get() && !$gatewaySwapTarget.get()

    const unsettle = () => {
      calm = false
    }

    const scopes = [$connection, $activeGatewayProfile, $profiles, $gatewayState, $gatewaySwitching, $gatewaySwapTarget]
    const offScopes = scopes.map(scope => scope.listen(unsettle))

    const probes = $sessionTiles
      .get()
      .filter(tile => !tile.runtimeId && !tile.workspaceTabTitle && !tileStoredRow(tile.storedSessionId))
      .map(tile =>
        lookup(tile.storedSessionId, tile.ownerRoute)
          .then(result => {
            const draft = takeSessionDraft(tile.storedSessionId)
            const current = $sessionTiles.get().find(candidate => candidate.storedSessionId === tile.storedSessionId)

            if (
              result.status === 'gone' &&
              calm &&
              !stopped &&
              restored.has(tile.storedSessionId) &&
              current &&
              !current.runtimeId &&
              !tileStoredRow(tile.storedSessionId) &&
              !tileBackendIdentityChanged(tile.ownerRoute?.connectionId, $connection.get()) &&
              !tileOpenedElsewhere(tile) &&
              !draft.text.trim() &&
              draft.attachments.length === 0
            ) {
              // Not `closeSessionTile`: a dead id must not sit on the reopen stack.
              discardObsoleteTile(current)
            }
          })
          .catch(() => undefined)
      )

    void Promise.all(probes).finally(() => offScopes.forEach(offScope => offScope()))
  }

  const off = $gatewayState.listen(run)
  run()

  return () => {
    stopped = true
    off()
  }
}

/** Drop persisted tile bindings that belong to a different backend than the
 *  one that just became active, and latch the wrong-backend error so a later
 *  resume cannot turn a cross-backend 404 into the durable-session retry copy.
 *  Classic only: the redesign's tabs span machines and resume on their own. */
export function startTileBackendIdentityGuard(activeConnection = () => $connection.get()): () => void {
  const run = () => {
    if ($sessionListSpansProfiles.get()) {
      return
    }

    const connection = activeConnection()
    const tiles = $sessionTiles.get()
    const next = unbindTilesForBackendIdentityChange(tiles, connection)

    if (next !== tiles) {
      $sessionTiles.set(next)
    }
  }

  const off = $connection.listen(run)
  run()

  return off
}

/** The tab's REGISTERED name. Deliberately the bare placeholder for a draft
 *  rather than its live composer title (`tabTitle` renders that): re-registering
 *  per keystroke would re-render the strip, and holding the draft's text here
 *  would let the registered name already match the row that lands on send —
 *  skipping the re-register that hands the tab back to this string. */
export function tileTitle(storedSessionId: string, stored = tileStoredRow(storedSessionId)): string {
  const explicit = $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId)?.workspaceTabTitle

  if (!stored) {
    if (explicit) {
      return explicit
    }

    return $portalShell.get() ? runtimeTranslations().sidebar.row.untitledPlaceholder : NEW_SESSION_TITLE
  }

  // An unsent draft's stub (or a listed row whose first send has not named it)
  // has no conversation title yet. The redesign names that state in its own,
  // localized wording; classic keeps main's "Untitled session" fallback.
  if ($portalShell.get() && !stored.title?.trim() && !stored.preview?.trim()) {
    return runtimeTranslations().sidebar.row.untitledPlaceholder
  }

  return sessionTitle(stored)
}

/** Whether a tile's stored row is still waiting for the first send to name it.
 *  An unlisted row is NOT automatically a draft: `$unlistedSessionOwnerRows`
 *  also parks hidden Bot Chat transcripts for owner lookups, and their real
 *  title must reach the tab. */
export function tileAwaitsTitle(stored: SessionInfo | undefined): boolean {
  if (!stored) {
    return true
  }

  return !stored.title?.trim() && !stored.preview?.trim()
}

/** The tile's workspace scope — the same fields `workspaceOwnerTitle` reads,
 *  so the rename gate agrees with the caption's notion of a bot tab. */
function tileWorkspaceScope(storedSessionId: string): Parameters<typeof workspaceSessionRenameable>[0] {
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  return tile
    ? { workspaceMode: tile.workspaceMode, workspaceTabTitle: tile.workspaceTabTitle }
    : ($botChatScopes.get()[storedSessionId] ?? {})
}

/** The tab's CAPTION: a bot chat's owner name over the canonical stored title
 *  (#99152). The menu keeps `tileTitle` — rename/delete show the real row. */
function tileCaption(storedSessionId: string): string {
  return workspaceOwnerTitle(
    tileTitle(storedSessionId),
    $sessionTiles.get().find(tile => tile.storedSessionId === storedSessionId),
    storedSessionId
  )
}

/** The `@session` link payload for a tile tab drag — id + owning profile + title.
 *  Resolved at drag time, so an unsent tab drags under its draft name. */
function tileDragPayload(storedSessionId: string): SessionDragPayload {
  const stored = tileStoredRow(storedSessionId)
  const tile = $sessionTiles.get().find(candidate => candidate.storedSessionId === storedSessionId)

  const title =
    stored && !tileAwaitsTitle(stored)
      ? sessionTitle(stored)
      : tile?.workspaceTabTitle ||
        draftTitleFor(storedSessionId) ||
        ($portalShell.get() ? runtimeTranslations().sidebar.row.untitledPlaceholder : NEW_SESSION_TITLE)

  return { id: storedSessionId, profile: stored?.profile ?? '', title: workspaceOwnerTitle(title, tile, storedSessionId) }
}

// ---------------------------------------------------------------------------
// Close confirmation — a BUSY tab (streaming, or blocked on clarify/approval
// input) doesn't close silently.
// ---------------------------------------------------------------------------

/** Stored id awaiting close confirmation (null = no dialog). */
const $confirmCloseTile = atom<null | string>(null)

/** The tile closer, gated: a quiet session closes immediately; a busy or
 *  input-blocked one asks first, and so does one with a folder or site card open. */
export function requestCloseSessionTile(storedSessionId: string): void {
  const runtimeId = $sessionTiles.get().find(t => t.storedSessionId === storedSessionId)?.runtimeId
  const state = runtimeId ? $sessionStates.get()[runtimeId] : undefined

  if (state?.busy || state?.awaitingResponse || (runtimeId && sessionNeedsInput(state, runtimeId))) {
    $confirmCloseTile.set(storedSessionId)
  } else {
    closeSessionTile(storedSessionId)
  }
}

/** Mounted once at the shell root: the "Close running tab?" confirmation. */
export function SessionTileCloseConfirm() {
  const { t } = useI18n()
  const storedSessionId = useStore($confirmCloseTile)

  return (
    <ConfirmDialog
      confirmLabel={t.zones.closeRunningConfirm}
      description={t.zones.closeRunningBody}
      destructive
      onClose={() => $confirmCloseTile.set(null)}
      onConfirm={() => {
        if (storedSessionId) {
          closeSessionTile(storedSessionId)
        }
      }}
      open={storedSessionId !== null}
      title={t.zones.closeRunningTitle}
    />
  )
}

/** Layout reset → every session tile collapses into the MAIN zone as a tab
 *  after the workspace (the primary session stays the first tab), the "smart"
 *  reset: N scattered tiles become one tab bar over the chat instead of
 *  re-docking to their old edges.
 *
 *  Runs BEFORE generic adoption (see registerLayoutResetHandler) — the tiles
 *  aren't in the fresh tree yet, so each `moveTreePane` ADDS the tile into the
 *  workspace group as a tab (append). The main group id is re-read each pass
 *  because appending returns a new tree. */
export function stackSessionTilesIntoMain(): void {
  for (const tile of $sessionTiles.get()) {
    const tree = $layoutTree.get()
    const mainGroup = tree ? findGroupOfPane(tree, 'workspace')?.id : null

    if (mainGroup) {
      moveTreePane(`session-tile:${tile.storedSessionId}`, { groupId: mainGroup, pos: 'center' })
    }
  }
}

/** The few values the tab menu actually renders, derived from the stored
 *  row. Subscribing to `$sessions` + `$projectTree` wholesale re-rendered
 *  every tab's menu wrapper on ANY session-list or tree churn (polls, title
 *  updates in other sessions) — for a context menu that's almost never open.
 *  Same class as the TreeGroup fix (#72245): derive narrowly, bail out unless
 *  the derived values change. */
function useTileMenuRow(
  storedSessionId: string,
  tabPaneId: string
): {
  archived: boolean
  certain: boolean
  ownerRoute?: SessionOwnerRoute
  pinId: string
  profile?: string
  renameable: boolean
  rowPinned: boolean
  title: string
} {
  const cache = useRef<{
    key: string
    value: ReturnType<typeof useTileMenuRow>
  } | null>(null)

  const subscribe = useCallback((onChange: () => void) => {
    const stops = [...TILE_ROW_STORES, ...TAB_OWNER_STORES].map(store => store.listen(onChange))

    // An untitled chat's name is in the app's language.
    stops.push(subscribeRuntimeI18nLocale(onChange))

    return () => stops.forEach(stop => stop())
  }, [])

  return useSyncExternalStore(subscribe, () => {
    // Owner and row are read together: the verb the menu shows and the chat it acts on are one chat's.
    const { certain, ownerRoute, profile: agent, row: stored } = openTabChat(storedSessionId, tabPaneId)
    const pinId = stored ? sessionPinId(stored) : storedSessionId
    const title = tileTitle(storedSessionId, stored)
    const profile = stored?.profile ?? (ownerRoute?.targetProfile || ownerRoute?.profile || agent)
    const archived = stored?.archived === true
    const renameable = workspaceSessionRenameable(tileWorkspaceScope(storedSessionId))
    // The menu's Pin/Unpin label follows the row's backend flag too (a server-flag-only pin the
    // local set never adopted), so a flip has to move the memo key or the open menu keeps the
    // stale verb.
    const rowPinned = stored?.pinned === true

    const key = [
      archived,
      certain,
      ownerRoute?.connectionId,
      ownerRoute?.profile,
      ownerRoute?.targetProfile,
      pinId,
      profile,
      renameable,
      rowPinned,
      title
    ].join('\u0000')

    if (cache.current?.key !== key) {
      cache.current = { key, value: { archived, certain, ownerRoute, pinId, profile, renameable, rowPinned, title } }
    }

    return cache.current.value
  })
}

interface SessionTabMenuTarget {
  /** Close this tab (tiles; the main tab passes nothing). */
  onClose?: () => void
  /** Hide the zone's tab bar (main tab only — the sticky bar's off switch). */
  onHideTabBar?: () => void
  /** Domain rows a bot-mode agent chat's tab keeps from the floating chip. */
  extraItems?: (kit: MenuKit) => ReactNode
  storedSessionId: string
  /** Layout-tree pane id — powers the Close-others/right/all verbs. */
  tabPaneId: string
}

/** The session verbs a TAB offers, wired to the tile delegate (whose verbs are
 *  generic over stored ids, primary included). One source for the right-click
 *  menu and the phone picker's button menu, so the two never drift. */
export function useSessionTabActions({ onClose, onHideTabBar, storedSessionId, tabPaneId }: SessionTabMenuTarget) {
  const { archived, certain, ownerRoute, pinId, profile, renameable, rowPinned, title } = useTileMenuRow(
    storedSessionId,
    tabPaneId
  )

  const pinnedSessionIds = useStore($pinnedSessionIds)
  const chat = { certain, ownerRoute, profile }
  // A backend pin the local set has not adopted yet is still a pin: unpin it instead of re-pinning.
  const pinned = pinnedSessionIds.includes(pinId) || rowPinned

  return {
    archived,
    // The row decides, as in the sidebar, but only for the verb shown: when another window got there
    // first there is nothing left to do.
    onArchive: certain
      ? () =>
          void runOnTabChat(storedSessionId, chat, archived ? 'unarchiveFailed' : 'archiveFailed', row =>
            (row?.archived === true) === archived
              ? sessionTileDelegate()?.archiveSession(storedSessionId, row)
              : undefined
          )
      : undefined,
    onBranch: certain
      ? () =>
          void runOnTabChat(storedSessionId, chat, 'branchFailed', row =>
            sessionTileDelegate()?.branchSession(storedSessionId, row)
          )
      : undefined,
    onClose,
    onDelete: certain
      ? () =>
          runOnTabChat(storedSessionId, chat, 'deleteFailed', row =>
            sessionTileDelegate()?.deleteSession(storedSessionId, row)
          )
      : undefined,
    onHideTabBar,
    onPin: () => (pinned ? unpinSessionDurable(pinId, ownTabRow(storedSessionId, ownerRoute)) : pinSession(pinId)),
    ownerRoute,
    ownerUnknown: !certain,
    pinned,
    profile,
    renameable,
    sessionId: storedSessionId,
    surface: 'tab' as const,
    tabPaneId,
    title
  }
}

/** A session TAB's context menu: the full session verb set (pin, copy id, new
 *  window, branch, rename, archive, delete) — the SAME menu a sidebar row
 *  gets. The wrapper stops the contextmenu from also opening the zone strip's
 *  menu. Shared by tile tabs AND the main tab. */
export function SessionTabMenu({ children, extraItems, ...target }: SessionTabMenuTarget & { children: React.ReactElement }) {
  const actions = useSessionTabActions(target)

  // Radix opens its context menu from a real `contextmenu` event. The keyboard
  // gesture has no coordinates of its own, so translate Shift+F10 / the
  // ContextMenu key into one anchored on the focused tab, exactly as a mouse
  // press would. This keeps Hide/Show agent name reachable without a pointer.
  const openContextMenuFromKeyboard = (event: ReactKeyboardEvent<HTMLSpanElement>) => {
    if (event.defaultPrevented || !(event.key === 'ContextMenu' || (event.key === 'F10' && event.shiftKey))) {
      return
    }

    const target = event.target instanceof HTMLElement ? event.target : event.currentTarget
    const rect = target.getBoundingClientRect()

    event.preventDefault()
    target.dispatchEvent(
      new MouseEvent('contextmenu', {
        bubbles: true,
        button: 2,
        cancelable: true,
        clientX: rect.left + rect.width / 2,
        clientY: rect.top + rect.height / 2
      })
    )
  }

  return (
    <span className="contents" onContextMenu={event => event.stopPropagation()} onKeyDown={openContextMenuFromKeyboard}>
      <SessionContextMenu {...actions} extraItems={extraItems}>
        {children}
      </SessionContextMenu>
    </span>
  )
}

/** The same tab menu opened from a button — the phone tab picker, where no
 *  strip exists to right-click (#145774). */
function SessionTabActionsMenu({
  extraItems,
  onOpenChange,
  open,
  trigger,
  ...target
}: SessionTabMenuTarget & TabActionsMenuProps) {
  const actions = useSessionTabActions(target)

  return (
    <SessionActionsMenu {...actions} align="start" extraItems={extraItems} onOpenChange={onOpenChange} open={open}>
      {trigger}
    </SessionActionsMenu>
  )
}

const WORKSPACE_TAB_BAR_STORES = [
  $hiddenTreePanes,
  $layoutEditRevealsHidden,
  $layoutTree,
  $narrowViewport,
  $portalShell,
  $registryVersion,
  $routeCollapsedPanes,
  $workspaceIsPage,
  $workspaceMode,
  $workspaceOwnerKey
] as const

const hideableWorkspaceGroup = () => {
  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, 'workspace') : null

  if (!group) {
    return null
  }

  const zone = stripZoneNow(group)

  if (tabStripPinnedForZone(zone)) {
    return null
  }

  if (!$portalShell.get()) {
    return group
  }

  return zone.active &&
    !isPortalZoneStripless(group, {
      active: zone.active,
      headerVeto: paneChrome(zone.paneFor(zone.active)).headerVeto,
      tree,
      workspaceIsPage: $workspaceIsPage.get()
    })
    ? group
    : null
}

const hideWorkspaceTabBar = () => {
  const group = hideableWorkspaceGroup()

  if (group) {
    setTreeGroupTabStrip(group.id, 'never')
  }
}

const useCanHideWorkspaceTabBar = () =>
  useStoresSelector(WORKSPACE_TAB_BAR_STORES, () => Boolean(hideableWorkspaceGroup()))

const workspaceTabTarget = (storedSessionId: string, canHideTabBar: boolean): SessionTabMenuTarget => ({
  extraItems: kit => botChatTabMenuItems(kit, storedSessionId),
  onClose: () => closeTreePane('workspace'),
  onHideTabBar: canHideTabBar ? hideWorkspaceTabBar : undefined,
  storedSessionId,
  tabPaneId: 'workspace'
})

/** The MAIN tab's menu: the same session verbs targeting the primary's loaded
 *  session, plus Close (the tab empties to a fresh draft — the workspace pane
 *  itself never leaves the tree) and the bar's off switch (the bar sticky-shows
 *  once a tab is ever gained; this is the explicit way back). A fresh draft has
 *  no session — no menu. */
export function WorkspaceTabMenu({ children }: { children: React.ReactElement }) {
  const selected = useStore($selectedStoredSessionId)
  const canHideTabBar = useCanHideWorkspaceTabBar()

  if (!selected) {
    return children
  }

  return <SessionTabMenu {...workspaceTabTarget(selected, canHideTabBar)}>{children}</SessionTabMenu>
}

function WorkspaceTabActionsMenu({
  storedSessionId,
  ...props
}: TabActionsMenuProps & { storedSessionId: string }) {
  const canHideTabBar = useCanHideWorkspaceTabBar()

  return <SessionTabActionsMenu {...props} {...workspaceTabTarget(storedSessionId, canHideTabBar)} />
}

/** The main tab's button menu (see `PaneChrome.tabActions`); none on a fresh
 *  draft, same as the right-click menu. */
export const workspaceTabActions = (): TabActionsMenu | undefined => {
  const selected = $selectedStoredSessionId.get()

  return selected ? props => <WorkspaceTabActionsMenu {...props} storedSessionId={selected} /> : undefined
}

const tileTabTarget = (storedSessionId: string): SessionTabMenuTarget => ({
  extraItems: kit => botChatTabMenuItems(kit, storedSessionId),
  onClose: () => requestCloseSessionTile(storedSessionId),
  storedSessionId,
  tabPaneId: `session-tile:${storedSessionId}`
})

export function SessionTileTabLead({ storedSessionId }: { storedSessionId: string }) {
  const portal = usePortalShell()
  const canonicalBotChat = useCanonicalBotChatSession(storedSessionId)
  const session = useStoresSelector(TILE_ROW_STORES, () => (portal ? undefined : tileStoredRow(storedSessionId)))

  if (portal) {
    return canonicalBotChat ? (
      <BotChatTabLead sessionId={storedSessionId} title={tileTitle(storedSessionId)} />
    ) : (
      <PortalChatTabMark storedSessionId={storedSessionId} />
    )
  }

  return (
    <SessionStatusDot
      botChatTab={canonicalBotChat}
      session={session}
      storedSessionId={storedSessionId}
    />
  )
}

/** The spoken twin of `SessionTileTabLead` — only a Portal chat's tab, never a
 *  canonical Bot Chat's face or Classic's own status dot, announces a state. */
function SessionTileTabDescription({ storedSessionId }: { storedSessionId: string }) {
  const portal = usePortalShell()
  const canonicalBotChat = useCanonicalBotChatSession(storedSessionId)

  return portal && !canonicalBotChat ? <PortalChatTabStatus storedSessionId={storedSessionId} /> : null
}

/** Keep pane contributions mirroring `$sessionTiles` (+ titles from
 *  `$sessions`). Tiles dock against main on the chosen edge, flex width. */
export const watchSessionTiles = paneMirror<SessionTile>({
  source: $sessionTiles,
  // $projectTree: a tile whose session is older than the recents page resolves
  // its title through the tree, which loads after the tiles register.
  // $cronSessions/$messagingSessions: `tileStoredRow` reads every sidebar
  // slice, so the strip must re-sync when the slice that owns a gateway
  // conversation lands — it arrives on its own fetch, after the tiles register,
  // and without it the tab stays stuck on its "New session" placeholder.
  // (The tab's status dot subscribes to color/state itself, so it needs no
  // `also` entry.)
  also: [
    $sessions,
    $cronSessions,
    $messagingSessions,
    // A draft stub leaving this atom is the first-send promotion: the tab must
    // re-sync from its localized placeholder to the now-listed chat's title.
    $unlistedSessionOwnerRows,
    // A shell switch changes the localized draft placeholder and the draft
    // presentation rule, so the strip re-registers its tab labels.
    $portalShell,
    $projectTree,
    $workspaceOwnerLabels,
    $workspaceOwnerChats
  ],
  key: t => t.storedSessionId,
  prefix: 'session-tile',
  dir: t => t.dir,
  anchor: t => t.anchor,
  before: t => t.before,
  minWidth: '20rem',
  title: tileCaption,
  // Portal leads with the sidebar's live mark while the chat is working,
  // waiting, or finished unread (idle tabs stay quiet); Classic keeps the
  // status dot.
  tabLead: storedSessionId => <SessionTileTabLead storedSessionId={storedSessionId} />,
  tabDescription: storedSessionId => <SessionTileTabDescription storedSessionId={storedSessionId} />,
  // takes its name from the composer instead — live, without re-registering. An
  // unsent draft's stub is not a real row: Portal names it locally until the first
  // send lists the chat; classic keeps the registered placeholder exactly as before.
  tabTitle: storedSessionId => {
    const stored = tileStoredRow(storedSessionId)
    const explicit = $sessionTiles.get().some(
      tile => tile.storedSessionId === storedSessionId && tile.workspaceTabTitle
    )
    const awaitsTitle = tileAwaitsTitle(stored)

    if (explicit || (stored && !awaitsTitle)) {
      return null
    }

    // Classic only swapped in the live draft title when no row existed at all.
    if (stored && !$portalShell.get()) {
      return null
    }

    return <SessionDraftTitle scope={storedSessionId} />
  },
  render: storedSessionId => <SessionTilePane storedSessionId={storedSessionId} />,
  tabWrap: (storedSessionId, tab) => <SessionTabMenu {...tileTabTarget(storedSessionId)}>{tab}</SessionTabMenu>,
  tabActions: storedSessionId => props => <SessionTabActionsMenu {...props} {...tileTabTarget(storedSessionId)} />,
  // A tile's tab drags like a sidebar row — stack / split / drop-to-link — with
  // its tap (activate) preserved. Always takes the drag.
  tabDrag: (storedSessionId, event, onTap) => {
    startSessionDrag(tileDragPayload(storedSessionId), event, { onTap })

    return true
  },
  close: requestCloseSessionTile
})
