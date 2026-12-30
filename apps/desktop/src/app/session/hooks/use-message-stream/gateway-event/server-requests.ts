import { LOCAL_CONNECTION_ID, type SetupBeat } from '@hermes/shared'

import { $apiRequestScope } from '@/api/client'
import { activePreviewInput } from '@/app/chat/right-rail/preview-input'
import {
  hasLivePreviewSurface,
  requestPopoutPreviewAct,
  requestPopoutPreviewRead,
  requestPopoutPreviewVault
} from '@/app/chat/right-rail/preview-popout-bridge'
import { readActivePreview } from '@/app/chat/right-rail/preview-reader'
import {
  abortPreviewTyping,
  releasePreviewTyping,
  trackPreviewTyping
} from '@/app/chat/right-rail/preview-typing-abort'
import { readActiveTerminal } from '@/app/right-sidebar/terminal/buffer'
import { pendingClarifyToolPayload } from '@/app/session/hooks/use-session-actions/restore-pending-clarify'
import { $hiddenTreePanes } from '@/components/pane-shell/tree/store'
import { abortPluginRequest, runPluginRequest } from '@/contrib/plugin-requests'
import { translateNow } from '@/i18n'
import { restorePendingClarifyToolCall } from '@/lib/chat-messages'
import { hostHas } from '@/lib/host-capabilities'
import type { PreviewActAction } from '@/lib/preview-act/act-in-page'
import type { TourAction, TourStep } from '@/lib/tour'
import { type AppearanceValues, applyAppearance, THEME_MODES } from '@/store/appearance-apply'
import { type ClarifyRequest, normalizeQuestions, setClarifyRequest } from '@/store/clarify'
import type { ScopedServerRequest } from '@/store/gateway'
import { $rightRailActiveTabId } from '@/store/layout'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { openPreview, previewTabIdsVisibleTo, previewTabsFor } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import type { PreviewOwner } from '@/store/preview-ownership'
import { normalizeProfileKey } from '@/store/profile'
import {
  setSecretRequest,
  setSudoRequest,
  setVaultCodeRequest,
  setVaultSaveLoginRequest,
  setVaultUnlockRequest
} from '@/store/prompts'
import { noteRoomMemberSession, roomMemberIsOpen } from '@/store/room-views'
import { rememberServerRequest } from '@/store/server-requests'
import {
  $selectedStoredSessionId,
  $sessions,
  lineageAliases,
  sessionMatchesStoredId,
  setSessionOwnerHint
} from '@/store/session'
import { $focusedSessionIsTile } from '@/store/session-focus'
import {
  $focusedRuntimeId,
  $sessionStates,
  $sessionTiles,
  previewScopeForRuntime,
  storedSessionIdForRuntimeId
} from '@/store/session-states'
import { parkSetupBeat, type SetupBeatCard } from '@/store/setup-beat'
import { parkThemePick } from '@/store/theme-pick'
import { $toursEnabled } from '@/store/tours'

import { approval } from './approval-request'
import { DEVICE_REQUEST_HANDLERS } from './device-requests'
import { previewTab } from './room-preview'
import {
  declineIfSessionStopped,
  type Handler,
  markNeedsInput,
  type ServerRequestContext,
  str
} from './server-request-context'

/** The preview engine, loaded on demand so ~25KB of page-injectable source stays
 *  off the boot path (dev: a fresh copy per action so edits reach the guest — see
 *  the previous home of this loader in desktop-bridge.ts for the full story). */
const loadPreviewEngine = () => {
  const stable = () => import('@/app/chat/right-rail/preview-act')

  if (!import.meta.hot) {
    return stable().then(mod => mod.actOnActivePreview)
  }

  return import(/* @vite-ignore */ '/src/app/chat/right-rail/preview-act.ts?hot=' + Date.now())
    .catch(stable)
    .then(mod => mod.actOnActivePreview as Awaited<ReturnType<typeof stable>>['actOnActivePreview'])
}

// This module owns short-lived bindings shared across open/evaluate/close
// requests. Keep its module instance stable even in dev HMR; the page script
// itself remains request data and is never cached here.
const loadPreviewVault = () => import('@/app/chat/right-rail/preview-vault')

/** Whose preview tabs a scoped agent request may see: the requesting
 *  runtime's stored id plus the tabs that runtime opened before the id bound,
 *  and the pins of the profile that runtime belongs to — never the viewed
 *  profile's pins on another profile's behalf. An id that does not resolve
 *  yet has no stored id — the runtime's own pending tabs — never the focused
 *  session's tabs. Only an unscoped request (no id) falls through to the
 *  focused session (undefined). */
const previewOwnerFor = (sessionId: string, ownOnly = false) =>
  sessionId
    ? {
        ...(ownOnly && { ownOnly }),
        profile: previewScopeForRuntime(sessionId),
        runtimeId: sessionId,
        sessionId: storedSessionIdForRuntimeId(sessionId)
      }
    : undefined

/** Whose tabs a read may use. A chat tab in the background reads its own page,
 *  the one its actions land on, and a pinned page only while it has none. */
const previewReaderFor = (sessionId: string, isActiveSession: boolean): PreviewOwner | undefined => {
  const own = isActiveSession ? undefined : previewOwnerFor(sessionId, true)

  return own && previewTabIdsVisibleTo(own).length > 0 ? own : previewOwnerFor(sessionId)
}

const num = (v: unknown): number | undefined => (typeof v === 'number' ? v : undefined)

const previewActionFrom = (p: Record<string, unknown>) => ({
  allowShortcut: p.allow_shortcut === true,
  amount: p.amount as never,
  key: p.key as never,
  kind: str(p.action),
  max: p.max as never,
  ref: p.ref as never,
  selector: p.selector as never,
  submit: p.submit as never,
  text: p.text as never,
  to: p.to as PreviewActAction['to']
})

/** Answer a string-valued request with a JSON-encoded result ('' = nothing / unavailable). */
const answerValue = (request: ScopedServerRequest, result: unknown) =>
  request.respond({ value: result ? JSON.stringify(result) : '' })

type PreviewSessionRoute = 'ignore' | 'retry' | 'run'

/**
 * Bridges answered from THIS window's panes (preview tab, xterm buffer, the
 * native window below, the tour overlay). Every attached window sees the
 * request; one not hosting the session has no pane for it and its empty answer
 * would win the race, so the tool reports "no preview tab / no terminal" while
 * the owner's pane is open (#113348).
 */
const WINDOW_OWNED_REQUESTS = new Set([
  'preview.act',
  'preview.open_tab',
  'preview.read',
  'preview.tab',
  'preview.tab_operation',
  'terminal.read',
  'theme.apply',
  'window.read',
  'tour'
])

/**
 * A window not hosting the session declines instead of staying silent. The
 * backend keeps the request open for the owner and only settles once every
 * attached window declined, so when no window shows the chat the agent is told
 * now rather than after its whole deadline (#119333). `decline` is a no-op
 * against a backend that would take the first error as the answer.
 */
const declineNotShown = (request: ScopedServerRequest) => request.decline?.('This window is not showing the session.')

/**
 * Whether a request's `session_id` names the same conversation as the pane's
 * active session. The two sides are not always the same identity class: the
 * gateway stamps requests with the RUNTIME session id — which auto-compression
 * rotates mid-conversation — while the pane may hold the durable/lineage id it
 * navigated to, so plain equality refuses the very session on screen (#122062).
 * Compare through the stored id each side resolves to (an unknown id passes
 * through unchanged: it may already be a stored id), then through the lineage,
 * so a compression-rotated tip and its root still read as one conversation.
 * The lineage leg requires ONE session row to answer to both ids — branch
 * siblings share a root but are distinct conversations.
 */
export function requestNamesActiveSession({
  activeSessionId,
  sessionId,
  storedIdForRuntimeId = () => undefined
}: {
  activeSessionId: null | string
  sessionId: string
  storedIdForRuntimeId?: (runtimeId: string) => string | undefined
}): boolean {
  if (!sessionId || !activeSessionId) {
    return false
  }

  if (sessionId === activeSessionId) {
    return true
  }

  const requestStoredId = storedIdForRuntimeId(sessionId) ?? sessionId
  const activeStoredId = storedIdForRuntimeId(activeSessionId) ?? activeSessionId

  if (requestStoredId === activeStoredId) {
    return true
  }

  return $sessions
    .get()
    .some(
      session => sessionMatchesStoredId(session, requestStoredId) && sessionMatchesStoredId(session, activeStoredId)
    )
}

const storedIdsOf = (deps: ServerRequestContext['deps']) => (runtimeId: string) =>
  deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId ?? undefined

function requestNames(deps: ServerRequestContext['deps'], sessionId: string, activeSessionId: null | string): boolean {
  return requestNamesActiveSession({ activeSessionId, sessionId, storedIdForRuntimeId: storedIdsOf(deps) })
}

/** The primary chat, or the chat tab the user has in front. A tab is never the
 *  primary, so the primary id alone refuses the very chat being typed in
 *  (#133421, #154823). `primary` defaults to the live one, for checks repeated
 *  after a wait. */
function sessionIsActive(
  deps: ServerRequestContext['deps'],
  sessionId: string,
  primary: null | string = deps.activeSessionIdRef.current
): boolean {
  return (
    requestNames(deps, sessionId, primary) ||
    ($focusedSessionIsTile.get() && requestNames(deps, sessionId, $focusedRuntimeId.get()))
  )
}

/** This window hosts the session: it is the primary view, an open session tile, or a bot of a group chat
 *  open here. */
export function windowHostsSession(
  sessionId: string,
  activeSessionId: null | string,
  storedIdForRuntimeId?: (runtimeId: string) => string | undefined
): boolean {
  return (
    requestNamesActiveSession({ activeSessionId, sessionId, storedIdForRuntimeId }) ||
    $sessionTiles.get().some(tile => tile.runtimeId === sessionId) ||
    roomMemberIsOpen(sessionId)
  )
}

/**
 * The window.read claim. window.read has no per-window pane, but its answer is
 * keyed to the ANSWERING window's bounds — "below" is measured from them — so
 * the only window that may answer is one showing the conversation. The strict
 * host check strands real states (#121609): the HUD shows the conversation
 * without holding it active (main holds the id on its behalf — hud-shell.tsx),
 * and after the HUD hands the conversation back the app window's active id
 * still names the pre-handoff runtime until a resume re-binds it (verified
 * live: only an explicit session resume restored the answer). So beyond the
 * strict checks, the asked id may resolve to a conversation this window
 * SHOWS: the selected stored session or a tile's stored session, matched
 * through lineageAliases (compression rotates the runtime tip under the
 * stored identity) and the session-state cache, which records which stored id
 * each runtime id maps to — an entry's stored id is what this window observed
 * for that runtime, so a stale entry still maps within its own conversation.
 * No shown conversation — nothing claimed, as before.
 *
 * Scoped to window.read only. preview.act needs a hosted session and tour the
 * active one, so a tolerated claim there would turn
 * another window's silence into a false refusal that wins the multi-window
 * race — and a tour refusal latches session["tour_bridge"] = "answered",
 * converting every later tour action in the session into a full 45s wait.
 * Pane-owned reads keep #113348's owner-waiting semantics.
 */
export function windowReadClaimsSession(sessionId: string, activeSessionId: null | string): boolean {
  if (windowHostsSession(sessionId, activeSessionId)) {
    return true
  }

  const sessions = $sessions.get()

  const shown = [$selectedStoredSessionId.get(), ...$sessionTiles.get().map(tile => tile.storedSessionId)]

  return shown.some(
    stored =>
      stored !== null &&
      (stored === sessionId ||
        lineageAliases(stored, sessions).includes(sessionId) ||
        ($sessionStates.get()[sessionId]?.storedSessionId ?? null) === stored)
  )
}

/**
 * Panes are local to one desktop window, while gateway requests fan out
 * to every connected window. A scoped request may only be answered by the
 * window hosting its session (primary view or a tile). During reconnect,
 * however, an open request can replay one event-loop turn before the resumed
 * session becomes active; retry that one narrow race and otherwise leave the
 * request for its owner.
 */
export function previewSessionRoute({
  activeSessionId,
  method,
  replayed,
  sessionId,
  storedIdForRuntimeId
}: {
  activeSessionId: null | string
  method?: string
  replayed: boolean | undefined
  sessionId: string
  storedIdForRuntimeId?: (runtimeId: string) => string | undefined
}): PreviewSessionRoute {
  if (!sessionId) {
    return 'run'
  }

  // window.read routes through the tolerant claim (see windowReadClaimsSession);
  // every other window-owned request keeps the strict host check.
  if (
    method === 'window.read'
      ? windowReadClaimsSession(sessionId, activeSessionId)
      : windowHostsSession(sessionId, activeSessionId, storedIdForRuntimeId)
  ) {
    return 'run'
  }

  return replayed && !activeSessionId ? 'retry' : 'ignore'
}

const notifyInput = (ctx: ServerRequestContext, body: string) => {
  if (!ctx.request.replayed) {
    dispatchNativeNotification({
      body,
      kind: 'input',
      sessionId: ctx.sessionId || null,
      title: translateNow('notifications.native.inputTitle')
    })
  }
}

// ── Blocking-input family (clarify / approval / sudo / secret / vault / MCP setup) ──
// Every one is parked per-session (like clarify) so a BACKGROUND session's turn can
// raise it and wait — the sidebar flags "needs input" and the card surfaces once the
// user focuses that chat. The Python side blocks on the response frame; without a
// handler the channel answers -32601 and the tool fails fast instead of stalling.

const parkClarify = (ctx: ServerRequestContext, clarifyRequest: ClarifyRequest) => {
  const { deps, request, sessionId } = ctx

  rememberServerRequest(request)
  setClarifyRequest(clarifyRequest)

  if (sessionId) {
    // A resumed/hydrated transcript may already contain this provider's clarify
    // call while carrying no live streamId. Re-arm that exact row instead of
    // letting the generic stream mutator append a second card.
    const occurredAt = Date.now() / 1000

    deps.updateSessionState(sessionId, state => {
      const projection = restorePendingClarifyToolCall(
        state.messages,
        pendingClarifyToolPayload(clarifyRequest),
        occurredAt
      )

      return {
        ...state,
        messages: projection.messages,
        streamId: projection.streamId,
        sawAssistantPayload: true,
        awaitingResponse: false,
        needsInput: true
      }
    })

    // The inline question follows normal transcript growth. Only a reader's
    // explicit jump should leave scrollback, even on the active session.
  }

  notifyInput(ctx, clarifyRequest.questions.map(q => q.question).join(' · '))
}

const clarify: Handler = ctx => {
  const { deps, request, sessionId } = ctx
  const p = request.params

  if (sessionId && deps.sessionInterrupted(sessionId)) {
    request.respond({})

    return
  }

  const questions = normalizeQuestions(p.questions)

  // `answers` rides along only on a reconnect replay (locks the server
  // already accepted).
  const lockedAnswers =
    typeof p.answers === 'object' && p.answers !== null
      ? Object.fromEntries(
          Object.entries(p.answers as Record<string, unknown>).filter(
            (entry): entry is [string, null | string] => entry[1] === null || typeof entry[1] === 'string'
          )
        )
      : undefined

  if (questions.length === 0) {
    request.respond({})

    return
  }

  parkClarify(ctx, {
    lockedAnswers,
    questions,
    receivedAt: Date.now() / 1000,
    requestId: request.id,
    sessionId: sessionId || null
  })
}

const sudo: Handler = ctx => {
  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  setSudoRequest({
    command: str(ctx.request.params.command),
    requestId: ctx.request.id,
    sessionId: ctx.sessionId || null
  })
  markNeedsInput(ctx)
  notifyInput(ctx, translateNow('notifications.native.inputBody'))
}

/** Bot Screen package install (`tui_gateway/methods_display.py`): the same masked card as `sudo`,
 *  but app-level. The gateway sends it sessionless — it belongs to the connection that clicked
 *  Install, not to a chat — so it is stored under the null session and survives a chat switch. */
const displayInstallSudo: Handler = ctx => {
  rememberServerRequest(ctx.request)
  setSudoRequest({
    description: translateNow('prompts.sudoInstallDesc'),
    requestId: ctx.request.id,
    sessionId: null
  })
  notifyInput(ctx, translateNow('prompts.sudoInstallDesc'))
}

const secret: Handler = ctx => {
  const p = ctx.request.params
  const envVar = str(p.env_var)
  const promptText = str(p.prompt)

  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  setSecretRequest({ envVar, prompt: promptText, requestId: ctx.request.id, sessionId: ctx.sessionId || null })
  markNeedsInput(ctx)
  notifyInput(ctx, promptText || envVar || translateNow('notifications.native.inputBody'))
}

const vaultCode: Handler = ctx => {
  const p = ctx.request.params
  const site = str(p.site)

  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  setVaultCodeRequest({ hint: str(p.hint), requestId: ctx.request.id, sessionId: ctx.sessionId || null, site })
  markNeedsInput(ctx)
  notifyInput(ctx, translateNow('prompts.vaultCodeTitle', site))
}

const vaultSaveLogin: Handler = ctx => {
  const p = ctx.request.params
  const origin = str(p.origin)
  const site = str(p.site) || origin

  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  setVaultSaveLoginRequest({ origin, requestId: ctx.request.id, sessionId: ctx.sessionId || null, site })
  markNeedsInput(ctx)
  notifyInput(ctx, translateNow('prompts.vaultSaveTitle', site))
}

const vaultUnlockPrompt: Handler = ctx => {
  const p = ctx.request.params
  const backend = str(p.backend)
  const displayName = str(p.display_name) || backend

  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  setVaultUnlockRequest({ backend, displayName, requestId: ctx.request.id, sessionId: ctx.sessionId || null })
  markNeedsInput(ctx)
  notifyInput(ctx, translateNow('prompts.vaultUnlockTitle', displayName))
}

// ── Desktop-surface bridges (answered immediately, no card) ─────────────────

const terminalRead: Handler = ({ request }) => {
  // read_terminal tool: serialize the renderer's xterm buffer. Empty = no live pane.
  answerValue(request, readActiveTerminal({ count: num(request.params.count), start: num(request.params.start) }))
}

function isExactPreviewRoute(request: ScopedServerRequest) {
  const scope = $apiRequestScope.get()
  return (
    (scope.connectionId || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID &&
    (request.connectionId || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID &&
    normalizeProfileKey(scope.profile) === normalizeProfileKey(request.profile)
  )
}

function exactPreviewChatIsFocused(deps: ServerRequestContext['deps'], sessionId: string) {
  const focused = $focusedSessionIsTile.get() ? $focusedRuntimeId.get() : deps.activeSessionIdRef.current
  return requestNames(deps, sessionId, focused)
}

const previewOpenTab: Handler = ({ deps, request, sessionId }) => {
  if (!exactPreviewChatIsFocused(deps, sessionId) || !isExactPreviewRoute(request)) {
    declineNotShown(request)
    return
  }

  const url = URL.parse(str(request.params.url))

  if (!url || !['http:', 'https:'].includes(url.protocol) || url.username || url.password) {
    answerValue(request, { error: 'A browser tab requires an HTTP or HTTPS URL without credentials.', success: false })
    return
  }

  const label = str(request.params.label).trim() || url.hostname
  const id = openPreview(
    { kind: 'url', label, source: url.href, url: url.href },
    storedSessionIdForRuntimeId(sessionId),
    sessionId,
    previewScopeForRuntime(sessionId),
    request.connectionId,
    false,
    true
  )
  answerValue(request, { success: true, tab_id: id, url: url.href })
}

const previewTabOperation: Handler = ({ deps, request, sessionId }) => {
  if (!exactPreviewChatIsFocused(deps, sessionId) || !isExactPreviewRoute(request)) {
    declineNotShown(request)
    return
  }

  const requester = previewOwnerFor(sessionId, true)
  const tabId = str(request.params.tab_id)
  const unavailable = { error: 'The requested preview tab is unavailable to this chat.', success: false }
  if (!requester || !tabId || tabId !== tabId.trim()) {
    answerValue(request, unavailable)
    return
  }
  const owner = { ...requester, tabId }
  const mayUseTab = () =>
    isExactPreviewRoute(request) &&
    exactPreviewChatIsFocused(deps, sessionId) &&
    previewScopeForRuntime(sessionId) === owner.profile &&
    previewTabsFor(owner).some(
      tab =>
        tab.id === tabId &&
        !tab.pinned &&
        tab.target.kind === 'url' &&
        (tab.connectionId || LOCAL_CONNECTION_ID) === LOCAL_CONNECTION_ID
    )

  if (!mayUseTab()) {
    answerValue(request, unavailable)
    return
  }

  const action = previewActionFrom(request.params)
  if (action.kind === 'read') {
    const { count, start } = request.params
    void readActivePreview({ count: num(count), start: num(start) }, owner).then(
      result => answerValue(request, (mayUseTab() && result) || unavailable),
      () => answerValue(request, unavailable)
    )
    return
  }

  const needsSelectedTab = ['click', 'hover', 'type', 'scroll', 'press', 'strobe'].includes(action.kind)
  if (!needsSelectedTab && !['elements', 'back', 'forward', 'reload'].includes(action.kind)) {
    answerValue(request, { error: 'Unsupported exact preview action.', success: false })
    return
  }
  const isAvailable = () => mayUseTab() && !deps.sessionInterrupted(sessionId)
  if (!isAvailable()) {
    answerValue(request, unavailable)
    return
  }
  const selectTabError = {
    error: 'Select the requested browser tab before sending pointer or keyboard input.',
    success: false
  }
  const isSelectedForInput = () =>
    !needsSelectedTab ||
    ($rightRailActiveTabId.get() === tabId &&
      !$hiddenTreePanes.get().has(`${PREVIEW_TILE_PREFIX}:${tabId}`) &&
      Boolean(activePreviewInput(owner)))
  if (!isSelectedForInput()) {
    answerValue(request, selectTabError)
    return
  }
  const mayAct = () => isAvailable() && isSelectedForInput()
  const signal = trackPreviewTyping(request.id)
  const failureResult = () => (isAvailable() && !signal.aborted && !isSelectedForInput() ? selectTabError : unavailable)
  void loadPreviewEngine()
    .then(async run => {
      if (!mayAct() || signal.aborted) {
        return failureResult()
      }
      try {
        return await run(action, signal, owner, mayAct)
      } catch {
        return {
          error: 'The preview action outcome is unknown. Inspect the requested tab before retrying.',
          success: false
        }
      }
    })
    .then(
      result => answerValue(request, result || unavailable),
      () => answerValue(request, unavailable)
    )
    .finally(() => releasePreviewTyping(request.id, signal))
}

const previewRead: Handler = ({ isActiveSession, request, sessionId }) => {
  // read_preview tool: the active preview tab's page text is async. Empty = nothing open.
  // The window that passes the session gate may be the chat window while the
  // live webview lives in the popped-out Browser renderer — forward there
  // first; a null (no pop-out answered) falls back to the legacy local read.
  // A local read sees only the tabs the requesting session can see.
  const opts = { count: num(request.params.count), start: num(request.params.start) }
  const owner = previewReaderFor(sessionId, isActiveSession)

  // A browser host has no pop-out and no readable surface to forward to, so
  // asking would only wait out the pop-out timeout before the same answer.
  void (async () => {
    const result =
      hasLivePreviewSurface(owner) || !hostHas('webviewPreview')
        ? await readActivePreview(opts, owner)
        : ((await requestPopoutPreviewRead(opts, owner)) ?? (await readActivePreview(opts, owner)))

    answerValue(request, result)
  })()
}

const previewAct: Handler = ({ deps, isActiveSession, request, sessionId }) => {
  // drive_preview tool: click/type/scroll/press inside the guest page. Every
  // chat open in this window drives its OWN page, in front or not, so a task
  // goes on while the user is in another tab. What a background tab never gets
  // is another chat's pinned page, which may be the one the user is working in
  // (desktop AGENTS.md: offer, don't hijack), or a saved login (vault, below).
  // Window ownership is settled by WINDOW_OWNED_REQUESTS before this runs.
  const p = request.params

  if (str(p.action) === 'vault') {
    const vault = p.vault && typeof p.vault === 'object' ? (p.vault as Record<string, unknown>) : {}
    const operation = str(vault.operation)
    const target = str(vault.target)
    const expression = str(vault.expression)
    const signal = trackPreviewTyping(request.id)

    const isSessionActive = () => sessionIsActive(deps, sessionId)

    const watch = sessionId
      ? setInterval(() => {
          if (deps.sessionInterrupted(sessionId)) {
            abortPreviewTyping(request.id, 'interrupted')
          }
        }, 50)
      : undefined

    const scope = { connectionId: request.connectionId ?? null, profile: request.profile, sessionId }
    const owner = previewOwnerFor(sessionId)

    // After pop-out the live document lives in the Browser window; this window
    // still owns the session gate. Forward the binding op there (mirroring the
    // non-vault act path below) and answer with the pop-out's result. No pop-out
    // answering (null) falls through to the local binding map, which keeps the
    // legacy behaviour for a pane docked in this window (#150283 pop-out vault).
    const forwardVault = (operation: string) =>
      hasLivePreviewSurface(owner)
        ? null
        : requestPopoutPreviewVault({ expression, operation, owner, scope, target }, owner, signal)

    void loadPreviewVault()
      .then(async mod => {
        // Close is cleanup and must remain available after the request was
        // withdrawn; it only drops the opaque renderer binding.
        if (operation === 'close') {
          return (await forwardVault('close')) ?? mod.closePreviewVaultBinding({ ...scope, target })
        }

        // A cancelled or stopped request may settle while the lazy module is
        // loading. Never let that delayed load reach the guest page.
        if (signal.aborted || (sessionId && deps.sessionInterrupted(sessionId))) {
          return { error: 'The preview vault action was interrupted.', success: false as const }
        }

        if (operation === 'open') {
          if (!isSessionActive()) {
            return { error: 'The session changed before the preview vault action.', success: false as const }
          }

          return (await forwardVault('open')) ?? mod.openPreviewVaultBinding(scope, owner)
        }

        if (operation === 'evaluate') {
          // The local binding re-checks isSessionActive itself; the forwarded
          // path cannot, so gate here before reaching across to the pop-out.
          if (!hasLivePreviewSurface(owner)) {
            if (!isSessionActive()) {
              return { error: 'The session changed before the preview vault action.', success: false as const }
            }

            const forwarded = await forwardVault('evaluate')

            if (forwarded) {
              return forwarded
            }
          }

          return mod.evaluatePreviewVaultBinding({
            ...scope,
            expression,
            isSessionActive,
            signal,
            target
          })
        }

        return { error: 'The preview vault operation is invalid.', success: false as const }
      })
      .then(
        result => {
          if ('decline' in result) {
            request.decline?.('This window does not own the preview vault target.')

            return
          }

          answerValue(request, result)
        },
        () => answerValue(request, { error: 'The preview vault request failed.', success: false })
      )
      .finally(() => {
        if (watch !== undefined) {
          clearInterval(watch)
        }

        releasePreviewTyping(request.id, signal)
      })

    return
  }

  if (!sessionId) {
    answerValue(request, { error: 'The in-app browser only takes actions from an open chat.', success: false })

    return
  }

  // The agent drives ITS session's page: with a tile focused, the primary's
  // agent must not reach into the tile's tabs (#73890).
  // Whether it may use pinned pages too is asked at every lookup: the page can
  // take a moment to come up, and the user may switch chats in the meantime.
  const owner: PreviewOwner = {
    profile: previewScopeForRuntime(sessionId),
    runtimeId: sessionId,
    sessionId: storedSessionIdForRuntimeId(sessionId),
    get ownOnly() {
      return sessionIsActive(deps, sessionId) ? undefined : true
    }
  }

  // The keystroke loop has to be able to stop when this request is withdrawn
  // (tool timeout or turn interrupt). The local interrupted flag can flip
  // before request.cancel arrives; poll it so Stop cuts the loop off too.
  const signal = trackPreviewTyping(request.id)

  const watch = sessionId
    ? setInterval(() => {
        if (deps.sessionInterrupted(sessionId)) {
          abortPreviewTyping(request.id, 'interrupted')
        }
      }, 50)
    : undefined

  const action = previewActionFrom(p)

  void (async () => {
    try {
      // After pop-out the live webview lives in the Browser window; this
      // window still owns the session gate, so forward the action there and
      // answer with the pop-out's result. No pop-out answering (null) falls
      // through to the local engine, which keeps the legacy NOTHING_OPEN
      // error for a genuinely closed pane.
      if (!hasLivePreviewSurface(owner)) {
        const remote = await requestPopoutPreviewAct(action, owner)

        if (remote) {
          answerValue(request, remote)

          return
        }
      }

      const run = await loadPreviewEngine()

      // The user may close the chat's tab during the wait, here or while the
      // page wakes. Same rule as on arrival: a window that no longer shows the
      // chat leaves it alone. Once started, an action finishes and answers.
      let shown = true

      const stillShown = () => {
        shown = windowHostsSession(sessionId, deps.activeSessionIdRef.current, storedIdsOf(deps))

        return shown
      }

      const result = stillShown() ? await run(action, signal, owner, stillShown) : null

      if (shown) {
        answerValue(request, result)
      } else {
        declineNotShown(request)
      }
    } catch (error) {
      answerValue(request, { error: error instanceof Error ? error.message : String(error), success: false })
    } finally {
      if (watch !== undefined) {
        clearInterval(watch)
      }

      releasePreviewTyping(request.id, signal)
    }
  })()
}

/** read_window_below's `{error, platform}` answer on a browser host: the
 *  agent relays it instead of retrying a call that can never succeed. */
const BROWSER_WINDOW_READ_REFUSAL = {
  error:
    'read_window_below needs the Hermes desktop app: this session is in a browser tab, which cannot see the OS windows around it.',
  platform: 'browser'
}

const windowRead: Handler = ({ request }) => {
  if (!hostHas('osWindowEnumeration')) {
    answerValue(request, BROWSER_WINDOW_READ_REFUSAL)

    return
  }

  // read_window_below tool: main owns native window enumeration. Empty =
  // unavailable (older shell without the handler, Wayland, …) — without an
  // answer the tool would stall its full 30s deadline.
  const read = window.hermesDesktop?.readWindowBelow

  void Promise.resolve(read ? read() : null).then(
    result => answerValue(request, result),
    () => answerValue(request, null)
  )
}

const NOT_ACTIVE_TOUR_ERROR = 'Tours only run in the session the user is looking at.'

const tour: Handler = ({ deps, isActiveSession, request, sessionId }) => {
  // tour tool: one guided-tour action via driver.js, app DOM or preview guest
  // page. Active session only, same window-ownership rule as preview.act
  // (WINDOW_OWNED_REQUESTS).
  const p = request.params

  if (!$toursEnabled.get()) {
    // Refused in words, not silently dropped: a no-op would leave the agent
    // narrating a spotlight the user can't see.
    answerValue(request, { error: 'The user has turned guided tours off.', success: false })

    return
  }

  if (!isActiveSession) {
    answerValue(request, { error: NOT_ACTIVE_TOUR_ERROR, success: false })

    return
  }

  const kind = (str(p.action) || 'stop') as TourAction['kind']

  // The built-in tour waits for local-model data before it opens, and the user
  // may switch chats meanwhile: ask again, against the live active id.
  const stillActive = () => sessionIsActive(deps, sessionId)

  // start with no steps is the app's own tour: one call, the app owns the stops.
  // The backend validated `preset`; absent means full.
  const run =
    kind === 'start' && !Array.isArray(p.steps)
      ? import('@/app/chat/built-in-tour').then(({ runBuiltInTour }) =>
          runBuiltInTour(p.preset === 'quick' ? 'quick' : 'full', stillActive, NOT_ACTIVE_TOUR_ERROR)
        )
      : import('@/lib/tour').then(({ runTour }) =>
          runTour(
            {
              kind,
              selector: p.selector as never,
              side: p.side as TourStep['side'],
              startAt: p.step_index as never,
              steps: p.steps as TourStep[] | undefined,
              text: p.text as never,
              title: p.title as never
            },
            p.surface === 'preview' ? 'preview' : 'app',
            previewOwnerFor(sessionId)
          )
        )

  void run.then(
    result => answerValue(request, result),
    error => answerValue(request, { error: error instanceof Error ? error.message : String(error), success: false })
  )
}

// ── set_theme ───────────────────────────────────────────────────────────────

const appearanceValues = ({ params }: ScopedServerRequest): AppearanceValues => {
  const mode = THEME_MODES.find(candidate => candidate === params.mode)

  return {
    ...(str(params.accent) && { accent: str(params.accent) }),
    ...(str(params.layout) && { layout: str(params.layout) }),
    ...(mode && { mode })
  }
}

const themeApply: Handler = ({ isActiveSession, request }) => {
  // Active session only, like the tour: a background turn never repaints the app the user is looking at.
  answerValue(
    request,
    isActiveSession
      ? applyAppearance(appearanceValues(request))
      : { error: 'set_theme only changes the app while the user is looking at this chat.', success: false }
  )
}

const themePick: Handler = ctx => {
  const picker = ctx.request.params.picker

  if (!ctx.sessionId || (picker !== 'accent' && picker !== 'layout')) {
    ctx.request.respond({ cancelled: true })

    return
  }

  if (declineIfSessionStopped(ctx)) {
    return
  }

  rememberServerRequest(ctx.request)
  parkThemePick({ picker, requestId: ctx.request.id, sessionId: ctx.sessionId })
  markNeedsInput(ctx)
  notifyInput(ctx, translateNow(`assistant.themePicker.${picker}`))
}

const SETUP_BEATS: readonly SetupBeat[] = ['name', 'theme', 'layout', 'connectors', 'plugins', 'tour', 'build']

const setupBeat: Handler = ctx => {
  const { request, sessionId } = ctx
  const beat = SETUP_BEATS.find(candidate => candidate === request.params.beat)

  if (!sessionId || !beat) {
    request.respond({})

    return
  }

  if (declineIfSessionStopped(ctx)) {
    return
  }

  const question = str(request.params.question)

  rememberServerRequest(request)
  parkSetupBeat({
    beat,
    // SAFETY: tools/setup_beat_tool.py::_card builds every card from agent/onboarding_flow.py::BEATS.
    card: (request.params.card ?? {}) as SetupBeatCard,
    question,
    requestId: request.id,
    sessionId,
    toolCallId: str(request.params.tool_call_id) || null
  })
  markNeedsInput(ctx)
  notifyInput(ctx, question)
}

// ── plugin.request ──────────────────────────────────────────────────────────

/** A plugin's Python half asking its own desktop half (`ctx.request_client` →
 *  `ctx.onRequest`). The plugin decides whether this window is the place to
 *  act (`windowShowsSession`, `request.decline()`); a window without the
 *  plugin's handler answers `ok: false` at once rather than leaving the tool
 *  waiting out its deadline. */
const pluginRequest: Handler = ({ isPrimarySession, request, sessionId }) => {
  const p = request.params
  const pluginId = str(p.plugin)
  const name = str(p.name)

  if (!pluginId || !name) {
    request.respond({ error: 'plugin.request needs a plugin and a name.', ok: false })

    return
  }

  // windowHostsSession's rule (the primary view or an open session tile), and only for a chat of the
  // (connection, profile) this window's REST calls go to ($apiRequestScope, which follows the active
  // gateway): the handler's `ctx.rest` talks to that one, so a background profile's chat with a same-id
  // tile must never act on the foreground profile's data.
  const profile = normalizeProfileKey(request.profile)
  const owner = `${request.connectionId ?? ''}|${profile}`
  const restOwner = (scope = $apiRequestScope.get()) =>
    `${scope.connectionId ?? ''}|${normalizeProfileKey(scope.profile)}`
  const inWindowScope = owner === restOwner()

  const windowShowsSession =
    inWindowScope &&
    (isPrimarySession ||
      $sessionTiles
        .get()
        .some(tile => tile.runtimeId === sessionId && normalizeProfileKey(tile.ownerProfile ?? profile) === profile))

  const outcome = runPluginRequest(pluginId, name, request.id, {
    payload: p.payload ?? null,
    sessionId,
    windowServesProfile: inWindowScope,
    windowShowsSession
  })

  // The scope is checked once, here: a window that switches profile or gateway while the handler
  // works aborts it, so a late `ctx.rest` write never lands on the newly selected owner.
  const stopWatchingOwner = inWindowScope
    ? $apiRequestScope.listen(scope => {
        if (restOwner(scope) !== owner) {
          abortPluginRequest(request.id)
        }
      })
    : () => {}

  void outcome.then(outcome => {
    stopWatchingOwner()

    if (outcome.kind === 'decline') {
      declineNotShown(request)
    } else {
      request.respond(outcome.result)
    }
  })
}

/** Method → handler. Every `ServerRequestMap` key the desktop answers. */
export const SERVER_REQUEST_HANDLERS: Record<string, Handler> = {
  ...DEVICE_REQUEST_HANDLERS,
  approval,
  clarify,
  'display.install.sudo': displayInstallSudo,
  'plugin.request': pluginRequest,
  'preview.act': previewAct,
  'preview.open_tab': previewOpenTab,
  'preview.read': previewRead,
  'preview.tab': previewTab,
  'preview.tab_operation': previewTabOperation,
  secret,
  setup_beat: setupBeat,
  sudo,
  'terminal.read': terminalRead,
  'theme.apply': themeApply,
  'theme.pick': themePick,
  tour,
  'vault.code': vaultCode,
  'vault.save_login': vaultSaveLogin,
  'vault.unlock_prompt': vaultUnlockPrompt,
  'window.read': windowRead
}

/** A group-chat bot's request names its own hidden session, its group chat and its agent: remember them, so
 *  the session counts as open while the group chat is and its files are read from that agent's machine. */
function noteRoomMember(request: ScopedServerRequest, sessionId: string, roomId: string): void {
  const { connectionId } = request
  const profile = normalizeProfileKey(str(request.params.profile) || request.profile)

  noteRoomMemberSession(sessionId, roomId, profile, connectionId ?? '')

  if (connectionId) {
    setSessionOwnerHint(sessionId, { connectionId, profile })
  }
}

/** Dispatch one server→client request; false when the desktop has no handler for its method. */
export function handleServerRequest(
  request: ScopedServerRequest,
  deps: ServerRequestContext['deps'],
  activeSessionId: null | string
): boolean {
  const handler = SERVER_REQUEST_HANDLERS[request.method]

  if (!handler) {
    return false
  }

  const sessionId = str(request.params.session_id)
  const roomId = str(request.params.room_id)

  if (roomId && sessionId) {
    noteRoomMember(request, sessionId, roomId)
  }

  // Resolve a request's runtime session id to its stored id through the state
  // cache the message stream maintains (rotation-aware: auto-compression
  // re-stamps `storedSessionId` on the same runtime entry). Unknown ids fall
  // through unchanged — they may already be stored ids.
  const storedIdForRuntimeId = storedIdsOf(deps)

  if (WINDOW_OWNED_REQUESTS.has(request.method)) {
    // Route window.read through the tolerant claim (see windowReadClaimsSession);
    // every other window-owned request keeps the strict host check.
    const route = previewSessionRoute({
      activeSessionId,
      method: request.method,
      replayed: request.replayed,
      sessionId,
      storedIdForRuntimeId
    })

    if (route === 'ignore') {
      // Silence alone lets the owner win the fanout race (#113348:
      // resolve_response keeps the FIRST response, so a fast empty or
      // wrong-geometry answer from a non-claiming window could beat the
      // claimant's real answer), but a decline is not an answer: the backend
      // counts it as that client's vote and keeps the request open for the
      // owner, settling only once every attached window declined (#119333).
      // So an unclaimed window.read — even in a tolerated state where no
      // window claims it (#121609) — fails fast instead of stalling the tool
      // for its whole deadline.
      declineNotShown(request)

      return true
    }

    if (route === 'retry') {
      // Re-read the ref instead of capturing activeSessionId: session resume
      // publishes its binding synchronously between this replay and the next
      // turn. A second miss leaves the request to another window.
      setTimeout(() => {
        if (
          previewSessionRoute({
            activeSessionId: deps.activeSessionIdRef.current,
            replayed: false,
            sessionId,
            storedIdForRuntimeId
          }) === 'run'
        ) {
          handler({
            deps,
            request,
            sessionId,
            isActiveSession: sessionIsActive(deps, sessionId),
            isPrimarySession: requestNames(deps, sessionId, deps.activeSessionIdRef.current)
          })
        } else {
          declineNotShown(request)
        }
      }, 0)

      return true
    }
  }

  handler({
    deps,
    request,
    sessionId,
    isActiveSession: sessionIsActive(deps, sessionId, activeSessionId),
    isPrimarySession: requestNames(deps, sessionId, activeSessionId)
  })

  return true
}
