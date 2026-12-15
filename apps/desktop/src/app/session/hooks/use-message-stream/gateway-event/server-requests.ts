import type { SetupBeat } from '@hermes/shared'

import { $apiRequestScope } from '@/api/client'
import { readActiveTerminal } from '@/app/right-sidebar/terminal/buffer'
import { pendingClarifyToolPayload } from '@/app/session/hooks/use-session-actions/restore-pending-clarify'
import { abortPluginRequest, runPluginRequest } from '@/contrib/plugin-requests'
import { translateNow } from '@/i18n'
import { restorePendingClarifyToolCall } from '@/lib/chat-messages'
import { hostHas } from '@/lib/host-capabilities'
import type { TourAction, TourStep } from '@/lib/tour'
import { type AppearanceValues, applyAppearance, THEME_MODES } from '@/store/appearance-apply'
import { type ClarifyRequest, normalizeQuestions, setClarifyRequest } from '@/store/clarify'
import type { ScopedServerRequest } from '@/store/gateway'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { normalizeProfileKey } from '@/store/profile'
import {
  setSecretRequest,
  setSudoRequest,
  setVaultCodeRequest,
  setVaultSaveLoginRequest,
  setVaultUnlockRequest
} from '@/store/prompts'
import { rememberServerRequest } from '@/store/server-requests'
import { $selectedStoredSessionId, $sessions, lineageAliases } from '@/store/session'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { parkSetupBeat, type SetupBeatCard } from '@/store/setup-beat'
import { parkThemePick } from '@/store/theme-pick'
import { requestScrollToBottom } from '@/store/thread-scroll'
import { $toursEnabled } from '@/store/tours'

import { approval } from './approval-request'
import { DEVICE_REQUEST_HANDLERS } from './device-requests'
import { PREVIEW_REQUEST_HANDLERS, previewOwnerFor } from './preview-requests'
import {
  answerValue,
  declineIfSessionStopped,
  type Handler,
  markNeedsInput,
  num,
  requestNamesActiveSession,
  type ServerRequestContext,
  str
} from './server-request-context'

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
  'preview.read',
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

export { requestNamesActiveSession } from './server-request-context'

/** This window hosts the session: it is the primary view or an open session tile. */
export function windowHostsSession(
  sessionId: string,
  activeSessionId: null | string,
  storedIdForRuntimeId?: (runtimeId: string) => string | undefined
): boolean {
  return (
    requestNamesActiveSession({ activeSessionId, sessionId, storedIdForRuntimeId }) ||
    $sessionTiles.get().some(tile => tile.runtimeId === sessionId)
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
 * Scoped to window.read only. preview.act and tour refuse unless
 * isActiveSession (raw id equality), so a tolerated claim there would turn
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

    if (sessionId === deps.activeSessionIdRef.current) {
      requestScrollToBottom(sessionId)
    }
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
  const stillActive = () =>
    requestNamesActiveSession({
      activeSessionId: deps.activeSessionIdRef.current,
      sessionId,
      storedIdForRuntimeId: runtimeId =>
        deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId ?? undefined
    })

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
const pluginRequest: Handler = ({ isActiveSession, request, sessionId }) => {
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
    (isActiveSession ||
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
  ...PREVIEW_REQUEST_HANDLERS,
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

  // Resolve a request's runtime session id to its stored id through the state
  // cache the message stream maintains (rotation-aware: auto-compression
  // re-stamps `storedSessionId` on the same runtime entry). Unknown ids fall
  // through unchanged — they may already be stored ids.
  const storedIdForRuntimeId = (runtimeId: string) =>
    deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId ?? undefined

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
          handler({ deps, request, sessionId, isActiveSession: true })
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
    isActiveSession: requestNamesActiveSession({ activeSessionId, sessionId, storedIdForRuntimeId })
  })

  return true
}
