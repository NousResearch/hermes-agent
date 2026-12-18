import { resolveAgentPreviewTab } from '@/app/chat/right-rail/preview-active-tab'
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
import { hostHas } from '@/lib/host-capabilities'
import type { PreviewActAction } from '@/lib/preview-act/act-in-page'
import type { PreviewOwner } from '@/store/preview-ownership'
import { previewScopeForRuntime, storedSessionIdForRuntimeId } from '@/store/session-states'

import {
  answerValue,
  type Handler,
  num,
  requestNamesActiveSession,
  type ServerRequestContext,
  str
} from './server-request-context'

// The Browser (in-app preview) requests: read_preview, drive_preview and the
// saved-login fills it carries. Window ownership (which window may answer at
// all) stays in `server-requests.ts`; this module decides which tab a request
// reaches, whether it may, and how a Stop or a takeover cancels it.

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

type VaultModule = Awaited<ReturnType<typeof loadPreviewVault>>

/** Whose preview tabs a scoped agent request may see: the requesting
 *  runtime's stored id plus the tabs that runtime opened before the id bound,
 *  and the pins of the profile that runtime belongs to — never the viewed
 *  profile's pins on another profile's behalf. An id that does not resolve
 *  yet has no stored id — the runtime's own pending tabs — never the focused
 *  session's tabs. Only an unscoped request (no id) falls through to the
 *  focused session (undefined). */
export const previewOwnerFor = (sessionId: string, lane = ''): PreviewOwner | undefined =>
  sessionId
    ? {
        // The delegated worker asking (stamped by the runtime): its own tab.
        ...(lane ? { lane } : {}),
        profile: previewScopeForRuntime(sessionId),
        runtimeId: sessionId,
        sessionId: storedSessionIdForRuntimeId(sessionId)
      }
    : undefined

/** Abort `requestId`'s signal once its session is stopped: the local
 *  interrupted flag can flip before request.cancel arrives. */
function watchInterrupt({ deps, request, sessionId }: ServerRequestContext): () => void {
  if (!sessionId) {
    return () => {}
  }

  const watch = setInterval(() => {
    if (deps.sessionInterrupted(sessionId)) {
      abortPreviewTyping(request.id, 'interrupted')
    }
  }, 50)

  return () => clearInterval(watch)
}

const previewRead: Handler = ({ request, sessionId }) => {
  // read_preview tool: the active preview tab's page text is async. Empty = nothing open.
  // The window that passes the session gate may be the chat window while the
  // live webview lives in the popped-out Browser renderer — forward there
  // first; a null (no pop-out answered) falls back to the legacy local read.
  // A local read sees only the tabs the requesting session can see.
  const opts = { count: num(request.params.count), start: num(request.params.start) }
  const owner = previewOwnerFor(sessionId, str(request.params.lane))

  // A browser host has no pop-out and no readable surface to forward to, so
  // asking would only wait out the pop-out timeout before the same answer.
  void (async () => {
    // A closed or taken-back tab refuses here, before any window is asked: a
    // pop-out showing a sibling tab must not answer in its place.
    const refusal = resolveAgentPreviewTab(owner)?.refusal

    if (refusal) {
      answerValue(request, { error: refusal })

      return
    }

    const result =
      hasLivePreviewSurface(owner) || !hostHas('webviewPreview')
        ? await readActivePreview(opts, owner)
        : ((await requestPopoutPreviewRead(opts, owner)) ?? (await readActivePreview(opts, owner)))

    answerValue(request, result)
  })()
}

const VAULT_SESSION_CHANGED = { error: 'The session changed before the preview vault action.', success: false as const }

/**
 * A saved-login fill (`browser_vault` target=preview, or the Browser bar's key
 * button). Two requesters share this path:
 * - the agent (a session id): its turn's tab, refused while the user holds it;
 * - the user (session-less): the tab whose bar they clicked, pinned by the
 *   binding they minted — held or not, since holding a tab is the user keeping
 *   it for themselves, never a reason to refuse their own fill.
 * The held-tab refusal and the takeover abort live with the binding
 * (`evaluatePreviewVaultBinding`), in whichever window shows the page.
 */
function previewVault(ctx: ServerRequestContext): void {
  const { deps, request, sessionId } = ctx
  const vault = (
    request.params.vault && typeof request.params.vault === 'object' ? request.params.vault : {}
  ) as Record<string, unknown>
  const expression = str(vault.expression)
  const operation = str(vault.operation)
  const target = str(vault.target)
  const signal = trackPreviewTyping(request.id)
  const stopWatch = watchInterrupt(ctx)
  const scope = { connectionId: request.connectionId ?? null, profile: request.profile, sessionId }
  const owner = previewOwnerFor(sessionId, str(request.params.lane))

  const isSessionActive = () =>
    requestNamesActiveSession({
      activeSessionId: deps.activeSessionIdRef.current,
      sessionId,
      storedIdForRuntimeId: (runtimeId: string) =>
        deps.sessionStateByRuntimeIdRef.current.get(runtimeId)?.storedSessionId ?? undefined
    })

  // After pop-out the live document lives in the Browser window; this window
  // still owns the session gate. Forward the binding op there and answer with
  // the pop-out's result. No pop-out answering (null) falls through to the
  // local binding map (#150283 pop-out vault). A binding minted here (the
  // user's own fill from this window's Browser bar) never leaves it.
  const forwards = (mod: VaultModule, op: string) =>
    !hasLivePreviewSurface(owner) && (op === 'open' || !mod.hasPreviewVaultBinding(target))

  const forwardVault = (mod: VaultModule, op: string) =>
    forwards(mod, op)
      ? requestPopoutPreviewVault({ expression, operation: op, owner, scope, target }, owner, signal)
      : null

  const run = async (mod: VaultModule) => {
    // Close is cleanup and must remain available after the request was
    // withdrawn; it only drops the opaque renderer binding.
    if (operation === 'close') {
      return (await forwardVault(mod, 'close')) ?? mod.closePreviewVaultBinding({ ...scope, target })
    }

    // A cancelled or stopped request may settle while the lazy module is
    // loading. Never let that delayed load reach the guest page.
    if (signal.aborted || (sessionId && deps.sessionInterrupted(sessionId))) {
      return { error: 'The preview vault action was interrupted.', success: false as const }
    }

    if (operation === 'open') {
      return isSessionActive()
        ? ((await forwardVault(mod, 'open')) ?? mod.openPreviewVaultBinding(scope, owner))
        : VAULT_SESSION_CHANGED
    }

    if (operation !== 'evaluate') {
      return { error: 'The preview vault operation is invalid.', success: false as const }
    }

    // The agent's turn keeps its tab: a closed or taken-back one refuses here,
    // before any window is asked. A session-less (user) fill names its tab
    // through its binding and is never an agent request.
    const refusal = sessionId ? resolveAgentPreviewTab(owner)?.refusal : undefined

    if (refusal) {
      return { error: refusal, success: false as const }
    }

    // The local binding re-checks isSessionActive itself; the forwarded path
    // cannot, so gate here before reaching across to the pop-out.
    if (sessionId && forwards(mod, 'evaluate') && !isSessionActive()) {
      return VAULT_SESSION_CHANGED
    }

    return (
      (await forwardVault(mod, 'evaluate')) ??
      mod.evaluatePreviewVaultBinding({ ...scope, expression, isSessionActive, signal, target })
    )
  }

  void loadPreviewVault()
    .then(run)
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
      stopWatch()
      releasePreviewTyping(request.id, signal)
    })
}

const previewAct: Handler = ctx => {
  // drive_preview tool: click/type/scroll/press inside the guest page. Active
  // session only: a background turn (including one in a tile this window hosts)
  // must never reach into the page the user is working in (desktop AGENTS.md:
  // offer, don't hijack). Window ownership is settled by WINDOW_OWNED_REQUESTS
  // before this runs, so a refusal here reaches the tool instead of stalling it.
  const { isActiveSession, request, sessionId } = ctx
  const p = request.params

  if (str(p.action) === 'vault') {
    previewVault(ctx)

    return
  }

  if (!isActiveSession) {
    answerValue(request, {
      error: 'The in-app browser only takes actions in the session the user is looking at.',
      success: false
    })

    return
  }

  // The agent drives ITS session's page: with a tile focused, the primary's
  // agent must not reach into the tile's tabs (#73890). A delegated worker
  // (a lane) drives only the tab it opened.
  const owner = previewOwnerFor(sessionId, str(p.lane))

  // The keystroke loop has to be able to stop when this request is withdrawn
  // (tool timeout or turn interrupt).
  const signal = trackPreviewTyping(request.id)
  const stopWatch = watchInterrupt(ctx)

  const action = {
    allowShortcut: p.allow_shortcut === true,
    amount: p.amount as never,
    key: p.key as never,
    kind: (str(p.action) || '') as never,
    max: p.max as never,
    ref: p.ref as never,
    selector: p.selector as never,
    submit: p.submit as never,
    text: p.text as never,
    to: p.to as PreviewActAction['to']
  }

  void (async () => {
    try {
      // A closed or taken-back tab refuses before any window is asked.
      const refusal = resolveAgentPreviewTab(owner)?.refusal

      if (refusal) {
        answerValue(request, { error: refusal, success: false })

        return
      }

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

      const runEngine = await loadPreviewEngine()

      answerValue(request, await runEngine(action, signal, owner))
    } catch (error) {
      answerValue(request, { error: error instanceof Error ? error.message : String(error), success: false })
    } finally {
      stopWatch()
      releasePreviewTyping(request.id, signal)
    }
  })()
}

export const PREVIEW_REQUEST_HANDLERS: Record<string, Handler> = {
  'preview.act': previewAct,
  'preview.read': previewRead
}
