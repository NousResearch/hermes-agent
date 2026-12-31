import { randomUUID } from 'node:crypto'
import { writeFileSync } from 'node:fs'

import type { ScrollBoxHandle } from '@hermes/ink'
import { evictInkCaches } from '@hermes/ink'
import type { InflightTurn, SessionResumeResult, Usage } from '@hermes/shared/gateway-events'
import type {
  SessionActivateResponse,
  SessionCloseResponse,
  SessionCreateResponse,
  SessionDetachResponse,
  SessionInfo,
  SessionTitleResponse,
  SetupStatusResponse
} from '@hermes/shared/gateway-types'
import { type RefObject, useCallback, useEffect, useMemo, useRef } from 'react'

import { STARTUP_WORKSPACE_CWD } from '../config/env.js'
import { buildSetupRequiredSections, setupRequiredTitle } from '../content/setup.js'
import { introMsg, toTranscriptMessages } from '../domain/messages.js'
import { ZERO } from '../domain/usage.js'
import { type GatewayClient } from '../gatewayClient.js'
import { t } from '../i18n/runtime.js'
import { launchRouteServes, localCreationOptions } from '../launchOptions.js'
import { migratePendingInputs } from '../lib/pendingInputs.js'
import { markSessionPersisted } from '../lib/programResume.js'
import { asRpcResult } from '../lib/rpc.js'
import type { Msg, PanelSection } from '../types.js'

import { noteBackgroundHandoff } from './backgroundSessionNotices.js'
import { applyConnectionRequest, clearConnectionOperation } from './connectionOperationStore.js'
import type { ComposerActions, GatewayRpc, StateSetter } from './interfaces.js'
import { patchOverlayState } from './overlayStore.js'
import { scheduleResumeScrollToBottom } from './sessionResumeView.js'
import { renameCanonicalSession } from './slash/canonicalSessionCommands.js'
import { captureDestination } from './submissionDestination.js'
import { turnController } from './turnController.js'
import { patchTurnState } from './turnStore.js'
import { getUiState, patchUiState } from './uiStore.js'
import { describeCredentialWarning, describeRpcError } from './userMessages.js'

export { refreshSessionView, scheduleResumeScrollToBottom } from './sessionResumeView.js'

const usageFrom = (info: null | SessionInfo): Usage => (info?.usage ? { ...ZERO, ...info.usage } : ZERO)

const statusFromLiveSession = (status?: string, running = false) => {
  if (status === 'waiting') {
    return t('session.status.waitingForInput')
  }

  if (status === 'starting') {
    return t('session.status.startingAgent')
  }

  return running || status === 'working' ? 'running…' : 'ready'
}

/** The status once a switch or /new failed and the view stays on its session, which may be mid-turn. */
const keptViewStatus = () => statusFromLiveSession(undefined, getUiState().busy)

/** Session-start notices, in their original order: credential, config, then the caller's message. */
const reportNewSessionNotices = (info: null | SessionInfo, msg: string | undefined, sys: (text: string) => void) => {
  if (info?.credential_warning) {
    sys(`warning: ${describeCredentialWarning(info.credential_warning)}`)
  }

  if (info?.config_warning) {
    sys(`warning: ${info.config_warning}`)
  }

  if (msg) {
    sys(msg)
  }
}

// Session id -> the storage cause once one of its replies was not saved (message.complete). Kept
// for the process so a later write of the same session (reconnect, resume) still carries it.
const unsavedCauses = new Map<string, string>()

// `unsaved` reaches the shell epilogue, which then offers no resume command that would come back
// without that reply.
export const writeActiveSessionFile = (
  sessionId: null | string,
  file = process.env.HERMES_TUI_ACTIVE_SESSION_FILE,
  unsaved: null | string = null
) => {
  if (!sessionId) {
    return
  }

  if (unsaved) {
    unsavedCauses.set(sessionId, unsaved)
  }

  const cause = unsavedCauses.get(sessionId)

  if (!file) {
    return
  }

  try {
    writeFileSync(file, JSON.stringify(cause ? { session_id: sessionId, unsaved: cause } : { session_id: sessionId }), {
      mode: 0o600
    })
  } catch {
    // Best-effort shell epilogue hint only; never break live session changes.
  }
}

export const liveSessionInflightMessages = (inflight?: null | InflightTurn): Msg[] => {
  const user = String(inflight?.user ?? '').trim()

  return user
    ? toTranscriptMessages([
        {
          role: 'user',
          text: user,
          ...(inflight?.display_kind ? { display_kind: inflight.display_kind } : {}),
          ...(inflight?.display_metadata ? { display_metadata: inflight.display_metadata } : {})
        }
      ])
    : []
}

export const hydrateLiveSessionInflight = (inflight?: null | InflightTurn) => {
  const assistant = String(inflight?.assistant ?? '')

  if (!assistant && !inflight?.streaming) {
    return
  }

  turnController.hydrateStreamingText(assistant)
}

export const signalFreshSessionBoundary = (
  previousSid: null | string,
  nextSid: null | string,
  onFreshSessionStarted?: (sessionId: string) => void
) => {
  if (!previousSid || !nextSid || previousSid === nextSid || !onFreshSessionStarted) {
    return false
  }

  onFreshSessionStarted(nextSid)

  return true
}

const trimTail = (items: Msg[]) => {
  const q = [...items]

  while (q.at(-1)?.role === 'assistant' || q.at(-1)?.role === 'tool') {
    q.pop()
  }

  if (q.at(-1)?.role === 'user') {
    q.pop()
  }

  return q
}

type CanonicalEndReason = 'tui_close' | 'tui_shutdown'

export interface UseSessionLifecycleOptions {
  colsRef: { current: number }
  composerActions: ComposerActions
  gw: GatewayClient
  onFreshSessionStarted?: (sessionId: string) => void
  panel: (title: string, sections: PanelSection[]) => void
  rpc: GatewayRpc
  scrollRef: RefObject<null | ScrollBoxHandle>
  setHistoryItems: StateSetter<Msg[]>
  setLastUserMsg: StateSetter<string>
  setSessionStartedAt: StateSetter<number>
  setStickyPrompt: StateSetter<string>
  setVoiceProcessing: StateSetter<boolean>
  setVoiceRecording: StateSetter<boolean>
  sys: (text: string) => void
}

/** The subscription a view hands back when it leaves *sid*. A session left mid-turn while it stays
 * live (`/new`, the switcher) keeps working in the background and keeps this view's subscription:
 * the owner asks its questions (clarify, sudo, secret, vault) only while a viewer is attached and
 * settles them as unanswered otherwise, so they must stay routed here until the user answers. */
function releasedOnLeave(sid: null | string, held: Map<string, string>, staysLive: boolean): string | undefined {
  if (!sid) {
    return undefined
  }

  if (staysLive && getUiState().busy) {
    noteBackgroundHandoff(sid)

    return undefined
  }

  return held.get(sid)
}

export function useSessionLifecycle(opts: UseSessionLifecycleOptions) {
  const {
    colsRef,
    composerActions,
    gw,
    onFreshSessionStarted,
    panel,
    rpc,
    scrollRef,
    setHistoryItems,
    setLastUserMsg,
    setSessionStartedAt,
    setStickyPrompt,
    setVoiceProcessing,
    setVoiceRecording,
    sys
  } = opts

  // Plugin on_session_finalize text comes back on the close result and is shown as system lines (never a
  // model turn). `deferMessages`: the caller resets the transcript next and shows them itself afterwards.
  // A canonical session is the gateway's: the view detaches, it never closes the owner's session.
  // Legacy closes run one at a time: a quick second /new must not close the first /new's replacement
  // before the predecessor's reset toward it has been validated.
  const legacyCloseChain = useRef<Promise<unknown>>(Promise.resolve())

  const closeSession = useCallback(
    (targetSid?: null | string, deferMessages = false, resetToSessionId?: string) => {
      if (!targetSid || gw.isCanonical) {
        return Promise.resolve(null)
      }

      const plain = () => rpc<SessionCloseResponse>('session.close', { session_id: targetSid })

      // /new names its replacement. A backend that predates the field (or refuses this replacement)
      // still gets a plain close, so the predecessor never stays open behind the switch.
      const linked = () =>
        gw
          .request<SessionCloseResponse>('session.close', { reset_to_session_id: resetToSessionId, session_id: targetSid })
          .then(raw => asRpcResult<SessionCloseResponse>(raw))
          .catch(() => null)
          .then(result => result ?? plain())

      const run = legacyCloseChain.current.then(resetToSessionId ? linked : plain)
      legacyCloseChain.current = run.catch(() => null)

      return run.then(closed => {
        if (!deferMessages) {
          closed?.messages?.forEach(message => sys(message))
        }

        return closed
      })
    },
    [gw, rpc, sys]
  )

  const cancelResumeScrollRef = useRef<null | (() => void)>(null)
  const attachmentFlight = useRef(0)
  const pendingAttachments = useRef(new Set<number>())
  const canonicalSubscriptions = useRef(new Map<string, string>())
  const canonicalDetachFlights = useRef(new Map<string, Promise<void>>())
  const staleAttachments = useRef(new Map<string, { session_id: string; subscription_id: string }>())

  // `endReason`: main's `session.close` stamp for a view this TUI closes for good (`tui_close` on /new or
  // a resume switch, `tui_shutdown` on exit); the owner applies it once no other viewer remains.
  // The one path that sends `session.detach`: it serializes detaches per session (flight tracking) and
  // forgets the subscription only while it is still the one this view holds. Resolves the owner's
  // reply, or null when nothing was sent; a failed RPC resolves null unless `surfaceErrors` asks for
  // the rejection (the switcher's close reports it; background detaches never do). `onlyIfHeld`: when
  // its turn in the flight comes, send only if this view still holds that subscription (a close that
  // queued behind another close of the same row has nothing left to end).
  const detachCanonical = useCallback(
    (
      sessionId?: null | string,
      subscriptionId?: null | string,
      endReason?: CanonicalEndReason,
      {
        onlyIfHeld = false,
        resetTo,
        surfaceErrors = false
      }: { onlyIfHeld?: boolean; resetTo?: string; surfaceErrors?: boolean } = {}
    ): Promise<null | SessionDetachResponse> => {
      if (!gw.isCanonical || !sessionId || !subscriptionId) {
        return Promise.resolve(null)
      }

      const params = {
        session_id: sessionId,
        subscription_id: subscriptionId,
        ...(endReason ? { end_reason: endReason } : {})
      }

      const plain = () => rpc<SessionDetachResponse>('session.detach', params)

      // /new names its replacement; a gateway that predates (or refuses) the field still gets the
      // plain closing detach, so the predecessor is never left held behind the switch.
      const send = (): Promise<null | SessionDetachResponse> =>
        endReason && resetTo
          ? gw
              .request<SessionDetachResponse>('session.detach', { ...params, reset_to_session_id: resetTo })
              .then(raw => asRpcResult<SessionDetachResponse>(raw))
              .catch(() => null)
              .then(result => result ?? plain())
          : plain()

      const detach = (): Promise<null | SessionDetachResponse> =>
        onlyIfHeld && canonicalSubscriptions.current.get(sessionId) !== subscriptionId
          ? Promise.resolve(null)
          : send().then(raw => {
              const result = asRpcResult<SessionDetachResponse>(raw)

              if (result?.detached && canonicalSubscriptions.current.get(sessionId) === subscriptionId) {
                canonicalSubscriptions.current.delete(sessionId)
              }

              return result
            })

      const previous = canonicalDetachFlights.current.get(sessionId)
      const run = previous ? previous.then(detach) : detach()

      const pending: Promise<void> = run.then(
        () => undefined,
        () => undefined
      )

      canonicalDetachFlights.current.set(sessionId, pending)
      void pending.then(() => {
        if (canonicalDetachFlights.current.get(sessionId) === pending) {
          canonicalDetachFlights.current.delete(sessionId)
        }
      })

      return surfaceErrors ? run : run.catch(() => null)
    },
    [gw, rpc]
  )

  // Exit (`/quit`, Ctrl+D): main's sidecar stamped every session it held `tui_shutdown` at shutdown.
  const closeForExit = useCallback(async () => {
    const open = [...canonicalSubscriptions.current.entries()]

    await Promise.all(open.map(([sessionId, subscriptionId]) => detachCanonical(sessionId, subscriptionId, 'tui_shutdown')))
  }, [detachCanonical])

  // The Ink session switcher's `^d` close of a live row. On the legacy transport it is main's
  // `session.close`; on a canonical gateway that method is not in the contract (-32601), so the view
  // can only drop its own hold with main's `tui_close` stamp: the owner ends the idle local session
  // once the last viewer leaves, which is what takes the row out of the live feed.
  const closeLiveView = useCallback(
    async (targetSid: string): Promise<null | SessionCloseResponse> => {
      if (!gw.isCanonical) {
        const closed = await rpc<SessionCloseResponse>('session.close', { session_id: targetSid })

        closed?.messages?.forEach(message => sys(message))

        return closed
      }

      // An in-flight detach for this row (a resume switch, /new) wins: this view no longer holds it.
      await canonicalDetachFlights.current.get(targetSid)

      const subscriptionId = canonicalSubscriptions.current.get(targetSid)

      if (!subscriptionId) {
        // A live row this view holds nothing for is not ours to end (another viewer's session, or an
        // ownerless row the gateway kept): nothing is sent, and the caller reports no close at all.
        return null
      }

      const result = await detachCanonical(targetSid, subscriptionId, 'tui_close', {
        onlyIfHeld: true,
        surfaceErrors: true
      })

      if (!result?.detached) {
        // The subscription was already stale: main had dropped this view's hold, so nothing was closed.
        return null
      }

      return { closed: true }
    },
    [detachCanonical, gw.isCanonical, rpc, sys]
  )

  const disposeStaleAttachments = useCallback(() => {
    // In-flight attaches can share a token before either result is adopted.
    // Decide disposal only after their handlers have adopted (or refused) it.
    if (pendingAttachments.current.size) {
      return
    }

    const stale = [...staleAttachments.current.values()]
    staleAttachments.current.clear()

    for (const result of stale) {
      if (canonicalSubscriptions.current.get(result.session_id) !== result.subscription_id) {
        detachCanonical(result.session_id, result.subscription_id)
      }
    }
  }, [detachCanonical])

  const finishAttachment = useCallback(
    (flight: number) => {
      pendingAttachments.current.delete(flight)
      disposeStaleAttachments()
    },
    [disposeStaleAttachments]
  )

  const discardStaleAttachment = useCallback(
    (result?: null | { session_id: string; subscription_id?: string }) => {
      if (result?.subscription_id) {
        staleAttachments.current.set(JSON.stringify([result.session_id, result.subscription_id]), {
          session_id: result.session_id,
          subscription_id: result.subscription_id
        })
      }

      disposeStaleAttachments()
    },
    [disposeStaleAttachments]
  )

  const adoptAttachment = useCallback(
    (
      result: { session_id: string; subscription_id?: string },
      previousSid?: null | string,
      previousSubscription?: null | string,
      closePrevious = false,
      resetPrevious = false
    ) => {
      if (!gw.isCanonical || !result.subscription_id) {
        return
      }

      canonicalSubscriptions.current.set(result.session_id, result.subscription_id)

      if (
        previousSid &&
        previousSubscription &&
        (previousSid !== result.session_id || previousSubscription !== result.subscription_id)
      ) {
        const closing = closePrevious && previousSid !== result.session_id

        // Only /new is a reset; a resume switch or the switcher's close ends the row without one.
        void detachCanonical(previousSid, previousSubscription, closing ? 'tui_close' : undefined, {
          resetTo: closing && resetPrevious ? result.session_id : undefined
        })
      }
    },
    [detachCanonical, gw.isCanonical]
  )

  // A /new superseded after its create: its replacement is nobody's. Canonical drops the hold; legacy
  // closes it (no reset) instead of leaking a live session.
  const discardStaleReplacement = useCallback(
    (result: null | SessionCreateResponse) => {
      discardStaleAttachment(result)

      if (result && !gw.isCanonical) {
        void closeSession(result.session_id, true)
      }
    },
    [closeSession, discardStaleAttachment, gw.isCanonical]
  )

  const resetSession = useCallback(() => {
    cancelResumeScrollRef.current?.()
    cancelResumeScrollRef.current = null
    turnController.fullReset()
    setVoiceRecording(false)
    setVoiceProcessing(false)
    patchUiState({ bgTasks: new Set(), info: null, sid: null, storedSid: null, usage: ZERO })
    setHistoryItems([])
    setLastUserMsg('')
    setStickyPrompt('')
    composerActions.setComposerTokens([])
    // Half-prune: new session has new keys, but keep a warm pool in case
    // the user resumes back to the prior session.
    evictInkCaches('half')
  }, [composerActions, setHistoryItems, setLastUserMsg, setStickyPrompt, setVoiceProcessing, setVoiceRecording])

  useEffect(
    () => () => {
      attachmentFlight.current++
      cancelResumeScrollRef.current?.()
      cancelResumeScrollRef.current = null
    },
    []
  )

  const resetVisibleHistory = useCallback(
    (info: null | SessionInfo = null) => {
      turnController.idle()
      turnController.clearReasoning()
      turnController.turnTools = []
      turnController.persistedToolLabels.clear()

      setHistoryItems(info ? [introMsg(info)] : [])
      setStickyPrompt('')
      setLastUserMsg('')
      composerActions.setComposerTokens([])
      patchTurnState({ activity: [] })
      patchUiState({ info, usage: usageFrom(info) })
    },
    [composerActions, setHistoryItems, setLastUserMsg, setStickyPrompt]
  )

  const startNewSession = useCallback(
    async (msg?: string, title?: string, keepCurrent = false) => {
      const flight = ++attachmentFlight.current
      const previousSid = getUiState().sid
      const previousSubscription = releasedOnLeave(previousSid, canonicalSubscriptions.current, keepCurrent)
      pendingAttachments.current.add(flight)

      try {
        const setup = await rpc<SetupStatusResponse>('setup.status', {})

        const ready =
          setup?.provider_configured !== false || (gw.isCanonical && (await launchRouteServes(rpc)))

        if (flight !== attachmentFlight.current) {
          return null
        }

        if (!ready) {
          panel(setupRequiredTitle(), buildSetupRequiredSections())
          patchUiState({ status: t('session.status.setupRequired') })

          return null
        }

        // HERMES_TUI_CWD is the dashboard-picked workspace: an explicit cwd on
        // session.create on both transports, so /new stays in that workspace.
        const workspaceCwd = STARTUP_WORKSPACE_CWD ? { cwd: STARTUP_WORKSPACE_CWD } : {}

        const r = await rpc<SessionCreateResponse>(
          'session.create',
          gw.isCanonical
            ? { request_id: randomUUID(), ...localCreationOptions(), ...workspaceCwd }
            : { cols: colsRef.current, ...workspaceCwd }
        )

        if (flight !== attachmentFlight.current) {
          discardStaleReplacement(r)

          return null
        }

        if (!r) {
          patchUiState({ status: keptViewStatus() })

          return null
        }

        // The durable id lives on the create result; the lazy-create `info` does
        // not carry it, and session.resume / the exit epilogue need the stored id.
        const storedSid = r.stored_session_id || r.info?.stored_session_id || r.session_id
        const info = r.info ? { ...r.info, stored_session_id: storedSid } : null
        const requestedTitle = title?.trim() ?? ''

        resetSession()
        setSessionStartedAt(Date.now())

        writeActiveSessionFile(storedSid)
        patchUiState({
          gatewayConnected: true,
          info,
          sid: r.session_id,
          status: gw.isCanonical || info?.version ? 'ready' : t('session.status.startingAgent'),
          storedSid,
          usage: usageFrom(info)
        })

        if (info) {
          setHistoryItems([introMsg(info)])
        }

        reportNewSessionNotices(info, msg, sys)

        // Legacy /new links both live records, closing the predecessor only after the replacement is
        // adopted: a slow finalize must not drop the replacement's session.info meanwhile. Plain
        // create/resume and keepCurrent open another conversation without resetting the predecessor.
        const closed = keepCurrent ? null : await closeSession(previousSid, true, r.session_id)

        // After the reset above, so the closed session's plugin messages stay visible.
        if (getUiState().sid === r.session_id) {
          closed?.messages?.forEach(message => sys(message))
        }

        if (requestedTitle) {
          ;(gw.isCanonical
            ? renameCanonicalSession(gw, r.session_id, requestedTitle).then(title =>
                title === undefined ? null : ({ title } as SessionTitleResponse)
              )
            : rpc<SessionTitleResponse>('session.title', { session_id: r.session_id, title: requestedTitle })
          )
            .then(result => {
              if (!result || getUiState().sid !== r.session_id) {
                return
              }

              const nextTitle = (result.title ?? requestedTitle).trim()
              const suffix = result.pending ? t('session.lifecycle.titleQueuedSuffix') : ''
              patchUiState({ sessionTitle: nextTitle })
              sys(`${t('session.lifecycle.sessionTitleSet', nextTitle)}${suffix}`)
            })
            .catch((err: unknown) => {
              if (getUiState().sid !== r.session_id) {
                return
              }

              sys(`warning: ${t('session.lifecycle.failedToSetTitle', describeRpcError(err))}`)
            })
        }

        signalFreshSessionBoundary(previousSid, r.session_id, onFreshSessionStarted)
        // Main closed the previous session here (`closeSession` → `tui_close`) unless kept live.
        adoptAttachment(r, previousSid, previousSubscription, !keepCurrent, !keepCurrent)

        return r.session_id
      } finally {
        finishAttachment(flight)
      }
    },
    [
      adoptAttachment,
      closeSession,
      colsRef,
      discardStaleReplacement,
      finishAttachment,
      gw,
      onFreshSessionStarted,
      panel,
      resetSession,
      rpc,
      setHistoryItems,
      setSessionStartedAt,
      sys
    ]
  )

  const newSession = useCallback(
    (msg?: string, title?: string) => startNewSession(msg, title, false),
    [startNewSession]
  )

  const newLiveSession = useCallback(
    (msg = t('session.lifecycle.newLiveSessionStarted'), title?: string) => {
      patchOverlayState({ sessions: false })

      return startNewSession(msg, title, true)
    },
    [startNewSession]
  )

  const activateLiveSession = useCallback(
    (id: string) => {
      const flight = ++attachmentFlight.current
      pendingAttachments.current.add(flight)
      const previousSid = getUiState().sid
      const previousSubscription = releasedOnLeave(previousSid, canonicalSubscriptions.current, previousSid !== id)
      patchOverlayState({ sessions: false })
      patchUiState({ status: t('session.status.switchingSession') })
      // The card belongs to the session being left; the activated one answers with its own.
      clearConnectionOperation()

      const pendingDetach = canonicalDetachFlights.current.get(id)
      const hold = gw.holdAttach?.(id) ?? null

      const request = pendingDetach
        ? pendingDetach.then(() =>
            flight === attachmentFlight.current
              ? gw.request<SessionActivateResponse>('session.activate', { session_id: id })
              : null
          )
        : gw.request<SessionActivateResponse>('session.activate', { session_id: id })

      request
        .then(raw => {
          const r = asRpcResult<SessionActivateResponse>(raw)

          if (flight !== attachmentFlight.current) {
            discardStaleAttachment(r)

            return
          }

          if (!r) {
            sys(`error: ${t('session.common.invalidResponse', 'session.activate')}`)

            return patchUiState({ status: keptViewStatus() })
          }

          // Agent-less (lazy) activations answer with `_fallback_session_info`, which
          // has no stored_session_id; the durable id is the response's session_key
          // (canonical snapshots carry it as stored_session_id).
          const storedSid = r.session_key || r.stored_session_id || r.info?.stored_session_id || r.session_id
          const info = r.info ? { ...r.info, stored_session_id: storedSid } : null
          const running = Boolean(r.running || r.status === 'working' || r.status === 'waiting')

          resetSession()
          setSessionStartedAt(r.started_at ? r.started_at * 1000 : Date.now())
          const transcript = [...toTranscriptMessages(r.messages), ...liveSessionInflightMessages(r.inflight)]
          setHistoryItems(info ? [introMsg(info), ...transcript] : transcript)
          writeActiveSessionFile(storedSid)
          patchUiState({
            busy: running,
            gatewayConnected: true,
            info,
            sid: r.session_id,
            status: statusFromLiveSession(r.status, running),
            storedSid,
            usage: usageFrom(info)
          })
          // resetSession dropped the previous session's controls; the snapshot's
          // still-pending approval/clarify prompts are the only way they come back.
          gw.hydrateSharedPrompts?.(r)
          hydrateLiveSessionInflight(r.inflight)
          gw.settleAttach?.(hold, r)

          if (r.pending_connection) {
            applyConnectionRequest(r.pending_connection)
          }

          cancelResumeScrollRef.current?.()
          cancelResumeScrollRef.current = scheduleResumeScrollToBottom(scrollRef)
          adoptAttachment(r, previousSid, previousSubscription)
        })
        .catch((e: Error) => {
          if (flight !== attachmentFlight.current) {
            return
          }

          sys(`error: ${describeRpcError(e)}`)
          patchUiState({ status: keptViewStatus() })
        })
        .finally(() => {
          // A failed or superseded attach releases what it held (no-op after a settled snapshot).
          gw.settleAttach?.(hold)
          finishAttachment(flight)
        })
    },
    [
      adoptAttachment,
      discardStaleAttachment,
      finishAttachment,
      gw,
      resetSession,
      scrollRef,
      setHistoryItems,
      setSessionStartedAt,
      sys
    ]
  )

  // Outcome contract: the bound session id on success, null when the resume
  // was refused or failed (no session bound), undefined when a newer flight
  // superseded this one or the setup-required panel already handled it.
  // Startup callers (gateway.ready) use null to tell a refused explicit
  // --resume apart from a superseded one.
  const resumeById = useCallback(
    (id: string) => {
      const flight = ++attachmentFlight.current
      pendingAttachments.current.add(flight)
      const current = captureDestination()

      const destination =
        current.sid === id || current.storedSid === id ? current : { ...current, sid: id, storedSid: id }

      patchOverlayState({ sessions: false })
      patchUiState({ status: t('session.status.resuming') })

      // The legacy transport builds the resumed agent from the profile's config. On the shared gateway
      // the stored session's frozen policy carries its own route, so only a failed resume asks.
      return (gw.isCanonical ? Promise.resolve(null) : rpc<SetupStatusResponse>('setup.status', {}))
        .then(setup => {
          if (flight !== attachmentFlight.current) {
            return
          }

          if (setup?.provider_configured === false) {
            panel(setupRequiredTitle(), buildSetupRequiredSections())
            patchUiState({ status: t('session.status.setupRequired') })

            return
          }

          const pendingDetach = canonicalDetachFlights.current.get(id)
          const hold = gw.holdAttach?.(id) ?? null

          const request = pendingDetach
            ? pendingDetach.then(() =>
                flight === attachmentFlight.current
                  ? gw.request<SessionResumeResult>('session.resume', { cols: colsRef.current, session_id: id })
                  : null
              )
            : gw.request<SessionResumeResult>('session.resume', { cols: colsRef.current, session_id: id })

          return request
            .then(raw => {
              const r = asRpcResult<SessionResumeResult>(raw)

              if (flight !== attachmentFlight.current) {
                discardStaleAttachment(r)

                return
              }

              if (!r) {
                sys(`error: ${t('session.common.invalidResponse', 'session.resume')}`)
                patchUiState({ status: keptViewStatus() })

                return null
              }

              const storedSid = r.session_key || r.info?.stored_session_id || r.stored_session_id || r.resumed || id
              const info = r.info ? { ...r.info, stored_session_id: storedSid } : null

              const running = Boolean(r.running || r.status === 'working' || r.status === 'waiting')

              // A successful resume authorizes the requested source → canonical
              // successor mapping; ordinary focus changes never migrate input.
              migratePendingInputs(destination, r.session_id, info?.stored_session_id)

              // Whether the view we leave is mid-turn is decided here, at adoption, not when the row was
              // picked: a turn can start while session.resume is in flight. A busy session keeps running
              // in the background with this view's subscription (the owner asks its questions only while
              // a viewer is attached); an idle one is closed as before. Read before resetSession and the
              // patch below replace the view's sid and busy flag.
              const previousSid = getUiState().sid
              const switching = previousSid !== r.session_id
              const closesPrevious = switching && !getUiState().busy
              const previousSubscription = releasedOnLeave(previousSid, canonicalSubscriptions.current, switching)

              resetSession()
              setSessionStartedAt(r.started_at ? r.started_at * 1000 : Date.now())

              const resumed = [...toTranscriptMessages(r.messages), ...liveSessionInflightMessages(r.inflight)]

              setHistoryItems(info ? [introMsg(info), ...resumed] : resumed)
              writeActiveSessionFile(storedSid)

              if (r.messages?.length || r.message_count) {
                markSessionPersisted(storedSid) // stored history (message_count covers a hydrating resume)
              }

              patchUiState({
                busy: running,
                info,
                sid: r.session_id,
                gatewayConnected: true,
                status: statusFromLiveSession(r.status ?? undefined, running),
                storedSid,
                usage: usageFrom(info)
              })
              gw.hydrateSharedPrompts?.(r)
              hydrateLiveSessionInflight(r.inflight)
              gw.settleAttach?.(hold, r)

              if (r.pending_connection) {
                applyConnectionRequest(r.pending_connection)
              } else {
                clearConnectionOperation()
              }

              cancelResumeScrollRef.current?.()
              cancelResumeScrollRef.current = scheduleResumeScrollToBottom(scrollRef)

              if (closesPrevious) {
                void closeSession(previousSid)
              }

              adoptAttachment(r, previousSid, previousSubscription, closesPrevious)

              return r.session_id
            })
            .catch(async (e: Error) => {
              if (flight !== attachmentFlight.current) {
                return
              }

              sys(`error: ${describeRpcError(e)}`)

              const setup = gw.isCanonical ? await rpc<SetupStatusResponse>('setup.status', {}) : null

              if (flight !== attachmentFlight.current) {
                return
              }

              if (setup?.provider_configured === false) {
                panel(setupRequiredTitle(), buildSetupRequiredSections())
                patchUiState({ status: t('session.status.setupRequired') })

                return undefined
              }

              patchUiState({ status: keptViewStatus() })

              return null
            })
            .finally(() => gw.settleAttach?.(hold))
        })
        .finally(() => finishAttachment(flight))
    },
    [
      adoptAttachment,
      closeSession,
      colsRef,
      discardStaleAttachment,
      finishAttachment,
      gw,
      panel,
      resetSession,
      rpc,
      scrollRef,
      setHistoryItems,
      setSessionStartedAt,
      sys
    ]
  )

  const guardBusySessionSwitch = useCallback(
    (what = t('session.lifecycle.switchSessions')) => {
      if (!getUiState().busy) {
        return false
      }

      sys(t('session.lifecycle.interruptBeforeSwitch', what))

      return true
    },
    [sys]
  )

  return useMemo(
    () => ({
      activateLiveSession,
      closeForExit,
      closeLiveView,
      closeSession,
      guardBusySessionSwitch,
      newLiveSession,
      newSession,
      resetSession,
      resetVisibleHistory,
      resumeById,
      trimLastExchange: trimTail
    }),
    [
      activateLiveSession,
      closeForExit,
      closeLiveView,
      closeSession,
      guardBusySessionSwitch,
      newLiveSession,
      newSession,
      resetSession,
      resetVisibleHistory,
      resumeById
    ]
  )
}
