import type { ConnectionRequestPayload, ConnectionUpdatePayload, GatewayEvent } from '@hermes/shared'

import { applyAccountConnectionUpdate } from '@/app/capabilities/connectors/data/account-operations'
import { abortPreviewTyping } from '@/app/chat/right-rail/preview-typing-abort'
import { pendingClarifyToolPayload } from '@/app/session/hooks/use-session-actions/restore-pending-clarify'
import { connectionRequestToolPayload } from '@/app/session/hooks/use-session-actions/restore-pending-connection'
import { abortPluginRequest } from '@/contrib/plugin-requests'
import { translateNow } from '@/i18n'
import { settlePendingClarifyToolCall, textPart } from '@/lib/chat-messages'
import { $clarifyRequests, clearClarifyRequest } from '@/store/clarify'
import {
  type ConnectionRequest,
  hasConnectionRequest,
  normalizeConnectionRequest,
  setConnectionRequest,
  updateConnectionRequest
} from '@/store/connection-request'
import { dispatchNativeNotification } from '@/store/native-notifications'
import { notify } from '@/store/notifications'
import {
  $secretRequests,
  $sudoRequests,
  $vaultCodeRequests,
  $vaultSaveLoginRequests,
  $vaultUnlockRequests,
  accessTarget,
  type ApprovalRequest,
  clearSecretRequest,
  clearSudoRequest,
  clearVaultCodeRequest,
  clearVaultSaveLoginRequest,
  clearVaultUnlockRequest,
  hasBlockingPromptRequest,
  networkTarget,
  networkTargetName,
  sessionApprovalRequests,
  withdrawApprovalRequest,
  withSpaceRuns
} from '@/store/prompts'
import { requestRoute, SAFETY_SETTINGS_ROUTE } from '@/store/recovery-requests'
import { forgetServerRequest } from '@/store/server-requests'
import { clearSetupBeat } from '@/store/setup-beat'
import { clearThemePick } from '@/store/theme-pick'
import { clearDeviceConsent } from '@/store/user-device'

import type { GatewayEventContext } from './types'

/** Settings → Safety, where `approvals.timeout` lives (settings/constants.ts). */

// A timed-out new-job card says the job was not created, not that a command did not run.
const TIMED_OUT_LINE_KEYS: Partial<Record<string, string>> = {
  schedule: 'assistant.approval.schedule.timedOutSystemLine',
  schedule_edit: 'assistant.approval.schedule.editTimedOutSystemLine',
  spend: 'assistant.approval.spend.timedOutSystemLine'
}

const timedOutLine = (kind?: string): string =>
  translateNow((kind && TIMED_OUT_LINE_KEYS[kind]) || 'assistant.approval.timedOutSystemLine')

type ConnectionRequestEvent = GatewayEvent<'connection.request'> & { payload: ConnectionRequestPayload }
type ConnectionUpdateEvent = GatewayEvent<'connection.update'> & { payload: ConnectionUpdatePayload }

const isConnectionRequestEvent = (event: GatewayEvent): event is ConnectionRequestEvent =>
  event.type === 'connection.request' && event.payload !== undefined

const isConnectionUpdateEvent = (event: GatewayEvent): event is ConnectionUpdateEvent =>
  event.type === 'connection.update' && event.payload !== undefined

/** `approval.settled` / `clarify.settled {prompt_id}`: take down the card
 *  parked under that server request id. Returns false for other events. */
function handlePromptSettledEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId } = ctx

  if (event.type !== 'approval.settled' && event.type !== 'clarify.settled') {
    return false
  }

  const promptId = (payload as { prompt_id?: unknown } | undefined)?.prompt_id

  if (typeof promptId !== 'string' || !promptId) {
    return true
  }

  forgetServerRequest(promptId)
  const key = sessionId ?? ''

  if (event.type === 'clarify.settled') {
    if ($clarifyRequests.get()[key]?.requestId === promptId) {
      clearClarifyRequest(promptId, sessionId)

      if (sessionId) {
        deps.updateSessionState(sessionId, state => ({ ...state, needsInput: false }))
      }
    }

    return true
  }

  const approval = sessionApprovalRequests(sessionId ?? null)
    .get()
    .find(request => request.serverRequestId === promptId)

  if (approval) {
    withdrawApproval(ctx, approval, promptId)
  }

  return true
}

// A display card has no targets to name.
const connectionRequestNoticeBody = (request: ConnectionRequest): string =>
  request.targets.map(target => target.name).join(', ') || translateNow('connectors.title')

/** What a withdrawn approval leaves in the chat on timeout: the line, and the toast's button.
 *  A folder or site card says what was not granted. Its sender owns the wait, so its toast has
 *  no button to the approval timeout setting. */
function approvalTimeoutNotice(approval: ApprovalRequest) {
  const access = accessTarget(approval)
  const network = networkTarget(approval)

  const notGranted = access
    ? translateNow('assistant.approval.access.timedOut', withSpaceRuns(access.path))
    : network
      ? translateNow('assistant.approval.network.timedOut', withSpaceRuns(networkTargetName(network)))
      : null

  return {
    action: notGranted
      ? undefined
      : {
          label: translateNow('assistant.approval.openSafetySettings'),
          onClick: () => requestRoute(SAFETY_SETTINGS_ROUTE)
        },
    line: notGranted ?? timedOutLine(approval.kind)
  }
}

/** Take down the card of an approval that ended without this window's answer. The card vanishing is
 *  the only thing the user would otherwise see after a timeout: say what happened in the chat, and
 *  point at the setting that controls the wait. */
function withdrawApproval(ctx: GatewayEventContext, approval: ApprovalRequest, id: string): void {
  const { deps, occurredAt, payload, sessionId } = ctx

  withdrawApprovalRequest(sessionId, approval.requestId)

  if (!sessionId) {
    return
  }

  if ((payload as { reason?: unknown } | undefined)?.reason === 'timeout') {
    const { action, line } = approvalTimeoutNotice(approval)

    deps.flushQueuedDeltas(sessionId)
    deps.updateSessionState(sessionId, state => ({
      ...state,
      messages: [
        ...state.messages,
        { id: `approval-timeout-${id}`, role: 'system', parts: [textPart(line, occurredAt)], timestamp: occurredAt }
      ]
    }))
    notify({ kind: 'warning', message: line, action })
  }

  // Another request in this chat still needs the user: its mark stays.
  if (!hasBlockingPromptRequest(sessionId) && !$clarifyRequests.get()[sessionId] && !hasConnectionRequest(sessionId)) {
    deps.updateSessionState(sessionId, state => ({ ...state, needsInput: false }))
  }
}

/** The blocking-input family arrives as server→client REQUESTS (see
 *  `server-requests.ts`); the one EVENT in the family is `request.cancel`, the
 *  backend withdrawing an open request (timeout / interrupt / session close):
 *  tear down whichever parked card carries that id. Cancel is request-correlated:
 *  a delayed cancel for an older prompt must not erase a newer one the same
 *  session raised. */
export function handleInputRequestEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, occurredAt } = ctx

  if (isConnectionRequestEvent(event)) {
    // An interrupted/deleted session's runtime has no turn left to consent to a
    // connection; the backend withdraws its request on the same boundary. Drop
    // the frame rather than parking a stale consent card (#75587).
    if (sessionId && deps.sessionInterrupted(sessionId)) {
      return true
    }

    // Park per-session and upsert a stable tool row so the card renders even if tool.start was missed.
    const request = normalizeConnectionRequest(event.payload, sessionId ?? null)

    if (request) {
      setConnectionRequest(request)

      if (sessionId) {
        deps.upsertToolCall(sessionId, connectionRequestToolPayload(request), 'running')
        deps.updateSessionState(sessionId, state => ({ ...state, needsInput: true }))
      }

      dispatchNativeNotification({
        body: connectionRequestNoticeBody(request),
        kind: 'input',
        sessionId,
        title: translateNow('notifications.native.inputTitle')
      })
    }

    return true
  }

  if (isConnectionUpdateEvent(event)) {
    if (event.payload.owner.type === 'account') {
      applyAccountConnectionUpdate(event.payload)

      return true
    }

    updateConnectionRequest(sessionId ?? null, event.payload)

    if (event.payload.settled && sessionId) {
      deps.updateSessionState(sessionId, state => ({ ...state, needsInput: false }))
    }

    return true
  }

  // Canonical gateways settle a shared prompt with `approval.settled` /
  // `clarify.settled {prompt_id}` once ANY attached viewer answered it (or the
  // turn ended). The prompt id is the server request id this window parked the
  // card under. Only the parked card comes down: the answer itself reaches the
  // transcript through the tool's own completion, so no "skipped" projection.
  if (handlePromptSettledEvent(ctx)) {
    return true
  }

  if (event.type !== 'request.cancel') {
    return false
  }

  const id = typeof payload?.id === 'string' ? payload.id : ''

  if (!id) {
    return true
  }

  // preview.act has no card. A timeout or interrupt still has to stop keystrokes
  // already queued for that type.
  abortPreviewTyping(id, typeof payload?.reason === 'string' ? payload.reason : 'interrupted')
  abortPluginRequest(id)

  forgetServerRequest(id)

  const key = sessionId ?? ''

  if ($clarifyRequests.get()[key]?.requestId === id) {
    const request = $clarifyRequests.get()[key]

    clearClarifyRequest(id, sessionId)

    // 'resolved' means another attached client answered this request; the
    // authoritative result arrives as tool.complete, so the pending part must
    // stay open rather than be stamped cancelled/unanswered by the settle below.
    const answeredElsewhere = payload?.reason === 'resolved'

    if (sessionId && request) {
      deps.updateSessionState(sessionId, state => {
        const projection = answeredElsewhere
          ? { messages: state.messages, streamId: null }
          : settlePendingClarifyToolCall(
              state.messages,
              pendingClarifyToolPayload(request),
              state.busy,
              occurredAt
            )

        return {
          ...state,
          messages: projection.messages,
          needsInput: false,
          streamId: state.busy ? (projection.streamId ?? state.streamId) : null
        }
      })
    }

    return true
  }

  const approval = sessionApprovalRequests(sessionId ?? null)
    .get()
    .find(request => request.serverRequestId === id)

  if (approval) {
    withdrawApproval(ctx, approval, id)
  } else {
    cancelParkedCredentialRequest(ctx, key, id)
  }

  return true
}

/** Withdraw the sudo / secret / vault / setup card parked under `id`, first match wins. */
function cancelParkedCredentialRequest(ctx: GatewayEventContext, key: string, id: string): void {
  const { sessionId } = ctx

  if ($sudoRequests.get()[key]?.requestId === id) {
    clearSudoRequest(sessionId, id)
  } else if ($sudoRequests.get()['']?.requestId === id) {
    clearSudoRequest(null, id) // the app-level Bot Screen install card: not owned by any chat
  } else if ($secretRequests.get()[key]?.requestId === id) {
    clearSecretRequest(sessionId, id)
  } else if ($vaultCodeRequests.get()[key]?.requestId === id) {
    clearVaultCodeRequest(sessionId, id)
  } else if ($vaultSaveLoginRequests.get()[key]?.requestId === id) {
    clearVaultSaveLoginRequest(sessionId, id)
  } else if ($vaultUnlockRequests.get()[key]?.requestId === id) {
    clearVaultUnlockRequest(sessionId, id)
  } else {
    clearParkedCard(ctx, id)
  }
}

function clearParkedCard({ deps, sessionId }: GatewayEventContext, requestId: string) {
  // The first-use card clears its chat's needs-input mark itself.
  if (clearDeviceConsent(requestId)) {
    return
  }

  if (sessionId && (clearThemePick(requestId, sessionId) || clearSetupBeat(requestId, sessionId))) {
    deps.updateSessionState(sessionId, state => ({ ...state, needsInput: false }))
  }
}
