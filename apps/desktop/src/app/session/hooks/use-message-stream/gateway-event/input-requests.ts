import type { CardUpdatePayload, ConnectionUpdatePayload, GatewayEvent } from '@hermes/shared'

import { applyAccountConnectionUpdate } from '@/app/capabilities/connectors/data/account-operations'
import { abortPreviewTyping } from '@/app/chat/right-rail/preview-typing-abort'
import { pendingClarifyToolPayload } from '@/app/session/hooks/use-session-actions/restore-pending-clarify'
import { abortPluginRequest } from '@/contrib/plugin-requests'
import { translateNow } from '@/i18n'
import { settlePendingClarifyToolCall, textPart } from '@/lib/chat-messages'
import { $cards, closeCardRequest, isCardSettled, updateCard } from '@/store/cards'
import { $clarifyRequests, clearClarifyRequest } from '@/store/clarify'
import { notify } from '@/store/notifications'
import {
  $secretRequests,
  $sudoRequests,
  $vaultCodeRequests,
  $vaultSaveLoginRequests,
  $vaultUnlockRequests,
  accessTarget,
  type ApprovalRequest,
  clearApprovalRequest,
  clearSecretRequest,
  clearSudoRequest,
  clearVaultCodeRequest,
  clearVaultSaveLoginRequest,
  clearVaultUnlockRequest,
  networkTarget,
  networkTargetName,
  sessionApprovalRequests,
  withSpaceRuns
} from '@/store/prompts'
import { requestRoute, SAFETY_SETTINGS_ROUTE } from '@/store/recovery-requests'
import {
  dropReplacedCards,
  releasedCard,
  type ReleasedOperation,
  releasedRequest
} from '@/store/released-connection-card'
import { forgetServerRequest } from '@/store/server-requests'
import { clearSetupBeat } from '@/store/setup-beat'
import { clearThemePick } from '@/store/theme-pick'
import { clearDeviceConsent } from '@/store/user-device'

import { openCardRequest } from './card-request'
import type { GatewayEventContext } from './types'

/** Settings → Safety, where `approvals.timeout` lives (settings/constants.ts). */

// A timed-out new-job card says the job was not created, not that a command did not run.
const TIMED_OUT_LINE_KEYS: Partial<Record<string, string>> = {
  schedule: 'assistant.approval.schedule.timedOutSystemLine',
  schedule_edit: 'assistant.approval.schedule.editTimedOutSystemLine'
}

const timedOutLine = (kind?: string): string =>
  translateNow((kind && TIMED_OUT_LINE_KEYS[kind]) || 'assistant.approval.timedOutSystemLine')

type ConnectionUpdateEvent = GatewayEvent<'connection.update'> & {
  payload: ConnectionUpdatePayload
}
type CardUpdateEvent = GatewayEvent<'card.update'> & {
  payload: CardUpdatePayload
}

/** Opens a connection operation. A gateway with cards sends it too, naming the card it repeats. */
const isReleasedRequestEvent = (event: GatewayEvent): event is GatewayEvent & { payload: ReleasedOperation } =>
  String(event.type) === 'connection.request' && event.payload !== undefined

const isCardUpdateEvent = (event: GatewayEvent): event is CardUpdateEvent =>
  event.type === 'card.update' && event.payload !== undefined

const isConnectionUpdateEvent = (event: GatewayEvent): event is ConnectionUpdateEvent =>
  event.type === 'connection.update' && event.payload !== undefined

/** `approval.settled` / `clarify.settled {prompt_id}`: take down the card
 *  parked under that server request id. A `card.update` says how a chat card ended.
 *  Returns false for other events. */
function handlePromptSettledEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId } = ctx

  if (event.type !== 'approval.settled' && event.type !== 'clarify.settled') {
    return handleCardUpdateEvent(ctx)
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
    clearApprovalRequest(sessionId, approval.requestId)
  }

  return true
}

function moveCard({ deps, sessionId }: GatewayEventContext, update: CardUpdatePayload): void {
  if (sessionId && updateCard(sessionId, update) && isCardSettled(update)) {
    deps.updateSessionState(sessionId, state => ({
      ...state,
      needsInput: false
    }))
  }
}

function handleCardUpdateEvent(ctx: GatewayEventContext): boolean {
  if (!isCardUpdateEvent(ctx.event)) {
    return false
  }

  moveCard(ctx, ctx.event.payload)

  return true
}

/** The chat's connection operation as a gateway released before the card protocol sends it. */
function handleReleasedConnection(ctx: GatewayEventContext, operation: ReleasedOperation): void {
  const { deps, sessionId } = ctx

  if (!sessionId || operation.card_id || (deps.sessionInterrupted(sessionId) && !operation.settled)) {
    return
  }

  const card = releasedCard(operation, sessionId)
  const opens = isReleasedRequestEvent(ctx.event)

  // Such a gateway also reports on an operation it never asked about, or one a newer request replaced.
  if (!opens && !$cards.get()[card.card_id]) {
    return
  }

  if (operation.settled) {
    moveCard(ctx, card)
  } else {
    if (opens) {
      dropReplacedCards(card)
    }

    openCardRequest(deps, sessionId, releasedRequest(operation, sessionId), card)
  }
}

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

/** The blocking-input family arrives as server→client REQUESTS (see
 *  `server-requests.ts`); the one EVENT in the family is `request.cancel`, the
 *  backend withdrawing an open request (timeout / interrupt / session close):
 *  tear down whichever parked card carries that id. Cancel is request-correlated:
 *  a delayed cancel for an older prompt must not erase a newer one the same
 *  session raised. */
export function handleInputRequestEvent(ctx: GatewayEventContext): boolean {
  const { deps, event, payload, sessionId, occurredAt } = ctx

  if (isReleasedRequestEvent(event)) {
    handleReleasedConnection(ctx, event.payload)

    return true
  }

  if (isConnectionUpdateEvent(event)) {
    if (event.payload.owner.type === 'account') {
      applyAccountConnectionUpdate(event.payload)
    } else {
      handleReleasedConnection(ctx, event.payload)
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

    if (sessionId && request) {
      deps.updateSessionState(sessionId, state => {
        const projection = settlePendingClarifyToolCall(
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
    clearApprovalRequest(sessionId, approval.requestId)

    // The Run/Reject bar vanishing is the only thing the user would otherwise
    // see; the tool row then shows a model-facing "BLOCKED" result. Say what
    // happened in human terms and point at the setting that controls the wait.
    if (payload?.reason === 'timeout' && sessionId) {
      const { action, line } = approvalTimeoutNotice(approval)

      deps.flushQueuedDeltas(sessionId)
      deps.updateSessionState(sessionId, state => ({
        ...state,
        messages: [
          ...state.messages,
          { id: `approval-timeout-${id}`, role: 'system', parts: [textPart(line, occurredAt)], timestamp: occurredAt }
        ]
      }))
      notify({
        kind: 'warning',
        message: line,
        action
      })
    }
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
  // The first-use card clears its chat's needs-input mark itself, and a chat card's `card.update` does.
  if (clearDeviceConsent(requestId) || closeCardRequest(requestId)) {
    return
  }

  if (sessionId && (clearThemePick(requestId, sessionId) || clearSetupBeat(requestId, sessionId))) {
    deps.updateSessionState(sessionId, state => ({ ...state, needsInput: false }))
  }
}
