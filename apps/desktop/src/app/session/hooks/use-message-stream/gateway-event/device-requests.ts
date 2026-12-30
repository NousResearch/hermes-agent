import {
  agentUserDeviceMode,
  DEVICE_NOT_ASKED,
  DEVICE_NOT_THIS,
  DEVICE_REFUSED,
  requestUserDeviceAgent,
  type UserDeviceAgent,
  type UserDeviceAnswer
} from '@hermes/shared'

import type { ScopedServerRequest } from '@/store/gateway'
import { forgetServerRequest, hasOpenServerRequest, rememberServerRequest } from '@/store/server-requests'
import { isThisDevice, loadUserDevice, parkDeviceConsent, userDeviceBridge } from '@/store/user-device'

import { declineIfSessionStopped, type Handler, markNeedsInput, str } from './server-request-context'

/**
 * The `device.*` server requests: a remote agent acting on this computer. Electron main judges
 * every one (that agent's mode, grant, device id); this module relays them with the agent each
 * came from (its connection and profile). Whether a command may run was already settled by the
 * backend's command approvals. A request naming another device id is declined (4404) — it was meant
 * for the window of another computer that declared on the same session.
 */

type Bridge = NonNullable<ReturnType<typeof userDeviceBridge>>

function relay<T extends object>(request: ScopedServerRequest, answer: UserDeviceAnswer<T>) {
  if (answer.ok) {
    request.respond(Object.fromEntries(Object.entries(answer.result)))
  } else {
    request.fail(answer.code, answer.message)
  }
}

/** The bridge when this request is for this computer; otherwise the request is answered with the refusal. */
async function bridgeFor(request: ScopedServerRequest): Promise<Bridge | null> {
  const bridge = userDeviceBridge()

  if (!bridge) {
    request.fail(DEVICE_REFUSED, 'Execution on this computer is only available in the Hermes Desktop app.')

    return null
  }

  await loadUserDevice()

  if (!isThisDevice(request.params.device_id)) {
    request.fail(DEVICE_NOT_THIS, 'This window is a different device.')

    return null
  }

  return bridge
}

// SAFETY (all four): the backend builds these params from tui_gateway/contracts/server_requests.py; main re-validates.
const params = <T>(request: ScopedServerRequest) => request.params as unknown as T

/**
 * The agent a request is from: the connection it arrived on and the profile its backend named
 * (`params.profile`). Never the request's display profile: on the shared primary socket that is the
 * agent on screen, and a background agent's request would borrow its setting.
 */
const agentOf = (request: ScopedServerRequest): UserDeviceAgent => ({
  ...requestUserDeviceAgent(request.connectionId, request.params),
  ...request.deviceTarget // Light: the saved gateway its socket dialled, whatever the route names now
})

const relayed =
  (call: (bridge: Bridge, request: ScopedServerRequest) => Promise<UserDeviceAnswer<object>>): Handler =>
  ({ request }) => {
    void bridgeFor(request).then(async bridge => {
      if (bridge) {
        relay(request, await call(bridge, request))
      }
    })
  }

/**
 * Main answers at once (Off: denied, On: a grant). An agent the user has not answered for yet parks the
 * first-use card in its chat instead (store/user-device.ts answers it). A chat stopped, or a request
 * withdrawn, while the bridge round trips were out never receives the grant: its tool must not start after Stop.
 */
const deviceAuthorize: Handler = ctx => {
  const { request } = ctx

  if (declineIfSessionStopped(ctx)) {
    return
  }

  // Open before the bridge round trips, so a `request.cancel` during them forgets it.
  rememberServerRequest(request)

  const gone = () => {
    if (!hasOpenServerRequest(request.id)) {
      return true
    }

    if (declineIfSessionStopped(ctx)) {
      forgetServerRequest(request.id)

      return true
    }

    return false
  }

  void bridgeFor(request)
    .then(async bridge => {
      if (!bridge) {
        forgetServerRequest(request.id)

        return
      }

      if (gone()) {
        return
      }

      const state = await loadUserDevice()

      if (gone()) {
        return
      }

      const agent = agentOf(request)
      const unset = state !== null && agentUserDeviceMode(state, agent) === 'unset'

      // Light asks main first: a chat still on the gateway its connection named before is refused without a card.
      if (!unset || state.boundToGateway) {
        const answer = await bridge.authorize(params(request), agent)

        if (gone()) {
          return
        }

        if (!answer.ok || answer.result.reason !== DEVICE_NOT_ASKED) {
          forgetServerRequest(request.id)
          relay(request, answer)

          return
        }
      }

      parkDeviceConsent({
        agent,
        gone,
        params: params(request),
        requestId: request.id,
        sessionId: ctx.sessionId,
        settled: () => {
          if (ctx.sessionId) {
            ctx.deps.updateSessionState(ctx.sessionId, session => ({ ...session, needsInput: false }))
          }
        },
        summary: str(request.params.summary)
      })
      markNeedsInput(ctx)
    })
    .catch((error: unknown) => {
      // Main could not read what it judges by. The agent is told now, not left waiting out its deadline.
      if (!gone()) {
        forgetServerRequest(request.id)
        request.fail(DEVICE_REFUSED, error instanceof Error ? error.message : String(error))
      }
    })
}

export const DEVICE_REQUEST_HANDLERS: Record<string, Handler> = {
  'device.authorize': deviceAuthorize,
  'device.cancel': relayed((bridge, request) => bridge.cancel(params(request), agentOf(request))),
  'device.exec': relayed((bridge, request) => bridge.exec(params(request), agentOf(request))),
  'device.release': relayed((bridge, request) => bridge.release(params(request), agentOf(request)))
}
