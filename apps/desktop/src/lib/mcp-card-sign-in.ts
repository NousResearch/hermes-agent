import { type ConnectionSignInResult, jsonRpcErrorReason, LOCAL_CONNECTION_ID } from '@hermes/shared'

import { translateNow } from '@/i18n'
import {
  $connectionRequests,
  type ConnectionOwner,
  type ConnectionRequest,
  type ConnectionTarget
} from '@/store/connection-request'
import { requestGatewayForAgent } from '@/store/gateway'

import { isMissingRpcMethod } from './gateway-rpc'
import { backendOnThisMachine, type CardSignIn, McpOAuthCancelled } from './mcp-dashboard-oauth'
import { completeMcpOAuth, isLoopbackHost } from './mcp-oauth-host'
import { isBrowserHostedDesktop } from './platform'

// The newest sign-in per card row. A second click replaces the link, so the first one stops waiting.
const newest = new Map<string, symbol>()

const liveTarget = (request: ConnectionRequest, name: string): ConnectionTarget | undefined => {
  const live = $connectionRequests.get()[request.sessionId ?? '']

  return live?.opId === request.opId && !live.settled ? live.targets.find(target => target.name === name) : undefined
}

/** Ask the card's own operation for a link whose redirect reaches this client. */
async function cardSignIn(
  owner: ConnectionOwner,
  request: ConnectionRequest,
  target: ConnectionTarget,
  clientRedirectUri?: string
): ReturnType<CardSignIn['start']> {
  let reply: ConnectionSignInResult

  try {
    reply = await requestGatewayForAgent<ConnectionSignInResult>(
      owner.connectionId,
      owner.profile,
      'connection.sign_in',
      {
        name: target.name,
        op_id: request.opId,
        owner: { session_id: request.sessionId, type: 'session' },
        ...(clientRedirectUri ? { client_redirect_uri: clientRedirectUri } : {})
      },
      60_000
    )
  } catch (error) {
    const noAddress = jsonRpcErrorReason(error) === 'NO_PUBLIC_ADDRESS'

    if (!noAddress && !isMissingRpcMethod(error)) {
      throw error
    }

    // A browser on the gateway's own machine reaches the listener the card's link already names.
    if (
      isBrowserHostedDesktop() &&
      isLoopbackHost(window.location.hostname) &&
      (!owner.connectionId || owner.connectionId === LOCAL_CONNECTION_ID)
    ) {
      return { authUrl: target.connectUrl, flowId: null }
    }

    throw new Error(translateNow(`assistant.mcpSetup.${noAddress ? 'signInNoAddress' : 'signInGatewayOld'}`))
  }

  // No link: the row connected with a saved sign-in, or failed, and says so itself.
  if (!reply.connect_url) {
    throw new McpOAuthCancelled()
  }

  return { authUrl: reply.connect_url, flowId: reply.flow_id ?? null }
}

/** The card's sign-in button. A gateway on this device receives the redirect itself, so its link just opens.
 *  Any other gateway runs the Connections page's flow on the card's operation. Resolves to why it could not
 *  work, or null; the row's own state says the rest. `onLink` runs once the link is made, long before the
 *  user is done. Runs outside the component: the chat may be left. */
export async function signInFromCard(
  owner: ConnectionOwner | null,
  request: ConnectionRequest,
  target: ConnectionTarget,
  onLink: () => void = () => {}
): Promise<null | string> {
  // Webapp: no await before the flow opens its tab, or the browser no longer counts it as the user's click.
  if (!owner || (!isBrowserHostedDesktop() && (await backendOnThisMachine(scopeOf(owner))))) {
    if (target.connectUrl) {
      await window.hermesDesktop.openExternal(target.connectUrl)
    }

    return null
  }

  const key = `${request.opId}\n${target.name}`
  const attempt = Symbol(key)
  newest.set(key, attempt)

  try {
    await completeMcpOAuth({
      cancelled: () => newest.get(key) !== attempt || liveTarget(request, target.name)?.state !== 'initiated',
      card: {
        start: async clientRedirectUri => {
          const link = await cardSignIn(owner, request, target, clientRedirectUri)
          onLink()

          return link
        }
      },
      profile: scopeOf(owner),
      serverName: target.name
    })
    // The gateway has it: let the card read the outcome now instead of at its next tick.
    await requestGatewayForAgent(owner.connectionId, owner.profile, 'connectors.operation.wake', {
      op_id: request.opId,
      owner: { session_id: request.sessionId, type: 'session' }
    }).catch(() => {})

    return null
  } catch (error) {
    return error instanceof McpOAuthCancelled ? null : error instanceof Error ? error.message : String(error)
  } finally {
    if (newest.get(key) === attempt) {
      newest.delete(key)
    }
  }
}

const scopeOf = (owner: ConnectionOwner) => ({
  profile: owner.profile,
  ...(owner.connectionId ? { connectionId: owner.connectionId } : {})
})

/** Why a row is not connected, in plain words where the gateway's text is a protocol code. */
export function signInFailureText(detail: string): string {
  if (/access_denied/i.test(detail)) {
    return translateNow('assistant.mcpSetup.signInDeclined')
  }

  return /timed out waiting for .*callback|timeout waiting for oauth callback|not finished in time/i.test(detail)
    ? translateNow('assistant.mcpSetup.signInTimedOut')
    : detail
}
