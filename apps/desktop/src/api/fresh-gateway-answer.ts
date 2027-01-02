import { isGatewayReauthRequired, isRelayGatewayCloseCode } from '@hermes/shared'

import { openGatewaySocket } from '@/api/canonical-protocol'

// A mint that fails this late ran into its own deadline: nobody answered it either.
const SLOW_MINT_MS = 4_000

/** Resolves on the socket's first sign of an answer: `open`/`message`, or a handshake the other side ended. */
function socketAnswers(socket: WebSocket, on: 'message' | 'open', signal: AbortSignal): Promise<boolean> {
  return new Promise<boolean>(resolve => {
    socket.addEventListener(on, () => resolve(true))
    // A refused or failed handshake. A relay that cannot reach the gateway behind it answers for
    // itself, not for that gateway.
    socket.addEventListener('close', event => resolve(!isRelayGatewayCloseCode(event.code)))
    signal.addEventListener('abort', () => resolve(false), { once: true })
  }).finally(() => socket.close())
}

/**
 * Whether the gateway at *dialedUrl* answers a NEW connection (`FreshAnswer`). Both steps are WebSocket
 * dials: Chromium never reuses a pooled connection for one, so a dead keep-alive cannot pose as a silent
 * gateway, and they take the very route the app's own socket takes (tunnel, proxy, Webapp origin).
 *
 * `reachable` dials the public health path, which every gateway refuses as a socket, with no credential.
 * `session` opens the session socket itself on a fresh ticket (*mint*) and waits for the gateway's first
 * frame, because a relay in front of a stuck gateway answers everything else on its own.
 */
export async function freshGatewayAnswer(
  step: 'reachable' | 'session',
  signal: AbortSignal,
  dialedUrl: string,
  mint: () => Promise<string>
): Promise<boolean> {
  if (step === 'reachable') {
    const url = new URL(dialedUrl)
    url.pathname = url.pathname.replace(/\/ws$/, '/health')
    url.search = ''

    return socketAnswers(new WebSocket(url.toString()), 'open', signal)
  }

  const startedAt = Date.now()

  try {
    const url = await mint()

    return !signal.aborted && (await socketAnswers(openGatewaySocket(url), 'message', signal))
  } catch (error) {
    return isGatewayReauthRequired(error) || Date.now() - startedAt < SLOW_MINT_MS
  }
}
