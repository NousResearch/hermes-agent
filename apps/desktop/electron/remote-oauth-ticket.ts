import { makeNousCloudBackendDownError } from './backend-health'
import { isCloudMachineNotRunning, isCloudSignInRequired } from './cloud-auth-errors'
import { gatewayTicketFailure, gatewayTicketTransportMessage, isCookieAuthMode } from './connection-config'
import { oauthTicketFailureAuthMessage } from './native-auth-decisions'

interface RemoteOauthTicketDeps {
  hasNativeSession: (baseUrl: string) => boolean
  mintGatewayWsTicket: (baseUrl: string, headers: Record<string, string>) => Promise<string>
}

// Roster dials use this same mint path before readiness; the ordinary 10s
// deadline can discard a healthy cookie-auth source while its cold session warms.
export function rosterSourceEnumerationTimeoutMs(connection: { kind?: string; authMode?: string }): number {
  return (connection.kind === 'remote' || connection.kind === 'cloud') && isCookieAuthMode(connection.authMode)
    ? 30_000
    : 10_000
}

export async function resolveRemoteOauthTicket(
  baseUrl: string,
  headers: Record<string, string>,
  deps: RemoteOauthTicketDeps
): Promise<string> {
  // The mint is authoritative: a cold cookie partition may not yet report a
  // session. Snapshot native state only for copy; a rejected mint can erase it.
  const hadNativeSession = deps.hasNativeSession(baseUrl)

  try {
    return await deps.mintGatewayWsTicket(baseUrl, headers)
  } catch (error) {
    // A Cloud machine's refused Nous login reaches the renderer as itself (the one sign-in prompt),
    // never reworded as a hand-added gateway's own "not signed in"; a stopped one, never as a
    // "could not reach" the renderer would wait out as a cold start.
    if (isCloudSignInRequired(error) || isCloudMachineNotRunning(error)) {
      throw error
    }

    // Transport faults keep one headline ("could not reach") but the copy now
    // names the actual failure class — timeout/DNS vs connection refused vs
    // an HTTP fault — so fleet logs stop hiding three different upstream
    // causes behind one sentence (#98647).
    throw (
      makeNousCloudBackendDownError(baseUrl, error) ??
      gatewayTicketFailure(error, oauthTicketFailureAuthMessage(hadNativeSession), gatewayTicketTransportMessage(error))
    )
  }
}

export async function withRosterEnumerationDeadline<T>(work: Promise<T>, timeoutMs: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | null = null

  try {
    return await Promise.race([
      work,
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error('roster enumeration timed out')), timeoutMs)
      })
    ])
  } finally {
    if (timer !== null) {
      clearTimeout(timer)
    }
  }
}
