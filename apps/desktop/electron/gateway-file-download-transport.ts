import http from 'node:http'
import https from 'node:https'

import { downloadAgentFor } from './api-transport'
import type {
  GatewayDownloadResponse,
  GatewayFileSaveContext,
  GatewayFileSaveDeps,
  GatewayFileSaveResult
} from './gateway-file-download'
import { destroyStalledBody, finalizeGatewayDownload, type StallWatchableBody } from './gateway-file-download'
import { DEFAULT_FETCH_TIMEOUT_MS, resolveTimeoutMs } from './hardening'
import { authProxySignInRequiredError } from './oauth-session-response'

export interface GatewayDownloadOptions {
  bearer?: string
  /** Auth-proxy mode: a 3xx redirect is the proxy sign-in bounce, not an unexpected redirect. */
  proxySession?: boolean
  /** The remote connection's own headers (an access-proxy service token, say); the credential wins a clash. */
  remoteHeaders?: Record<string, string>
  timeoutMs?: number
  /** Idle deadline for a body being read (reset per chunk); defaults to the fetch timeout. */
  bodyIdleTimeoutMs?: number
}

function bodyIdleMs(options: GatewayDownloadOptions): number {
  return resolveTimeoutMs(options.bodyIdleTimeoutMs, DEFAULT_FETCH_TIMEOUT_MS)
}

function downloadUrl(url: string): URL {
  let parsed: URL

  try {
    parsed = new URL(url)
  } catch (error) {
    throw new Error(`Invalid URL: ${error instanceof Error ? error.message : String(error)}`)
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported Hermes backend URL protocol: ${parsed.protocol}`)
  }

  return parsed
}

export function downloadViaTokenToFile(
  url: string,
  token: null | string,
  context: GatewayFileSaveContext,
  deps: GatewayFileSaveDeps,
  options: GatewayDownloadOptions = {}
): Promise<GatewayFileSaveResult> {
  return new Promise((resolve: (result: GatewayFileSaveResult) => void, reject: (error: Error) => void): void => {
    const parsed: URL = downloadUrl(url)
    const client: typeof http | typeof https = parsed.protocol === 'https:' ? https : http
    const timeoutMs: number = resolveTimeoutMs(options.timeoutMs, DEFAULT_FETCH_TIMEOUT_MS)

    const request: http.ClientRequest = client.request(
      parsed,
      {
        agent: downloadAgentFor(parsed.protocol),
        method: 'GET',
        headers: {
          ...options.remoteHeaders,
          ...(options.bearer
            ? { Authorization: `Bearer ${options.bearer}` }
            : token
              ? { 'X-Hermes-Session-Token': token }
              : {})
        }
      },
      (response: http.IncomingMessage): void => {
        // Headers end the connection deadline, not the user's save-dialog time;
        // a body that then stops arriving mid-read is bounded by the idle deadline.
        request.setTimeout(0)

        // Node does not follow redirects, so a 3xx body is an access proxy's page, never the file.
        if (response.statusCode && response.statusCode >= 300 && response.statusCode < 400) {
          request.destroy()
          reject(
            options.proxySession
              ? authProxySignInRequiredError(response.statusCode)
              : new Error(`Unexpected download redirect (${response.statusCode})`)
          )

          return
        }

        destroyStalledBody(response, bodyIdleMs(options))
        void finalizeGatewayDownload(
          response,
          context,
          (): void => {
            request.destroy()
          },
          deps
        ).then(resolve, reject)
      }
    )

    request.on('error', reject)
    request.setTimeout(timeoutMs, (): void => {
      request.destroy(new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`))
    })
    request.end()
  })
}

export interface GatewayOauthDownloadRequest {
  on(event: 'response', listener: (response: GatewayDownloadResponse) => void): void
  on(event: 'error', listener: (error: Error) => void): void
  on(event: 'redirect', listener: (statusCode: number, method: string, redirectUrl: string) => void): void
  abort(): void
  end(): void
}

export interface GatewayOauthRequestOptions<S> {
  method: 'GET'
  url: string
  session: S
  useSessionCookies: true
  redirect: 'manual'
}

export interface GatewayOauthDownloadDeps<S> extends GatewayFileSaveDeps {
  getSession: (url: string) => S | null
  request: (options: GatewayOauthRequestOptions<S>) => GatewayOauthDownloadRequest
}

export function downloadViaOauthSessionToFile<S>(
  url: string,
  context: GatewayFileSaveContext,
  deps: GatewayOauthDownloadDeps<S>,
  options: GatewayDownloadOptions = {}
): Promise<GatewayFileSaveResult> {
  return new Promise((resolve: (result: GatewayFileSaveResult) => void, reject: (error: Error) => void): void => {
    const session: S | null = deps.getSession(url)

    if (!session) {
      throw new Error('OAuth session partition is unavailable.')
    }

    downloadUrl(url)
    const timeoutMs: number = resolveTimeoutMs(options.timeoutMs, DEFAULT_FETCH_TIMEOUT_MS)

    const request: GatewayOauthDownloadRequest = deps.request({
      method: 'GET',
      url,
      session,
      useSessionCookies: true,
      redirect: 'manual'
    })

    let settled: boolean = false

    const timer: ReturnType<typeof setTimeout> = setTimeout((): void => {
      if (settled) {
        return
      }

      settled = true
      request.abort()
      reject(new Error(`Timed out connecting to Hermes backend after ${timeoutMs}ms`))
    }, timeoutMs)

    request.on('response', (response: GatewayDownloadResponse): void => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)

      // Electron net's IncomingMessage is a Readable: bound a stalled body the same way.
      if (typeof (response as Partial<StallWatchableBody>).destroy === 'function') {
        destroyStalledBody(response as unknown as StallWatchableBody, bodyIdleMs(options))
      }

      void finalizeGatewayDownload(
        response,
        context,
        (): void => {
          request.abort()
        },
        deps
      ).then(resolve, reject)
    })
    // Like the token transport: a proxy that answers expired cookies with a sign-in redirect would
    // otherwise end on its HTML login page, which the save dialog would write as the file.
    request.on('redirect', (statusCode: number): void => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      request.abort()
      reject(
        options.proxySession
          ? authProxySignInRequiredError(statusCode)
          : new Error(`Unexpected download redirect (${statusCode})`)
      )
    })
    request.on('error', (error: Error): void => {
      if (settled) {
        return
      }

      settled = true
      clearTimeout(timer)
      reject(error)
    })
    request.end()
  })
}
