import type http from 'node:http'

import { joinBackendApiUrl } from './backend-api-url'
import type { RegistryBackendRequestScope } from './connection-config'
import { downloadViaTokenToFile as downloadViaNativeGatewayToFile } from './gateway-download-transport'
import {
  finalizeGatewayDownload,
  type GatewayDownloadRequest,
  type GatewayFileSaveContext,
  type GatewayFileSaveDeps,
  type GatewayFileSaveResult
} from './gateway-file-download'
import {
  downloadViaOauthSessionToFile,
  downloadViaTokenToFile,
  type GatewayOauthDownloadDeps
} from './gateway-file-download-transport'
import type { GatewayEndpoint } from './local-gateway'
import { requestWithOauthFallback } from './oauth-rest-request'

export interface GatewayFileConnection extends RegistryBackendRequestScope {
  gatewayEndpoint?: GatewayEndpoint
  authMode?: 'native' | 'oauth' | 'token'
  baseUrl: string
  token?: null | string
}

interface GatewayDownloaderDeps<S> {
  ensureNativeAccessToken: (baseUrl: string) => Promise<null | string>
  getSession: GatewayOauthDownloadDeps<S>['getSession']
  headersFor: (url: string) => Record<string, string>
  request: GatewayOauthDownloadDeps<S>['request']
}

export type GatewayDownloader = (
  connection: GatewayFileConnection,
  requestPath: string,
  context: GatewayFileSaveContext,
  deps: GatewayFileSaveDeps,
  request?: GatewayDownloadRequest
) => Promise<GatewayFileSaveResult>

/** Save one gateway response to a local file, signed the way *connection* signs its REST requests. */
export function createGatewayDownloader<S>({
  ensureNativeAccessToken,
  getSession,
  headersFor,
  request: oauthRequest
}: GatewayDownloaderDeps<S>): GatewayDownloader {
  return async (connection, requestPath, context, deps, request = {}) => {
    const url = joinBackendApiUrl(connection.baseUrl, requestPath)

    if (connection.authMode === 'oauth') {
      return requestWithOauthFallback(connection.baseUrl, {
        ensureNativeAccessToken,
        requestWithBearer: (bearer: string) =>
          downloadViaTokenToFile(url, null, context, deps, { ...request, bearer, remoteHeaders: headersFor(url) }),
        requestWithCookie: () =>
          downloadViaOauthSessionToFile<S>(url, context, { ...deps, getSession, request: oauthRequest }, request)
      })
    }

    // A canonical local gateway authenticates with its native descriptor
    // headers; that transport also retries the connection phase and refuses
    // redirects so a one-use grant never reaches a new target.
    if (connection.gatewayEndpoint) {
      return downloadViaNativeGatewayToFile(
        url,
        connection.token ?? null,
        context,
        (
          response: http.IncomingMessage,
          _statusCode: number,
          _headers: http.IncomingHttpHeaders,
          transport: { abort: () => void }
        ) => finalizeGatewayDownload(response, context, transport.abort, deps),
        { ...request, gatewayDescriptor: connection }
      )
    }

    return downloadViaTokenToFile(url, connection.token ?? null, context, deps, {
      ...request,
      remoteHeaders: headersFor(url)
    })
  }
}
