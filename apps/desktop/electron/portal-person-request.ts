import { type JsonCacheValue, readStatusCode } from './api-transport'
import type { PortalGrantsDeps } from './portal-grants'
import type { PortalGrantPermissions } from './portal-grants-types'

/** A change to the person's own rules for connected apps. What it leaves out stays as the Portal has it. */
export interface PortalRulesWrite {
  scope: 'member'
  expectedRevision: string
  connectors?: string[]
  disabledConnectors?: string[]
  tools?: { [connector: string]: string[] }
}

export type PortalRequestOptions =
  | { method: 'DELETE' | 'GET' }
  | { body: PortalRulesWrite | { permissions: PortalGrantPermissions }; method: 'PUT' }

export interface PortalPersonDeps extends Pick<PortalGrantsDeps, 'accessToken' | 'portalBaseUrl'> {
  request: (url: string, options: PortalRequestOptions & { bearer: string }) => Promise<JsonCacheValue>
}

/** One Portal request on the person's login, renewed once if the Portal refuses it. Null: no login is left. */
export function createPersonRequest(deps: PortalPersonDeps) {
  return async (path: string, options: PortalRequestOptions): Promise<null | { answer: JsonCacheValue }> => {
    const bearer = await deps.accessToken()

    if (!bearer) {
      return null
    }

    const attempt = (token: string) => deps.request(deps.portalBaseUrl() + path, { ...options, bearer: token })

    try {
      return { answer: await attempt(bearer) }
    } catch (error) {
      if (readStatusCode(error) !== 401) {
        throw error
      }
    }

    const renewed = await deps.accessToken({ forceRefresh: true, rejectedAccessToken: bearer })

    return renewed && renewed !== bearer ? { answer: await attempt(renewed) } : null
  }
}
