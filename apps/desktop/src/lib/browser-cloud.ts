import type {
  DesktopCloudAgentSignInResult,
  DesktopCloudDiscoverResult,
  DesktopCloudStatus,
  HermesApiRequest
} from '@/global'
import { signInSavedConnection } from '@/lib/browser-saved-connection-oauth'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { createCloudMachinesClient } from '@/lib/cloud-machines-client'

type Api = <T>(request: HermesApiRequest) => Promise<T>

/**
 * Hermes Cloud for the Webapp. Native Desktop lists cloud agents through its own portal browser
 * session; a browser tab has none, so the gateway serving it asks Nous Portal with its own sign-in
 * (`GET /api/cloud/agents`). Signing in to one agent is the serving gateway's saved-connection
 * OAuth, the flow Settings ▸ Gateway already runs here. `machines` is the renderer's REST client
 * over the serving gateway, which holds the Nous accounts and saves their machines.
 */
export function createBrowserCloudBridge({
  api,
  relays
}: {
  api: Api
  relays: BrowserSavedConnections | null
}): Window['hermesDesktop']['cloud'] {
  const status = async (): Promise<DesktopCloudStatus> => {
    const portal = await api<{ logged_in?: boolean; portal_url?: string }>({ path: '/api/portal' })

    return { portalBaseUrl: portal.portal_url || '', signedIn: Boolean(portal.logged_in) }
  }

  return {
    machines: createCloudMachinesClient({ api }),
    status,
    // The install signs in to Nous Portal from Settings ▸ Providers; a browser tab cannot run it here.
    login: async () => ({ ...(await status()), ok: false }),
    logout: async () => ({ ...(await status()), ok: false }),
    // No browser sign-in runs from a tab, so there is none to cancel or link to.
    cancelLogin: async () => ({ cancelled: false }),
    loginUrl: async () => ({ url: null }),
    discover: (org?: string) =>
      api<DesktopCloudDiscoverResult>({
        path: `/api/cloud/agents${org ? `?org=${encodeURIComponent(org)}` : ''}`,
        timeoutMs: 30_000
      }),
    agentSignIn: async (dashboardUrl: string): Promise<DesktopCloudAgentSignInResult> => {
      if (!relays) {
        return { baseUrl: dashboardUrl, connected: false }
      }

      const label = new URL(dashboardUrl).hostname.split('.')[0] || 'Hermes Cloud'
      const result = await signInSavedConnection(api, relays, dashboardUrl, { kind: 'cloud', label })

      return { baseUrl: dashboardUrl, connected: result.connected, connectionId: result.connectionId }
    }
  }
}
