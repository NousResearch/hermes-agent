/**
 * hermes-cloud-runtime.ts
 *
 * Hermes Cloud in the main process, built once by main.ts:
 *
 *   - the system-browser sign-in (client `hermes-desktop`, RFC 8252 loopback + PKCE) whose
 *     desktop token authenticates portal discovery and mints per-agent bearers by RFC 8693
 *     exchange (portal-session.ts, cloud-agent-auth.ts). It serves the `hermes:cloud:*` IPC
 *     (Settings ▸ Backup & Transfer, the boot overlay, hand-saved cloud rows);
 *   - the rows the local gateway saved for its Nous accounts (cloud-gateway-machines.ts),
 *     which mint through that gateway instead;
 *   - `tokenRoute`, the per-URL choice between the two the native-token coordinator uses.
 *
 * `hermes-cloud-agents.json` (userData) keeps the portal-confirmed dashboardUrl → agent
 * bindings of the desktop sign-in.
 */

import fs from 'node:fs'
import path from 'node:path'

import type { IpcMain } from 'electron'

import { createCloudAgentAuth, createCloudAgentRegistry } from './cloud-agent-auth'
import { discoverCloudAgentsWithBearer } from './cloud-discovery'
import {
  type CloudTokenRoute,
  createCloudTokenRouter,
  createGatewayCloudMachines,
  gatewayInstanceKey,
  type LocalGatewayCall
} from './cloud-gateway-machines'
import { cloudMachineLink } from './cloud-machines-types'
import { normalizeRegistry } from './connection-registry'
import { keptOutOfSetup } from './light-cloud-selection'
import type { NativeTokenSet } from './native-oauth'
import { isUserWake } from './oauth-rest-request'
import { createPortalAgentSleep } from './portal-agent-sleep'
import { createPortalSession } from './portal-session'

export interface HermesCloudRuntimeDeps {
  userDataDir: () => string
  portalBaseUrl: () => string
  normalizeUrl: (url: string) => string
  nativeTokens: {
    load: (key: string) => NativeTokenSet | null
    store: (key: string, tokens: NativeTokenSet) => void
    clear: (key: string) => void
    urls: () => string[]
    /** The coordinator's epoch-fenced store/clear, for agent bearers. */
    coordinatedStore: (baseUrl: string, tokens: NativeTokenSet) => void
    coordinatedClear: (baseUrl: string) => void
  }
  postJson: (url: string, body: unknown, options?: any) => Promise<any>
  fetchJson: (url: string, token: null | string, options?: any) => Promise<any>
  openExternal: (url: string) => Promise<void>
  localGateway: () => LocalGatewayCall | null
  /** The running local gateway's descriptor, never starting one; it names the gateway instance
   *  (cloud-gateway-machines.ts `localGatewayInstance`). */
  localGatewayDescriptor?: () => Promise<Parameters<typeof gatewayInstanceKey>[0]>
  /** The local gateway started on demand, for a Cloud row's own dial (cloud-gateway-machines.ts). */
  startLocalGateway?: () => LocalGatewayCall
  /** A roster enumeration deferred a Cloud row while its listing was in flight and that listing
   *  then confirmed the machine awake: the renderer re-enumerates instead of waiting for focus. */
  onDeferredRosterReady?: () => void
  readRegistry: () => { connections?: Array<Record<string, unknown>> }
  log: (line: string) => void
}

export function createHermesCloudRuntime(deps: HermesCloudRuntimeDeps) {
  const portalSession = createPortalSession({
    resolvePortalBaseUrl: deps.portalBaseUrl,
    loadTokens: deps.nativeTokens.load,
    storeTokens: (key, tokens) => deps.nativeTokens.store(deps.normalizeUrl(key), tokens),
    clearTokens: key => deps.nativeTokens.clear(deps.normalizeUrl(key)),
    postJson: (url, body, opts) => deps.postJson(url, body, opts),
    openExternal: url => deps.openExternal(url),
    rememberLog: deps.log,
    // A sign-in as another person or team than the one the agent registry was populated under
    // (persisted, so this also holds across a sign-out) drops the previous principal's bearers.
    onSignedIn: principal => agentAuth.adoptSessionOrg(principal)
  })

  const registryPath = () => path.join(deps.userDataDir(), 'hermes-cloud-agents.json')

  const agentRegistry = createCloudAgentRegistry(
    {
      readText: () => fs.readFileSync(registryPath(), 'utf8'),
      writeText: text => {
        fs.mkdirSync(path.dirname(registryPath()), { recursive: true })
        fs.writeFileSync(registryPath(), text, { mode: 0o600 })
      }
    },
    deps.normalizeUrl
  )

  const discoverRaw = () =>
    discoverCloudAgentsWithBearer({
      portalBaseUrl: deps.portalBaseUrl(),
      getAccessToken: options => portalSession.getPortalAccessToken(options),
      fetchJson: (url, token, options) => deps.fetchJson(url, token, options)
    })

  const agentAuth = createCloudAgentAuth({
    normalizeBaseUrl: deps.normalizeUrl,
    registry: agentRegistry,
    exchangeForAgent: agentId => portalSession.exchangeForAgent(agentId),
    storeAgentTokens: deps.nativeTokens.coordinatedStore,
    clearAgentTokens: deps.nativeTokens.coordinatedClear,
    listStoredTokenUrls: deps.nativeTokens.urls,
    loadStoredTokens: deps.nativeTokens.load,
    clearPortalSession: () => portalSession.logout(),
    discoverAgents: async () => (await discoverRaw()).agents,
    log: deps.log
  })

  // Discovery in the org the desktop token is pinned to; only portal results feed the agent
  // registry, each as an authoritative snapshot (unlisted URLs are dropped).
  async function discover() {
    const ticket = agentAuth.beginDiscovery()
    const result = await discoverRaw()

    if (agentAuth.reconcileDiscovered(result.agents, ticket)) {
      portalAgentSleep.listed(result.agents)
    }

    return {
      ...result,
      agents: result.agents.map(agent => (keptOut(agent) ? { ...agent, keptOut: true as const } : agent))
    }
  }

  /** Whether setup must leave this agent to the user, by the saved list as it is now. */
  function keptOut(agent: { id: string; dashboardUrl: null | string }): boolean {
    return keptOutOfSetup(normalizeRegistry(deps.readRegistry()), agent)
  }

  const gatewayMachines = createGatewayCloudMachines({
    localGateway: deps.localGateway,
    localGatewayInstance: async () => gatewayInstanceKey((await deps.localGatewayDescriptor?.()) ?? null),
    startLocalGateway: deps.startLocalGateway,
    background: () => !isUserWake(),
    rowIdsFor: baseUrl => {
      const url = deps.normalizeUrl(baseUrl)

      // A saved row whose URL no longer parses matches nothing; it never hides the other rows.
      const sameUrl = (entryUrl: unknown) => {
        try {
          return typeof entryUrl === 'string' && deps.normalizeUrl(entryUrl) === url
        } catch {
          return false
        }
      }

      const row = deps
        .readRegistry()
        .connections?.find(entry => cloudMachineLink(entry) !== null && sameUrl(entry.url))

      const link = cloudMachineLink(row)

      return link && { ...link, connectionId: String(row?.id ?? '') }
    },
    normalizeBaseUrl: deps.normalizeUrl,
    ...(deps.onDeferredRosterReady && { onDeferredRosterReady: deps.onDeferredRosterReady }),
    log: deps.log
  })

  const portalAgentSleep = createPortalAgentSleep({
    listAgents: async () => (await discoverRaw()).agents,
    signedIn: () => portalSession.hasLivePortalSession(),
    normalizeUrl: deps.normalizeUrl,
    onLateListing: deps.onDeferredRosterReady,
    log: deps.log
  })

  const machines = {
    ...gatewayMachines,
    shouldDeferRoster: async (row: {
      cloudAccountId?: string
      cloudMachineId?: string
      portalAgentId?: string
      url?: string
    }) =>
      row.portalAgentId && !cloudMachineLink(row)
        ? portalAgentSleep.asleep(row.portalAgentId, row.url)
        : gatewayMachines.shouldDeferRoster(row)
  }

  const tokenRoute = createCloudTokenRouter(machines, {
    isCloudAgentUrl: baseUrl => agentRegistry.agentIdFor(baseUrl) !== null,
    confirmedCloudAgentId: baseUrl => agentAuth.confirmedAgentIdFor(baseUrl),
    isCloudBindingCurrent: (baseUrl, agentId) => agentAuth.isBindingCurrent(baseUrl, agentId),
    exchangeForAgent: agentId => portalSession.exchangeForAgent(agentId),
    hasLivePortalSession: () => portalSession.hasLivePortalSession()
  })

  return { portalSession, agentRegistry, agentAuth, discover, keptOut, machines, tokenRoute, normalizeUrl: deps.normalizeUrl }
}

export type HermesCloudRuntime = ReturnType<typeof createHermesCloudRuntime>

/** The runtime's token route resolved per call, for the coordinator built before the runtime. */
export function lateCloudTokenRoute(route: () => CloudTokenRoute): CloudTokenRoute {
  return {
    isCloudAgentUrl: baseUrl => route().isCloudAgentUrl(baseUrl),
    confirmedCloudAgentId: baseUrl => route().confirmedCloudAgentId(baseUrl),
    isCloudBindingCurrent: (baseUrl, agentId) => route().isCloudBindingCurrent(baseUrl, agentId),
    exchangeForAgent: (agentId, baseUrl, rejectedToken) => route().exchangeForAgent(agentId, baseUrl, rejectedToken),
    hasLivePortalSession: baseUrl => route().hasLivePortalSession(baseUrl)
  }
}

export interface HermesCloudIpcDeps {
  portalBaseUrl: () => string
  clearLegacyPortalCookies: () => Promise<boolean>
  /** The coordinator's ensure: bootstraps (mints and stores) a missing bearer. */
  ensureAgentToken: (baseUrl: string) => Promise<null | string>
}

async function agentSignIn(
  cloud: HermesCloudRuntime,
  deps: HermesCloudIpcDeps,
  dashboardUrl: unknown,
  agentId: unknown,
  automatic: unknown
) {
  const url = String(dashboardUrl || '')

  if (automatic === true && cloud.keptOut({ id: String(agentId || ''), dashboardUrl: url })) {
    return { baseUrl: cloud.normalizeUrl(url), connected: false }
  }

  // A row the local gateway saved mints through it; there is no desktop sign-in to ask.
  if (url && cloud.machines.routes(url)) {
    return { baseUrl: cloud.normalizeUrl(url), connected: Boolean(await deps.ensureAgentToken(url)) }
  }

  // The agent id hint is honoured only when it matches portal discovery for this URL.
  return cloud.agentAuth.signIn(url, typeof agentId === 'string' && agentId ? agentId : null)
}

/** The single-session `hermes:cloud:*` channels the renderer's `cloud` bridge rides. */
export function registerHermesCloudIpc(
  ipcMain: Pick<IpcMain, 'handle'>,
  cloud: HermesCloudRuntime,
  deps: HermesCloudIpcDeps
) {
  const session = cloud.portalSession

  ipcMain.handle('hermes:cloud:status', async () => ({
    portalBaseUrl: deps.portalBaseUrl(),
    signedIn: session.hasLivePortalSession()
  }))
  // Opens the default browser; resolves when the loopback redirect lands. A Deny (or
  // login-cancel) is a clean `{ ok: false, cancelled }` that keeps an existing session.
  ipcMain.handle('hermes:cloud:login', async () => {
    const result = await session.login()

    return {
      ok: result.signedIn && !result.cancelled,
      signedIn: result.signedIn,
      ...(result.cancelled ? { cancelled: true } : {})
    }
  })
  ipcMain.handle('hermes:cloud:login-cancel', async () => ({ cancelled: session.cancelLogin() }))
  // The pending sign-in's authorize URL, for "browser didn't open? copy link".
  ipcMain.handle('hermes:cloud:login-url', async () => ({ url: session.pendingAuthorizeUrl() }))
  // Clears the desktop portal session AND every bearer it derived (no revoke endpoint).
  ipcMain.handle('hermes:cloud:logout', async () => {
    cloud.agentAuth.logout()
    await deps.clearLegacyPortalCookies()

    return { ok: true, signedIn: session.hasLivePortalSession() }
  })
  ipcMain.handle('hermes:cloud:discover', async () => cloud.discover())
  ipcMain.handle('hermes:cloud:agent-sign-in', async (_event, dashboardUrl, agentId, automatic) =>
    agentSignIn(cloud, deps, dashboardUrl, agentId, automatic)
  )
}
