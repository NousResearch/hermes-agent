/**
 * Registry fleet-roster enumeration for the Electron main process.
 *
 * Enumerates every eligible registry connection's agents concurrently without
 * letting one dead source wedge the roster: SSH sources list through the
 * connection's own inventory probe (never spawning a dashboard), connect-on-
 * demand sources defer without dialing, and every source is bounded by its
 * roster deadline. Tool-only connections and sources that discover they are
 * tool-only during enumeration contribute no rows.
 */

// Relative, not `@hermes/shared`: esbuild bundles electron/ without tsconfig paths.
import { isAgentToolsOnlyConnection } from '../../shared/src/connection-role'

import { isReauthRequiredError } from './backend-health'
import { isCloudLoginRequired } from './cloud-auth-errors'
import { connectionInstallIds, rosterSourceErrors, sshRosterCache } from './connection-caches'
import { isGatewayAuthRejection } from './connection-config'
import {
  type ConnectionAgents,
  type RegistryConnection,
  rememberSshEnumeration,
  rosterSourceKind
} from './connection-registry'
import { profileMetadataFromApiProfiles, type RosterProfileMetadata } from './connection-registry-profile-metadata'
import { backendDialKey } from './desktop-remote-route'
import { withoutInteractiveOauthLogin } from './oauth-rest-request'
import { rosterSourceEnumerationTimeoutMs, withRosterEnumerationDeadline } from './remote-oauth-ticket'
import { fetchRosterSourceData } from './roster-source-fetch'
import { redactSecrets } from './ssh-connection'

export interface RegistryAgentSourceEnumeratorDeps {
  backendDialClaims: {
    run: (key: string, work: () => Promise<any>) => Promise<any>
  }
  ensureRegistryBackend: (connectionId: any, profile: any) => Promise<any>
  fetchJsonForBackend: (descriptor: any, requestPath: string, options?: any) => Promise<any>
  /** SSH: roaming inventory probe; may annotate the row as tool-only. */
  launchedProfiles: {
    rosterBackend: (kind: string, dial: () => Promise<any>) => Promise<any>
  }
  probeConnectionInstallId: (connectionId: string, descriptor: any) => Promise<string | undefined>
  probeSshProfileInventory: (connection: any) => Promise<any>
  readAvailableConnections: () => any
  rememberLog: (message: string) => void
  rosterSourceDeferred: (connection: any) => Promise<boolean>
}

interface SourceEnumerationRaw {
  connection: any
  error?: string
  installId?: string
  needsSignIn?: boolean
  profileMetadata?: Record<string, RosterProfileMetadata>
  profiles: null | string[]
}

export interface EnumeratedRegistryAgentSource extends ConnectionAgents {
  needsSignIn?: boolean
}

// A roster source whose credential is gone (gateway reauth, a Cloud agent
// without a portal session, or a refused OAuth gateway) shows Sign in.
function rosterSourceNeedsSignIn(connection: any, error: any): boolean {
  return (
    isReauthRequiredError(error) ||
    isCloudLoginRequired(error) ||
    (connection.authMode === 'oauth' && isGatewayAuthRejection(error))
  )
}

async function probeSshSource(connection: any, deps: RegistryAgentSourceEnumeratorDeps): Promise<null | SourceEnumerationRaw> {
  // SSH roster listing must never spawn a dashboard. A stale sshConnections key
  // used to fall into ensureRegistryBackend and respawn Spark/Mini every Bot
  // Mode poll (~5s), then the mux died (ECONNRESET / liveness probe drop).
  const inventory = await deps.probeSshProfileInventory(connection)

  if (inventory === 'tool-only' || inventory === 'stale') {
    return null
  }

  // The inventory probe learns the backend's install id on its own session;
  // carrying it here is what lets two ssh addresses for one machine collapse
  // to one row.
  return {
    connection,
    profiles: null,
    error: 'connect-on-demand',
    installId: connectionInstallIds.get(connection.id)?.id
  }
}

async function probeRemoteSource(connection: any, deps: RegistryAgentSourceEnumeratorDeps): Promise<SourceEnumerationRaw> {
  // Claim-guarded (#90812): this ~5s roster poll can race a renderer's own
  // reconnect dial for the same connection; coalescing avoids bootstrapping a
  // second SSH tunnel / remote dashboard.
  const descriptor: any = await withRosterEnumerationDeadline(
    Promise.resolve(
      deps.backendDialClaims.run(backendDialKey(connection.id, null), () =>
        deps.launchedProfiles.rosterBackend(connection.kind, () => deps.ensureRegistryBackend(connection.id, null))
      )
    ),
    rosterSourceEnumerationTimeoutMs(connection)
  )

  const { body, installId } = await fetchRosterSourceData(
    () => deps.fetchJsonForBackend(descriptor, '/api/profiles', { timeoutMs: 8_000 }),
    () => deps.probeConnectionInstallId(connection.id, descriptor)
  )

  // The install-id probe is TTL-cached, so the 5s roster poll usually pays
  // zero extra requests; on a miss it runs beside /api/profiles.
  const profiles = Array.isArray(body?.profiles)
    ? body.profiles.map((p: any) => String(p?.name || '').trim()).filter(Boolean)
    : []

  const profileMetadata = Array.isArray(body?.profiles)
    ? profileMetadataFromApiProfiles(body.profiles)
    : undefined

  // The root HERMES_HOME is an agent too; enumerations that omit it (older
  // backends list only named profiles) still get a default row.
  if (!profiles.includes('default')) {
    profiles.unshift('default')
  }

  return {
    connection,
    profiles,
    ...(installId ? { installId } : {}),
    ...(profileMetadata ? { profileMetadata } : {})
  }
}

async function probeNonSshSource(connection: any, deps: RegistryAgentSourceEnumeratorDeps): Promise<null | SourceEnumerationRaw> {
  // Same connect-on-demand courtesy for the forced-local path: when the
  // primary route is remote, enumerating "This device" would SPAWN a local
  // backend this user has never asked for — a phantom `default` agent that
  // also forces -device handle disambiguation onto the real one (remote-
  // gateway-only desktops showed their main agent twice, Aug 17 2026).
  // Enumerate the local source only when it is the delegate route (local-
  // primary desktops, unchanged behavior) or a forced-local child is ALREADY
  // pooled (the user opened one).
  // A sleeping (or not running) Hermes Cloud machine keeps its last-known
  // agents: /api/profiles would wake a scale-to-zero machine just to list them.
  if (await deps.rosterSourceDeferred(connection)) {
    return null
  }

  return probeRemoteSource(connection, deps)
}

function rememberSourceOutcome(
  connection: any,
  raw: SourceEnumerationRaw,
  sourceFailureDetail: string,
  deps: RegistryAgentSourceEnumeratorDeps
): void {
  if (raw.error && raw.error !== 'connect-on-demand') {
    const diagnostic = redactSecrets([raw.error, sourceFailureDetail].filter(Boolean).join(' | '))
      .replace(/[\r\n]+/g, ' ')
      .slice(0, 800)

    if (rosterSourceErrors.get(connection.id) !== diagnostic) {
      deps.rememberLog(`[fleet-roster] ${connection.id}: ${diagnostic}`)
      rosterSourceErrors.set(connection.id, diagnostic)
    }
  } else if (raw.profiles && rosterSourceErrors.delete(connection.id)) {
    deps.rememberLog(`[fleet-roster] ${connection.id}: connection recovered`)
  }

  if (raw.profiles && raw.profiles.length > 0) {
    sshRosterCache.set(connection.id, raw.profiles)
  }
}

async function enumerateConnectionSource(
  connection: any,
  deps: RegistryAgentSourceEnumeratorDeps
): Promise<null | EnumeratedRegistryAgentSource> {
  let sourceFailureDetail = ''
  let raw: null | SourceEnumerationRaw = null

  try {
    if (connection.kind === 'ssh') {
      raw = await probeSshSource(connection, deps)
      if (!raw) {
        return null
      }
    } else {
      raw = await probeNonSshSource(connection, deps)
      if (!raw) {
        const deferred = { profiles: null, error: 'connect-on-demand' }

        return {
          connection,
          ...rememberSshEnumeration(deferred, sshRosterCache.get(connection.id), rosterSourceKind(connection))
        }
      }
    }
  } catch (error: any) {
    sourceFailureDetail = [error?.statusCode, error?.cause?.message].filter(Boolean).join(' | ')
    raw = {
      connection,
      profiles: null,
      error: redactSecrets(String(error?.message || error)),
      needsSignIn: rosterSourceNeedsSignIn(connection, error)
    }
  }

  rememberSourceOutcome(connection, raw, sourceFailureDetail, deps)

  const remembered = rememberSshEnumeration(raw, sshRosterCache.get(connection.id), rosterSourceKind(connection))

  return {
    connection,
    ...remembered,
    ...(raw.needsSignIn ? { needsSignIn: true } : {}),
    ...(raw.installId ? { installId: raw.installId } : {}),
    ...(raw.profileMetadata ? { profileMetadata: raw.profileMetadata } : {})
  }
}

export function createRegistryAgentSourceEnumerator(deps: RegistryAgentSourceEnumeratorDeps) {
  return async function enumerateRegistryAgentSources(registry = deps.readAvailableConnections()) {
    // One dead source must not wedge the whole roster: ensureRegistryBackend
    // on an unreachable remote can block up to the 45s readiness timeout, and
    // the Bot Mode poll runs every 5s — each poll queued behind the dead dial,
    // so the renderer painted stale rows for the entire outage (and the roster
    // IPC hung >30s in live repro). Bound each source's enumeration; a timeout
    // is reported like any other unreachable source and retried on the next
    // poll.

    return withoutInteractiveOauthLogin(async () => {
      const rows = await Promise.all(
        (registry.connections as RegistryConnection[])
          .filter(connection => !isAgentToolsOnlyConnection(connection))
          .map(connection => enumerateConnectionSource(connection, deps))
      )

      return rows.filter((row): row is EnumeratedRegistryAgentSource => Boolean(row))
    })
  }
}
