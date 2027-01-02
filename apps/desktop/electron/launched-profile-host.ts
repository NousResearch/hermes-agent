import fs from 'node:fs'
import path from 'node:path'

import {
  connectionScopeKey,
  profileHasRemoteConnection,
  profileIsLaunched,
  type ProfileRouteOptions
} from './connection-config'
import { DEFAULT_FETCH_TIMEOUT_MS, resolveTimeoutMs } from './hardening'
import { assertLocalBackendAllowed } from './install-stamp'
import { assertBackendProfileArg } from './profile-id-guard'
import { assertProfileMayRunLocally, readRunElsewhereMarker } from './profile-runs-elsewhere'

// What this host still does for a profile a plugin runs elsewhere (a launched
// profile: its per-profile entry carries `launcher`, see connection-config).
// The launched backend serves only that profile's home, so the host answers
// the profile listing for it, and nothing on the host may start or serve a
// profile core marks as run elsewhere (profile-runs-elsewhere).

/**
 * The REST calls the host answers for a launched profile instead of its
 * backend: `GET /api/profiles` (the launched backend cannot list the host's
 * profiles) and `GET /api/profiles/active` (it is scoped to its own profile by
 * construction). Null for anything else.
 */
export function launchedProfileHostRequest(method: unknown, requestPath: unknown): null | 'active' | 'list' {
  if (String(method || 'GET').toUpperCase() !== 'GET') {
    return null
  }

  let pathname: string

  try {
    pathname = new URL(String(requestPath || ''), 'https://example.invalid').pathname
  } catch {
    return null
  }

  if (pathname === '/api/profiles') {
    return 'list'
  }

  return pathname === '/api/profiles/active' ? 'active' : null
}

export interface LaunchedProfileHostDeps<Backend> {
  /** The backend `resolveProfileBackendRoute` gives a local profile. */
  ensureProfileBackend: (profile: string) => Promise<Backend>
  fetchJson: (backend: Backend, path: string, opts: { method: 'GET'; timeoutMs: number }) => Promise<unknown>
  hermesHome: string
  isProfileName: (name: string) => boolean
  primaryProfile: () => string
  readConfig: () => Record<string, any>
  startPrimary: () => Promise<Backend>
}

/** The registered connection a request is pinned to: its kind, and the dial of that connection's own backend. */
export interface PinnedConnection<Backend> {
  dial: () => Promise<Backend>
  kind: () => unknown
}

export function createLaunchedProfileHost<Backend>(deps: LaunchedProfileHostDeps<Backend>) {
  const isLaunched = (profile: null | string | undefined) => profileIsLaunched(deps.readConfig(), profile)
  const isMarked = (profile: string) => Boolean(readRunElsewhereMarker(deps.hermesHome, profile))

  // Hermes's own backend on this computer serves the profile: no plugin runs
  // it (a launcher entry is a remote connection too), core does not mark it,
  // and the user has not connected it to a remote host, whose backend would
  // list that computer's profiles.
  const runsHere = (profile: string) => !isMarked(profile) && !profileHasRemoteConnection(deps.readConfig(), profile)

  // Local profile names (folders under <HERMES_HOME>/profiles), default first.
  const localProfileNames = (): string[] => {
    try {
      const names = fs
        .readdirSync(path.join(deps.hermesHome, 'profiles'), { withFileTypes: true })
        .filter(entry => entry.isDirectory() && entry.name !== 'default' && deps.isProfileName(entry.name))
        .map(entry => entry.name)

      return ['default', ...names.sort()]
    } catch {
      return ['default']
    }
  }

  // The profile whose backend lists this host's profiles while a plugin runs the primary profile: the
  // first local one that runs here (resolveProfileBackendRoute pools it on this host).
  const hostListingProfile = (): string => {
    const hostProfile = localProfileNames().find(runsHere)

    if (!hostProfile) {
      throw new Error(
        'Every profile on this computer runs through a plugin or connects to a remote host, so none can list profiles.'
      )
    }

    return hostProfile
  }

  // The backend that lists this host's profiles.
  const ensureHostBackend = async (): Promise<Backend> =>
    isLaunched(deps.primaryProfile()) ? deps.ensureProfileBackend(hostListingProfile()) : deps.startPrimary()

  // The backend a roster source lists from. `dial` gets the profile to dial and claims under that same name; null is
  // the connection's own. A claim under any other name would be shared with the plugin's backend.
  const rosterBackend = async (kind: unknown, dial: (profile: null | string) => Promise<Backend>): Promise<Backend> =>
    dial(kind === 'local' && isLaunched(deps.primaryProfile()) ? hostListingProfile() : null)

  // The sticky CLI profile (`hermes profile use`), as /api/profiles/active reports it.
  const stickyActiveProfile = (): string => {
    try {
      return fs.readFileSync(path.join(deps.hermesHome, 'active_profile'), 'utf8').trim() || 'default'
    } catch {
      return 'default'
    }
  }

  return {
    /**
     * The renderer's REST call when the host answers it for a launched profile; undefined otherwise.
     * `pinned`: the request names a registered connection. "This device" is this computer too, so the
     * host answers there as well, from that connection's own backend; a gateway on another computer
     * lists its own profiles.
     */
    async answer(
      request: { method?: unknown; path?: string; profile?: unknown; timeoutMs?: unknown },
      pinned?: PinnedConnection<Backend>
    ) {
      const kind = launchedProfileHostRequest(request?.method, request?.path)
      const profile = connectionScopeKey(request?.profile) || deps.primaryProfile()

      if (!kind || !isLaunched(profile) || (pinned && pinned.kind() !== 'local')) {
        return undefined
      }

      if (kind === 'active') {
        return { active: stickyActiveProfile(), current: profile }
      }

      const backend = pinned && !isLaunched(deps.primaryProfile()) ? pinned.dial() : ensureHostBackend()

      return deps.fetchJson(await backend, String(request.path), {
        method: 'GET',
        timeoutMs: resolveTimeoutMs(request?.timeoutMs, DEFAULT_FETCH_TIMEOUT_MS)
      })
    },

    /**
     * The host's own answer when it has one for the request (`answer`); every
     * other request goes on to `forward`. A launched profile's listing never
     * reaches `forward`, whose route for that profile is the plugin's backend.
     */
    async answerOr<Result>(
      request: { method?: unknown; path?: string; profile?: unknown; timeoutMs?: unknown },
      pinned: PinnedConnection<Backend> | undefined,
      forward: () => Promise<Result> | Result
    ) {
      const answered = await this.answer(request, pinned)

      return answered === undefined ? forward() : answered
    },

    /**
     * Start (or attach to) `profile`'s backend on this computer through
     * `start`. A profile core marks as run elsewhere is refused first: `start`
     * is never called, and the rejection names the profile and the plugin. So
     * is a name that is not a profile id: `start` puts it after `--profile`,
     * and the folder check before it also passes for `<anything>/..`.
     */
    async startLocally<Args extends unknown[], Result>(
      profile: null | string | undefined,
      start: (...args: Args) => Promise<Result> | Result,
      ...args: Args
    ): Promise<Result> {
      assertLocalBackendAllowed()
      assertBackendProfileArg(profile)
      assertProfileMayRunLocally(deps.hermesHome, profile)

      return start(...args)
    },

    /**
     * The same for a profile the local primary would serve by scope: `join`
     * joins the primary's backend. The primary's own profile, and a profile a
     * remote serves, are not this computer's shared backend to refuse.
     */
    async serveByScope<Result>(
      profile: string,
      route: ProfileRouteOptions,
      join: () => Promise<Result> | Result
    ): Promise<Result> {
      const servedElsewhere = route.profileRemoteOverride || route.globalRemote || route.primaryRemoteActive

      if (profile !== deps.primaryProfile() && !servedElsewhere) {
        assertProfileMayRunLocally(deps.hermesHome, profile)
      }

      return join()
    },

    /**
     * The route options of `resolveProfileBackendRoute`, completed with whether
     * a plugin runs the primary profile. Such a primary serves only its own
     * home, so every other local profile gets a backend of its own.
     */
    routeOptions(
      config: Record<string, any>,
      options: Omit<ProfileRouteOptions, 'primaryLaunched'>
    ): ProfileRouteOptions {
      return { ...options, primaryLaunched: profileIsLaunched(config, deps.primaryProfile()) }
    },

    ensureHostBackend,

    rosterBackend,

    /** A home a sandbox can write: launched now, or marked by core whether or not this app reaches it. */
    homeIsSandboxed: (profile: string) => isLaunched(profile) || isMarked(profile),

    isLaunched
  }
}
