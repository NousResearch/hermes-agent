// Test fixture: publishes the route facts a profile refresh would, computed by Electron's own
// resolveInstructionsRoute from a synthetic connection setup, so renderer tests exercise the one
// ladder the requests take instead of a hand-written copy of its answers.
import type { DesktopInstructionsRoute } from '@/global'

import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $profileRemoteOverrides, $profileRouteFacts } from './profile-remote-override'

type ResolveInstructionsRoute = (
  profile: string,
  inputs: { defaultRemoteOverride: boolean; globalRemote: boolean; routeOptions: Record<string, unknown> }
) => DesktopInstructionsRoute

// Loaded by a computed specifier: the renderer's strict tsconfig would otherwise type-check the
// Electron route modules it reaches, which are written for the Electron tsconfig.
const ELECTRON_ROUTE = '../../electron/project-instructions-route'

/** Electron's own resolveInstructionsRoute (electron/project-instructions-route.ts). */
export const { resolveInstructionsRoute } = (await import(/* @vite-ignore */ ELECTRON_ROUTE)) as {
  resolveInstructionsRoute: ResolveInstructionsRoute
}

const PROFILES = ['default', 'home', 'notes', 'ops', 'work']

/** Route facts for every test profile, from the per-profile overrides already in
 *  $profileRemoteOverrides (a `launcher` one is a plugin-launched backend) plus the stored local
 *  entries, as main.ts's profileRouteOptions would describe them. A remote primary without an
 *  override of its own is a global remote unless *globalRemote* says otherwise. */
export function setRouteFacts({
  globalRemote,
  localEntries = {},
  unknown
}: { globalRemote?: boolean; localEntries?: Record<string, true>; unknown?: Record<string, true> } = {}) {
  const overrides = $profileRemoteOverrides.get()
  const primaryProfile = gatewayState().primaryProfile?.trim() || 'default'
  const global = globalRemote ?? ($primaryGatewayRoute.get().mode === 'remote' && !overrides[primaryProfile])
  const names = new Set([...PROFILES, ...Object.keys(overrides), ...Object.keys(localEntries)])

  const routes = Object.fromEntries(
    [...names].map(profile => [
      profile,
      resolveInstructionsRoute(profile, {
        defaultRemoteOverride: Boolean(overrides.default),
        globalRemote: global,
        routeOptions: {
          globalRemote: global,
          ownEntry: Boolean(overrides[profile] || localEntries[profile]),
          primaryLaunched: Boolean(overrides[primaryProfile]?.launcher),
          primaryProfile,
          primaryRemoteActive: Boolean(overrides[primaryProfile]) || global,
          profileRemoteOverride: Boolean(overrides[profile])
        }
      })
    ])
  )

  $profileRouteFacts.set({
    routes,
    unprofiledLocal: routes.default.unprofiledLocal,
    ...(unknown ? { unknown } : {})
  })
}
