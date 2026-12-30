import { atom, onMount } from 'nanostores'
import type { ReactNode } from 'react'
import { matchPath, matchRoutes } from 'react-router'

import { noteActiveTreeGroup, revealTreePane } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import {
  NEW_CHAT_ROUTE,
  type ParsedSessionRouteOwner,
  routePathname,
  type SessionRouteOwner,
  sessionRouteOwner
} from '@/lib/route-owner'
import type { InterfaceTier } from '@/store/interface-mode'

type NavigateLike = (to: string, options?: { replace?: boolean }) => void

export { NEW_CHAT_ROUTE, type ParsedSessionRouteOwner, routePathname, type SessionRouteOwner, sessionRouteOwner }

export const SESSION_ROUTE_PREFIX = '/'
export const SETTINGS_ROUTE = '/settings'
export const COMMAND_CENTER_ROUTE = '/command-center'
export const SESSION_IMPORT_ROUTE = '/session-import'
export const CONNECTIONS_ROUTE = '/connections'
export const CAPABILITIES_ROUTE = '/capabilities'
export const MESSAGING_ROUTE = '/messaging'
export const WEBHOOKS_ROUTE = '/webhooks'
export const ARTIFACTS_ROUTE = '/artifacts'
export const CRON_ROUTE = '/cron'
export const INBOX_ROUTE = '/inbox'
export const PROFILES_ROUTE = '/profiles'
export const AGENTS_ROUTE = '/agents'
export const STARMAP_ROUTE = '/starmap'
export const DESIGN_SYSTEM_ROUTE = '/design-system'

export type AppView =
  | 'session-import'
  | 'agents'
  | 'artifacts'
  | 'capabilities'
  | 'chat'
  | 'command-center'
  | 'connections'
  | 'cron'
  | 'design-system'
  // A contributed (plugin) full page at its own route — NOT chat. Without this
  // distinction contributed paths fell through appViewForPath's 'chat' default,
  // so the sidebar kept a session highlighted and the titlebar kept the
  // session-title dropdown while a plugin page was showing.
  | 'extension'
  | 'inbox'
  | 'messaging'
  | 'profiles'
  | 'settings'
  | 'starmap'
  | 'unresolved'
  | 'webhooks'

export type AppRouteId =
  | 'session-import'
  | 'agents'
  | 'artifacts'
  | 'capabilities'
  | 'command-center'
  | 'connections'
  | 'cron'
  | 'design-system'
  | 'inbox'
  | 'messaging'
  | 'new'
  | 'profiles'
  | 'settings'
  | 'starmap'
  | 'webhooks'

export interface AppRoute {
  id: AppRouteId
  path: string
  view: AppView
}

export const APP_ROUTES = [
  { id: 'session-import', path: SESSION_IMPORT_ROUTE, view: 'session-import' },
  { id: 'new', path: NEW_CHAT_ROUTE, view: 'chat' },
  { id: 'settings', path: SETTINGS_ROUTE, view: 'settings' },
  { id: 'command-center', path: COMMAND_CENTER_ROUTE, view: 'command-center' },
  { id: 'connections', path: CONNECTIONS_ROUTE, view: 'connections' },
  { id: 'capabilities', path: CAPABILITIES_ROUTE, view: 'capabilities' },
  { id: 'messaging', path: MESSAGING_ROUTE, view: 'messaging' },
  { id: 'webhooks', path: WEBHOOKS_ROUTE, view: 'webhooks' },
  { id: 'artifacts', path: ARTIFACTS_ROUTE, view: 'artifacts' },
  { id: 'cron', path: CRON_ROUTE, view: 'cron' },
  { id: 'inbox', path: INBOX_ROUTE, view: 'inbox' },
  { id: 'profiles', path: PROFILES_ROUTE, view: 'profiles' },
  { id: 'agents', path: AGENTS_ROUTE, view: 'agents' },
  { id: 'starmap', path: STARMAP_ROUTE, view: 'starmap' },
  { id: 'design-system', path: DESIGN_SYSTEM_ROUTE, view: 'design-system' }
] as const satisfies readonly AppRoute[]

const APP_VIEW_BY_PATH = new Map<string, AppView>(APP_ROUTES.map(route => [route.path, route.view]))
const APP_ROUTE_PATTERNS = [...APP_ROUTES]

function builtInViewForPath(pathname: string): AppView | undefined {
  return (
    APP_VIEW_BY_PATH.get(pathname) ??
    (/[A-Z%]|\/$/.test(pathname) ? matchRoutes(APP_ROUTE_PATTERNS, { pathname })?.[0]?.route.view : undefined)
  )
}

// ── Contributed routes — the `routes` registry area ─────────────────────────
// A contribution mounts a FULL PAGE in the workspace pane at `data.path`
// (`render` on the contribution itself, like every other area). Contributed
// paths are reserved exactly like APP_ROUTES so the session-id parser never
// mistakes them for a session route. Navigate with `host.navigate(path)`.

export const ROUTES_AREA = 'routes'

/** Payload of a `routes` contribution's `data`. */
export interface RouteContribution {
  /** Absolute path, e.g. `/kanban`. One segment; no params. */
  path: string
}

/** Bumps whenever the `routes` area mutates. For non-React consumers that
 *  derive from `contributedRoutes()` outside a render (paneMirror titles):
 *  hand it to `also` so a plugin route registering after its tile opened
 *  re-syncs the tab title. Subscribes to the registry only while listened to. */
export const $routesVersion = atom(0)
onMount($routesVersion, () => registry.subscribeArea(ROUTES_AREA, () => $routesVersion.set($routesVersion.get() + 1)))

function contributedRoutePath(contribution: Contribution): string | null {
  const path = (contribution.data as RouteContribution | undefined)?.path

  if (!path?.startsWith('/') || !contribution.render) {
    return null
  }

  return !path.includes('%') && builtInViewForPath(path) ? null : path
}

// React consumers pass their useContributions(ROUTES_AREA) snapshot so the
// compiler sees the dependency on late registration.
export function contributedRoutes(
  contributions: readonly Contribution[] = registry.getArea(ROUTES_AREA)
): Array<{ key: string; path: string; title?: string; render: () => ReactNode }> {
  const routes: Array<{ key: string; path: string; title?: string; render: () => ReactNode }> = []

  for (const contribution of contributions) {
    const path = contributedRoutePath(contribution)

    if (path && contribution.render) {
      routes.push({
        key: `${contribution.source ?? 'core'}:${contribution.id}`,
        path,
        title: contribution.title,
        render: contribution.render
      })
    }
  }

  return routes
}

function isContributedPath(pathname: string, contributions = registry.getArea(ROUTES_AREA)): boolean {
  return contributions.some(contribution => {
    const path = contributedRoutePath(contribution)

    if (!path) {
      return false
    }

    return pathname.includes('%')
      ? matchRoutes([{ path }], { pathname }) !== null
      : path === pathname || matchPath(path, pathname) !== null
  })
}

// ── Contributed sidebar nav — the `sidebar.nav` registry area ────────────────
// A DATA contribution adds a row to the sidebar's top nav (below Artifacts).
// Pair with a ROUTES_AREA page: the row navigates to `path` and lights up
// while the app is there.

export const SIDEBAR_NAV_AREA = 'sidebar.nav'

/** Payload of a `sidebar.nav` data contribution. */
export interface SidebarNavContribution {
  /** Codicon name, e.g. `'project'`. */
  codicon: string
  label: string
  /** Route to navigate to (usually a contributed page's path). */
  path: string
  /** `'advanced'` keeps the row out of Simple mode; unset shows it everywhere. */
  tier?: InterfaceTier
}

// ── Contributed profile-group header — the `sidebar.profileGroup.header` area ─
// A RENDER contribution mounted at the top of each gateway/profile group in the
// Sessions sidebar (above its session rows) while the group is expanded. The
// contribution's `data` is a `ProfileGroupHeaderContribution`; core calls
// `render(route)` with the group's connection + profile so one contribution
// serves every group. First consumer: the Bots plugin's Screen portal.

export const SIDEBAR_PROFILE_GROUP_HEADER_AREA = 'sidebar.profileGroup.header'

export interface ProfileGroupRoute {
  connectionId: null | string
  profile: string
}

/** Payload of a `sidebar.profileGroup.header` data contribution. */
export interface ProfileGroupHeaderContribution {
  render: (route: ProfileGroupRoute) => ReactNode
}

// Views that render as a full-screen modal card (OverlayView) over the shell.
// While one is open the app's titlebar control clusters must hide so they don't
// bleed over the overlay (they sit at a higher z-index than the overlay card).
export const OVERLAY_VIEWS: ReadonlySet<AppView> = new Set([
  'session-import',
  'agents',
  'command-center',
  'cron',
  'profiles',
  'settings',
  'starmap',
  'webhooks'
])

export function isOverlayView(view: AppView): boolean {
  return OVERLAY_VIEWS.has(view)
}

/** True when TitlebarControls may hide the app's fixed tool clusters.
 *  Overlays already own the window (clusters AND titleBar slots unmount).
 *  Contributed full pages (`extension`) hide the app clusters only while the
 *  page actually mounts `titleBar.*` chrome — those slots are mount-scoped, so
 *  a plugin page with no titlebar contribution keeps the app controls.
 *  First-party workspace pages (capabilities/messaging/artifacts) keep the clusters. */
export function hidesFixedTitlebarClusters(view: AppView): boolean {
  return isOverlayView(view) || view === 'extension'
}

export function isNewChatRoute(pathname: string): boolean {
  return routePathname(pathname) === NEW_CHAT_ROUTE
}

function isLegacyRedirectPath(path: string): boolean {
  return /^\/(?:new|move-to-cloud|sessions\/[^/]+)\/*$/i.test(path)
}

export function routeSessionId(pathname: string, contributions?: readonly Contribution[]): string | null {
  const path = routePathname(pathname)

  if (
    !path.startsWith(SESSION_ROUTE_PREFIX) ||
    builtInViewForPath(path) ||
    isLegacyRedirectPath(path) ||
    isContributedPath(path, contributions)
  ) {
    return null
  }

  const id = path.slice(SESSION_ROUTE_PREFIX.length)

  return id && !id.includes('/') ? decodeURIComponent(id) : null
}

/**
 * The primary composer's durable scope key candidate: the route is the source
 * of truth for which chat is on screen, so prefer its (stable) stored session
 * id over a store selection that can be momentarily null/stale mid-switch
 * (#59305). A genuine new-chat route always wins with `null`, never falling
 * back to a leftover selection from the chat just left. A non-chat route
 * (settings, an overlay) has no session opinion, so the store selection passes
 * through unchanged.
 */
export function primaryRouteSelectedSessionId(pathname: string, storeSelectedSessionId: string | null): string | null {
  if (isNewChatRoute(pathname)) {
    return null
  }

  return routeSessionId(pathname) ?? storeSelectedSessionId
}

export function sessionRoute(sessionId: string, owner?: SessionRouteOwner | null): string {
  const base = `${SESSION_ROUTE_PREFIX}${encodeURIComponent(sessionId)}`

  if (!owner) {
    return base
  }

  const connectionId = owner.connectionId?.trim() || ''
  const profile = (owner.targetProfile ?? owner.profile ?? '').trim()

  if (connectionId && connectionId !== 'local') {
    const params = new URLSearchParams({ connection: connectionId, profile: profile || 'default' })

    return `${base}?${params.toString()}`
  }

  if (profile) {
    return `${base}?${new URLSearchParams({ profile }).toString()}`
  }

  return base
}

export function routeSessionOwnerFromHash(
  hash = typeof window === 'undefined' ? '' : window.location.hash
): ParsedSessionRouteOwner | null {
  const raw = hash.replace(/^#/, '')

  if (!routeSessionId(raw)) {
    return null
  }

  const queryIndex = raw.indexOf('?')

  return queryIndex === -1 ? null : sessionRouteOwner(raw.slice(queryIndex))
}

export function appViewForPath(
  pathname: string,
  contributions?: readonly Contribution[],
  diskPluginsScanPending = false
): AppView {
  const path = routePathname(pathname)
  const builtInView = builtInViewForPath(path)

  if (builtInView) {
    return builtInView
  }

  if (isContributedPath(path, contributions)) {
    return 'extension'
  }

  return diskPluginsScanPending && !isLegacyRedirectPath(path) ? 'unresolved' : 'chat'
}

function isWorkspacePageView(view: AppView): boolean {
  return view !== 'chat' && view !== 'unresolved' && !isOverlayView(view)
}

/** Does `to` land on a full page rendered INSIDE the workspace pane
 *  (skills/messaging/artifacts/contributed routes)? Overlays don't count —
 *  they float over whatever the workspace is already showing. */
export function isWorkspacePageRoute(to: string): boolean {
  return isWorkspacePageView(appViewForPath(to))
}

/** True while the workspace pane shows a FULL PAGE (skills/messaging/
 *  artifacts/plugin routes) instead of the chat. Published by the wiring
 *  (which owns the router location); the workspace pane contribution mirrors
 *  it as `headerVeto` so the zone tab bar stands down on pages. Overlays
 *  (settings/…) don't count — the chat stays beneath them. */
export const $workspaceIsPage = atom(false)

/** True while a full-screen page (settings, agents, …) covers the chats. Published with it. */
export const $routeOverlayOpen = atom(false)

/** Page-owned controls (kanban's board switcher) projected into the workspace
 *  panel's tab-header space while `$workspaceIsPage` holds — the page's title
 *  row, not the native band. Distinct from `titleBar.*`, whose slots stay
 *  mounted on every route so plugin components never remount on navigation. */
export const WORKSPACE_PAGE_HEADER_AREA = 'workspace.pageHeader'

let workspaceReveals = 0

function revealWorkspacePane(): void {
  // A reveal lands the workspace pane in front exactly like a click back into the main chat does.
  // The difference is intent: a page taking the stage is not the user choosing main, so focus
  // watchers must be able to tell the two apart.
  workspaceReveals += 1

  try {
    noteActiveTreeGroup(null)
    revealTreePane('workspace')
  } finally {
    workspaceReveals -= 1
  }
}

/** True while a route-driven reveal is switching the focused pane to the workspace. */
export function isWorkspaceRevealInProgress(): boolean {
  return workspaceReveals > 0
}

/**
 * Point the workspace at `pathname`: mirror "showing a full page" into
 * `$workspaceIsPage`, and FRONT the pane when it is one.
 *
 * A page renders inside `workspace`, so a main zone parked on a session tile
 * keeps the tile on screen while the route and the page content change behind
 * it — the navigation looks dead (#72602). Session switches already front the
 * pane in `store/session-states.ts`; pages had no equivalent.
 *
 * The router location drives this, so every entry point gets it without opting
 * in: sidebar, keybinds, command palette, Command Center, contributed
 * statusbar/titlebar `to` targets, back/forward, and cold-start restore.
 */
export function syncWorkspaceRoute(pathname: string, view = appViewForPath(pathname)): void {
  const isPage = isWorkspacePageView(view)

  if (isPage !== $workspaceIsPage.get()) {
    $workspaceIsPage.set(isPage)
  }

  $routeOverlayOpen.set(isOverlayView(view))

  if (isPage) {
    revealWorkspacePane()
  }
}

/**
 * Navigate to `to`, fronting the workspace pane when it is a page route.
 *
 * `syncWorkspaceRoute` covers route CHANGES; this covers the RE-CLICK, the one
 * case it can't see — hitting Capabilities while already on `/capabilities` with a
 * tile focused leaves the location untouched, so no effect fires and only an
 * imperative reveal brings the page back. Use it wherever a nav affordance can
 * be triggered from the page it targets.
 */
export function navigateToWorkspacePage(navigate: NavigateLike, to: string, options?: { replace?: boolean }): void {
  navigate(to, options)

  if (isWorkspacePageRoute(to)) {
    revealWorkspacePane()
  }
}
