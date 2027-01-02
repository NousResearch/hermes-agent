import { computed } from 'nanostores'

import { sessionProjectColor } from '@/app/chat/sidebar/projects/workspace-groups'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { $activeConnectionId } from '@/store/connections'
import { backendProjectOwnerMapForAgent } from '@/store/portal-project-owner-map'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  agentPortalProjectsFor,
  ownerSupportsProjectMembership,
  portalOptimisticKey,
  type PortalProjectBackendSessions,
  resolvePortalProjectForSession
} from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $projectOwnerBySessionId, $projects } from '@/store/projects'
import { $sessions, sessionPinId } from '@/store/session'
import type { ProjectInfo, SessionInfo } from '@/types/hermes'

// Per-session color OVERRIDES — a user-picked color that wins over the inherited
// project color (#66565 layer 2). Desktop-local like pins, keyed by the DURABLE
// lineage id so a color survives auto-compression's session-id rotation. To take
// this to the TUI later, promote this one atom to a backend SessionInfo.color
// field — the resolver below and the picker UI stay exactly as they are.
export const $sessionColorOverrides = persistentAtom<Record<string, string>>(
  'hermes.desktop.sessionColors',
  {},
  Codecs.stringRecord
)

// Set a session's override (null clears it → falls back to the project color).
export function setSessionColorOverride(durableId: string, color: null | string): void {
  const prev = $sessionColorOverrides.get()

  if (color) {
    $sessionColorOverrides.set({ ...prev, [durableId]: color })
  } else if (durableId in prev) {
    const next = { ...prev }
    delete next[durableId]
    $sessionColorOverrides.set(next)
  }
}

// The resolved color for every session, keyed by live session id — the ONE
// source of truth both the sidebar rows and the pane tabs read, so the two
// surfaces can never drift. Recomputed only when the session list, projects, or
// overrides change (all cold atoms; the working/streaming pulse lives in
// $sessionStates, so a busy flip never rebuilds this), and every consumer reads
// it as an O(1) lookup rather than re-deriving membership per render.
//
// Precedence in one place: an explicit per-session override wins over the
// inherited project color. Agent-set color (#66565 layer 3) slots in here too.
// A chat's project can live on a machine that is not the active gateway: Portal lists
// every agent's chats while `$projects` only holds the ACTIVE profile's rows. Each
// agent's `projects.list` (colors included) already sits in `$portalAgentProjects`, so
// resolve the inherited color there through the same membership the Portal sidebar
// groups the row by, using the row's OWN owner. Without this, a launch or machine
// switch showed no dots until a project mutation refreshed `$projects` (#176223).
function sessionOwnerOf(
  session: SessionInfo,
  activeConnectionId: null | string
): { connectionId: null | string; profile: string } {
  // A row without a connection id was served by the active gateway, the same rule
  // `sessionAgentKey` attributes untagged sidebar rows by.
  return {
    connectionId: session.connection_id?.trim() || activeConnectionId,
    profile: session.profile?.trim() || 'default'
  }
}

function portalProjectColor(
  session: SessionInfo,
  owner: { connectionId: null | string; profile: string },
  projectSessionsCache: Readonly<Record<string, PortalProjectBackendSessions>>,
  optimisticMap: Readonly<Record<string, null | string | undefined>>,
  ownerMapCache?: Map<string, ReadonlyMap<string, string>>
): undefined | string {
  const entry = agentPortalProjectsFor($portalAgentProjects.get(), owner)

  if (entry.projects.length === 0) {
    return undefined
  }

  const cacheKey = `${owner.connectionId ?? ''}\0${owner.profile}`
  let backendOwnerMap = ownerMapCache?.get(cacheKey)

  if (!backendOwnerMap) {
    const validProjectIds = new Set(entry.projects.map(project => project.id))
    backendOwnerMap = backendProjectOwnerMapForAgent(projectSessionsCache, owner, validProjectIds)
    ownerMapCache?.set(cacheKey, backendOwnerMap)
  }

  const optimistic = optimisticMap[portalOptimisticKey(owner, session.id)]
  const projectId = resolvePortalProjectForSession(entry, session, backendOwnerMap, {
    backendSupportsProjectId: ownerSupportsProjectMembership(owner, [session]),
    optimistic
  })

  return entry.projects.find(project => project.id === projectId)?.color ?? undefined
}

function resolveSessionColor(
  session: SessionInfo,
  projects: ProjectInfo[],
  overrides: Record<string, string>,
  owners: ReadonlyMap<string, string>,
  projectSessionsCache: Readonly<Record<string, PortalProjectBackendSessions>>,
  optimisticMap: Readonly<Record<string, null | string | undefined>>,
  activeConnectionId: null | string,
  activeProfile: string,
  ownerMapCache?: Map<string, ReadonlyMap<string, string>>
): string | undefined {
  const override = overrides[sessionPinId(session)]

  if (override) {
    return override
  }

  const owner = sessionOwnerOf(session, activeConnectionId)
  const isActiveOwner = owner.connectionId === activeConnectionId && owner.profile === activeProfile

  if (!isActiveOwner) {
    return portalProjectColor(session, owner, projectSessionsCache, optimisticMap, ownerMapCache)
  }

  return (
    sessionProjectColor(session, projects, owners) ??
    portalProjectColor(session, owner, projectSessionsCache, optimisticMap, ownerMapCache)
  )
}

export const $sessionColorById = computed(
  [
    $sessions,
    $projects,
    $sessionColorOverrides,
    $projectOwnerBySessionId,
    $portalAgentProjects,
    $portalProjectSessions,
    $portalOptimisticSessionProject,
    $portalProjectBackendSupport,
    $activeConnectionId,
    $activeGatewayProfile
  ],
  (
    sessions,
    projects,
    overrides,
    owners,
    _portalProjects,
    projectSessionsCache,
    optimisticMap,
    _backendSupport,
    activeConnectionId,
    activeGatewayProfile
  ) => {
    const map: Record<string, string> = {}
    const activeProfile = activeGatewayProfile || 'default'
    const ownerMapCache = new Map<string, ReadonlyMap<string, string>>()

    for (const session of sessions) {
      const color = resolveSessionColor(
        session,
        projects,
        overrides,
        owners,
        projectSessionsCache,
        optimisticMap,
        activeConnectionId,
        activeProfile,
        ownerMapCache
      )

      if (color) {
        map[session.id] = color
      }
    }

    return map
  }
)

// The color for a single session object (the tabs already hold the SessionInfo
// they render, so they resolve through the same map the sidebar reads). A row
// that isn't in `$sessions` — e.g. a project-tree session older than the
// paginated recents page, opened as a tab — misses the map, so fall back to the
// same resolver the map is built from.
export function sessionColorFor(session: null | SessionInfo | undefined): string | undefined {
  if (!session) {
    return undefined
  }

  return (
    $sessionColorById.get()[session.id] ??
    resolveSessionColor(
      session,
      $projects.get(),
      $sessionColorOverrides.get(),
      $projectOwnerBySessionId.get(),
      $portalProjectSessions.get(),
      $portalOptimisticSessionProject.get(),
      $activeConnectionId.get(),
      $activeGatewayProfile.get() || 'default'
    )
  )
}
