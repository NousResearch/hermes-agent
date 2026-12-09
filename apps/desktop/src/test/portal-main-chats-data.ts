import { $apiRequestScope } from '@/api/client'
import {
  $hiddenSidebarAgents,
  $portalAgentsSectionOpen,
  $portalMainChatOwner,
  $portalPinnedSectionOpen,
  $sidebarAgentExpanded,
  agentSidebarKey
} from '@/store/agent-sidebar-preferences'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { $pinnedSessionIds, $sidebarShowArchived, $sidebarStatusFilter } from '@/store/layout'
import {
  $portalAgentProjects,
  $portalLocalProjectSessions,
  $portalProjectExpanded,
  $portalProjectSessions,
  portalProjectCacheKey
} from '@/store/portal-projects'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $gatewayState, $sessionProfilesTruncated, $sessions, $sessionsLoading } from '@/store/session'
import { $removedSessionIds } from '@/store/session-removal'
import { $archivedSessions } from '@/store/sidebar-archive'

import { makeSessionInfo } from './session-info'

export const mainOwner = { connectionId: 'main-remote', profile: 'default' }
export const mainRows = Array.from({ length: 113 }, (_, index) =>
  makeSessionInfo({
    connection_id: mainOwner.connectionId,
    profile: mainOwner.profile,
    id: `main-${index + 1}`,
    title: `Main chat ${String(index + 1).padStart(3, '0')} with a long descriptive conversation title`,
    message_count: 2,
    source: 'desktop',
    last_active: 1_800_000_000 - index * 60,
    started_at: 1_799_000_000 - index * 60,
    ...(index < 10 ? { project_id: 'project-a' } : {})
  })
)
export const cachedOnly = makeSessionInfo({
  ...mainRows[0],
  id: 'cached-only',
  title: 'Cached project-only chat',
  last_active: 1_800_000_030,
  project_id: 'project-b'
})
export const pinnedChat = makeSessionInfo({
  ...mainRows[0],
  id: 'pinned-main',
  title: 'Pinned main chat',
  pinned: true
})
export const otherChat = makeSessionInfo({
  ...mainRows[0],
  connection_id: 'other-remote',
  title: 'Other remote default chat',
  project_id: ''
})

export function seedMainChats() {
  $gatewayState.set('closed')
  $sessionsLoading.set(false)
  $connection.set({
    connectionId: mainOwner.connectionId,
    mode: 'remote',
    profile: 'default',
    registryScoped: true,
    baseUrl: 'http://fixture.invalid',
    wsUrl: 'ws://fixture.invalid',
    token: '',
    logs: [],
    isFullscreen: false,
    nativeOverlayWidth: 0,
    windowButtonPosition: null
  })
  $apiRequestScope.set(mainOwner)
  $activeGatewayProfile.set('default')
  $profiles.set([
    { name: 'default', is_default: true, has_env: false, model: null, provider: null, path: '/fixture', skill_count: 0 }
  ])
  $connectionsRegistry.set({
    version: 1,
    secureTokenStorage: true,
    primary: mainOwner.connectionId,
    connections: [
      { id: 'local', kind: 'local', label: 'This device', tokenSet: false, tokenPreview: null },
      {
        id: mainOwner.connectionId,
        kind: 'remote',
        label: 'Main remote',
        url: 'https://main.invalid',
        tokenSet: false,
        tokenPreview: null
      },
      {
        id: 'other-remote',
        kind: 'remote',
        label: 'Other remote',
        url: 'https://other.invalid',
        tokenSet: false,
        tokenPreview: null
      }
    ]
  })
  const agents = [
    { connectionId: 'local', profile: 'default', connectionKind: 'local' as const, connectionLabel: 'This device' },
    {
      connectionId: mainOwner.connectionId,
      profile: 'default',
      connectionKind: 'remote' as const,
      connectionLabel: 'Main remote'
    },
    {
      connectionId: 'other-remote',
      profile: 'default',
      connectionKind: 'remote' as const,
      connectionLabel: 'Other remote'
    },
    ...Array.from({ length: 5 }, (_, index) => ({
      connectionId: mainOwner.connectionId,
      profile: `bot-${index + 1}`,
      connectionKind: 'remote' as const,
      connectionLabel: 'Main remote',
      profileMetadata: { display_name: `Bot ${index + 1}` }
    }))
  ]
  $fleetRoster.set({
    primaryConnectionId: mainOwner.connectionId,
    agents,
    sources: [
      { connectionId: 'local', kind: 'local', label: 'This device', reachable: true },
      { connectionId: mainOwner.connectionId, kind: 'remote', label: 'Main remote', reachable: true },
      { connectionId: 'other-remote', kind: 'remote', label: 'Other remote', reachable: true }
    ]
  } as NonNullable<ReturnType<typeof $fleetRoster.get>>)
  $hiddenSidebarAgents.set([])
  $portalMainChatOwner.set(null)
  $portalAgentsSectionOpen.set(false)
  $portalPinnedSectionOpen.set(true)
  $sidebarAgentExpanded.set(
    Object.fromEntries([
      ...agents.map(agent => [agentSidebarKey(agent), false]),
      ...['local', mainOwner.connectionId, 'other-remote'].map(id => [JSON.stringify(['gateway', id]), false])
    ])
  )
  $pinnedSessionIds.set(['pinned-main'])
  $sidebarShowArchived.set(false)
  $sidebarStatusFilter.set([])
  $removedSessionIds.set(new Set())
  $archivedSessions.set([])
  $portalAgentProjects.set({
    [agentSidebarKey(mainOwner)]: {
      projects: [
        { id: 'project-a', name: 'Project A', createdAt: 1, backend: true },
        { id: 'project-b', name: 'Project B', createdAt: 2, backend: true }
      ],
      sessionProject: { 'main-1': 'project-a', 'cached-only': 'project-b' }
    }
  })
  $portalProjectExpanded.set({ 'project-a': false, 'project-b': false })
  $portalLocalProjectSessions.set({})
  $portalProjectSessions.set({
    [portalProjectCacheKey(mainOwner, 'project-b')]: {
      sessions: [cachedOnly, mainRows[0]],
      sessionIds: [cachedOnly.id, mainRows[0].id],
      sessionCount: 2,
      loading: false,
      failed: false
    }
  })
  setMainPage(1)
}

export function setMainPage(page: number) {
  $sessions.set([...mainRows.slice(0, page * 40), pinnedChat, otherChat])
  $sessionProfilesTruncated.set({ default: page < 3 })
}
