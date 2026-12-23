import { atom } from 'nanostores'
import { createContext, type ReactNode } from 'react'

import type { SessionInfo } from '@/hermes'
import { type AgentSidebarOwner, canonicalSidebarOwner } from '@/store/agent-sidebar-preferences'
import type { PortalProject } from '@/store/portal-projects'
import type { SessionDotState } from '@/store/session-dot-state'

export const SIDEBAR_SESSIONS_AREA = 'sidebar.sessions'

export function sidebarSessionOwner(row: SessionInfo, owner: string | null): AgentSidebarOwner {
  return canonicalSidebarOwner({ connectionId: row.connection_id || owner, profile: row.profile || 'default' })
}

export interface SidebarAgent extends AgentSidebarOwner {
  label: string
  gateway: string
}

export interface SidebarSession extends AgentSidebarOwner {
  sessionId: string
  source: string
  state: SessionDotState
  running: boolean
  lastActiveMs: number
}

export interface SidebarRowDetail {
  sessionId: string
  section: string | null
  agent: SidebarAgent
  project: Pick<PortalProject, 'id' | 'name' | 'color' | 'icon'> | null
}

/** One layout owns the partition. Native lists keep focus, owner routing and mutations. */
export interface SidebarSessionView {
  includeOwner?: (owner: AgentSidebarOwner) => boolean
  filterLabel?: string | ((props: { agents: readonly SidebarAgent[]; locale: string }) => string)
  resetFilter?: () => void
  renderFilter?: (props: { agents: readonly SidebarAgent[] }) => ReactNode
  agentsOpen?: boolean
  toggleAgents?: () => void
  group?: (row: SidebarSession) => string | undefined
  render: (props: {
    pinned: ReactNode
    pinnedCount: number
    pinnedOpen: boolean
    settled: boolean
    sections: ReadonlyMap<string, { items: readonly SidebarSession[]; rows: ReactNode }>
  }) => ReactNode
  renderDetail?: (props: SidebarRowDetail) => ReactNode
  renderAction?: (props: { className: string; section: string; title: string; archive: () => void }) => ReactNode
}

export const defaultSessionView = atom<SidebarSessionView | undefined>(undefined)
export const SessionViewContext = createContext<{ view?: SidebarSessionView; agents: SidebarAgent[] }>({ agents: [] })
