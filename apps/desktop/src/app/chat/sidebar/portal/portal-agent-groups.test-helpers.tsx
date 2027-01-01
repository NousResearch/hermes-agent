import { render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'

import type { SimplifiedAgent } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'

export const agent = (connectionId: string, profile: string, gateway: string): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, profile]),
  label: profile,
  profile
})

export const source = (connectionId: string) => ({ connectionId, label: connectionId, reachable: true })
export const installed = (connectionId: string, profile: string) => ({ connectionId, profile })
export const onNewAgent = vi.fn()
export const onNewSessionSplit = vi.fn()

/** Studio is this window's machine; Lab box is another. */
export function Groups(props: Omit<Parameters<typeof PortalAgentGroups>[0], 'newAgent'>) {
  return <PortalAgentGroups {...props} newAgent={useNewAgentOffers(props.agents)} />
}

export function groupsTree(
  agents: SimplifiedAgent[],
  expanded: Record<string, boolean> = {},
  onToggle = () => {},
  query = '',
  sessionsByAgent: ReadonlyMap<string, SessionInfo[]> = new Map(),
  owner: null | string = 'studio',
  filtering = false
) {
  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <Groups
            agents={{ agents, owner, sessionsByAgent }}
            allSessions={[]}
            expanded={expanded}
            filtering={filtering}
            onNewAgent={onNewAgent}
            onNewSessionSplit={onNewSessionSplit}
            onOpenAgent={() => {}}
            onResumeSession={() => {}}
            onToggle={onToggle}
            pending={null}
            query={query}
            renderSessions={() => null}
            scrollRef={{ current: null }}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

export function mount(
  agents: SimplifiedAgent[],
  expanded: Record<string, boolean> = {},
  onToggle = () => {},
  query = '',
  sessionsByAgent: Map<string, SessionInfo[]> = new Map(),
  owner: null | string = 'studio',
  filtering = false
) {
  return render(groupsTree(agents, expanded, onToggle, query, sessionsByAgent, owner, filtering))
}
