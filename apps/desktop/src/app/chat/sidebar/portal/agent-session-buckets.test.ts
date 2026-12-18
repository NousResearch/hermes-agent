import { expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'
import type { AgentPortalProjects } from '@/store/portal-projects'

import { searchResultToSession } from '../search-result-to-session'

import { bucketAgentSessions } from './agent-session-buckets'

// Two agents, each with an active and an archived backend project of its own.
const projectsOf = (agent: string): AgentPortalProjects => ({
  projects: [
    { backend: true, createdAt: 1, id: `${agent}-live`, name: `${agent} live` },
    { archived: true, backend: true, createdAt: 1, id: `${agent}-old`, name: `${agent} old` }
  ],
  sessionProject: {}
})

// Search hits for chats past the loaded page: the row exists only as the gateway's hit.
const hit = (id: string, membership: Record<string, unknown>): SessionInfo =>
  searchResultToSession({ session_id: id, snippet: 'zephyr', ...membership } as never)

function file(agent: string, rows: SessionInfo[]) {
  return bucketAgentSessions(rows, {
    agentProjects: projectsOf(agent),
    backendSupportsProjectId: true,
    draftsLoose: true,
    optimisticMap: {},
    owner: { connectionId: null, profile: agent }
  })
}

it.each(['alpha', 'beta'])('files unloaded hits of agent %s by their own membership only', agent => {
  const other = agent === 'alpha' ? 'beta' : 'alpha'
  const { loadedByProject, looseSessions } = file(agent, [
    hit('in-live', { project_id: `${agent}-live` }),
    hit('in-old', { project_id: `${agent}-old` }),
    // An older gateway sends no membership; another agent's project id names nothing here.
    hit('no-membership', {}),
    hit('other-agent', { project_id: `${other}-old` })
  ])

  expect(loadedByProject.get(`${agent}-live`)?.map(row => row.id)).toEqual(['in-live'])
  expect(Object.fromEntries(looseSessions.map(row => [row.id, row.archived_project ?? null]))).toEqual({
    'in-old': `${agent} old`,
    'no-membership': null,
    'other-agent': null
  })
})

it('marks an archived project only while a search or filter lists the chat loose', () => {
  const rows = [hit('in-old', { project_id: 'alpha-old' })]
  const resting = bucketAgentSessions(rows, {
    agentProjects: projectsOf('alpha'),
    backendSupportsProjectId: true,
    draftsLoose: false,
    optimisticMap: {},
    owner: { connectionId: null, profile: 'alpha' }
  })

  expect(resting.looseSessions[0]?.archived_project).toBeUndefined()
})
