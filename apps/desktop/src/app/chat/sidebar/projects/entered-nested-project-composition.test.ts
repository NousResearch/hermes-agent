import { describe, expect, it } from 'vitest'

import { makeSessionInfo } from '@/test/session-info'
import type { ProjectInfo, SessionInfo } from '@/types/hermes'

import { enteredProjectLiveRows } from './gateway-project-rows'
import {
  enteredProjectLiveSessions,
  overlayLiveLanes,
  projectOwnerBySessionId,
  type SidebarProjectTree
} from './workspace-groups'

const session = (id: string, cwd: string): SessionInfo =>
  makeSessionInfo({ id, cwd, git_repo_root: '/vault' })

const project = (id: string, path: string, sessionIds: string[]): SidebarProjectTree => ({
  id,
  label: id,
  path,
  repos: [{ id: '/vault', label: 'vault', path: '/vault', groups: [], sessionCount: 0 }],
  sessionCount: sessionIds.length,
  sessionIds
})

const explicitProject = (id: string, path: string): ProjectInfo =>
  ({ id, folders: [{ path }] }) as ProjectInfo

const gatewayOwners = {
  foreignOwner: (_row: SessionInfo) => null,
  ownerKey: (_row: SessionInfo) => 'local:default'
}

describe('entered nested project composition', () => {
  it('does not inject a fresh live row from outside the nested project', () => {
    const customers = project('p_customers', '/vault/Delfoi/Customers', ['owned'])
    const vault = project('p_vault', '/vault', ['vault-chat', 'other'])
    const live = [
      session('owned', '/vault/Delfoi/Customers'),
      session('vault-chat', '/vault'),
      session('other', '/vault/Action Review'),
      session('fresh-in', '/vault/Delfoi/Customers/Acme'),
      session('fresh-out', '/vault')
    ]
    const projectOwners = projectOwnerBySessionId([customers, vault])
    const ownerRows = enteredProjectLiveRows(customers, live, gatewayOwners)
    const liveRows = enteredProjectLiveSessions(
      customers,
      ownerRows,
      [explicitProject('p_vault', '/vault'), explicitProject('p_customers', '/vault/Delfoi/Customers')],
      projectOwners
    )
    const overlaid = overlayLiveLanes(
      customers,
      liveRows,
      new Set(),
      projectOwners,
      gatewayOwners.ownerKey
    )
    const ids = overlaid.repos.flatMap(repo => repo.groups.flatMap(group => group.sessions.map(row => row.id))).sort()

    expect(ids).toEqual(['fresh-in', 'owned'])
  })
})
