import { afterEach, describe, expect, it } from 'vitest'

import type { ProjectInfo } from '@/types/hermes'

import { makeCwdSession } from '../test/session-info'

import { agentSidebarKey } from './agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectSessions,
  portalOptimisticKey
} from './portal-projects'
import { $projects } from './projects'
import { $sessions } from './session'
import { $sessionColorById, $sessionColorOverrides, sessionColorFor, setSessionColorOverride } from './session-color'

function makeProject(id: string, folders: string[], color: null | string): ProjectInfo {
  return {
    archived: false,
    board_slug: null,
    color,
    created_at: 0,
    description: null,
    folders: folders.map((path, i) => ({ added_at: 0, is_primary: i === 0, label: null, path })),
    icon: null,
    id,
    name: id,
    primary_path: folders[0] ?? null,
    slug: id
  }
}

afterEach(() => {
  $sessions.set([])
  $projects.set([])
  $sessionColorOverrides.set({})
  $portalAgentProjects.set({})
  $portalOptimisticSessionProject.set({})
  $portalProjectBackendSupport.set({})
  $portalProjectSessions.set({})
})

/** A colored project as the owning agent's own `projects.list` reports it. */
function setAgentProject(owner: { connectionId: null | string; profile: string }, color: null | string) {
  $portalAgentProjects.set({
    [agentSidebarKey(owner)]: {
      projects: [{ backend: true, color, createdAt: 0, id: 'p_design', name: 'Design', path: '/srv/design' }],
      sessionProject: {}
    }
  })
}

describe('$sessionColorById', () => {
  it('maps each session under a colored project to that color, keyed by live id', () => {
    const a = makeCwdSession('/www/app/src', { git_repo_root: '/www/app' })
    const b = makeCwdSession('/other/place')

    $projects.set([makeProject('p_app', ['/www/app'], '#4a9eff')])
    $sessions.set([a, b])

    const map = $sessionColorById.get()

    expect(map[a.id]).toBe('#4a9eff')
    // Sessions with no colored project are absent (a sparse map, not null-filled).
    expect(b.id in map).toBe(false)
  })

  it('recomputes when the projects list changes (color applied later)', () => {
    const a = makeCwdSession('/www/app', { git_repo_root: '/www/app' })

    $sessions.set([a])
    $projects.set([makeProject('p_app', ['/www/app'], null)])
    expect($sessionColorById.get()[a.id]).toBeUndefined()

    $projects.set([makeProject('p_app', ['/www/app'], '#7bc86c')])
    expect($sessionColorById.get()[a.id]).toBe('#7bc86c')
  })
})

describe('$sessionColorOverrides', () => {
  it('clearing an override falls back to the project color', () => {
    const a = makeCwdSession('/www/app', { git_repo_root: '/www/app' })

    $projects.set([makeProject('p_app', ['/www/app'], '#4a9eff')])
    $sessions.set([a])

    setSessionColorOverride(a.id, '#ff0000')
    expect($sessionColorById.get()[a.id]).toBe('#ff0000')

    setSessionColorOverride(a.id, null)
    expect($sessionColorById.get()[a.id]).toBe('#4a9eff')
  })

  it('keys on the durable lineage id so a color survives compression', () => {
    // The live id rotates on auto-compression; the override is stored against the
    // lineage root, so the continuation tip still resolves to the same color.
    const root = makeCwdSession('/x', { id: 'root' })
    const tip = makeCwdSession('/x', { id: 'tip', _lineage_root_id: 'root' })

    setSessionColorOverride('root', '#abcdef')

    $sessions.set([tip])
    expect($sessionColorById.get().tip).toBe('#abcdef')
  })
})

describe('a chat on a machine that is not the active gateway', () => {
  // Portal launch and machine switches list every agent's chats while `$projects`
  // only mirrors the ACTIVE profile's rows, so the inherited color must come from
  // the row's own agent (#176223).
  it('inherits the color its own agent’s project carries', () => {
    const remote = makeCwdSession('/srv/design', { connection_id: 'studio' })

    setAgentProject({ connectionId: 'studio', profile: 'default' }, '#ff7a45')
    $sessions.set([remote])

    expect($projects.get()).toEqual([])
    expect($sessionColorById.get()[remote.id]).toBe('#ff7a45')
    expect(sessionColorFor(remote)).toBe('#ff7a45')
  })

  it('follows that agent’s explicit project membership for a chat outside the folder', () => {
    const moved = makeCwdSession('/tmp/scratch', {
      connection_id: 'studio',
      profile: 'work',
      project_id: 'p_design'
    })

    setAgentProject({ connectionId: 'studio', profile: 'work' }, '#ff7a45')
    $sessions.set([moved])

    expect($sessionColorById.get()[moved.id]).toBe('#ff7a45')
  })

  it('keeps the remote agent’s own color when the active gateway has a different color on the same folder', () => {
    const remote = makeCwdSession('/srv/design', { connection_id: 'studio', profile: 'default' })

    $projects.set([makeProject('p_local', ['/srv/design'], '#4a9eff')])
    setAgentProject({ connectionId: 'studio', profile: 'default' }, '#ff7a45')
    $sessions.set([remote])

    expect($sessionColorById.get()[remote.id]).toBe('#ff7a45')
    expect(sessionColorFor(remote)).toBe('#ff7a45')
  })

  it('colors a sibling-worktree chat whose membership comes only from projects.project_sessions', () => {
    const owner = { connectionId: 'studio', profile: 'default' }
    const worktree = makeCwdSession('/srv/worktree-elsewhere', {
      connection_id: 'studio',
      id: 's-wt',
      profile: 'default'
    })

    setAgentProject(owner, '#ff7a45')
    $portalProjectSessions.set({
      [`${agentSidebarKey(owner)}::p_design`]: {
        failed: false,
        hasMore: false,
        loading: false,
        nextCursor: null,
        sessionCount: 1,
        sessionIds: ['s-wt'],
        sessions: [worktree]
      }
    })
    $sessions.set([worktree])

    expect($sessionColorById.get()['s-wt']).toBe('#ff7a45')
    expect(sessionColorFor(worktree)).toBe('#ff7a45')
  })

  it('follows an optimistic project move before the server reply updates project_id', () => {
    const owner = { connectionId: 'studio', profile: 'default' }
    const chat = makeCwdSession('/srv/design', {
      connection_id: 'studio',
      id: 's-move',
      profile: 'default',
      project_id: 'p_design'
    })

    $portalAgentProjects.set({
      [agentSidebarKey(owner)]: {
        projects: [
          { backend: true, color: '#ff7a45', createdAt: 0, id: 'p_design', name: 'Design', path: '/srv/design' },
          { backend: true, color: '#22c55e', createdAt: 0, id: 'p_ship', name: 'Ship', path: '/srv/ship' }
        ],
        sessionProject: {}
      }
    })
    $sessions.set([chat])
    expect($sessionColorById.get()['s-move']).toBe('#ff7a45')

    $portalOptimisticSessionProject.set({ [portalOptimisticKey(owner, 's-move')]: 'p_ship' })
    expect($sessionColorById.get()['s-move']).toBe('#22c55e')
  })
})

describe('sessionColorFor', () => {
  it('reads a single session through the same shared map', () => {
    const a = makeCwdSession('/www/app', { git_repo_root: '/www/app' })

    $projects.set([makeProject('p_app', ['/www/app'], '#5865f2')])
    $sessions.set([a])

    expect(sessionColorFor(a)).toBe('#5865f2')
  })
})
