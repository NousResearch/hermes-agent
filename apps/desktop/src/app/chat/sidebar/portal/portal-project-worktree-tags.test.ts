import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/hermes'
import { makeSessionInfo } from '@/test/session-info'

import type { SidebarProjectTree, SidebarSessionGroup } from '../projects/workspace-groups'

import { buildProjectWorktreeTags } from './portal-project-worktree-tags'

const batch = (id: string, title: string, cwd: string, extra: Partial<SessionInfo> = {}): SessionInfo =>
  makeSessionInfo({ cwd, id, title, last_active: 100, started_at: 100, ...extra })

const lane = (
  overrides: Partial<SidebarSessionGroup> & Pick<SidebarSessionGroup, 'id' | 'label' | 'path'>
): SidebarSessionGroup => ({
  sessions: [],
  ...overrides
})

const tree = (groups: SidebarSessionGroup[], path = '/code/hermes-agent'): SidebarProjectTree[] => [
  {
    id: 'p_hermes',
    label: 'Hermes Agent',
    path,
    repos: [
      { groups, id: path, label: 'hermes-agent', path, sessionCount: groups.reduce((n, g) => n + g.sessions.length, 0) }
    ],
    sessionCount: groups.reduce((n, g) => n + g.sessions.length, 0)
  }
]

const project = { folders: ['/code/hermes-agent'], id: 'p_hermes', path: '/code/hermes-agent' }
const projectPath = project.path

const mainLane = lane({
  id: '/code/hermes-agent::main',
  isMain: true,
  label: 'main',
  path: '/home/me/projects/hermes-agent',
  sessions: [{ id: 'home-chat' } as SessionInfo]
})

const featureLane = lane({
  id: '/home/me/.worktrees/agents/fix-dark-mode',
  label: 'fix-dark-mode',
  path: '/home/me/.worktrees/agents/fix-dark-mode',
  sessionCount: 2,
  sessions: [{ id: 'feature-chat' } as SessionInfo, { id: 'feature-chat-2' } as SessionInfo]
})

describe('buildProjectWorktreeTags (HADESK-531)', () => {
  it('tags every chat with its lane when Advanced mode shows a git project spanning two worktrees', () => {
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('feature-chat', 'Feature work', '/home/me/.worktrees/agents/fix-dark-mode')
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project,
      sessions,
      tree: tree([mainLane, featureLane])
    })

    expect(tags.get('home-chat')).toEqual({
      branchLabel: 'main',
      worktreePath: '/home/me/projects/hermes-agent'
    })
    expect(tags.get('feature-chat')).toEqual({
      branchLabel: 'fix-dark-mode',
      worktreePath: '/home/me/.worktrees/agents/fix-dark-mode'
    })
  })

  it('shows no tags in Simple mode', () => {
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('feature-chat', 'Feature work', '/home/me/.worktrees/agents/fix-dark-mode')
    ]

    expect(
      buildProjectWorktreeTags({
        advanced: false,
        project,
        sessions,
        tree: tree([mainLane, featureLane])
      }).size
    ).toBe(0)
  })

  it('shows no tags when every chat shares one worktree lane', () => {
    const sessions = [
      batch('feature-chat', 'Feature work', '/home/me/.worktrees/agents/fix-dark-mode'),
      batch('feature-chat-2', 'More feature work', '/home/me/.worktrees/agents/fix-dark-mode')
    ]

    expect(
      buildProjectWorktreeTags({
        advanced: true,
        project,
        sessions,
        tree: tree([mainLane, featureLane])
      }).size
    ).toBe(0)
  })

  it('shows no tags for a plain folder project with no git repo', () => {
    const folder = lane({
      id: '/notes::folder',
      isGit: false,
      label: 'notes',
      path: '/home/me/notes',
      sessions: [{ id: 'note-a' } as SessionInfo, { id: 'note-b' } as SessionInfo]
    })
    const sessions = [
      batch('note-a', 'First note', '/home/me/notes'),
      batch('note-b', 'Second note', '/home/me/notes/sub')
    ]

    expect(
      buildProjectWorktreeTags({
        advanced: true,
        project: { id: 'p_notes', path: '/home/me/notes' },
        sessions,
        tree: tree([folder], '/home/me/notes')
      }).size
    ).toBe(0)
  })

  it('gives kanban task worktrees one shared lane tag instead of a tag per task branch', () => {
    const kanban = lane({
      id: '/home/me/projects/hermes-agent::kanban',
      isKanban: true,
      label: 'kanban',
      path: '/home/me/projects/hermes-agent/.worktrees',
      sessions: [{ id: 'task-a' } as SessionInfo, { id: 'task-b' } as SessionInfo]
    })
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('task-a', 'Task A', '/home/me/projects/hermes-agent/.worktrees/t_abc123'),
      batch('task-b', 'Task B', '/home/me/projects/hermes-agent/.worktrees/t_def456')
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project,
      sessions,
      tree: tree([mainLane, kanban])
    })

    expect(tags.get('task-a')).toEqual({
      branchLabel: 'kanban',
      worktreePath: '/home/me/projects/hermes-agent/.worktrees'
    })
    expect(tags.get('task-b')).toEqual(tags.get('task-a'))
  })

  it('maps a live row missing from the snapshot by its longest containing lane', () => {
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('fresh', 'Fresh worktree chat', '/home/me/.worktrees/agents/fix-dark-mode/src')
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project,
      sessions,
      tree: tree([mainLane, featureLane])
    })

    expect(tags.get('fresh')?.branchLabel).toBe('fix-dark-mode')
  })

  it('finds the tree node by folder when its id is not the portal project id', () => {
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('feature-chat', 'Feature work', '/home/me/.worktrees/agents/fix-dark-mode')
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project: { id: 'p_local_alias', path: '/code/hermes-agent' },
      sessions,
      tree: tree([mainLane, featureLane])
    })

    expect(tags.size).toBe(2)
  })

  it('shows no tags when the project has no backend tree node', () => {
    const sessions = [
      batch('home-chat', 'Main work', '/home/me/projects/hermes-agent'),
      batch('feature-chat', 'Feature work', '/home/me/.worktrees/agents/fix-dark-mode')
    ]

    expect(
      buildProjectWorktreeTags({
        advanced: true,
        project,
        sessions,
        tree: []
      }).size
    ).toBe(0)
  })

  it('disambiguates same-root main-checkout branches by the session branch when lanes are not hydrated', () => {
    const emptyMain = lane({ id: 'main-lane', isMain: true, label: 'main', path: projectPath, sessions: [] })
    const featLane = lane({ id: 'feat-lane', isMain: true, label: 'feat-a', path: projectPath, sessions: [] })
    const sessions = [
      batch('main-chat', 'Main work', projectPath, { git_branch: 'main' }),
      batch('feat-chat', 'Feature work', projectPath, { git_branch: 'feat-a' })
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project,
      sessions,
      tree: tree([emptyMain, featLane], projectPath)
    })

    expect(tags.get('main-chat')?.branchLabel).toBe('main')
    expect(tags.get('feat-chat')?.branchLabel).toBe('feat-a')
  })

  it('never tags a user worktree under .worktrees as kanban', () => {
    const kanbanLane = lane({
      id: 'kanban-lane',
      isKanban: true,
      label: 'kanban',
      path: `${projectPath}/.worktrees`,
      sessions: []
    })
    const mainBranch = lane({ id: 'main-lane', isMain: true, label: 'main', path: projectPath, sessions: [] })
    const sessions = [
      batch('main-chat', 'Main work', projectPath, { git_branch: 'main' }),
      batch('task-chat', 'Task work', `${projectPath}/.worktrees/t_abc123`, { git_branch: 'task-branch' }),
      batch('user-chat', 'User worktree', `${projectPath}/.worktrees/my-feature`, { git_branch: 'my-feature' })
    ]

    const tags = buildProjectWorktreeTags({
      advanced: true,
      project,
      sessions,
      tree: tree([mainBranch, kanbanLane], projectPath)
    })

    expect(tags.get('task-chat')?.branchLabel).toBe('kanban')
    expect(tags.get('user-chat')?.branchLabel).not.toBe('kanban')
  })

  it('returns no tags for a mixed folder + single-worktree git project', () => {
    const notesFolder = lane({
      id: '/notes::folder',
      isGit: false,
      label: 'notes',
      path: '/home/me/notes',
      sessions: [{ id: 'note-a' } as SessionInfo]
    })
    const repoLane = lane({
      id: '/home/me/code::main',
      isMain: true,
      label: 'main',
      path: '/home/me/code',
      sessions: [{ id: 'code-a' } as SessionInfo]
    })
    const sessions = [batch('note-a', 'A note', '/home/me/notes'), batch('code-a', 'Code work', '/home/me/code')]

    expect(
      buildProjectWorktreeTags({
        advanced: true,
        project: { folders: ['/home/me/notes', '/home/me/code'], id: 'p_hermes', path: '/home/me/code' },
        sessions,
        tree: tree([notesFolder, repoLane], '/home/me/code')
      }).size
    ).toBe(0)
  })
})
