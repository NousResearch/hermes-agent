import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/hermes'
import { $connection } from '@/store/session'

import { desktopGit, desktopGitFor } from './desktop-git'

const repoStatus = vi.fn(async () => ({ branch: 'main' }))
const worktreeList = vi.fn(async () => [{ branch: 'main', detached: false, isMain: true, locked: false, path: '/r' }])
const localGit = { repoStatus, review: { stage: vi.fn() }, worktreeList }

const defaultApi = async ({ path }: { path: string }): Promise<unknown> => {
  if (path.startsWith('/api/git/status')) {
    return { branch: 'remote-main' }
  }

  if (path.startsWith('/api/git/worktrees')) {
    return { worktrees: [{ branch: 'main', detached: false, isMain: true, locked: false, path: '/srv/r' }] }
  }

  if (path.startsWith('/api/git/review/diff')) {
    return { diff: 'remote-diff' }
  }

  if (path.startsWith('/api/git/branches')) {
    return {
      branches: [{ checkedOut: false, isDefault: false, isRemote: true, name: 'origin/feature', worktreePath: null }]
    }
  }

  return { ok: true }
}

const api = vi.fn(defaultApi)

describe('desktop git facade', () => {
  beforeEach(() => {
    vi.stubGlobal('window', { hermesDesktop: { api, git: localGit } })
    $connection.set(null)
  })

  afterEach(() => {
    setApiRequestConnection(null)
    vi.unstubAllGlobals()
    vi.clearAllMocks()
    api.mockImplementation(defaultApi)
    $connection.set(null)
  })

  it('returns undefined after the renderer global is torn down', () => {
    vi.stubGlobal('window', undefined)

    expect(desktopGit()).toBeUndefined()
  })

  it('uses Electron git locally', async () => {
    $connection.set({ mode: 'local' } as never)

    await expect(desktopGit()?.repoStatus('/work')).resolves.toEqual({ branch: 'main' })
    expect(repoStatus).toHaveBeenCalledWith('/work')
    expect(api).not.toHaveBeenCalled()
  })

  it('routes reads through the backend REST mirror on a remote gateway', async () => {
    $connection.set({ mode: 'remote' } as never)

    await expect(desktopGit()?.repoStatus('/srv/work')).resolves.toEqual({ branch: 'remote-main' })
    expect(api).toHaveBeenCalledWith({ path: '/api/git/status?path=%2Fsrv%2Fwork' })

    // List endpoints unwrap their envelope to the bare array the bridge returns.
    await expect(desktopGit()?.worktreeList('/srv/work')).resolves.toEqual([
      { branch: 'main', detached: false, isMain: true, locked: false, path: '/srv/r' }
    ])

    // review.diff unwraps { diff } to a string.
    await expect(desktopGit()?.review.diff('/srv/work', 'a.txt', 'uncommitted', null, false)).resolves.toBe(
      'remote-diff'
    )

    expect(repoStatus).not.toHaveBeenCalled()
  })

  it('targets the active profile backend so a remote profile never touches the local repo', async () => {
    $connection.set({ mode: 'remote', profile: 'remote-docker' } as never)

    await desktopGit()?.repoStatus('/srv/work')
    await desktopGit()?.review.stage('/srv/work', 'a.txt')

    expect(api).toHaveBeenCalledWith({ path: '/api/git/status?path=%2Fsrv%2Fwork', profile: 'remote-docker' })
    expect(api).toHaveBeenCalledWith({
      body: { file: 'a.txt', path: '/srv/work' },
      method: 'POST',
      path: '/api/git/review/stage',
      profile: 'remote-docker'
    })
  })

  it('routes remote git reads and writes through the active registered gateway', async () => {
    setApiRequestConnection('remote-user')
    $connection.set({ mode: 'remote', profile: 'default' } as never)

    await desktopGit()?.repoStatus('/srv/work')
    await desktopGit()?.review.stage('/srv/work', 'a.txt')

    expect(api).toHaveBeenCalledWith({
      connectionId: 'remote-user',
      path: '/api/git/status?path=%2Fsrv%2Fwork',
      profile: 'default'
    })
    expect(api).toHaveBeenCalledWith({
      body: { file: 'a.txt', path: '/srv/work' },
      connectionId: 'remote-user',
      method: 'POST',
      path: '/api/git/review/stage',
      profile: 'default'
    })
  })

  // The ⌘⇧B "convert a branch into a worktree" flow (#81724): on a remote
  // gateway both halves must reach the backend mirror — the picker's branch
  // list (which now carries remote-tracking refs) and the worktree add that
  // receives the picked `origin/…` name.
  it('routes the convert-a-branch worktree flow through the backend on a remote gateway', async () => {
    $connection.set({ mode: 'remote' } as never)

    await expect(desktopGit()?.branchList('/srv/work')).resolves.toEqual([
      { checkedOut: false, isDefault: false, isRemote: true, name: 'origin/feature', worktreePath: null }
    ])
    expect(api).toHaveBeenCalledWith({ path: '/api/git/branches?path=%2Fsrv%2Fwork' })

    await desktopGit()?.worktreeAdd('/srv/work', { existingBranch: 'origin/feature' })

    expect(api).toHaveBeenCalledWith({
      body: { existingBranch: 'origin/feature', path: '/srv/work' },
      method: 'POST',
      path: '/api/git/worktree/create'
    })
  })

  // A backend from before the ask-first contract serves only /worktree/add, which
  // silently runs `git init` in any non-Git folder: nothing may reach it until a
  // read proved the folder is already a repo or the user agreed.
  it('never sends a possibly-initializing add to an old backend for a non-Git folder', async () => {
    $connection.set({ mode: 'remote' } as never)
    const posted: string[] = []
    api.mockImplementation((async ({ method, path }: { method?: string; path: string }) => {
      if (method === 'POST') {
        posted.push(path)

        if (path === '/api/git/worktree/create') {
          throw new Error('404: {"detail":"Not Found"}')
        }

        return { branch: 'x', path: '/srv/plain/.worktrees/x', repoRoot: '/srv/plain' }
      }

      return path.startsWith('/api/git/status?path=%2Fsrv%2Frepo') ? { branch: 'main' } : null
    }) as typeof defaultApi)

    await expect(desktopGit()!.worktreeAdd('/srv/plain', { branch: 'x' })).rejects.toThrow(
      /worktree_needs_git_init/
    )
    expect(posted).toEqual(['/api/git/worktree/create'])

    await desktopGit()!.worktreeAdd('/srv/plain', { branch: 'x', initGit: true })
    await desktopGit()!.worktreeAdd('/srv/repo', { branch: 'y' })
    expect(posted).toEqual([
      '/api/git/worktree/create',
      '/api/git/worktree/create',
      '/api/git/worktree/add',
      '/api/git/worktree/create',
      '/api/git/worktree/add'
    ])
  })

  it('scans server repositories via /api/chat/workspaces?scan=1 with profile and connection routing', async () => {
    setApiRequestConnection('remote-user')
    $connection.set({ mode: 'remote', profile: 'worker' } as never)

    api.mockResolvedValueOnce({
      home: '/home/worker',
      repos: [
        { label: 'alpha', last_active: 0, root: '/home/worker/code/alpha', sessions: 0 },
        { label: '  ', last_active: 10, root: '/home/worker/code/beta/', sessions: 2 },
        { label: 'duplicate-beta', last_active: 5, root: '/home/worker/code/beta', sessions: 1 },
        { label: 'excluded', last_active: 0, root: '/home/worker/code/vendor/lib', sessions: 0 }
      ],
      scan_enabled: true
    })

    await expect(
      desktopGit()?.scanRepos(['~/code'], { enabled: true, excludePaths: ['~/code/vendor'] })
    ).resolves.toEqual([
      { label: 'alpha', root: '/home/worker/code/alpha' },
      { label: 'beta', root: '/home/worker/code/beta/' }
    ])

    expect(api).toHaveBeenCalledWith({
      connectionId: 'remote-user',
      path: '/api/chat/workspaces?scan=1',
      profile: 'worker'
    })
  })

  it('routes desktopGitFor(owner).scanRepos to the secondary relayed gateway', async () => {
    api.mockResolvedValueOnce({
      home: '/srv',
      repos: [{ label: 'relayed-repo', last_active: 0, root: '/srv/relayed-repo', sessions: 0 }],
      scan_enabled: true
    })

    await expect(
      desktopGitFor({ connectionId: 'gw-east', profile: 'coder' })?.scanRepos([])
    ).resolves.toEqual([{ label: 'relayed-repo', root: '/srv/relayed-repo' }])

    expect(api).toHaveBeenCalledWith({
      connectionId: 'gw-east',
      path: '/api/chat/workspaces?scan=1',
      priority: 'foreground',
      profile: 'coder'
    })
  })

  it('degrades remote scanRepos to [] when disabled locally, disabled on host, or unsupported (404)', async () => {
    $connection.set({ mode: 'remote', profile: 'default' } as never)

    await expect(desktopGit()?.scanRepos(['/srv'], { enabled: false })).resolves.toEqual([])
    expect(api).not.toHaveBeenCalled()

    api.mockResolvedValueOnce({
      repos: [{ label: 'session-only', last_active: 10, root: '/srv/session-only', sessions: 1 }],
      scan_enabled: false
    })
    await expect(desktopGit()?.scanRepos(['/srv'])).resolves.toEqual([])

    api.mockRejectedValueOnce(new Error('404: {"detail":"No such API endpoint: /api/chat/workspaces"}'))
    await expect(desktopGit()?.scanRepos(['/srv'])).resolves.toEqual([])
  })
})
