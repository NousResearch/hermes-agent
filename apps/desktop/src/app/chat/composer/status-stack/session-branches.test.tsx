import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as gateway from '@/store/gateway'
import { $pullRequestsByBranch } from '@/store/pull-requests'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $sessionWorktreesBySession, liveSessionBranches } from '@/store/session-worktrees'

const prList = vi.fn(async (_root: string, _branches: string[], _numbers: number[]) => ({ prs: [] as unknown[] }))

// Another gateway's git: what a session it owns has on that machine.
const ownedPrList = vi.fn(async (_root: string, _branches: string[], _numbers: number[]) => ({ prs: [] as unknown[] }))
const ownedStatus = vi.fn(async (_path: string) => null as unknown)
const gitOwners: unknown[] = []

vi.mock('@/lib/desktop-git', () => ({
  desktopGit: () => ({ review: { prList } }),
  desktopGitFor: (owner: unknown) => {
    gitOwners.push(owner)

    return { repoStatus: ownedStatus, review: { prList: ownedPrList } }
  }
}))

vi.mock('@/store/coding-status', () => ({
  registerRepoStatusCwd: () => undefined,
  repoStatusForCwd: (cwd?: string) =>
    atom({
      added: cwd?.endsWith('lane-1') ? 40 : 1,
      ahead: 0,
      behind: 0,
      branch: 'main',
      defaultBranch: 'main',
      detached: false,
      removed: cwd?.endsWith('lane-1') ? 7 : 1,
      untracked: 0
    }),
  repoWorktreesForCwd: () => atom([])
}))

const { CodingStatusRow } = await import('./coding-row')

const lane = (name: string, branch: string, subagent_id: string, goal: string) => ({
  branch,
  goal,
  path: `/repo/.worktrees/${name}`,
  repo: '/repo',
  subagent_id
})

function backendReports(worktrees: unknown[], connectionId = 'local') {
  setSessionOwnerHint('chat', { connectionId, profile: 'default' })
  vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(
    async (_c, _p, method) => (method === 'session.worktrees' ? { worktrees } : {}) as never
  )
}

describe('the coding row of a conversation working in several checkouts', () => {
  afterEach(() => {
    cleanup()
    $sessionWorktreesBySession.set({})
    $pullRequestsByBranch.set({})
    _resetSessionOwnerHintsForTests()
    vi.restoreAllMocks()
    prList.mockReset()
    prList.mockImplementation(async () => ({ prs: [] }))
    ownedPrList.mockReset()
    ownedPrList.mockImplementation(async () => ({ prs: [] }))
    gitOwners.length = 0
  })

  it('counts the live checkouts in an "N branches" chip that lists each lane, its PR and its +/-', async () => {
    backendReports([
      { branch: 'main', goal: null, path: '/repo', repo: '/repo', subagent_id: null },
      // Every lane starts in the parent's folder; it is listed under the checkout it moved on to.
      { branch: 'main', goal: 'Fix the parser', path: '/repo', repo: '/repo', subagent_id: 'sub-1' },
      lane('lane-1', 'feat/parser', 'sub-1', 'Fix the parser'),
      lane('lane-2', 'feat/docs', 'sub-2', 'Write the docs'),
      lane('lane-3', 'feat/old', 'sub-3', 'Already landed')
    ])
    const prs = [
      { branch: 'feat/parser', draft: false, number: 101, state: 'open', title: 'Parser', url: '' },
      // A merged lane is finished work: it neither counts nor lists.
      { branch: 'feat/old', draft: false, number: 99, state: 'merged', title: 'Old', url: '' }
    ]
    prList.mockImplementation(async (_root, branches) => ({ prs: prs.filter(pr => branches.includes(pr.branch)) }))

    render(<CodingStatusRow onOpen={() => undefined} repoPath="/repo" sessionId="chat" />)

    const chip = await screen.findByRole('button', { name: /3 branches/ })
    fireEvent.click(chip)

    const items = await waitFor(() => {
      const found = screen.getAllByRole('listitem')
      expect(found).toHaveLength(3)

      return found.map(item => item.textContent)
    })

    expect(items[0]).toContain('This chat')
    expect(items[0]).not.toContain('Fix the parser')
    expect(items[1]).toMatch(/lane-1.*101.*feat\/parser.*40.*7.*Fix the parser/)
    expect(items[2]).toMatch(/lane-2.*feat\/docs.*Write the docs/)
    expect(items.join('\n')).not.toContain('lane-3')
  })

  it("keeps a single checkout's row as it was: no chip", async () => {
    backendReports([{ branch: 'main', goal: null, path: '/repo', repo: '/repo', subagent_id: null }])

    const { container } = render(<CodingStatusRow onOpen={() => undefined} repoPath="/repo" sessionId="chat" />)

    await waitFor(() => expect($sessionWorktreesBySession.get().chat).toHaveLength(1))
    expect(container.querySelector('[data-slot="coding-status-branches"]')).toBeNull()
    expect(container.querySelector('[data-slot="coding-status-folder"]')?.textContent).toBe('repo')
  })

  it('drops a lane whose PR merges after the list first asked, on the next poll or focus', async () => {
    backendReports([
      { branch: 'main', goal: null, path: '/repo', repo: '/repo', subagent_id: null },
      lane('lane-1', 'feat/parser', 'sub-1', 'Fix the parser')
    ])
    const pr = (state: string) => ({ branch: 'feat/parser', draft: false, number: 101, state, title: 'P', url: '' })
    prList.mockImplementation(async (_root, branches) => ({
      prs: branches.includes('feat/parser') ? [pr('open')] : []
    }))

    render(<CodingStatusRow onOpen={() => undefined} repoPath="/repo" sessionId="chat" />)
    await screen.findByRole('button', { name: /2 branches/ })

    prList.mockImplementation(async (_root, branches) => ({
      prs: branches.includes('feat/parser') ? [pr('merged')] : []
    }))
    const later = Date.now() + 61_000
    vi.spyOn(Date, 'now').mockReturnValue(later)
    fireEvent.focus(window)

    await waitFor(() => expect(screen.queryByRole('button', { name: /branches/ })).toBeNull())
  })

  it("asks another gateway's session's PRs and +/- on that gateway, never the window's", async () => {
    backendReports(
      [
        { branch: 'main', goal: null, path: '/repo', repo: '/repo', subagent_id: null },
        lane('lane-1', 'feat/parser', 'sub-1', 'Fix the parser')
      ],
      'remote-1'
    )
    // The same path on this machine holds a same-named branch whose PR merged: it says nothing about the remote's.
    prList.mockImplementation(async () => ({
      prs: [{ branch: 'feat/parser', draft: false, number: 5, state: 'merged', title: 'Local', url: '' }]
    }))
    ownedPrList.mockImplementation(async (_root, branches) => ({
      prs: branches.includes('feat/parser')
        ? [{ branch: 'feat/parser', draft: false, number: 202, state: 'open', title: 'Remote', url: '' }]
        : []
    }))
    ownedStatus.mockImplementation(async path => ({
      added: path.endsWith('lane-1') ? 12 : 0,
      ahead: 0,
      behind: 0,
      branch: 'feat/parser',
      defaultBranch: 'main',
      detached: false,
      removed: path.endsWith('lane-1') ? 3 : 0,
      untracked: 0
    }))
    // The coding row's own folder probe still asks the window: only what the chip reads is the session's.
    prList.mockClear()

    render(<CodingStatusRow onOpen={() => undefined} repoPath="/repo" sessionId="chat" />)

    fireEvent.click(await screen.findByRole('button', { name: /2 branches/ }))
    await waitFor(() =>
      expect(screen.getAllByRole('listitem')[1]?.textContent).toMatch(/lane-1.*202.*feat\/parser.*12.*3/)
    )
    expect(gitOwners).toContainEqual({ connectionId: 'remote-1', profile: 'default' })
    expect(prList.mock.calls.some(([, branches]) => branches.includes('feat/parser'))).toBe(false)
  })
})

describe('liveSessionBranches', () => {
  it('reads a composer folder inside a recorded checkout as that checkout, not a second branch', () => {
    const rows = [
      { branch: 'main', goal: null, path: '/repo', repo: '/repo', subagent_id: null },
      lane('lane-1', 'feat/parser', 'sub-1', 'Fix the parser')
    ]

    const branches = liveSessionBranches(rows, {}, { branch: 'main', path: '/repo/src' })

    expect(branches.map(branch => branch.path)).toEqual(['/repo', '/repo/.worktrees/lane-1'])
  })

  it('keeps a composer worktree nested under a recorded repo as its own checkout', () => {
    const rows = [{ branch: 'main', goal: 'Look around', path: '/repo', repo: '/repo', subagent_id: 'sub-1' }]

    const branches = liveSessionBranches(rows, {}, { branch: 'feat/current', path: '/repo/.worktrees/current' })

    expect(branches.map(branch => [branch.path, branch.branch])).toEqual([
      ['/repo/.worktrees/current', 'feat/current'],
      ['/repo', 'main']
    ])
  })
})
