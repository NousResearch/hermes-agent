import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import * as gateway from '@/store/gateway'
import { $pullRequestsByBranch, branchPrKey } from '@/store/pull-requests'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $sessionWorktreesBySession } from '@/store/session-worktrees'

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

function backendReports(worktrees: unknown[]) {
  setSessionOwnerHint('chat', { connectionId: 'local', profile: 'default' })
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
    $pullRequestsByBranch.set({
      [branchPrKey('/repo', 'feat/parser')]: {
        branch: 'feat/parser',
        draft: false,
        number: 101,
        state: 'open',
        title: 'Parser',
        url: ''
      },
      // A merged lane is finished work: it neither counts nor lists.
      [branchPrKey('/repo', 'feat/old')]: {
        branch: 'feat/old',
        draft: false,
        number: 99,
        state: 'merged',
        title: 'Old',
        url: ''
      }
    })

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
})
