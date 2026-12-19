// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SidebarProjectTree } from '@/app/chat/sidebar/projects/workspace-groups'
import type { ClientSessionState } from '@/app/types'
import type { HermesReviewFile } from '@/global'

import { $projectTree } from './project-tree'
import {
  $reviewOpen,
  $reviewScope,
  $reviewScopeCwd,
  $reviewTurnBase,
  openReview,
  refreshReview,
  revealReview,
  stageReviewFile
} from './review'
import { $reviewTurnRoots } from './review-turn-roots'
import { $currentCwd } from './session'
import { $sessionStates } from './session-states'

vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('./coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const CLIENT = '/work/client'
const SERVER = '/work/server'

const indexTs = (added: number, removed: number): HermesReviewFile =>
  ({ added, path: 'src/index.ts', removed, staged: false, status: 'modified' }) as HermesReviewFile

const project = (over: Partial<SidebarProjectTree>): SidebarProjectTree => ({
  id: 'p_app',
  label: 'App',
  path: CLIENT,
  repos: [],
  sessionCount: 0,
  ...over
})

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

type ListResult = { base: null | string; files: HermesReviewFile[] }

function stubGit(listByRoot: Record<string, () => Promise<ListResult>>) {
  const review = {
    diff: vi.fn(async () => ''),
    list: vi.fn(async (root: string) => (listByRoot[root] ?? (async () => ({ base: 'b', files: [] })))()),
    revParse: vi.fn(async (root: string) => `base-${root.split('/').pop()}`),
    shipInfo: vi.fn(async () => ({ ghReady: false, pr: null })),
    stage: vi.fn(async () => undefined)
  }

  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = { git: { review } }

  return review
}

beforeEach(() => {
  $reviewOpen.set(false)
  $reviewScope.set('lastTurn')
  $reviewScopeCwd.set(null)
  $reviewTurnBase.set({})
  $reviewTurnRoots.set([])
  $sessionStates.set({})
  $currentCwd.set(CLIENT)
  $projectTree.set([project({ folders: [CLIENT, SERVER] })])
})

afterEach(() => {
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('last turn across attached project folders', () => {
  it('captures a baseline in every attached folder and keeps same-named files apart per folder', async () => {
    const git = stubGit({
      [CLIENT]: async () => ({ base: 'base-client', files: [indexTs(3, 1)] }),
      [SERVER]: async () => ({ base: 'base-server', files: [indexTs(5, 2)] })
    })

    $sessionStates.set({ rt: { busy: true, cwd: CLIENT } as ClientSessionState })
    await flush()

    expect($reviewTurnBase.get()).toEqual({ [CLIENT]: 'base-client', [SERVER]: 'base-server' })

    openReview()
    await flush()

    expect(git.list).toHaveBeenCalledWith(SERVER, 'lastTurn', 'base-server')
    expect(
      $reviewTurnRoots
        .get()
        .map(({ label, status, added, removed, files }) => [label, status, added, removed, files.map(f => f.path)])
    ).toEqual([
      ['client', 'ok', 3, 1, ['src/index.ts']],
      ['server', 'ok', 5, 2, ['src/index.ts']]
    ])
  })

  it('keeps the healthy folder diff when another folder disconnects, and says which has no baseline', async () => {
    stubGit({
      [CLIENT]: async () => ({ base: 'base-client', files: [indexTs(3, 1)] }),
      [SERVER]: async () => {
        throw new Error('folder unavailable')
      }
    })

    $reviewTurnBase.set({ [CLIENT]: 'base-client', [SERVER]: 'base-server' })
    $reviewOpen.set(true)
    await refreshReview()
    await flush()

    const [client, server] = $reviewTurnRoots.get()
    expect(client).toMatchObject({ label: 'client', status: 'ok', added: 3 })
    expect(server).toMatchObject({ label: 'server', status: 'unavailable', files: [] })

    $reviewTurnBase.set({ [CLIENT]: 'base-client' })
    await refreshReview()
    await flush()

    expect($reviewTurnRoots.get().map(root => root.status)).toEqual(['ok', 'noBaseline'])
  })

  it('marks an unmounted folder unavailable, never "no changes"', async () => {
    stubGit({
      [CLIENT]: async () => ({ base: 'base-client', files: [indexTs(3, 1)] }),
      // What the backend answers for a folder that no longer exists.
      [SERVER]: async () => ({ base: null, files: [] })
    })

    $reviewTurnBase.set({ [CLIENT]: 'base-client', [SERVER]: 'base-server' })
    $reviewOpen.set(true)
    await refreshReview()
    await flush()

    expect($reviewTurnRoots.get().map(root => `${root.label}:${root.status}:${root.files.length}`)).toEqual([
      'client:ok:1',
      'server:unavailable:0'
    ])
  })

  it('writes only in the folder the pane selected, never the sibling folder', async () => {
    const git = stubGit({})

    openReview()
    revealReview(SERVER)
    $reviewScope.set('uncommitted')
    await stageReviewFile('src/index.ts')

    expect(git.stage).toHaveBeenCalledTimes(1)
    expect(git.stage).toHaveBeenCalledWith(SERVER, 'src/index.ts')
  })

  it('reads no other folder for an auto project or a single-folder project', async () => {
    const git = stubGit({})

    $projectTree.set([project({ folders: [CLIENT, SERVER], isAuto: true })])
    $reviewTurnBase.set({ [CLIENT]: 'a', [SERVER]: 'b' })
    $reviewOpen.set(true)
    await refreshReview()
    await flush()

    $projectTree.set([project({ folders: [CLIENT] })])
    await refreshReview()
    await flush()

    expect(git.list.mock.calls.map(call => call[0])).toEqual([CLIENT, CLIENT])
    expect($reviewTurnRoots.get()).toEqual([])
  })
})
