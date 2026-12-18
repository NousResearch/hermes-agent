// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup, noteHoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { $previewTabs, closeRightRail, openPreview, type PreviewTab } from '@/store/preview'
import {
  agentLeasedTabId,
  bindAgentLease,
  handBackPreviewTab,
  laneLeaseKey,
  previewLeaseKey,
  releaseAgentLease,
  takeControlOfPreviewTab
} from '@/store/preview-lease'

import { actOnActivePreview } from './preview-act'
import { registerPreviewScriptRunner } from './preview-script-runner'

// Two parallel workers of chat s-1 (runtime rt-1), as the runtime stamps them, and the chat's own agent.
const lane = (id: string) => ({ lane: id, profile: null, runtimeId: 'rt-1', sessionId: 's-1' })
const WORKER_A = lane('sa-0-aaaa')
const WORKER_B = lane('sa-1-bbbb')
const CHAT_AGENT = { profile: null, runtimeId: 'rt-1', sessionId: 's-1' }

const USER_TAB = 'url:browser-user'

/** What use-preview-routing does for a worker's preview.open. */
function workerOpens(owner: ReturnType<typeof lane>, url: string): string {
  const key = previewLeaseKey(owner)!

  const id = openPreview(
    { kind: 'url', label: url, source: url, url },
    's-1',
    'rt-1',
    undefined,
    undefined,
    agentLeasedTabId(key) ?? null,
    true
  )

  bindAgentLease(key, id)

  return id
}

describe('parallel workers each work in their own Browser tab', () => {
  let cleanups: Array<() => void> = []
  const hits: string[] = []

  const runner = (tabId: string) =>
    registerPreviewScriptRunner(tabId, () => {
      hits.push(tabId)

      return Promise.resolve(JSON.stringify({ elements: [], success: true }))
    })

  beforeEach(() => {
    cleanups.forEach(cleanup => cleanup())
    cleanups = []
    hits.length = 0

    for (const key of ['rt-1', laneLeaseKey('rt-1', WORKER_A.lane), laneLeaseKey('rt-1', WORKER_B.lane)]) {
      releaseAgentLease(key)
    }

    closeRightRail()
    window.localStorage.clear()
    noteHoveredTreeGroup(null)
    // The person is browsing their own tab, focused.
    const userTab: PreviewTab = {
      id: USER_TAB,
      pinned: false,
      sessionId: 's-1',
      target: { kind: 'url', label: 'Docs', source: 'https://docs.test', url: 'https://docs.test' }
    }

    $previewTabs.set([userTab])
    $layoutTree.set(
      split('row', [group([`preview-tile:${USER_TAB}`], { active: `preview-tile:${USER_TAB}`, id: 'grp-user' })])
    )
    noteActiveTreeGroup('grp-user')
    cleanups.push(runner(USER_TAB))
  })

  it('keeps two workers and the person on three separate tabs; taking one back leaves the other running', async () => {
    const tabA = workerOpens(WORKER_A, 'http://127.0.0.1:5173/')
    const tabB = workerOpens(WORKER_B, 'http://127.0.0.1:5174/')

    cleanups.push(runner(tabA), runner(tabB))
    expect(new Set([tabA, tabB, USER_TAB]).size).toBe(3)

    // The pointer on the person's tab never redirects either worker.
    noteHoveredTreeGroup('grp-user')
    await actOnActivePreview({ kind: 'elements' }, undefined, WORKER_A)
    await actOnActivePreview({ kind: 'elements' }, undefined, WORKER_B)
    expect(hits).toEqual([tabA, tabB])

    // A worker that opened nothing borrows no one's tab.
    hits.length = 0
    const stray = await actOnActivePreview({ kind: 'elements' }, undefined, lane('sa-2-cccc'))

    expect(stray.success).toBe(false)
    expect(hits).toEqual([])

    // The person takes worker A's tab: A stops, B keeps going.
    takeControlOfPreviewTab(tabA, 'http://127.0.0.1:5173')
    const refusedA = await actOnActivePreview({ kind: 'elements' }, undefined, WORKER_A)

    await actOnActivePreview({ kind: 'elements' }, undefined, WORKER_B)
    expect(refusedA.success).toBe(false)
    expect(hits).toEqual([tabB])

    // The chat's own agent looks at the person's page, never a worker's tab.
    hits.length = 0
    await actOnActivePreview({ kind: 'elements' }, undefined, CHAT_AGENT)
    expect(hits).toEqual([USER_TAB])
    handBackPreviewTab(tabA)
  })

  it('reopens a worker in its own tab, never the sibling worker’s', () => {
    const tabA = workerOpens(WORKER_A, 'http://127.0.0.1:5173/')
    const tabB = workerOpens(WORKER_B, 'http://127.0.0.1:5174/')

    expect(workerOpens(WORKER_B, 'http://127.0.0.1:5174/login')).toBe(tabB)
    expect(workerOpens(WORKER_A, 'http://127.0.0.1:5173/login')).toBe(tabA)
    expect($previewTabs.get().find(tab => tab.id === USER_TAB)?.target).toMatchObject({ url: 'https://docs.test' })
  })
})
