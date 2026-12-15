// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup, noteHoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { $previewTabs, closeRightRail, closeRightRailTab, type PreviewTab } from '@/store/preview'

import { actOnActivePreview } from './preview-act'
import { registerPreviewScriptRunner } from './preview-script-runner'

// The agent of session s-1, as server-requests.ts addresses it.
const AGENT = { profile: null, runtimeId: 'rt-1', sessionId: 's-1' }

function browserTab(id: `url:${string}`, url: string): PreviewTab {
  return { id, pinned: false, sessionId: 's-1', target: { kind: 'url', label: 'Browser', source: url, url } }
}

describe('an agent stays in the tab it is working in', () => {
  let cleanups: Array<() => void> = []
  const hits: string[] = []

  const answer = (tabId: string) => () => {
    hits.push(tabId)

    return Promise.resolve(JSON.stringify({ elements: [], success: true }))
  }

  beforeEach(() => {
    for (const cleanup of cleanups) {
      cleanup()
    }

    cleanups = []
    hits.length = 0
    closeRightRail()
    window.localStorage.clear()
    noteHoveredTreeGroup(null)
    noteActiveTreeGroup(null)

    // Two Browser tabs in one session: the one the agent works in, and one the
    // user opened to read something else.
    $previewTabs.set([browserTab('url:browser-agent', 'https://a.test'), browserTab('url:browser-user', 'https://b.test')])
    $layoutTree.set(
      split('row', [
        group(['preview-tile:url:browser-agent'], { active: 'preview-tile:url:browser-agent', id: 'grp-agent' }),
        group(['preview-tile:url:browser-user'], { active: 'preview-tile:url:browser-user', id: 'grp-user' })
      ])
    )
    cleanups.push(registerPreviewScriptRunner('url:browser-agent', answer('url:browser-agent')))
    cleanups.push(registerPreviewScriptRunner('url:browser-user', answer('url:browser-user')))
    noteActiveTreeGroup('grp-agent')
  })

  it('keeps acting on its tab when the pointer moves to the user’s tab', async () => {
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    noteHoveredTreeGroup('grp-user')
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)

    expect(new Set(hits)).toEqual(new Set(['url:browser-agent']))
  })

  it('refuses rather than moving into another tab when its tab is closed', async () => {
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    hits.length = 0
    closeRightRailTab('url:browser-agent')
    noteActiveTreeGroup('grp-user')

    const result = await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)

    expect(result.success).toBe(false)
    expect(hits).toEqual([])
  })
})
