// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { retireTurnToolProgress } from '@/app/session/hooks/use-message-stream/gateway-event/tools'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup, noteHoveredTreeGroup } from '@/components/pane-shell/tree/store'
import { selectRightRailTab } from '@/store/layout'
import { $previewTabs, closeRightRail, closeRightRailTab, openPreview, type PreviewTab } from '@/store/preview'
import {
  agentLeasedTabId,
  agentLeaseTurn,
  bindAgentLease,
  handBackPreviewTab,
  releaseAgentLease,
  takeControlOfPreviewTab,
  trackAgentAction
} from '@/store/preview-lease'

import { actOnActivePreview } from './preview-act'
import { type PreviewInputEvent, registerPreviewInput } from './preview-input'
import { registerPreviewScriptRunner } from './preview-script-runner'

// The agent of session s-1, as server-requests.ts addresses it.
const AGENT = { profile: null, runtimeId: 'rt-1', sessionId: 's-1' }
// A second lane of the same session.
const LANE_2 = { profile: null, runtimeId: 'rt-2', sessionId: 's-1' }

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
    releaseAgentLease('rt-1')
    releaseAgentLease('rt-2')
    handBackPreviewTab('url:browser-agent')
    handBackPreviewTab('url:browser-user')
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

  it('taking control of one lane’s tab stops that lane and leaves the other running', async () => {
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    noteActiveTreeGroup('grp-user')
    await actOnActivePreview({ kind: 'elements' }, undefined, LANE_2)
    hits.length = 0

    const running = trackAgentAction('url:browser-agent')

    takeControlOfPreviewTab('url:browser-agent', 'https://a.test')

    expect(running.signal.aborted).toBe(true)
    running.done()

    const refused = await actOnActivePreview({ kind: 'click', ref: 'e1' }, undefined, AGENT)
    const other = await actOnActivePreview({ kind: 'elements' }, undefined, LANE_2)

    expect(refused.success).toBe(false)
    expect(other.success).toBe(true)
    expect(hits).toEqual(['url:browser-user'])
  })

  it('a fresh lane never resolves a tab the user holds', async () => {
    takeControlOfPreviewTab('url:browser-agent', 'https://a.test')
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)

    expect(hits).toEqual(['url:browser-user'])
  })

  it('after a hand-back on another site the lane must look before it acts', async () => {
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    takeControlOfPreviewTab('url:browser-agent', 'https://elsewhere.test')
    handBackPreviewTab('url:browser-agent')
    hits.length = 0

    const blind = await actOnActivePreview({ kind: 'click', ref: 'e1' }, undefined, AGENT)

    expect(blind.success).toBe(false)
    expect(hits).toEqual([])

    const look = await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)

    expect(look.success).toBe(true)
  })

  it('a takeover mid-glide stops the click before any button goes down', async () => {
    const sent: PreviewInputEvent['type'][] = []

    cleanups.push(
      registerPreviewScriptRunner('url:browser-agent', () =>
        Promise.resolve(
          JSON.stringify({
            acted: 'the button',
            point: { x: 40, y: 40 },
            success: true
          })
        )
      ),
      registerPreviewInput('url:browser-agent', {
        focus: () => {},
        send: event => {
          sent.push(event.type)

          // The user grabs the tab as soon as the pointer starts moving.
          if (sent.length === 1) {
            takeControlOfPreviewTab('url:browser-agent', 'https://a.test')
          }
        }
      })
    )

    const result = await actOnActivePreview({ kind: 'click', selector: '#go' }, undefined, AGENT)

    expect(result.success).toBe(false)
    expect(sent).toEqual(['mouseMove'])
  })

  it('a failed look after a hand-back keeps refusing blind actions', async () => {
    await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    takeControlOfPreviewTab('url:browser-agent', 'https://elsewhere.test')
    handBackPreviewTab('url:browser-agent')
    cleanups.push(registerPreviewScriptRunner('url:browser-agent', () => Promise.reject(new Error('page gone'))))

    const look = await actOnActivePreview({ kind: 'elements' }, undefined, AGENT)
    const blind = await actOnActivePreview({ kind: 'click', ref: 'e1' }, undefined, AGENT)

    expect(look.success).toBe(false)
    expect(blind.success).toBe(false)
    expect(blind.error).toContain('handed this tab back')
  })

  it('a turn boundary, even a missed end, drops the lease and stale binds', () => {
    bindAgentLease('rt-1', 'url:browser-agent')
    const turn = agentLeaseTurn('rt-1')

    retireTurnToolProgress('message.start', 'rt-1')
    expect(agentLeasedTabId('rt-1')).toBeUndefined()

    // An open the finished turn started lands late: it binds nothing.
    bindAgentLease('rt-1', 'url:browser-agent', turn)
    expect(agentLeasedTabId('rt-1')).toBeUndefined()
  })

  it('a person’s link lands in the tab they hold, never the agent’s', () => {
    bindAgentLease('rt-1', 'url:browser-agent')
    takeControlOfPreviewTab('url:browser-user', 'https://b.test')
    selectRightRailTab('url:browser-user')

    openPreview(
      {
        kind: 'url',
        label: 'c',
        source: 'https://c.test',
        url: 'https://c.test'
      },
      's-1'
    )

    const byId = new Map($previewTabs.get().map(tab => [tab.id, tab.target.url]))

    expect(byId.get('url:browser-agent')).toBe('https://a.test')
    expect([...byId.values()]).toContain('https://c.test')
  })
})
