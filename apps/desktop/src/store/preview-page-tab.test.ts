import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { activePreviewTabFor } from '@/app/chat/right-rail/preview-active-tab'
import { noteAgentTouch, noteTabOpened, noteUserTouch, userTouchedLast } from '@/lib/preview-touch'

import { recentPagesOwnerOfTab } from './browser-recents'
import { $rightRailActiveTabId } from './layout'
import { $offscreenPreviewOpen, $previewTabs, closeRightRail, openPreview, openUrlInNewBrowserTab } from './preview'
import { openTabFromPage } from './preview-page-tab'
import { $selectedStoredSessionId } from './session'

const page = (url: string) => ({ kind: 'url' as const, label: url, source: url, url })
const urls = () => $previewTabs.get().map(tab => tab.target.url)

function reset() {
  $selectedStoredSessionId.set(null)
  closeRightRail()
}

describe('openTabFromPage', () => {
  beforeEach(reset)
  afterEach(reset)

  it('opens right after the page that asked, in its chat, and is the tab the agent now works in', () => {
    $selectedStoredSessionId.set('chat-a')
    openPreview(page('https://shop.example'))
    const [opener] = $previewTabs.get()
    openUrlInNewBrowserTab('https://last.example', 'last')

    expect(openTabFromPage(opener.id, 'https://shop.example/item')).toBe(true)

    expect(urls()).toEqual(['https://shop.example', 'https://shop.example/item', 'https://last.example'])
    const [, opened] = $previewTabs.get()
    expect(opened.sessionId).toBe('chat-a')
    expect($rightRailActiveTabId.get()).toBe(opened.id)
    expect(activePreviewTabFor('chat-a')?.id).toBe(opened.id)
  })

  it('stays with a chat that is out of view, without moving the one on screen', () => {
    $selectedStoredSessionId.set('chat-a')
    openPreview(page('https://a.example'))
    const [opener] = $previewTabs.get()
    $selectedStoredSessionId.set('chat-b')
    openPreview(page('https://b.example'))
    const front = $rightRailActiveTabId.get()

    expect(openTabFromPage(opener.id, 'https://a.example/next')).toBe(true)

    const opened = $previewTabs.get()[1]
    expect(opened).toMatchObject({ sessionId: 'chat-a', target: { url: 'https://a.example/next' } })
    expect($rightRailActiveTabId.get()).toBe(front)
    expect($offscreenPreviewOpen.get()).toEqual({ id: opened.id })
  })

  it('counts as visited by the user only when the user, not the agent, clicked the link', () => {
    openPreview(page('https://a.example'))
    const [opener] = $previewTabs.get()

    // The new tab's pane asks this as it mounts.
    const visited = (url: string) => {
      openTabFromPage(opener.id, url)
      const [, opened] = $previewTabs.get()
      noteTabOpened(opened.id, url)

      return userTouchedLast(opened.id)
    }

    noteUserTouch(opener.id)
    expect(visited('https://a.example/mine')).toBe(true)
    noteAgentTouch(opener.id)
    expect(visited('https://a.example/agent')).toBe(false)
  })

  it('lists its visits under the machine of the page that asked', () => {
    openPreview(page('https://a.example'))
    const [opener] = $previewTabs.get()
    $previewTabs.set([{ ...opener, connectionId: 'studio' }])

    openTabFromPage(opener.id, 'https://a.example/next')

    const [, opened] = $previewTabs.get()
    expect(recentPagesOwnerOfTab(opened.sessionId, opened.id)).toContain('studio')
    expect(recentPagesOwnerOfTab(opened.sessionId, opened.id)).toBe(recentPagesOwnerOfTab(opener.sessionId, opener.id))
  })

  it('opens nothing for a page that is not one of this window’s tabs', () => {
    expect(openTabFromPage('url:browser-gone', 'https://a.example')).toBe(false)
    expect(urls()).toEqual([])
  })
})
