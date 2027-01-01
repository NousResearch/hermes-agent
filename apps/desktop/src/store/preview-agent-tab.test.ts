// @vitest-environment jsdom
import { beforeEach, expect, it } from 'vitest'

import { activePreviewTabFor } from '@/app/chat/right-rail/preview-active-tab'

import { type RightRailTabId, selectRightRailTab } from './layout'
import { $previewTabs, closeRightRail, closeRightRailTab, openAgentPreview, type PreviewTarget } from './preview'
import { freeAgentTab } from './preview-agent-tab'
import { openTabFromPage } from './preview-page-tab'
import { noteRoomMemberSession } from './room-views'
import { $activeSessionId, $selectedStoredSessionId } from './session'

const agent = { runtimeId: 'live-1', sessionId: 'chat-1' }
const page = (url: string): PreviewTarget => ({ kind: 'url', label: url, source: url, url })
const agentUrl = () => activePreviewTabFor(agent)?.target.url
const agentOpens = (url: string) => openAgentPreview(page(url), agent.sessionId, agent.runtimeId)

/** The user's own second tab in the same chat, now in front. */
function userLooksAt(url: string): RightRailTabId {
  const id: RightRailTabId = `url:user-${url}`

  $previewTabs.set([...$previewTabs.get(), { id, pinned: false, sessionId: agent.sessionId, target: page(url) }])
  selectRightRailTab(id)

  return id
}

beforeEach(() => {
  $activeSessionId.set(agent.runtimeId)
  $selectedStoredSessionId.set(agent.sessionId)
  closeRightRail()
  freeAgentTab(agent.runtimeId)
})

it('keeps an agent on its page while the user looks at another tab of the chat', () => {
  agentOpens('https://work.test/')
  const docs = userLooksAt('https://docs.test/')

  expect(agentUrl()).toBe('https://work.test/')

  // Its next address goes into its own tab, not over the page being read.
  agentOpens('https://work.test/2')
  expect(agentUrl()).toBe('https://work.test/2')
  expect($previewTabs.get().find(tab => tab.id === docs)?.target.url).toBe('https://docs.test/')

  // So does one after an HTML file: tabs never stack up.
  openAgentPreview(
    { kind: 'file', label: 'a', path: '/a.html', previewKind: 'html', source: '/a.html', url: 'file:///a.html' },
    agent.sessionId,
    agent.runtimeId
  )
  agentOpens('https://work.test/3')
  expect($previewTabs.get().filter(tab => tab.target.kind === 'url')).toHaveLength(2)

  // A page its click opened in a new tab is where it goes on.
  openTabFromPage(activePreviewTabFor(agent)?.id, 'https://work.test/popup')
  selectRightRailTab(docs)
  expect(agentUrl()).toBe('https://work.test/popup')

  // The next turn starts from what the user looks at.
  freeAgentTab(agent.runtimeId)
  expect(agentUrl()).toBe('https://docs.test/')
})

it('never moves an agent on to the tab beside its own', () => {
  agentOpens('https://work.test/')
  const docs = userLooksAt('https://docs.test/')
  closeRightRailTab(activePreviewTabFor(agent)!.id)

  expect(activePreviewTabFor(agent)).toBeNull()

  agentOpens('https://work.test/again')
  expect(agentUrl()).toBe('https://work.test/again')
  expect($previewTabs.get().find(tab => tab.id === docs)?.target.url).toBe('https://docs.test/')

  // Nor when its page is out of its reach for now, as another chat's pin is for a chat in the background.
  const own = activePreviewTabFor(agent)!.id
  $previewTabs.set($previewTabs.get().map(tab => (tab.id === own ? { ...tab, sessionId: 'chat-2' } : tab)))
  expect(activePreviewTabFor(agent)).toBeNull()

  // A group-chat bot goes by what is in front, as no window hears its next turn start.
  noteRoomMemberSession('bot', 'room-1')
  openAgentPreview(page('https://bot.test/'), 'bot', undefined, null, null, true)
  const bot = { runtimeId: 'bot', sessionId: 'bot' }
  $previewTabs.set([...$previewTabs.get(), { ...activePreviewTabFor(bot)!, id: 'url:bot-2' }])
  selectRightRailTab('url:bot-2')
  expect(activePreviewTabFor(bot)?.id).toBe('url:bot-2')
})
