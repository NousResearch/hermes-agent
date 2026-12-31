import { beforeEach, expect, it, vi } from 'vitest'

import { noteBrowserPage } from './browser-pages'
import { dropClosedChat, dropClosedTabs } from './closed-tabs'
import { $rightRailActiveTabId } from './layout'
import {
  $previewTabs,
  closeRightRail,
  closeRightRailTab,
  getPreviewScope,
  openUrlInNewBrowserTab,
  type PreviewTab,
  previewTabOwnerProfile,
  previewTabsFor,
  setPreviewScope
} from './preview'
import type { ClosedPageChat } from './preview-closed-page'
import { $draftMachine } from './preview-ownership'
import { $selectedStoredSessionId, $sessions } from './session'
import { reopenLastClosedTile } from './session-states'

const urls = () => $previewTabs.get().map(tab => tab.target.url)

/** What the app does to bring a chat to the front: its agent's pages, then the chat. */
const goTo = vi.fn(({ chat, profile }: ClosedPageChat) => {
  setPreviewScope(profile)
  $selectedStoredSessionId.set(chat)

  return true
})

function front(chat: null | string, agent = 'blue') {
  $selectedStoredSessionId.set(chat)
  setPreviewScope(agent)
}

/** Opens and closes a page, with `extra` written on it first; returns it as it was. */
function closedPage(name: string, extra: object = {}): PreviewTab {
  openUrlInNewBrowserTab(`https://${name}.example/`, name)
  const id = $previewTabs.get().at(-1)!.id
  $previewTabs.set($previewTabs.get().map(tab => (tab.id === id ? { ...tab, ...extra } : tab)))
  const tab = $previewTabs.get().at(-1)!
  closeRightRailTab(id)

  return tab
}

beforeEach(() => {
  dropClosedTabs('blue')
  dropClosedTabs('red')
  dropClosedTabs('conn:attic::blue')
  $draftMachine.set(null)
  $sessions.set([
    { connection_id: 'local', id: 'chat-a', profile: 'blue' },
    { connection_id: 'local', id: 'chat-b', profile: 'blue' },
    { connection_id: 'local', id: 'chat-red', profile: 'red' },
    { connection_id: 'attic', id: 'chat-attic', profile: 'blue' }
  ] as never)
  front('chat-a')
  closeRightRail()
  dropClosedChat(['chat-a', 'chat-b', 'chat-red', 'chat-attic'])
  goTo.mockClear()
})

it('reopens closed pages, last one first, at the address they showed and in their place', () => {
  for (const name of ['one', 'two', 'three']) {
    openUrlInNewBrowserTab(`https://${name}.example/`, name)
  }

  const [, two, three] = $previewTabs.get()
  noteBrowserPage(two.id, { title: 'Two', url: 'https://two.example/deep' })
  closeRightRailTab(two.id)
  closeRightRailTab(three.id)
  expect(urls()).toEqual(['https://one.example/'])

  reopenLastClosedTile(goTo)
  expect(urls()).toEqual(['https://one.example/', 'https://three.example/'])

  reopenLastClosedTile(goTo)
  expect(urls()).toEqual(['https://one.example/', 'https://two.example/deep', 'https://three.example/'])
  expect($rightRailActiveTabId.get()).toBe(two.id)
  expect(goTo).not.toHaveBeenCalled()
})

it('goes to the chat, agent and machine of a page instead of giving the page to the chat in front', () => {
  const ofA = closedPage('a')
  front('chat-red', 'red')
  const ofRed = closedPage('red')
  front('chat-attic')
  const ofAttic = closedPage('attic')
  front('chat-b')

  for (const [tab, agent] of [
    [ofAttic, 'blue'],
    [ofRed, 'red'],
    [ofA, 'blue']
  ] as const) {
    reopenLastClosedTile(goTo)
    expect(goTo.mock.lastCall![0]).toMatchObject({ chat: tab.sessionId, profile: agent })
    expect(getPreviewScope()).toBe(agent)
    expect($previewTabs.get()).toContainEqual(tab)
    expect(previewTabOwnerProfile(tab.id)).toBe(agent)
    expect($rightRailActiveTabId.get()).toBe(tab.id)
    expect(previewTabsFor('chat-b')).toEqual([])
  }

  expect(goTo).toHaveBeenCalledTimes(3)
})

it('keeps the pin and the group chat of a page, and a pinned page needs no other chat of its agent', () => {
  const pinned = closedPage('pin', { pinned: true })
  const room = closedPage('room', { openedInRoom: 'room-1', pinned: true, room: 'room-1/red' })
  front('chat-b')

  reopenLastClosedTile(goTo)
  reopenLastClosedTile(goTo)
  expect(goTo).not.toHaveBeenCalled()
  expect($previewTabs.get()).toEqual([pinned, room])

  closeRightRailTab(room.id)
  closeRightRailTab(pinned.id)
  front('chat-red', 'red')
  reopenLastClosedTile(goTo)
  expect(goTo).toHaveBeenCalledOnce()
  expect(getPreviewScope()).toBe('blue')
})

it('drops the pages of a deleted chat or agent and takes the next one', () => {
  const kept = closedPage('kept')
  front('chat-b')
  closedPage('gone')
  front('chat-red', 'red')
  closedPage('gone-too')
  front('chat-a')

  dropClosedChat(['chat-b'], { connectionId: 'attic', profile: 'blue' })
  dropClosedChat(['chat-b'], { connectionId: 'local', profile: 'blue' })
  dropClosedTabs('red')
  reopenLastClosedTile(goTo)

  expect(goTo).not.toHaveBeenCalled()
  expect($previewTabs.get()).toEqual([kept])
})

it('keeps a page of a new chat for that chat, and passes it over elsewhere', () => {
  front('chat-a')
  const ofA = closedPage('a')
  front(null)
  const ofDraft = closedPage('draft')
  front('chat-a')

  reopenLastClosedTile(goTo)
  expect($previewTabs.get()).toEqual([ofA])

  front(null)
  reopenLastClosedTile(goTo)
  expect($previewTabs.get()).toEqual([ofDraft, ofA])
  expect(goTo).not.toHaveBeenCalled()
})
