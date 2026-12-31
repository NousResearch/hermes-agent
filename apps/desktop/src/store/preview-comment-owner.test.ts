// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

const front = vi.hoisted(() => ({ room: false }))

vi.mock('./workspace-focus', () => ({ $groupChatInFront: { get: () => front.room } }))
vi.mock('./session-focus', async original => ({
  ...(await original<Record<string, unknown>>()),
  $frontContentPane: { get: () => 'plugin-workspace:hermes-bots:group:sales' }
}))

const { freshDraftScope } = await import('./composer')
const { $previewTabs, newBrowserTab, openBrowserTab } = await import('./preview')
const { openTabFromPage } = await import('./preview-page-tab')
const { previewCommentOwner } = await import('./preview-comment-owner')
const { $pendingRuntimeByTab } = await import('./preview-ownership')

const tab = {
  id: 'browser-1',
  target: { kind: 'url', label: '', source: '', url: 'http://site.test' }
} as never as Parameters<typeof previewCommentOwner>[0]

afterEach(() => {
  front.room = false
  $pendingRuntimeByTab.set(new Map())
  $previewTabs.set([])
  window.document.body.innerHTML = ''
})

it('names the chat, the room of a bot, or nobody', () => {
  expect(previewCommentOwner({ ...tab, sessionId: 'chat-b' })).toEqual({ conversationId: 'chat-b' })
  expect(previewCommentOwner(tab)).toEqual({ conversationId: freshDraftScope() })
  expect(previewCommentOwner({ ...tab, room: '["room-1","scout","local"]' })).toEqual({ room: 'id:room-1' })
  expect(previewCommentOwner({ ...tab, pinned: true })).toBe('active')

  $pendingRuntimeByTab.set(new Map([[tab.id, 'runtime-of-another-chat']]))
  expect(previewCommentOwner(tab)).toBeNull()
})

it('remembers the group room a tab is opened in, not another one on screen', () => {
  window.document.body.innerHTML = ['design', 'sales']
    .map(
      name => `<div data-preview-annotate-destination="group" data-preview-annotate-composer-key="id:${name}"
        data-preview-annotate-pane="plugin-workspace:hermes-bots:group:${name}"></div>`
    )
    .join('')
  front.room = true
  newBrowserTab()
  expect(previewCommentOwner($previewTabs.get()[0])).toMatchObject({ room: 'id:sales' })

  // A room that takes no comments: they do not go to the chat behind it instead.
  window.document.body.innerHTML = ''
  $previewTabs.set([])
  newBrowserTab()
  expect(previewCommentOwner($previewTabs.get()[0])).toBeNull()
})

it.each([
  ['a room', 'sales', { room: 'id:sales' }],
  ['a room that takes no comments', '', null]
])('a tab that a page opens belongs where that page does: %s', (_name, key, owner) => {
  window.document.body.innerHTML = key
    ? `<div data-preview-annotate-destination="group" data-preview-annotate-composer-key="id:${key}"
        data-preview-annotate-pane="plugin-workspace:hermes-bots:group:${key}"></div>`
    : ''
  front.room = true
  newBrowserTab()
  const [opener] = $previewTabs.get()
  front.room = false
  expect(openTabFromPage(opener.id, 'http://site.test/next')).toBe(true)

  // Shown again from another place, a tab stays whose it was.
  openBrowserTab()
  const tabs = $previewTabs.get()
  expect(tabs).toHaveLength(2)

  for (const item of tabs) {
    const found = previewCommentOwner(item)
    expect(found && typeof found === 'object' ? { room: found.room } : found).toEqual(owner)
  }
})
