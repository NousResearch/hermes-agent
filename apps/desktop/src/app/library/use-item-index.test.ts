// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { $itemHistory, _resetItemHistoryForTests, EMPTY_HISTORY } from '@/store/item-history'
import { _resetItemIndexForTests, ownerIndex, recordChatMessages } from '@/store/item-index'

import { useItemIndex } from './use-item-index'

afterEach(() => {
  _resetItemHistoryForTests()
  _resetItemIndexForTests()
  window.localStorage.clear()
})

it('keeps the earlier file when a streamed reply brings an older chat back into the recent window', () => {
  const chat = { connectionId: 'local', profile: 'design', sessionId: 'poster' }

  recordChatMessages(chat, [{ role: 'assistant', content: 'MEDIA:/out/brief.md', timestamp: 1000 }])
  const { chats } = ownerIndex('local').snapshot

  _resetItemIndexForTests()
  window.localStorage.clear()
  $itemHistory.set({ local: { ...EMPTY_HISTORY, chats, pages: 1 } })
  recordChatMessages(chat, [{ role: 'assistant', content: 'MEDIA:/out/final.md', timestamp: 2000 }])

  const { result, unmount } = renderHook(() => useItemIndex({ autoRefresh: false }))

  expect(result.current.items.map(item => item.label)).toEqual(['final.md', 'brief.md'])
  expect(result.current.history.chats).toBe(1)
  unmount()
})
