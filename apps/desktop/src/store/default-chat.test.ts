// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.defaultChat'

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
})

it('stores a default chat with its owner and reads it back across reloads', async () => {
  const mod = await import('./default-chat')
  const chat = { id: 'chat-1', owner: { connectionId: 'local', profile: 'work' } }

  mod.setDefaultChat(chat)

  expect(JSON.parse(localStorage.getItem(KEY) ?? 'null')).toEqual(chat)

  vi.resetModules()
  const restored = await import('./default-chat')
  expect(restored.getDefaultChat()).toEqual(chat)

  restored.setDefaultChat(null)
  expect(localStorage.getItem(KEY)).toBeNull()
  expect(restored.getDefaultChat()).toBeNull()
})

it('drops a stored value this build cannot read', async () => {
  localStorage.setItem(KEY, JSON.stringify({ id: '', owner: { connectionId: 'local', profile: 'default' } }))

  const mod = await import('./default-chat')

  expect(mod.getDefaultChat()).toBeNull()
  expect(localStorage.getItem(KEY)).toBeNull()
})

it('matches only the same chat id and owner', async () => {
  const { isSameDefaultChat } = await import('./default-chat')
  const chat = { id: 'chat-1', owner: { connectionId: 'local', profile: 'work' } }

  expect(isSameDefaultChat(chat, 'chat-1', { connectionId: 'local', profile: 'work' })).toBe(true)
  expect(isSameDefaultChat(chat, 'chat-1', { connectionId: 'local', profile: 'default' })).toBe(false)
  expect(isSameDefaultChat(chat, 'chat-2', { connectionId: 'local', profile: 'work' })).toBe(false)
  expect(isSameDefaultChat(null, 'chat-1', { connectionId: 'local', profile: 'work' })).toBe(false)
})
