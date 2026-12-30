// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'

import { dropSavedMessages, migrateSavedMessages, readSavedMessages, setMessageSaved } from './saved-messages'

const owner = { connectionId: 'local', profile: 'work' }
const remote = { ...owner, connectionId: 'studio' }
const renamed = { ...owner, profile: 'research' }
const question = {
  sessionId: 'one',
  title: 'Travel',
  rowId: 12,
  role: 'user' as const,
  preview: 'Where?',
  timestamp: 123
}
const answer = { ...question, rowId: 13, role: 'assistant' as const, preview: 'Paris' }

afterEach(() => {
  localStorage.clear()
  vi.restoreAllMocks()
})

it('persists individual rows outside shared preferences and isolates profile and gateway through rename and deletion', async () => {
  setMessageSaved(owner, question, true)
  setMessageSaved(owner, answer, true)
  setMessageSaved(owner, answer, true)
  expect(Object.keys(localStorage).some(isSharedPreferenceKey)).toBe(false)
  vi.resetModules()
  const restarted = await import('./saved-messages')
  expect(restarted.readSavedMessages(owner)).toEqual([answer, question])
  expect(readSavedMessages(remote)).toEqual([])
  expect(readSavedMessages(renamed)).toEqual([])
  setMessageSaved(remote, question, true)
  setMessageSaved(owner, question, false)
  migrateSavedMessages(owner, renamed)
  expect(readSavedMessages(owner)).toEqual([])
  expect(readSavedMessages(renamed)).toEqual([answer])
  dropSavedMessages(renamed)
  expect(readSavedMessages(renamed)).toEqual([])
  expect(readSavedMessages(remote)).toEqual([question])
})

it('does not report success or lose earlier saves when storage is full', () => {
  setMessageSaved(owner, question, true)
  vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => {
    throw new DOMException('quota')
  })
  expect(setMessageSaved(owner, answer, true)).toBe(false)
  expect(readSavedMessages(owner)).toEqual([question])
})
it('retains distinct backend overrides and updates a matching target when the Desktop profile moves', () => {
  const alias = { ...remote, targetProfile: 'backend' }
  const direct = { ...remote, targetProfile: remote.profile }
  setMessageSaved(alias, question, true)
  setMessageSaved(direct, question, true)
  const destination = { ...remote, profile: 'renamed' }
  migrateSavedMessages(remote, destination)
  expect(readSavedMessages(remote)).toEqual([])
  expect(readSavedMessages(destination)).toEqual([
    { ...question, targetProfile: 'renamed' },
    { ...question, targetProfile: 'backend' }
  ])
  setMessageSaved({ ...destination, targetProfile: 'backend' }, question, false)
  expect(readSavedMessages(destination)).toEqual([{ ...question, targetProfile: 'renamed' }])
})
