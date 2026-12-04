import { expect, it } from 'vitest'

import type { ErrorSurface } from '@/lib/error-surface'

import { retireSupersededErrorCards } from './error-cards'
import { textPart } from './parts'
import type { ChatMessage } from './types'

const keyRejected: ErrorSurface = {
  code: 'auth',
  layer: 'auth',
  model: 'gpt-astra',
  provider: 'openai-api',
  retryable: false
}

const user = (id: string, rowId?: number): ChatMessage => ({ id, role: 'user', parts: [textPart(`ask ${id}`)], rowId })

const failed = (id: string, surface: ErrorSurface, text = ''): ChatMessage => ({
  id,
  role: 'assistant',
  parts: text ? [textPart(text)] : [],
  error: 'HTTP 401',
  errorSurface: surface
})

const reply = (id: string): ChatMessage => ({ id, role: 'assistant', parts: [textPart(`reply ${id}`)] })

const cards = (messages: ChatMessage[]) => messages.filter(message => message.error).map(message => message.id)

it('keeps the card while the session still runs on the route that failed, and retires it once the user leaves it', () => {
  const messages = [user('u1', 1), failed('a1', keyRejected)]

  // Same route: the card is the way forward.
  expect(retireSupersededErrorCards(messages, { model: 'gpt-astra', provider: 'openai-api' })).toBe(messages)
  // Same model on another provider (the subscription route), or another model: the card is history.
  expect(cards(retireSupersededErrorCards(messages, { model: 'gpt-astra', provider: 'openai-codex' }))).toEqual([])
  expect(cards(retireSupersededErrorCards(messages, { model: 'other', provider: 'openai-api' }))).toEqual([])
  // A failure that is not the provider's (the disk filled) stays: another route fixes nothing.
  const disk = [user('u1', 1), failed('a1', { ...keyRejected, code: 'disk_full', layer: 'disk' })]
  expect(retireSupersededErrorCards(disk, { model: 'other', provider: 'openai-codex' })).toBe(disk)
  // Bare `custom` names no route (the session reports the named endpoint), so only the model decides.
  const custom = [user('u1', 1), failed('a1', { ...keyRejected, provider: 'custom' })]
  expect(retireSupersededErrorCards(custom, { model: 'gpt-astra', provider: 'custom:mock' })).toBe(custom)
})

it('retires a card a later turn superseded, on any route, and keeps partial output of the failed reply', () => {
  const messages = [user('u1', 1), failed('a1', keyRejected, 'half an answer'), user('u2', 3), reply('a2')]
  const painted = retireSupersededErrorCards(messages, { model: 'gpt-astra', provider: 'openai-api' })

  expect(cards(painted)).toEqual([])
  expect(painted.map(message => message.id)).toEqual(['u1', 'a1', 'u2', 'a2'])
  // View-only: the session state keeps the error the ordinal space reads.
  expect(messages[1].error).toBe('HTTP 401')

  const bare = [user('u1', 1), failed('a1', keyRejected), user('u2', 3), reply('a2')]
  expect(retireSupersededErrorCards(bare, { model: '', provider: '' }).map(message => message.id)).toEqual([
    'u1',
    'u2',
    'a2'
  ])

  // An older history page that stops before the newer prompt is still history: the
  // conversation's latest prompt (from the live tail) decides, not the page's last row.
  const page = [user('u1', 1), failed('a1', keyRejected)]
  const route = { model: 'gpt-astra', provider: 'openai-api' }
  expect(cards(retireSupersededErrorCards(page, route, user('u2-live', 3)))).toEqual([])
  expect(retireSupersededErrorCards(page, route, user('u1-live', 1))).toBe(page)
})
