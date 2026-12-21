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
  // No proof of a later prompt (the live copy's receipt is still pending): the card stays.
  expect(retireSupersededErrorCards(page, route, user('user-submission'))).toBe(page)
})

it('over every page of every transcript, a card retires on its own route only when a later prompt exists', () => {
  const route = { model: 'gpt-astra', provider: 'openai-api' }

  for (let mask = 0; mask < 1 << 4; mask += 1) {
    // Four turns, rows 2t+1 (prompt) and 2t+2 (reply); bit t set = that turn failed.
    const all = [0, 1, 2, 3].flatMap(turn => [
      user(`u${turn}`, 2 * turn + 1),
      mask & (1 << turn) ? failed(`a${turn}`, keyRejected) : reply(`a${turn}`)
    ])

    for (const receipt of [true, false]) {
      const live = receipt ? all[6] : { ...all[6], id: 'user-pending', rowId: undefined }

      for (let start = 0; start < all.length; start += 1) {
        for (let end = start + 1; end <= all.length; end += 1) {
          const shown = new Set(cards(retireSupersededErrorCards(all.slice(start, end), route, live)))

          for (const id of cards(all.slice(start, end))) {
            const turn = Number(id.slice(1))
            const page = all.slice(start, end)
            const pageHasLater = page.some(m => m.role === 'user' && Number(m.id.slice(1)) > turn)
            const provenByRow = receipt && turn < 3 && page.some(m => m.id === `u${turn}`)
            // Retired only when a later prompt is proven (in view, or by stored row); never otherwise.
            expect(shown.has(id)).toBe(!pageHasLater && !provenByRow)
          }
        }
      }
    }
  }
})

it('turns a card a later reply got past into a resolved history line, and keeps any card after the newest reply live', () => {
  const route = { model: 'gpt-astra', provider: 'openai-codex' }
  const busy: ErrorSurface = { code: 'rate_limit', layer: 'provider', provider: 'openai-codex', retryable: true }
  // The same turn recovered (or a hidden wake answered) after the limit: no later visible prompt.
  const recovered = [user('u1', 1), failed('a1', busy), reply('a2')]
  const painted = retireSupersededErrorCards(recovered, route)

  expect(cards(painted)).toEqual([])
  expect(painted.map(message => message.id)).toEqual(['u1', 'a1', 'a2'])
  expect(painted[1].resolvedError).toEqual({ error: 'HTTP 401', surface: busy })
  // View-only: the stored row keeps its error.
  expect(recovered[1].error).toBe('HTTP 401')

  // A failure after the newest reply is the live one; a streaming reply proves nothing yet.
  const active = [user('u1', 1), reply('a0'), failed('a1', busy)]
  expect(retireSupersededErrorCards(active, route)).toBe(active)
  for (const partial of [
    { pending: true },
    { interim: true },
    { interrupted: true },
    { recovered: true },
    { durableComplete: false }
  ]) {
    const unfinished = [user('u1', 1), failed('a1', busy), { ...reply('a2'), pending: false, ...partial }]
    expect(retireSupersededErrorCards(unfinished, route)).toBe(unfinished)
  }
})
