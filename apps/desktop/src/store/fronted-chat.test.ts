// @vitest-environment jsdom
import { expect, it } from 'vitest'

import { $frontedChat, enterPane, frontFor, watchOpen } from './fronted-chat'

it('gives a slow open the keyboard only while the user has not moved on', () => {
  const finish = (move?: () => void) => {
    $frontedChat.set(null)
    const watch = watchOpen()
    move?.()
    frontFor(watch, () => enterPane('zone', 'session-tile:late'))

    return $frontedChat.get()?.target ?? null
  }

  const field = document.body.appendChild(document.createElement('input'))

  expect(finish()).toBe('tile:late')
  expect(finish(() => field.focus())).toBeNull()
  expect(finish(() => document.body.dispatchEvent(new Event('pointerdown', { bubbles: true })))).toBeNull()
  expect(
    finish(() => document.body.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'a' })))
  ).toBeNull()
})
