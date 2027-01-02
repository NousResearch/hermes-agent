// @vitest-environment jsdom
import { expect, it } from 'vitest'

import { $activeTreeGroup } from '@/components/pane-shell/tree/store'

import { $frontedChat, enterPane, frontFor, watchOpen } from './fronted-chat'

it('leaves the zone in use alone when a chat opens after the user moved on', () => {
  $activeTreeGroup.set('here')
  const watch = watchOpen()
  document.body.dispatchEvent(new Event('pointerdown', { bubbles: true }))
  frontFor(watch, () => enterPane('zone', 'session-tile:late'))
  expect($activeTreeGroup.get()).toBe('here')

  frontFor(watchOpen(), () => enterPane('zone', 'session-tile:late'))
  expect($activeTreeGroup.get()).toBe('zone')
})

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
