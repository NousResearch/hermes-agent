import { beforeEach, describe, expect, it } from 'vitest'

import { makeSessionInfo } from '@/test/session-info'

import { $sessionWindows, recordSessionWindows } from './session-windows'

describe('recordSessionWindows', () => {
  beforeEach(() => $sessionWindows.set({}))

  it('moves only the connections a page delivered rows from', () => {
    recordSessionWindows(
      [makeSessionInfo({ id: 'a', connection_id: 'lan' }), makeSessionInfo({ id: 'b', connection_id: 'studio' })],
      50
    )
    // The raised page reached lan only: studio's read failed, so its rows are still from the 50-row page.
    recordSessionWindows([makeSessionInfo({ id: 'a', connection_id: 'lan' }), makeSessionInfo({ id: 'c' })], 100)

    expect($sessionWindows.get()).toEqual({ lan: 100, studio: 50 })
  })
})
