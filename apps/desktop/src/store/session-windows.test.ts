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

  // A connection lists several profiles in one window. A page where one of them failed holds that
  // profile's rows from the last page, so the connection is still only as deep as that page.
  it('keeps a connection at its last page while one of its profiles failed, then moves on the retry', () => {
    const lan = (id: string, profile: string) => makeSessionInfo({ id, connection_id: 'lan', profile })
    recordSessionWindows([lan('a1', 'alpha'), lan('b1', 'beta')], 50)

    recordSessionWindows([lan('b1', 'beta')], 100, [{ connection_id: 'lan', profile: 'alpha' }], null)
    expect($sessionWindows.get()).toEqual({ lan: 50 })

    recordSessionWindows([lan('a1', 'alpha'), lan('b1', 'beta')], 100, [], null)
    expect($sessionWindows.get()).toEqual({ lan: 100 })
  })
})
