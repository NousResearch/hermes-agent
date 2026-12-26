// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'
import { $turnWorkFold, setTurnWorkFold } from '@/store/turn-work-fold'

const KEY = 'hermes.desktop.turnWorkFold.v1'

describe('the finished-turn fold preference', () => {
  beforeEach(() => {
    window.localStorage.clear()
    setTurnWorkFold(true)
  })

  it('is registered as machine-shared, so Desktop and this machine’s Webapp agree', () => {
    expect(isSharedPreferenceKey(KEY)).toBe(true)
  })

  it('adopts a peer removing the key, without re-creating a stored record', () => {
    // A peer's "back to default" is a removal. Echoing the fallback here would write a
    // record the peer deliberately deleted — the write-back defect, reached from the
    // other side. (The same contract for a corrupt value is covered by
    // `lib/persisted.test.ts`, which `persistentAtom` is built on.)
    setTurnWorkFold(false)
    window.localStorage.removeItem(KEY)
    window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: null, oldValue: 'false' }))

    expect($turnWorkFold.get()).toBe(true)
    expect(window.localStorage.getItem(KEY)).toBeNull()
  })

  it('follows a change made by another window on the same key', () => {
    // The other half of the same defect: a machine-shared preference with no `storage`
    // listener stays stale until reload, so a flip in one window disagrees with another.
    window.localStorage.setItem(KEY, 'false')
    window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: 'false', oldValue: 'true' }))

    expect($turnWorkFold.get()).toBe(false)
  })

  it('does not write the adopted value back when a peer removes the key', () => {
    // A peer’s "back to default" is a removal; echoing the fallback here would re-create
    // a stored record the peer deliberately deleted.
    setTurnWorkFold(false)
    window.localStorage.removeItem(KEY)
    window.dispatchEvent(new StorageEvent('storage', { key: KEY, newValue: null, oldValue: 'false' }))

    expect($turnWorkFold.get()).toBe(true)
    expect(window.localStorage.getItem(KEY)).toBeNull()
  })

  it('persists a real change made here', () => {
    setTurnWorkFold(false)

    expect($turnWorkFold.get()).toBe(false)
    expect(window.localStorage.getItem(KEY)).toBe('false')
  })
})
