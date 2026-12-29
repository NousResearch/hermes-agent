// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, describe, expect, it } from 'vitest'

import { watchAtom } from './atom-churn'

describe('atom-churn Map equality', () => {
  const stops: Array<() => void> = []

  afterEach(() => {
    window.__ATOM_CHURN__?.stop()
    window.__ATOM_CHURN__?.clear()
    for (const stop of stops.splice(0)) {
      stop()
    }
  })

  it('counts a changed Map entry as real work and an equivalent Map republish as wasted', () => {
    const store = atom(new Map<string, Array<{ name: string }>>())
    stops.push(watchAtom('$profilesByConnection', store))

    const counter = window.__ATOM_CHURN__!
    counter.clear()
    counter.start()

    store.set(new Map([['local', [{ name: 'work' }]]]))
    expect(counter.report()[0]).toMatchObject({ name: '$profilesByConnection', notifies: 1, wasted: 0 })

    store.set(new Map([['local', [{ name: 'work' }]]]))
    expect(counter.report()[0]).toMatchObject({ name: '$profilesByConnection', notifies: 2, wasted: 1 })
  })
})
