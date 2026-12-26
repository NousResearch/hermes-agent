// A claim belongs to the turn, not to the id it wore when it was taken.

import { describe, expect, it } from 'vitest'

import { createSpeechLedger } from './speech-ledger'

const newLedger = () => createSpeechLedger({ readText: () => '', appendLine: () => {}, writeText: () => {}, now: () => 1 })

describe('bind carries the claim', () => {
  it('keeps the speaking window as the owner when nothing was committed yet', async () => {
    const ledger = newLedger()

    expect(await ledger.claim('turn:live-1', 'window-a')).toBe(true)
    await ledger.bind('turn:live-1', 'turn:42')

    expect(await ledger.claim('turn:42', 'window-b')).toBe(false)
    expect(await ledger.claim('turn:42', 'window-a')).toBe(true)
  })

  it('leaves the turn with the window that already holds its durable id', async () => {
    const ledger = newLedger()

    await ledger.claim('turn:live-1', 'window-a')
    await ledger.claim('turn:42', 'window-b')
    await ledger.bind('turn:live-1', 'turn:42')

    expect(await ledger.claim('turn:42', 'window-a')).toBe(false)
  })
})
