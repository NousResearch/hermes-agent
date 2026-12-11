import { describe, expect, it } from 'vitest'

import type { LiveTranscriptFragment } from '@/lib/voice-live'

import { LiveTranscriptPublishPacer, TRANSCRIPT_PUBLISH_MS } from './transcript-pacer'

// A hand-driven clock: timers fire only when `advance` crosses their deadline.
function harness() {
  let time = 1_000
  let nextId = 1
  const timers = new Map<number, { at: number; fn: () => void }>()
  const published: LiveTranscriptFragment[] = []

  const pacer = new LiveTranscriptPublishPacer({
    clearTimer: id => void timers.delete(id),
    now: () => time,
    publish: fragment => published.push(fragment),
    setTimer: (fn, ms) => {
      const id = nextId++

      timers.set(id, { at: time + ms, fn })

      return id
    }
  })

  const advance = (ms: number) => {
    const target = time + ms

    for (;;) {
      const due = [...timers.entries()].filter(([, timer]) => timer.at <= target).sort((a, b) => a[1].at - b[1].at)[0]

      if (!due) {
        break
      }

      time = due[1].at
      timers.delete(due[0])
      due[1].fn()
    }

    time = target
  }

  return { advance, pacer, published, timers }
}

describe('LiveTranscriptPublishPacer', () => {
  it('opens a new line immediately, then coalesces deltas within 100 ms into one publish', () => {
    const { advance, pacer, published } = harness()

    pacer.push('assistant', 'Hel')

    expect(published.map(fragment => fragment.text)).toEqual(['Hel'])

    advance(20)
    pacer.push('assistant', 'lo ')
    advance(30)
    pacer.push('assistant', 'there')

    expect(published).toHaveLength(1)

    advance(TRANSCRIPT_PUBLISH_MS)

    expect(published.map(fragment => fragment.text)).toEqual(['Hel', 'lo there'])
  })

  it('still flushes the trailing delta of a paced line', () => {
    const { advance, pacer, published } = harness()

    pacer.push('user', 'a')
    pacer.push('user', 'b')
    advance(TRANSCRIPT_PUBLISH_MS - 1)

    expect(published.map(fragment => fragment.text)).toEqual(['a'])

    advance(1)

    expect(published.map(fragment => fragment.text)).toEqual(['a', 'b'])
  })

  it('gives lines ids that only grow, even after old lines are evicted from the ring', () => {
    const { pacer } = harness()

    for (let turn = 0; turn < 250; turn += 1) {
      pacer.push('user', `line ${turn}`)
      pacer.endTurn()
    }

    const ids = pacer.lines().map(line => line.id)

    expect(ids).toHaveLength(200)
    expect(ids[0]).toBe(51)
    expect(ids.at(-1)).toBe(250)
    expect(ids).toEqual([...ids].sort((a, b) => a - b))

    pacer.push('user', 'next')

    expect(pacer.lines().at(-1)!.id).toBe(251)
  })

  it('keeps one id while an open line grows', () => {
    const { pacer } = harness()

    pacer.push('user', 'a')

    const before = pacer.lines()[0]!.id

    pacer.push('user', 'b')

    expect(pacer.lines()).toMatchObject([{ id: before, text: 'ab' }])
  })

  it('publishes only the new delta on later publishes', () => {
    const { advance, pacer, published } = harness()

    pacer.push('user', 'What is ')
    pacer.push('user', 'the weather')
    advance(TRANSCRIPT_PUBLISH_MS)

    expect(published.map(fragment => fragment.text)).toEqual(['What is ', 'the weather'])
    pacer.push('user', '?')
    advance(TRANSCRIPT_PUBLISH_MS)

    expect(published.map(fragment => fragment.text)).toEqual(['What is ', 'the weather', '?'])
    expect(pacer.lines().map(line => line.text)).toEqual(['What is the weather?'])
  })

  it('publishes the previous line and the new line immediately on a speaker change', () => {
    const { pacer, published } = harness()

    pacer.push('user', 'Hi')
    pacer.push('user', ' there')
    pacer.push('assistant', 'Hello')

    expect(published.map(({ speaker, text }) => ({ speaker, text }))).toEqual([
      { speaker: 'user', text: 'Hi' },
      { speaker: 'user', text: ' there' },
      { speaker: 'assistant', text: 'Hello' }
    ])
  })

  it('flushes the open line on endTurn and starts a new line afterwards', () => {
    const { pacer, published } = harness()

    pacer.push('assistant', 'One.')
    pacer.endTurn()

    expect(published.map(fragment => fragment.text)).toEqual(['One.'])

    pacer.push('assistant', 'Two.')
    pacer.flush()

    expect(published.map(fragment => fragment.text)).toEqual(['One.', 'Two.'])
    expect(pacer.lines().map(line => line.text)).toEqual(['One.', 'Two.'])
  })

  it('flush publishes the trailing remainder once and cancels the pending timer', () => {
    const { advance, pacer, published, timers } = harness()

    pacer.push('assistant', 'head')
    pacer.push('assistant', 'tail')
    pacer.flush()

    expect(published.map(fragment => fragment.text)).toEqual(['head', 'tail'])
    expect(timers.size).toBe(0)

    advance(TRANSCRIPT_PUBLISH_MS * 2)
    pacer.flush()

    expect(published).toHaveLength(2)
  })

  it('ignores empty deltas', () => {
    const { advance, pacer, published, timers } = harness()

    pacer.push('assistant', '')
    advance(TRANSCRIPT_PUBLISH_MS * 2)
    pacer.flush()

    expect(published).toEqual([])
    expect(timers.size).toBe(0)
    expect(pacer.lines()).toEqual([])
  })

  it('returns whole coalesced lines, oldest first', () => {
    const { pacer } = harness()

    pacer.push('user', 'Play ')
    pacer.push('user', 'some jazz')
    pacer.push('assistant', 'Sure, ')
    pacer.push('assistant', 'playing it.')
    pacer.endTurn()
    pacer.push('user', 'Thanks')

    expect(pacer.lines().map(({ speaker, text }) => ({ speaker, text }))).toEqual([
      { speaker: 'user', text: 'Play some jazz' },
      { speaker: 'assistant', text: 'Sure, playing it.' },
      { speaker: 'user', text: 'Thanks' }
    ])
  })

  it('never drops or duplicates a fragment across mixed publish paths', () => {
    const { advance, pacer, published } = harness()

    pacer.push('assistant', 'a')
    advance(TRANSCRIPT_PUBLISH_MS)
    pacer.push('assistant', 'b')
    pacer.push('assistant', 'c')
    pacer.flush()
    pacer.push('assistant', 'd')
    advance(50)
    pacer.push('user', 'x')
    pacer.endTurn()

    const assistant = published.filter(fragment => fragment.speaker === 'assistant').map(fragment => fragment.text)

    expect(assistant.join('')).toBe('abcd')
    expect(assistant).toEqual(['a', 'bc', 'd'])
    expect(published.filter(fragment => fragment.speaker === 'user').map(fragment => fragment.text)).toEqual(['x'])
  })

  it('does not publish after dispose', () => {
    const { advance, pacer, published } = harness()

    pacer.push('assistant', 'open')
    pacer.push('assistant', 'late')
    pacer.dispose()
    advance(TRANSCRIPT_PUBLISH_MS * 2)

    expect(published.map(fragment => fragment.text)).toEqual(['open'])
  })
})
