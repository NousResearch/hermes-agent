/**
 * A Stop follows its turn across the pending->durable bind, and a malformed row never poisons a
 * turn's cursor.
 */

import { describe, expect, it } from 'vitest'

import { createSpeechLedger, type SpanCommit, type SpeechLedgerIo } from './speech-ledger'

function makeIo(seed = '') {
  let text = seed
  const warned: string[] = []

  const io: SpeechLedgerIo & { text: () => string; warned: string[] } = {
    readText: () => text,
    appendLine: line => {
      text += line
    },
    writeText: next => {
      text = next
    },
    now: () => 1_000_000_000_000,
    pruneDays: 7,
    warn: message => warned.push(message),
    text: () => text,
    warned
  }

  return io
}

const span = (turnId: string, seq: number, start: number, text: string): SpanCommit => ({
  turnId,
  seq,
  spanHash: `h${seq}`,
  charRange: { start, end: start + text.length },
  text,
  status: 'played',
  at: 1_000_000_000_000
})

describe('halt follows the bind', () => {
  it('a turn halted under its provisional id reads halted under the durable id', async () => {
    const io = makeIo()
    const ledger = createSpeechLedger(io)

    await ledger.commit(span('turn:live-abc', 0, 0, 'hello'))
    await ledger.halt('turn:live-abc')
    await ledger.bind('turn:live-abc', 'turn:uid-u9')

    expect((await ledger.cursor('turn:uid-u9')).halted).toBe(true)

    // The file replays halt-then-bind in that order on the next launch.
    expect((await createSpeechLedger(makeIo(io.text())).cursor('turn:uid-u9')).halted).toBe(true)
  })

  it('a turn halted before it spoke anything stays halted across the bind', async () => {
    const io = makeIo()
    const ledger = createSpeechLedger(io)

    await ledger.halt('turn:live-abc')
    await ledger.bind('turn:live-abc', 'turn:uid-u9')

    expect((await ledger.cursor('turn:uid-u9')).halted).toBe(true)
    expect((await createSpeechLedger(makeIo(io.text())).cursor('turn:uid-u9')).halted).toBe(true)
  })
})

describe('malformed rows', () => {
  it('a commit without a character range is dropped, and the turn still reads', async () => {
    const io = makeIo()
    const ledger = createSpeechLedger(io)

    await ledger.commit(span('turn:a', 0, 0, 'hello'))
    await ledger.commit({ turnId: 'turn:a', seq: 1, text: 'broken', status: 'played' } as unknown as SpanCommit)

    expect(await ledger.cursor('turn:a')).toMatchObject({ committedSpans: 1, committedCharEnd: 5 })
    expect(io.text()).not.toContain('broken')
    expect(io.warned).toHaveLength(1)
  })

  it('a malformed span row already in the file is skipped on load', async () => {
    const good = JSON.stringify({ ...span('turn:a', 0, 0, 'hello'), t: 'span' })
    const bad = JSON.stringify({ t: 'span', turnId: 'turn:a', seq: 1, text: 'broken', status: 'played', at: 1 })
    const io = makeIo(`${good}\n${bad}\n`)
    const ledger = createSpeechLedger(io)

    expect(await ledger.cursor('turn:a')).toMatchObject({ committedSpans: 1, committedCharEnd: 5 })
    expect(await ledger.played!(Infinity)).toHaveLength(1)
    expect(io.warned).toHaveLength(1)
  })
})

describe('prune bounds bind and halt rows', () => {
  const DAY = 24 * 60 * 60 * 1000
  const NOW = 1_000_000_000_000

  const ioAt = (seed: string, now: number) => ({ ...makeIo(seed), now: () => now })

  const rows = (...records: object[]) => records.map(record => JSON.stringify(record)).join('\n') + '\n'

  it('drops old bind and halt rows whose turn has no spans left, and keeps recent ones', () => {
    const old = NOW - 30 * DAY

    const seed = rows(
      { t: 'bind', pendingTurnId: 'turn:live-old', turnId: 'turn:uid-old', at: old },
      { t: 'halt', turnId: 'turn:never-spoke', at: old },
      { t: 'bind', pendingTurnId: 'turn:live-new', turnId: 'turn:uid-new', at: NOW },
      { t: 'halt', turnId: 'turn:stopped-early', at: NOW },
      { ...span('turn:ancient', 0, 0, 'hello'), at: old, t: 'span' }
    )

    const io = ioAt(seed, NOW)

    createSpeechLedger(io)

    expect(io.text()).not.toContain('turn:uid-old')
    expect(io.text()).not.toContain('turn:never-spoke')
    expect(io.text()).toContain('turn:uid-new')
    expect(io.text()).toContain('turn:stopped-early')
  })

  it('rewrites even when no span turn is old, so stale rows cannot pile up', () => {
    const io = ioAt(rows({ t: 'halt', turnId: 'turn:never-spoke', at: NOW - 30 * DAY }), NOW)

    createSpeechLedger(io)

    expect(io.text()).not.toContain('turn:never-spoke')
  })

  it('a turn halted under its provisional id stays halted after a prune rewrite', async () => {
    const io = makeIo()
    const ledger = createSpeechLedger(io)

    await ledger.commit({ ...span('turn:old', 0, 0, 'old'), at: NOW - 30 * DAY })
    await ledger.commit(span('turn:live-abc', 0, 0, 'hello'))
    await ledger.halt('turn:live-abc')
    await ledger.bind('turn:live-abc', 'turn:uid-u9')

    const rewritten = ioAt(io.text(), NOW)

    createSpeechLedger(rewritten)
    expect(rewritten.text()).not.toContain('turn:old')
    expect((await createSpeechLedger(ioAt(rewritten.text(), NOW)).cursor('turn:uid-u9')).halted).toBe(true)
  })
})
