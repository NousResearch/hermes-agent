import { describe, expect, it } from 'vitest'

import { createSpeechLedger, type LedgerCursor, type SpanCommit, type SpeechLedgerIo } from './speech-ledger'

function makeIo(seed = '', now = () => 1_000_000_000_000) {
  let text = seed

  const io: SpeechLedgerIo & { text: () => string } = {
    readText: () => {
      if (!text) {
        throw new Error('ENOENT')
      }

      return text
    },
    appendLine: line => {
      text += line
    },
    writeText: next => {
      text = next
    },
    now,
    pruneDays: 7,
    text: () => text
  }

  return io
}

const span = (turnId: string, seq: number, start: number, text: string, at = 1_000_000_000_000): SpanCommit => ({
  turnId,
  seq,
  spanHash: `h${seq}`,
  charRange: { start, end: start + text.length },
  text,
  status: 'played',
  at
})

describe('createSpeechLedger', () => {
  it('a repeated (turnId, seq) commit is dropped', async () => {
    const ledger = createSpeechLedger(makeIo())

    await ledger.commit(span('turn:a', 0, 0, 'hello'))
    await ledger.commit(span('turn:a', 0, 0, 'hello'))

    expect(ledger.size()).toBe(1)
    expect(await ledger.cursor('turn:a')).toMatchObject({ committedSpans: 1, committedCharEnd: 5 })
  })

  it('the cursor only advances', async () => {
    const ledger = createSpeechLedger(makeIo())
    const reads: LedgerCursor[] = []

    for (let i = 0; i < 3; i += 1) {
      await ledger.commit(span('turn:a', i, i * 10, 'x'.repeat(10) as string))
      reads.push(await ledger.cursor('turn:a'))
    }

    for (let i = 1; i < reads.length; i += 1) {
      expect(reads[i].committedSpans).toBeGreaterThanOrEqual(reads[i - 1].committedSpans)
      expect(reads[i].committedCharEnd).toBeGreaterThanOrEqual(reads[i - 1].committedCharEnd)
    }
  })

  it('bind moves the cursor from the pending id to the durable id exactly once', async () => {
    const ledger = createSpeechLedger(makeIo())

    await ledger.commit(span('turn:pending:0', 0, 0, 'first part'))
    await ledger.bind('turn:pending:0', 'turn:106')

    expect(await ledger.cursor('turn:pending:0')).toMatchObject({ committedSpans: 0, committedCharEnd: 0 })
    expect(await ledger.cursor('turn:106')).toMatchObject({ committedSpans: 1, committedCharEnd: 10 })
  })

  it('a durable row id bound to its uid reads the uid cursor, so a commit under it is never lost', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.bind('turn:437851@local/default', 'turn:uid-f313@local/default')
    await first.commit(span('turn:uid-f313@local/default', 0, 0, 'The gate verdict is in.'))
    await first.commit(span('turn:uid-f313@local/default', 1, 24, 'Reading the review:'))

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(await reloaded.cursor('turn:437851@local/default')).toMatchObject({
      committedSpans: 2,
      committedCharEnd: 43
    })

    await reloaded.commit(span('turn:437851@local/default', 2, 44, 'Next part.'))

    expect(await reloaded.cursor('turn:437851@local/default')).toMatchObject({ committedSpans: 3 })
    expect(await reloaded.cursor('turn:uid-f313@local/default')).toMatchObject({ committedSpans: 3 })
  })

  it('restart: the file replays so the cursor survives and no span re-speaks', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:a', 0, 0, 'sentence one. '))
    await first.bind('turn:pending:2', 'turn:210')

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(await reloaded.cursor('turn:a')).toMatchObject({ committedSpans: 1, committedCharEnd: 14 })
    expect(reloaded.size()).toBe(1)
  })

  it('tolerates a torn final line (crash mid-append) without losing earlier decisions', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:a', 0, 0, 'kept'))

    const reloaded = createSpeechLedger(makeIo(`${io.text()}{"t":"span","turnId":"turn:b"`))

    expect(reloaded.size()).toBe(1)
    expect(await reloaded.cursor('turn:a')).toMatchObject({ committedSpans: 1, committedCharEnd: 4 })
  })

  it('prunes turns older than the retention window on startup', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:old', 0, 0, 'ancient', 1_000))
    await first.commit(span('turn:new', 0, 0, 'recent', 1_000_000_000_000))

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(reloaded.turnIds()).toEqual(['turn:new'])
  })

  it('claim: the first window wins, a peer is denied, the owner is idempotent', async () => {
    const ledger = createSpeechLedger(makeIo())

    expect(await ledger.claim('turn:a', 'window-1')).toBe(true)
    expect(await ledger.claim('turn:a', 'window-1')).toBe(true)
    expect(await ledger.claim('turn:a', 'window-2')).toBe(false)
  })

  it('the bind row is durable — the durable cursor survives a restart (no whole-turn repeat)', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:pending:2', 0, 0, 'first part'))
    await first.bind('turn:pending:2', 'turn:210')

    // The bind goes through the SAME fsynced append path as a span commit.
    expect(io.text()).toContain('"t":"bind"')

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(await reloaded.cursor('turn:210')).toMatchObject({ committedSpans: 1, committedCharEnd: 10 })
  })

  it('without the durable bind the durable id reads zero — the turn repeats WHOLE', async () => {
    const partial = `${JSON.stringify({ ...span('turn:pending:2', 0, 0, 'first part'), t: 'span' })}\n`
    const reloaded = createSpeechLedger(makeIo(partial))

    // The span exists, but under the pending id only: the durable id the core resolves to
    // now reads a zero cursor, so the whole turn would be re-spoken.
    expect(await reloaded.cursor('turn:210')).toMatchObject({ committedSpans: 0, committedCharEnd: 0 })
    expect(await reloaded.cursor('turn:pending:2')).toMatchObject({ committedSpans: 1, committedCharEnd: 10 })
  })

  it('claim expiry: a claim past its TTL is re-takeable, so a dead window cannot block the turn', async () => {
    let t = 1000
    const ledger = createSpeechLedger({ ...makeIo(), now: () => t, claimTtlMs: 500 })

    expect(await ledger.claim('turn:a', 'window-1')).toBe(true)
    expect(await ledger.claim('turn:a', 'window-2')).toBe(false)

    t = 1600 // past the TTL, without renewal

    expect(await ledger.claim('turn:a', 'window-2')).toBe(true)
  })

  it('prune keeps bind rows, so a surviving durable turn is still not re-speakable', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:old', 0, 0, 'ancient', 1_000))
    await first.commit(span('turn:pending:2', 0, 0, 'recent', 1_000_000_000_000))
    await first.bind('turn:pending:2', 'turn:210')

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(reloaded.turnIds()).toContain('turn:210')
    expect(await reloaded.cursor('turn:210')).toMatchObject({ committedSpans: 1, committedCharEnd: 6 })
  })

  describe('a stopped turn is terminal across a restart', () => {
    it('halt is persisted, replays on load, and reads halted after a restart', async () => {
      const io = makeIo()
      const ledger = createSpeechLedger(io)

      await ledger.commit(span('turn:106', 0, 0, 'hello'))
      await ledger.halt?.('turn:106')

      expect((await ledger.cursor('turn:106')).halted).toBe(true)
      expect(io.text()).toContain('"t":"halt"')

      const reloaded = createSpeechLedger(makeIo(io.text()))

      expect((await reloaded.cursor('turn:106')).halted).toBe(true)
      expect((await reloaded.cursor('turn:106')).committedSpans).toBe(1)
    })

    it('halt is idempotent: one row per turn however many stops', async () => {
      const io = makeIo()
      const ledger = createSpeechLedger(io)

      await ledger.halt?.('turn:106')
      await ledger.halt?.('turn:106')
      await ledger.halt?.('turn:106')

      expect((io.text().match(/"t":"halt"/g) ?? []).length).toBe(1)
    })

    it('prune drops a turn past the window together with its halt', async () => {
      const day = 24 * 60 * 60 * 1000
      const base = 1_000_000_000_000
      const io = makeIo('', () => base)
      const ledger = createSpeechLedger(io)

      await ledger.commit(span('turn:old', 0, 0, 'ancient'))
      await ledger.halt?.('turn:old')

      const laterIo = makeIo(io.text(), () => base + 8 * day)
      const later = createSpeechLedger(laterIo)

      expect(later.turnIds()).toEqual([])
      expect((await later.cursor('turn:old')).halted).toBeUndefined()
      // The rewrite dropped the pruned turn's halt row too, so it cannot come back on reload.
      expect(laterIo.text()).not.toContain('"t":"halt"')

      const reloaded = createSpeechLedger(makeIo(laterIo.text(), () => base + 8 * day))

      expect((await reloaded.cursor('turn:old')).halted).toBeUndefined()
    })
  })
})

describe('createSpeechLedger: claims, scopes and the cursor', () => {
  it('the owner RENEWS its claim: a turn still being spoken never expires to a peer', async () => {
    let t = 1000
    const ledger = createSpeechLedger({ ...makeIo(), now: () => t, claimTtlMs: 500 })

    expect(await ledger.claim('turn:a', 'owner')).toBe(true)
    t = 1400
    expect(await ledger.claim('turn:a', 'owner')).toBe(true) // renewal
    t = 1800 // 800 ms after the FIRST claim, 400 ms after the renewal

    expect(await ledger.claim('turn:a', 'peer')).toBe(false)
  })

  it('never folds a profile-scoped id onto another profile\'s row', async () => {
    const io = makeIo()
    const first = createSpeechLedger(io)

    await first.commit(span('turn:30000@local/researcher', 0, 0, 'from researcher'))

    const reloaded = createSpeechLedger(makeIo(io.text()))

    expect(await reloaded.cursor('turn:30000@local/tester')).toMatchObject({ committedSpans: 0 })
    expect(await reloaded.cursor('turn:30000@local/researcher')).toMatchObject({ committedSpans: 1 })
  })

  it('reports the highest committed span, the anchor for resuming a rewritten turn', async () => {
    const ledger = createSpeechLedger(makeIo())

    await ledger.commit(span('turn:a', 0, 0, 'First part. '))
    await ledger.commit(span('turn:a', 1, 12, 'Second part.'))

    expect(await ledger.cursor('turn:a')).toEqual({
      committedSpans: 2,
      committedCharEnd: 24,
      lastCommitted: { text: 'Second part.', charRange: { start: 12, end: 24 } },
      spokenText: 'First part.  Second part.',
      heardText: 'First part.  Second part.',
      heardSpans: [{ text: 'First part. ' }, { text: 'Second part.' }]
    })
  })

  it('heardText also carries skipped and failed spans — what the content cursor never selects again', async () => {
    const ledger = createSpeechLedger(makeIo())

    await ledger.commit(span('turn:b', 0, 0, 'Heard first. '))
    await ledger.commit({ ...span('turn:b', 1, 13, 'Silenced by Stop.'), status: 'skipped' })

    const cursor = await ledger.cursor('turn:b')

    expect(cursor.spokenText).toBe('Heard first. ')
    expect(cursor.heardText).toBe('Heard first.  Silenced by Stop.')
  })
})
