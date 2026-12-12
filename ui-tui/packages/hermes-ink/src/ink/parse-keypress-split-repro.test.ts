import { describe, expect, it } from 'vitest'

import { BURST_END_QUIET_MS, INITIAL_STATE, parseMultipleKeypresses } from './parse-keypress.js'

// Adversarial chunk-boundary tests. ConPTY (WSL + Windows Terminal) re-coalesces
// stdin reads at arbitrary byte positions — a burst the terminal sent as one
// write can arrive split across several reads, at ANY offset. These feed the
// parser the exact splits a real ConPTY pipeline produces for fast typing that
// crosses a line break (Ctrl+Enter / Enter at the wrap point).
//
// Repro for: typed messages arriving with random missing letters and stray
// spaces when the composer line breaks (Windows Terminal + WSL, v0.23.x;
// absent in v0.22.2, which lacked pendingReturn/burst handling).

const textOf = (keys: Array<Record<string, unknown>>) =>
  keys.map(k => (typeof k.raw === 'string' ? k.raw : (k.name ?? ''))).join('')

describe('CSI-u split across reads (ConPTY arbitrary boundaries)', () => {
  // Windows Terminal with kitty keyboard support sends Ctrl+Enter as CSI 13;5u.
  // ConPTY may hand it to us in pieces.
  const splitPoints = [1, 2, 3, 4, 5, 6, 7]

  it.each(splitPoints)('Ctrl+Enter CSI 13;5u split after byte %i still yields exactly one Ctrl+Enter', split => {
    const seq = '\x1b[13;5u'
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    for (const chunk of [seq.slice(0, split), seq.slice(split)]) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    expect(keys).toHaveLength(1)
    expect(keys[0]).toMatchObject({ kind: 'key', name: 'return', ctrl: true })
  })

  it('Ctrl+Enter split across a watchdog flush yields exactly one Ctrl+Enter', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    for (const chunk of ['\x1b[13', null, ';5u'] as Array<string | null>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    expect(keys).toHaveLength(1)
    expect(keys[0]).toMatchObject({ kind: 'key', name: 'return', ctrl: true })
  })

  it('text + Ctrl+Enter + text coalesced into one read parses as text, return, text', () => {
    const [keys] = parseMultipleKeypresses(INITIAL_STATE, 'the quick\x1b[13;5u brown')
    const named = keys as Array<Record<string, unknown>>

    expect(named.some(k => k.raw === 'the quick')).toBe(true)
    expect(named.some(k => k.name === 'return' && k.ctrl === true)).toBe(true)
    expect(named.some(k => k.raw === ' brown')).toBe(true)
  })
})

describe('UTF-8 multibyte split across reads (ConPTY arbitrary boundaries)', () => {
  // 'é' is 0xc3 0xa9. ConPTY can split ANY multibyte char across reads.
  it('keeps é when its two bytes arrive in separate reads', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    for (const chunk of [Buffer.from([0x63, 0x61, 0x66, 0xc3]), Buffer.from([0xa9, 0x21])] as Buffer[]) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const joined = keys.map(k => (typeof k.raw === 'string' ? k.raw : '')).join('')

    expect(joined).toBe('café!')
    // must NOT leak an Alt/meta keypress or a lone escape from the high bytes
    expect(keys.some(k => k.meta === true)).toBe(false)
  })

  it('keeps a lone high byte that begins a char in its own read (split mid-burst)', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    for (const chunk of [Buffer.from('wor'), Buffer.from([0xc3]), Buffer.from([0xa9]), Buffer.from('d')] as Buffer[]) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const joined = keys.map(k => (typeof k.raw === 'string' ? k.raw : '')).join('')

    // The byte stream is w-o-r-C3-A9-d: é decodes between 'wor' and 'd'.
    expect(joined).toBe('woréd')
    expect(keys.some(k => k.meta === true || k.name === 'escape')).toBe(false)
  })

  it('keeps an em dash (3-byte) split one byte per read', () => {
    // U+2014 = e2 80 94
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    for (const chunk of [Buffer.from([0xe2]), Buffer.from([0x80]), Buffer.from([0x94])] as Buffer[]) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const joined = keys.map(k => (typeof k.raw === 'string' ? k.raw : '')).join('')

    expect(joined).toBe('\u2014')
  })
})

describe('held-Enter (burst) vs fast human typing', () => {
  // Human scenario at the wrap boundary: user types "word", presses Enter;
  // ConPTY coalesces "word\r" into one read; user keeps typing the next
  // message before the 250 ms window closes (typing ahead while the previous
  // turn starts). The burst heuristic treats the Enter as a split-paste line
  // break and the following typed words become PASTE CONTENT joined with an
  // unintended newline — the submitted message carries a stray line break /
  // space in the middle of what was two separate messages/words.
  it('next typed word within the quiet window must NOT convert Enter into a newline', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    // Realistic human cadence: single-keystroke reads ~20ms apart, Enter
    // riding the last burst, then the next word typed 20ms later (typing
    // ahead). The Enter must submit; it is not paste framing.
    for (const [chunk, now] of [
      ['w', 1_000],
      ['o', 1_020],
      ['r', 1_040],
      ['d\r', 1_060],
      ['more words', 1_080]
    ] as Array<[string, number]>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk, now)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const [flushed] = parseMultipleKeypresses(state, null, 1_080 + BURST_END_QUIET_MS)

    keys.push(...(flushed as Array<Record<string, unknown>>))

    // The Enter was a REAL submit: exactly one return keypress, and no text
    // token may carry a fused '\r' between the two human inputs.
    const returns = keys.filter(k => k.name === 'return')

    expect(returns).toHaveLength(1)
    expect(keys.some(k => typeof k.raw === 'string' && /\r/.test(k.raw) && k.raw !== '\r')).toBe(false)
  })

  it('cold-start chunked write within the quiet window is still treated as paste', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    // Upstream contract (tmux-style scripted writer): with no prior read
    // history, a text read ending in CR followed by a fast continuation is
    // split-paste content, not a human Enter. The continuation must be
    // paste-sized: a keystroke-sized read is indistinguishable from typing,
    // and a fused CR in one reaches the composer as a fake bracketed paste
    // (chip-spaced phantom spaces mid-word, stuck cursor) — see the
    // keystroke-sized describe block below.
    for (const [chunk, now] of [
      ['one\r', 1_000],
      ['and a paste-sized continuation chunk', 1_100]
    ] as Array<[string, number]>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk, now)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const [flushed] = parseMultipleKeypresses(state, null, 1_100 + BURST_END_QUIET_MS)

    keys.push(...(flushed as Array<Record<string, unknown>>))

    const returns = keys.filter(k => k.name === 'return')
    const joined = keys.map(k => (typeof k.raw === 'string' ? k.raw : '')).join('')

    expect(returns).toHaveLength(0)
    expect(joined).toContain('\rand a paste-sized continuation chunk')
  })
})

describe('keystroke-sized follow-up releases the held Enter (fake-paste fusion)', () => {
  // The follow-up read decides: split-paste content arrives in paste-sized
  // chunks (kernel/PTY relay buffers), a typist resuming after Enter emits
  // keystroke-sized reads. Fusing a CR into a keystroke-sized read yields one
  // text token containing \r, which the composer routes through the
  // bracketed-paste path — the phantom chip space mid-word at wrap points,
  // the space after '/' when typing paths, and the cursor desync behind it.

  it('human typing a path after a scripted-looking line read keeps the Enter as a submit', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    // Cold start with a scripted-looking arming read (large, no prior read):
    // pendingReturnHumanish is false. A human then types a path 120 ms later
    // — keystroke-sized reads must release the Enter, not fuse it into '/'.
    for (const [chunk, now] of [
      ['dir listing please xxxxx\r', 1_000],
      ['/etc/passwd', 1_120]
    ] as Array<[string, number]>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk, now)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const [flushed] = parseMultipleKeypresses(state, null, 1_120 + BURST_END_QUIET_MS)

    keys.push(...(flushed as Array<Record<string, unknown>>))

    const returns = keys.filter(k => k.name === 'return')

    expect(returns).toHaveLength(1)
    expect(keys.some(k => typeof k.raw === 'string' && /\r/.test(k.raw) && k.raw !== '\r')).toBe(false)
    expect(keys.some(k => k.raw === '/etc/passwd')).toBe(true)
  })

  it('fast-typist follow-up after a scripted-looking previous read releases the Enter', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    // The arming read is human-sized, but the read BEFORE it was large
    // (ConPTY re-coalesced a whole batch), so the human-cadence test fails
    // on previous-read size. The follow-up is 2 keystroke bytes: it must
    // release the Enter even though neither cadence signal fired.
    for (const [chunk, now] of [
      ['x'.repeat(40), 1_000],
      ['hello there\r', 1_015],
      ['ok', 1_030]
    ] as Array<[string, number]>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk, now)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const [flushed] = parseMultipleKeypresses(state, null, 1_030 + BURST_END_QUIET_MS)

    keys.push(...(flushed as Array<Record<string, unknown>>))

    const returns = keys.filter(k => k.name === 'return')

    expect(returns).toHaveLength(1)
    expect(keys.some(k => typeof k.raw === 'string' && /\r/.test(k.raw) && k.raw !== '\r')).toBe(false)
    expect(keys.some(k => k.raw === 'ok')).toBe(true)
  })

  it('paste-sized follow-up inside the window still fuses the CR as split-paste content', () => {
    let state = INITIAL_STATE
    const keys: Array<Record<string, unknown>> = []

    // Preservation: scripted back-to-back writes with a large continuation
    // keep the split-paste hold — the Enter must NOT surface as a submit.
    for (const [chunk, now] of [
      ['x'.repeat(40), 1_000],
      ['hello there\r', 1_015],
      ['a paste-sized continuation chunk here', 1_025]
    ] as Array<[string, number]>) {
      const [parsed, next] = parseMultipleKeypresses(state, chunk, now)

      keys.push(...(parsed as Array<Record<string, unknown>>))
      state = next
    }

    const [flushed] = parseMultipleKeypresses(state, null, 1_025 + BURST_END_QUIET_MS)

    keys.push(...(flushed as Array<Record<string, unknown>>))

    const returns = keys.filter(k => k.name === 'return')
    const joined = keys.map(k => (typeof k.raw === 'string' ? k.raw : '')).join('')

    expect(returns).toHaveLength(0)
    expect(joined).toContain('\ra paste-sized continuation chunk here')
  })
})
