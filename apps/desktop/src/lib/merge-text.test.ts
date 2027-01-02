import { expect, it } from 'vitest'

import { mergeText } from './merge-text'

// mulberry32: the same edits on every run.
function randomFrom(seed: number) {
  return (below: number) => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) % below
  }
}

it('keeps both sides of edits that are apart, and refuses the ones that touch', () => {
  const random = randomFrom(7)
  let refused = 0

  for (let round = 0; round < 400; round++) {
    const breaks = ['\n', '\r\n'][random(2)]
    const base = Array.from({ length: 12 + random(20) }, (_, i) => `line ${i}`)
    // Each entry is what stands in that line's place; blank lines make neighbours look alike.
    const sides = [base.map(line => [line]), base.map(line => [line])]
    const touched: number[][] = [[], []]

    sides.forEach((side, who) => {
      for (let n = 0; n <= random(3); n++) {
        const at = random(base.length)
        const added = [`${who ? 'theirs' : 'mine'} ${round}.${n}`, ...(random(2) ? [''] : [])]
        side[at] = [[...added, base[at]], added, []][random(3)]
        touched[who].push(at)
      }
    })

    const end = random(2) ? breaks : ''
    const text = (lines: string[][]) => lines.flat().join(breaks) + end
    const [mine, theirs] = sides.map(text)
    const original = text(base.map(line => [line]))
    const gap = Math.min(...touched[0].flatMap(a => touched[1].map(b => Math.abs(a - b))))
    const merged = mergeText(original, mine, theirs)

    expect(mergeText(original, mine, original)).toBe(mine)
    expect(mergeText(original, original, theirs)).toBe(theirs)
    expect(mergeText(original, mine, mine)).toBe(mine)

    if (gap === 0) {
      expect(merged === null || mine === original || theirs === original || mine === theirs).toBe(true)
    } else if (gap > 2 && end) {
      expect(merged).toBe(text(base.map((_, i) => (touched[0].includes(i) ? sides[0][i] : sides[1][i]))))
    }

    refused += merged === null ? 1 : 0
  }

  expect(refused).toBeGreaterThan(20)
  expect(refused).toBeLessThan(380)
})

it.each<[string, string, string, string, null | string]>([
  ['two insertions at one place', 'a\nb\n', 'a\nM\nb\n', 'a\nT\nb\n', null],
  ['neighbouring lines', 'a\nb\nc\n', 'M\nb\nc\n', 'a\nT\nc\n', null],
  ['a line moved to two places', 'x\na\nb\nc\nd\n', 'a\nb\nc\nd\nx\n', 'a\nb\nx\nc\nd\n', null],
  ['a line moved here and removed there', 'x\na\nb\nc\nd\n', 'a\nb\nc\nd\nx\n', 'a\nT\nc\nd\n', null],
  [
    'one of several equal lines removed on both sides',
    'run\n}\n}\n}\n\nend\n',
    'M\n}\n}\n\nend\n',
    'run\n}\n}\n\nT\n',
    null
  ],
  ['one pair added on both sides beside other edits', 's\np\nw\ne\n', 's\np\nw\np\nw\nM\n', 'T\np\nw\np\nw\ne\n', null],
  ['one pair removed on both sides beside other edits', 's\np\nw\np\nw\ne\n', 's\np\nw\nM\n', 'T\np\nw\ne\n', null],
  ['the same new text', 'a\nb\n', 'M\nb\n', 'M\nb\n', 'M\nb\n'],
  ['no final newline', 'a\nb\nc', 'a\nb\nM', 'T\nb\nc', 'T\nb\nM'],
  ['appending to a file without a final newline', 'a\nb\nc', 'M\nb\nc', 'a\nb\nc\nT\n', 'M\nb\nc\nT\n'],
  ['line breaks changed on one side only', 'a\nb\nc\n', 'M\nb\nc\n', 'a\nb\nc\r\n', 'M\nb\nc\r\n'],
  ['an empty file filled from both sides', '', 'M\n', 'T\n', null],
  ['a file emptied on disk', 'a\nb\n', 'M\nb\n', '', null]
])('%s', (_name, base, mine, theirs, merged) => {
  expect(mergeText(base, mine, theirs)).toBe(merged)
})

it('gives up on two texts that have almost nothing in common', () => {
  const unlike = (word: string) => Array.from({ length: 5000 }, (_, i) => `${word}${i}`).join('\n')
  expect(mergeText(unlike('a'), `x\n${unlike('a')}`, unlike('b'))).toBeNull()
})
