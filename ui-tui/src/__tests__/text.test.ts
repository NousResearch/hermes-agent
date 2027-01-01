import { describe, expect, it } from 'vitest'

import { t } from '../i18n/runtime.js'
import {
  boundedLiveRenderText,
  buildToolTrailLine,
  buildVerboseToolTrailLine,
  edgePreview,
  estimateRows,
  isToolTrailResultLine,
  lastCotTrailIndex,
  parseToolTrailResultLine,
  pasteTokenLabel,
  sameToolTrailGroup,
  splitToolDuration,
  splitToolTrailRaw,
  thinkingPreview
} from '../lib/text.js'

describe('isToolTrailResultLine', () => {
  it('detects completion markers', () => {
    expect(isToolTrailResultLine('foo ✓')).toBe(true)
    expect(isToolTrailResultLine('foo ✗')).toBe(true)
    expect(isToolTrailResultLine('drafting x…')).toBe(false)
  })
})

describe('buildToolTrailLine', () => {
  it('puts completion duration inline before the result marker', () => {
    const line = buildToolTrailLine('read_file', 'x', false, '', 0.94)

    expect(line).toBe('Read File("x") (0.9s) ✓')
    expect(parseToolTrailResultLine(line)).toEqual({ call: 'Read File("x") (0.9s)', detail: '', mark: '✓', raw: '' })
    expect(splitToolDuration('Read File("x") (0.9s)')).toEqual({ label: 'Read File("x")', duration: ' (0.9s)' })
  })
})

describe('buildVerboseToolTrailLine', () => {
  it('preserves multiline args and result details', () => {
    const line = buildVerboseToolTrailLine(
      'terminal',
      'npm test',
      false,
      1.25,
      '{\n  "cmd": "npm test"\n}',
      'first line\nsecond :: line'
    )

    expect(line).toContain(`${t('libText.text.argsLabel')}:\n{`)
    expect(line).toContain(`${t('libText.text.resultLabel')}:\nfirst line\nsecond :: line`)
    expect(parseToolTrailResultLine(line)).toEqual({
      call: 'Terminal("npm test") (1.3s)',
      detail: 'Args:\n{\n  "cmd": "npm test"\n}\nResult:\nfirst line\nsecond :: line',
      mark: '✓',
      raw: ''
    })
  })

  it('labels verbose failures as errors', () => {
    const line = buildVerboseToolTrailLine('terminal', 'npm test', true, 0.5, undefined, 'command failed')

    expect(line).toContain('Error:\ncommand failed')
    expect(line).not.toContain('Result:\ncommand failed')
    expect(parseToolTrailResultLine(line)).toEqual({
      call: 'Terminal("npm test") (0.5s)',
      detail: 'Error:\ncommand failed',
      mark: '✗',
      raw: ''
    })
  })

  it('caps a large result to a small inline preview plus a bounded retained block (#34095)', () => {
    // A 40KB browser-snapshot-sized result must NOT be embedded whole. The row
    // renders `visible` while collapsed (small); the block the user can expand is
    // capped at the live-render budget.
    const huge = 'A'.repeat(40_000)
    const line = buildVerboseToolTrailLine('browser_snapshot', 'https://x.example', false, 2, undefined, huge)
    const { raw, visible } = splitToolTrailRaw(line)

    expect(visible).toContain('Result:\n')
    expect(visible).toContain('omitted')
    expect(visible.endsWith(' ✓')).toBe(true)
    expect(visible.length).toBeLessThan(2_000)
    expect(isToolTrailResultLine(line)).toBe(true)
    expect(parseToolTrailResultLine(line)?.raw).toBe(raw)

    expect(raw.length).toBeGreaterThan(1_000)
    expect(raw.length).toBeLessThan(20_000)
  })

  it('keeps the retained block out of what line consumers compare', () => {
    const line = buildVerboseToolTrailLine('browser_snapshot', 'x', false, 1, undefined, 'A'.repeat(4_000))

    expect(splitToolTrailRaw(line).raw).not.toBe('')
    expect(sameToolTrailGroup('Browser Snapshot', line)).toBe(true)
    expect(isToolTrailResultLine(line)).toBe(true)
    expect(lastCotTrailIndex([line])).toBe(-1)
  })

  it('does not truncate a result that already fits the preview budget', () => {
    const small = 'ok: 3 files changed'
    const line = buildVerboseToolTrailLine('patch', 'index.html', false, 0.1, undefined, small)

    expect(line).toContain(`Result:\n${small}`)
    expect(line).not.toContain('omitted')
    // Nothing beyond the preview to retain, so no block rides along.
    expect(line).not.toContain('\u0000')
    expect(splitToolTrailRaw(line).raw).toBe('')
  })

  it('round-trips a raw block containing NUL bytes without corrupting the packed fields', () => {
    const rawResult = `before\u0000after::${'x'.repeat(2_000)}`
    const line = buildVerboseToolTrailLine('terminal', 'npm test', false, 1, undefined, rawResult)
    const { raw, visible } = splitToolTrailRaw(line)

    expect(raw).toContain('before\u0000after::')
    expect(splitToolTrailRaw(line).raw).toBe(raw)
    expect(visible).not.toContain('\u0000')
    expect(isToolTrailResultLine(line)).toBe(true)
  })
})

describe('lastCotTrailIndex', () => {
  it('finds last non-result line', () => {
    expect(lastCotTrailIndex(['a ✓', 'thinking…'])).toBe(1)
    expect(lastCotTrailIndex(['only result ✓'])).toBe(-1)
  })
})

describe('sameToolTrailGroup', () => {
  it('matches bare check lines', () => {
    expect(sameToolTrailGroup('searching', 'searching ✓')).toBe(true)
    expect(sameToolTrailGroup('searching', 'searching ✗')).toBe(true)
  })

  it('matches contextual lines', () => {
    expect(sameToolTrailGroup('searching', 'searching: * ✓')).toBe(true)
    expect(sameToolTrailGroup('searching', 'searching: foo ✓')).toBe(true)
  })

  it('rejects other tools', () => {
    expect(sameToolTrailGroup('searching', 'reading ✓')).toBe(false)
    expect(sameToolTrailGroup('searching', 'searching extra ✓')).toBe(false)
  })
})

describe('thinkingPreview', () => {
  it('adds paragraph breaks before markdown thinking headings', () => {
    const raw =
      '**Considering user instructions**\nI need to answer.**Planning tool execution**\nI can run tools.**Determining weather search parameters**\nUse SF.'

    expect(thinkingPreview(raw, 'full')).toBe(
      '**Considering user instructions**\nI need to answer.\n\n**Planning tool execution**\nI can run tools.\n\n**Determining weather search parameters**\nUse SF.'
    )
  })
})

describe('boundedLiveRenderText', () => {
  it('preserves short live text verbatim', () => {
    expect(boundedLiveRenderText('one\ntwo', { maxChars: 100, maxLines: 10 })).toBe('one\ntwo')
  })

  it('keeps the live tail by character budget', () => {
    const out = boundedLiveRenderText('abcdefghij', { maxChars: 4, maxLines: 10 })

    expect(out).toContain('ghij')
    expect(out).toContain('omitted')
    expect(out).not.toContain('abcdef')
  })

  it('keeps the live tail by line budget', () => {
    const out = boundedLiveRenderText(['a', 'b', 'c', 'd'].join('\n'), { maxChars: 100, maxLines: 2 })

    expect(out).toContain('c\nd')
    expect(out).toContain(t('libText.text.omittedLinesChars', t('libText.text.showingLiveTail'), '2', '4'))
    expect(out).not.toContain('a\nb')
  })
})

describe('edgePreview', () => {
  it('keeps both ends for long text', () => {
    expect(edgePreview('Vampire Bondage ropes slipped from her neck, still stained with blood', 8, 18)).toBe(
      'Vampire.. stained with blood'
    )
  })
})

describe('thinkingPreview over-bound tail', () => {
  it('retains the live tail when reasoning exceeds the clean bound', () => {
    const TAIL = '<<<LIVE_TAIL_MARKER>>>'
    // Slightly above the 24k clean-tail bound, so the implementation must trim.
    const reasoning = 'A'.repeat(25_000) + '\n' + TAIL
    const result = thinkingPreview(reasoning, 'full')
    expect(result).toContain(TAIL)
    // The bounded window is shorter than the 25k prefix, but the tail remains.
    expect(result.length).toBeLessThanOrEqual(25_000)
  })
})
describe('pasteTokenLabel', () => {
  it('builds readable long-paste labels with counts', () => {
    const label = pasteTokenLabel('Vampire Bondage ropes slipped from her neck, still stained with blood', 250)
    expect(label.startsWith('[[ ')).toBe(true)
    expect(label).toContain(t('libText.text.pasteLinesChip', '250'))
    expect(label.endsWith(' ]]')).toBe(true)
  })
})

describe('estimateRows', () => {
  it('handles tilde code fences', () => {
    const md = ['~~~markdown', '# heading', '~~~'].join('\n')

    expect(estimateRows(md, 40)).toBeGreaterThanOrEqual(2)
  })

  it('handles checklist bullets as list rows', () => {
    const md = ['- [x] done', '- [ ] todo'].join('\n')

    expect(estimateRows(md, 40)).toBe(2)
  })

  it('keeps intraword underscores when sizing snake_case identifiers', () => {
    const w = 80
    const snake = 'look at test_case_with_underscores now'
    const plain = 'look at test case with underscores now'

    expect(estimateRows(snake, w)).toBe(estimateRows(plain, w))
  })
})
