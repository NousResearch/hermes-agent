import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// `use-sticky-prompt-clip.ts` writes this value once per scroll frame onto
// elements that are whole turns (markdown, code, tool output). If the property
// stops being registered as a typed, NON-inherited property, every write goes
// back to invalidating the element's entire subtree — a style recalculation per
// frame on a long thread that also charges to whichever geometry read forces the
// flush. Measured on a real scroll before the fix: 195 UpdateLayoutTree events,
// 4,646ms total, 189ms worst.
const STYLES = readFileSync(resolve(process.cwd(), 'src/styles.css'), 'utf8')
const REDESIGN = readFileSync(resolve(process.cwd(), 'src/components/assistant-ui/thread/redesign.css'), 'utf8')

const clipBlock = STYLES.match(/@property\s+--sticky-prompt-clip\s*\{[^}]*\}/)?.[0] ?? ''
const edgeBlock = STYLES.match(/@property\s+--sticky-prompt-edge\s*\{[^}]*\}/)?.[0] ?? ''

describe('--sticky-prompt-clip and --sticky-prompt-edge registration', () => {
  it('registers both as typed non-inherited numbers so writes stay local and Gecko cannot double-zoom a <length>', () => {
    for (const block of [clipBlock, edgeBlock]) {
      expect(block).not.toBe('')
      expect(block).toMatch(/syntax:\s*'<number>'/)
      expect(block).toMatch(/inherits:\s*false/)
      expect(block).toMatch(/initial-value:\s*0\b/)
    }
  })

  it('consumes both as calc(var(...) * 1px)', () => {
    expect(STYLES).toContain('clip-path: inset(calc(var(--sticky-prompt-clip) * 1px) 0 0)')
    expect(REDESIGN).toContain('top: calc(var(--sticky-prompt-edge) * 1px)')
  })
})
