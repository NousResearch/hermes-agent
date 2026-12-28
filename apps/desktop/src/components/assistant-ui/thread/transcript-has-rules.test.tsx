import { readdirSync, readFileSync } from 'node:fs'
import { join, relative } from 'node:path'

import { describe, expect, it } from 'vitest'

// A streaming reply adds elements many times a second. When a `:has()` argument depends on siblings
// or child position, Blink re-checks every element its compound reached on each insertion. So such a
// compound must name its own elements, never a plain div or a transcript row.

const SRC = join(process.cwd(), 'src')

const TRANSCRIPT = `
  <div data-slot="aui_message-group">
    <div data-slot="aui_turn-pair"><div class="aui-md prose"><p><span></span></p><p></p></div></div>
  </div>`

interface HasRule {
  argument: string
  compound: string
}

function closingParen(css: string, open: number): number {
  let depth = 0

  for (let at = open; at < css.length; at += 1) {
    if (css[at] === '(') {
      depth += 1
    } else if (css[at] === ')' && (depth -= 1) === 0) {
      return at
    }
  }

  return css.length
}

/** The compound a `:has(` at `end` is written on: back to the nearest combinator outside brackets. */
function compoundBefore(css: string, end: number): string {
  let depth = 0
  let at = end - 1

  for (; at >= 0; at -= 1) {
    if (css[at] === ')' || css[at] === ']') {
      depth += 1
    } else if ((css[at] === '(' || css[at] === '[') && depth > 0) {
      depth -= 1
    } else if (depth === 0 && /[\s,>+~{};(]/.test(css[at])) {
      break
    }
  }

  return css.slice(at + 1, end)
}

function hasRules(source: string): HasRule[] {
  const css = source.replace(/\/\*[\s\S]*?\*\//g, '')

  // Nested in `:is()`/`:not()`, the compound around it decides; those are left alone.
  const nested = (index: number) => {
    const before = css.slice(Math.max(css.lastIndexOf('{', index), css.lastIndexOf('}', index)) + 1, index)

    return before.split('(').length !== before.split(')').length
  }

  return [...css.matchAll(/:has\(/g)]
    .filter(({ index }) => !nested(index))
    .map(({ index }) => ({
      argument: css.slice(index + 5, closingParen(css, index + 4)).trim(),
      compound: compoundBefore(css, index) || '*'
    }))
}

const dependsOnPosition = ({ argument }: HasRule) =>
  /^[+~]|\s[+~]\s|:(?:first|last|only|nth)-|:empty/.test(argument)

describe('`:has()` rules and the streaming transcript', () => {
  it('keeps position-dependent :has() off transcript rows and plain elements', () => {
    const host = window.document.createElement('div')
    host.innerHTML = TRANSCRIPT
    const nodes = [...host.querySelectorAll('*')]

    const files = readdirSync(SRC, { recursive: true, withFileTypes: true })
      .filter(entry => entry.isFile() && entry.name.endsWith('.css'))
      .map(entry => join(entry.parentPath, entry.name))

    const rules = files.flatMap(file =>
      hasRules(readFileSync(file, 'utf8')).map(rule => ({ ...rule, file: relative(SRC, file) }))
    )

    const positional = rules.filter(dependsOnPosition)

    // The scan itself still finds such rules; an empty list would pass for the wrong reason.
    expect(positional.length).toBeGreaterThan(3)
    expect(positional.filter(rule => nodes.some(node => node.matches(rule.compound)))).toEqual([])
  })
})
