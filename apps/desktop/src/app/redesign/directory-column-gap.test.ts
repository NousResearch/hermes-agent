import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SRC = resolve(process.cwd(), 'src')
const read = (path: string) => readFileSync(resolve(SRC, path), 'utf8')
const stripComments = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, '')
const normalize = (text: string) => stripComments(text).replace(/\s+/g, ' ').trim()

/** Top-level CSS rules outside `@...` at-rule blocks. */
function topLevelRules(css: string): { body: string; prelude: string }[] {
  const clean = stripComments(css)
  let out = ''
  let i = 0

  while (i < clean.length) {
    const at = clean.indexOf('@', i)

    if (at < 0) {
      out += clean.slice(i)
      break
    }

    out += clean.slice(i, at)
    const semicolon = clean.indexOf(';', at)
    let j = clean.indexOf('{', at)

    if (semicolon >= 0 && (j < 0 || semicolon < j)) {
      i = semicolon + 1
      continue
    }

    let depth = 0

    for (; j < clean.length; j++) {
      depth += clean[j] === '{' ? 1 : clean[j] === '}' ? -1 : 0

      if (depth === 0) {
        break
      }
    }

    i = j + 1
  }

  return [...out.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(match => ({
    body: match[2] ?? '',
    prelude: normalize(match[1] ?? '')
  }))
}

function declMap(body: string): Map<string, string> {
  const map = new Map<string, string>()

  for (const part of body.split(';')) {
    const colon = part.indexOf(':')

    if (colon > 0) {
      map.set(part.slice(0, colon).trim().toLowerCase(), normalize(part.slice(colon + 1)))
    }
  }

  return map
}

function findRule(rules: { body: string; prelude: string }[], prelude: string): Map<string, string> {
  const matches = rules.filter(rule => rule.prelude === prelude)

  expect(matches, `Expected exactly one rule for ${prelude}`).toHaveLength(1)

  return declMap(matches[0]!.body)
}

/** Evaluate `clamp(minRem, calc(pct*cqw - offsetRem), maxRem)` at 16px root for a container width. */
function evalColumnGapClamp(expr: string, containerWidthPx: number, rootPx = 16): number {
  const match = /^clamp\(\s*([\d.]+)rem\s*,\s*calc\(\s*([\d.]+)cqw\s*-\s*([\d.]+)rem\s*\)\s*,\s*([\d.]+)rem\s*\)$/.exec(
    expr
  )

  expect(match, `Unexpected clamp expression: ${expr}`).not.toBeNull()

  const minPx = Number(match![1]) * rootPx
  const pct = Number(match![2]) / 100
  const offsetPx = Number(match![3]) * rootPx
  const maxPx = Number(match![4]) * rootPx

  return Math.min(maxPx, Math.max(minPx, containerWidthPx * pct - offsetPx))
}

const spaceCss = read('app/redesign/tokens/space.css')

const spaceTokens = findRule(topLevelRules(spaceCss), ":root[data-shell='portal']")

describe('HADESK-605 responsive directory column-gap across Agents and Connections', () => {
  it('defines a shared cqw-based column-gap token hitting 24px @ 640, 40px @ 800, 64px @ 1040+', () => {
    const gap = spaceTokens.get('--portal-directory-column-gap')

    expect(gap).toBeDefined()
    expect(gap).toContain('cqw')
    expect(gap).not.toContain('vw')
    expect(evalColumnGapClamp(gap!, 500)).toBe(24)
    expect(evalColumnGapClamp(gap!, 640)).toBe(24)
    expect(evalColumnGapClamp(gap!, 800)).toBe(40)
    expect(evalColumnGapClamp(gap!, 1040)).toBe(64)
    expect(evalColumnGapClamp(gap!, 1200)).toBe(64)
  })
})
