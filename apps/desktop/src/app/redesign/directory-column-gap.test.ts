import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const spaceCss = readFileSync(resolve(process.cwd(), 'src/app/redesign/tokens/space.css'), 'utf8').replace(
  /\/\*[\s\S]*?\*\//g,
  ''
)

/** Evaluate `clamp(minRem, calc(pct*cqw - offsetRem), maxRem)` at 16px root for a container width. */
function evalColumnGapClamp(expr: string, containerWidthPx: number, rootPx = 16): number {
  const match =
    /^clamp\(\s*([\d.]+)rem\s*,\s*calc\(\s*([\d.]+)cqw\s*-\s*([\d.]+)rem\s*\)\s*,\s*([\d.]+)rem\s*\)$/.exec(expr)

  expect(match, `Unexpected clamp expression: ${expr}`).not.toBeNull()

  const minPx = Number(match![1]) * rootPx
  const pct = Number(match![2]) / 100
  const offsetPx = Number(match![3]) * rootPx
  const maxPx = Number(match![4]) * rootPx

  return Math.min(maxPx, Math.max(minPx, containerWidthPx * pct - offsetPx))
}

describe('responsive directory column-gap shared by Agents and Connections', () => {
  it('resolves to 24px at 640 and below, 40px at 800, 64px at 1040 and above', () => {
    const decls = [...spaceCss.matchAll(/--portal-directory-column-gap\s*:\s*([^;]+);/g)].map(m =>
      m[1]!.replace(/\s+/g, ' ').trim()
    )

    expect(decls).toHaveLength(1)
    const gap = decls[0]!

    expect(evalColumnGapClamp(gap, 500)).toBe(24)
    expect(evalColumnGapClamp(gap, 640)).toBe(24)
    expect(evalColumnGapClamp(gap, 800)).toBe(40)
    expect(evalColumnGapClamp(gap, 1040)).toBe(64)
    expect(evalColumnGapClamp(gap, 1200)).toBe(64)
  })
})
