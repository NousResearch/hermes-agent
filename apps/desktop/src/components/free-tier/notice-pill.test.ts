import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { parseCssBlocks } from '@/lib/design-tokens'

// The pill's tones are color.css's --msg-chip-* roles, the same pairs the messaging status chips
// wear (the success tone reads the good pair). Vitest hands CSS imports over empty, so their
// cascade is rebuilt from the shipped files' text and the pairs are proven at ≥ 4.5:1 in both
// modes here.
const TOKENS = join(dirname(fileURLToPath(import.meta.url)), '../../app/redesign/tokens')
const read = (stem: string) => readFileSync(join(TOKENS, `${stem}.css`), 'utf8')

const PORTAL_ROOT = ":root[data-shell='portal']"
const PORTAL_LIGHT = ":root[data-shell='portal']:not(.dark)"

interface CssBlock {
  children: CssBlock[]
  decls: { prop: string; value: string }[]
  prelude: string
}

/** Every block of a sheet, flattened in source order. */
function blocksOf(css: string): CssBlock[] {
  const out: CssBlock[] = []

  const visit = (block: CssBlock) => {
    out.push(block)
    block.children.forEach(visit)
  }

  visit(parseCssBlocks(css) as unknown as CssBlock)

  return out
}

const SHEETS = ['raw', 'color'].map((stem) => blocksOf(read(stem)))

/** Every custom property in force for one mode of the Portal shell, in cascade order. */
function environment(mode: 'dark' | 'light'): Map<string, string> {
  const env = new Map<string, string>()
  const matching = mode === 'light' ? [PORTAL_ROOT, PORTAL_LIGHT] : [PORTAL_ROOT]

  for (const sheet of SHEETS) {
    for (const selector of matching) {
      for (const block of sheet.filter((entry) => entry.prelude === selector)) {
        for (const { prop, value } of block.decls) {
          if (prop.startsWith('--')) {
            env.set(prop, value)
          }
        }
      }
    }
  }

  return env
}

function resolve(value: string, env: Map<string, string>, depth = 0): string {
  if (depth > 40) {
    throw new Error(`var() cycle resolving ${value}`)
  }

  const start = value.indexOf('var(')

  if (start < 0) {
    return value
  }

  let nested = 0
  let end = start + 4

  for (; end < value.length; end += 1) {
    if (value[end] === '(') {
      nested += 1
    } else if (value[end] === ')') {
      if (nested === 0) {
        break
      }

      nested -= 1
    }
  }

  const inner = value.slice(start + 4, end)
  const comma = inner.indexOf(',')
  const name = (comma === -1 ? inner : inner.slice(0, comma)).trim()
  const fallback = comma === -1 ? undefined : inner.slice(comma + 1).trim()
  const replacement = env.get(name) ?? fallback

  if (replacement === undefined) {
    throw new Error(`${name} is undefined and has no fallback`)
  }

  const resolved = resolve(replacement, env, depth + 1)

  return resolve(value.slice(0, start) + resolved + value.slice(end + 1), env, depth + 1)
}

function luminance(hex: string): number {
  const full = hex.length === 4 ? `#${[...hex.slice(1)].map((channel) => channel + channel).join('')}` : hex
  const [r, g, b] = [1, 3, 5].map((index) => parseInt(full.slice(index, index + 2), 16) / 255)
  const linear = (channel: number) => (channel <= 0.03928 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4)

  return 0.2126 * linear(r) + 0.7152 * linear(g) + 0.0722 * linear(b)
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x)

  return (hi + 0.05) / (lo + 0.05)
}

const TONES = ['neutral', 'attention', 'danger', 'good'] as const

describe('the free-tier notice pill', () => {
  it.each(['dark', 'light'] as const)('keeps every tone at AA in %s mode', (mode) => {
    const env = environment(mode)

    for (const tone of TONES) {
      const fill = resolve(`var(--msg-chip-${tone}-fill)`, env)
      const ink = resolve(`var(--msg-chip-${tone}-ink)`, env)

      expect(fill).toMatch(/^#[0-9a-f]{3,8}$/i)
      expect(ink).toMatch(/^#[0-9a-f]{3,8}$/i)
      expect({ mode, ratio: contrast(fill, ink) >= 4.5, tone }).toEqual({ mode, ratio: true, tone })
    }
  })
})
