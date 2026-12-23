import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SRC_ROOT = dirname(fileURLToPath(import.meta.url))

function walkCss(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)

    if (entry.isDirectory()) {
      walkCss(full, out)
    } else if (entry.name.endsWith('.css')) {
      out.push(full)
    }
  }

  return out
}

describe('CSS [class~=...] invalidation hygiene', () => {
  it('rewrites Tailwind Typography [class~=not-prose] in vite.config.ts', () => {
    const cfg = readFileSync(join(SRC_ROOT, '../vite.config.ts'), 'utf8')
    expect(cfg).toContain("replaceAll('[class~=not-prose]', '.not-prose')")
  })

  it('does not use [class~=...] with a descendant or child combinator in source CSS', () => {
    for (const file of walkCss(SRC_ROOT)) {
      const css = readFileSync(file, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
      const rel = relative(SRC_ROOT, file)

      for (const match of css.matchAll(/([^{}]+)\{/g)) {
        for (const selector of match[1]!.split(',')) {
          const trimmed = selector.replace(/\s+/g, ' ').replace(/\s+\)/g, ')').trim()

          if (/\[class~=[^\]]+\][^,{}]*(?:\s|>)/.test(trimmed)) {
            expect.fail(`Avoid [class~=...] before a combinator in ${rel}: ${trimmed}`)
          }
        }
      }
    }
  })
})
