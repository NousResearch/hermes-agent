import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

import { rewriteNotProseSelector } from '../scripts/rewrite-not-prose'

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
  it('rewrites Tailwind Typography [class~=not-prose] in emitted CSS assets only', () => {
    const plugin = rewriteNotProseSelector()
    const bundle: Record<string, { fileName: string; source?: string | Uint8Array; type: string }> = {
      'assets/main.css': {
        fileName: 'assets/main.css',
        source:
          '.prose :not(:where([class~=not-prose],[class~=not-prose] *)),[class~="not-prose"],[class~=\'not-prose\']{color:red}',
        type: 'asset'
      },
      'assets/main.js': {
        fileName: 'assets/main.js',
        source: 'const keep = "[class~=not-prose]"',
        type: 'asset'
      }
    }

    plugin.generateBundle({}, bundle)
    expect(bundle['assets/main.css']!.source).toBe(
      '.prose :not(:where(.not-prose,.not-prose *)),.not-prose,.not-prose{color:red}'
    )
    expect(bundle['assets/main.js']!.source).toBe('const keep = "[class~=not-prose]"')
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
