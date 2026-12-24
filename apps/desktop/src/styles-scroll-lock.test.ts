import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SRC_ROOT = dirname(fileURLToPath(import.meta.url))

function walk(dir: string, out: string[] = []): string[] {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)

    if (entry.isDirectory()) {
      walk(full, out)
    } else if (!entry.name.includes('.test.') && /\.(?:css|ts|tsx)$/.test(entry.name)) {
      out.push(full)
    }
  }

  return out
}

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, '')
}

describe('body[data-scroll-locked] window-drag override', () => {
  const styles = stripCssComments(readFileSync(join(SRC_ROOT, 'styles.css'), 'utf8'))

  it('does not use universal descendant selectors or [data-slot] on body[data-scroll-locked]', () => {
    expect(styles).not.toMatch(/body\[data-scroll-locked\]\s+\*/)
    expect(styles).not.toMatch(/data-scroll-locked[^{]*\[data-slot/)
  })

  it('sets body lock baseline properties so react-remove-scroll-bar does not flip them', () => {
    const bodyBlocks = [...styles.matchAll(/^\s*body\s*\{([^}]*)\}/gm)].map(match => match[1]!)

    expect(bodyBlocks.length).toBeGreaterThan(0)
    const combined = bodyBlocks.join('\n')

    expect(combined).toMatch(/position\s*:\s*relative\b/)
    expect(combined).toMatch(/overscroll-behavior\s*:\s*contain\b/)
    expect(combined).toMatch(/--removed-body-scroll-bar-size\s*:\s*0px\b/)
  })

  it('covers every -webkit-app-region: drag declaration in apps/desktop/src', () => {
    const lockBlock = /((?::is\(body\[data-scroll-locked\][^{]+,\s*)*:is\(body\[data-scroll-locked\][^{]+)\{[^}]*-webkit-app-region\s*:\s*no-drag\s*!important/.exec(
      styles
    )

    expect(lockBlock).not.toBeNull()
    const lockSelectors = lockBlock![1]!.replace(/\s+/g, ' ')

    // Class-name aliases used to avoid indexing broad attribute names like `data-slot`.
    const subjectAlias: Record<string, string> = {
      "[data-slot='global-nav']::before": '.portal-global-nav::before'
    }

    // Every CSS rule declaring app-region: drag must be matched by a corresponding selector.
    const requiredMarkers: string[] = []

    for (const file of walk(SRC_ROOT)) {
      const text = readFileSync(file, 'utf8')
      const rel = relative(SRC_ROOT, file)

      if (file.endsWith('.css')) {
        const clean = stripCssComments(text)

        for (const match of clean.matchAll(/([^{}]+)\{([^{}]*app-region\s*:\s*drag\b[^{}]*)\}/g)) {
          const selectors = match[1]!.split(',').map(part => part.replace(/\s+/g, ' ').trim())

          for (const selector of selectors) {
            if (!selector) {
              continue
            }

            // Tail after the last combinator/space (e.g. `.portal-sidebar-head`, `[data-slot='global-nav']::before`).
            const rawSubject = selector.split(/\s+/).pop()!
            const subject = subjectAlias[rawSubject] ?? rawSubject

            requiredMarkers.push(`${rel} -> ${subject}`)
            expect(lockSelectors, `Missing scroll-lock no-drag override for ${rel}: ${selector}`).toContain(subject)
          }
        }
      } else {
        // Inline or Tailwind utility drag regions.
        expect(text, `Unexpected inline appRegion: 'drag' in ${rel}`).not.toMatch(
          /(?:WebkitAppRegion|appRegion)\s*:\s*['"]drag['"]/
        )

        for (const match of text.matchAll(/(?:[\w-]+:)*\[(?:-webkit-)?app-region:drag\]/g)) {
          const token = match[0]!

          expect(token, `Unexpected Tailwind drag variant in ${rel}: ${token}`).toBe('[-webkit-app-region:drag]')
          expect(lockSelectors).toContain('.\\[-webkit-app-region\\:drag\\]')
        }
      }
    }

    expect(requiredMarkers.length).toBeGreaterThan(0)
  })
})
