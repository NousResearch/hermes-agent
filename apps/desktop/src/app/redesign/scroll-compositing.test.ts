import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SRC_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const DIST_ASSETS = path.resolve(SRC_ROOT, '../dist/assets')

function walkCss(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      walkCss(full, out)
    } else if (entry.name.endsWith('.css')) {
      out.push(full)
    }
  }
  return out
}

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, '')
}

describe('scroll compositing invariants', () => {
  it('never uses background-attachment: fixed in desktop CSS', () => {
    const hits: string[] = []
    for (const file of walkCss(SRC_ROOT)) {
      const text = stripCssComments(fs.readFileSync(file, 'utf8'))
      if (/background-attachment\s*:\s*fixed\b/i.test(text)) {
        hits.push(path.relative(SRC_ROOT, file))
      }
      // Also catch shorthand `background: ... fixed` (e.g. `no-repeat fixed` or `repeat fixed`).
      if (/background\s*:[^;]*\b(?:no-repeat|repeat(?:-[xy])?)\s+fixed\b/i.test(text)) {
        hits.push(`${path.relative(SRC_ROOT, file)} (shorthand)`)
      }
      // Also catch `--artwork-paint: ... fixed` custom property declarations.
      if (/--artwork-paint\s*:[^;]*\bfixed\b/i.test(text)) {
        hits.push(`${path.relative(SRC_ROOT, file)} (--artwork-paint)`)
      }
    }
    expect(hits).toEqual([])
  })

  it('never emits background-attachment: fixed in built CSS assets when dist exists', () => {
    if (!fs.existsSync(DIST_ASSETS)) {
      return
    }
    const hits: string[] = []
    for (const name of fs.readdirSync(DIST_ASSETS)) {
      if (!name.endsWith('.css')) {
        continue
      }
      const text = stripCssComments(fs.readFileSync(path.join(DIST_ASSETS, name), 'utf8'))
      if (/background-attachment\s*:\s*fixed\b/i.test(text) || /--artwork-paint\s*:[^;]*\bfixed\b/i.test(text)) {
        hits.push(name)
      }
    }
    expect(hits).toEqual([])
  })

  it('uses standard scrollbar-width: thin instead of ::-webkit-scrollbar rules in desktop CSS', () => {
    const hits: string[] = []
    for (const file of walkCss(SRC_ROOT)) {
      const text = stripCssComments(fs.readFileSync(file, 'utf8'))
      if (/::-webkit-scrollbar\b/.test(text)) {
        hits.push(path.relative(SRC_ROOT, file))
      }
    }
    expect(hits).toEqual([])
    const css = stripCssComments(fs.readFileSync(path.join(SRC_ROOT, 'styles.css'), 'utf8'))
    expect(css).toMatch(/scrollbar-width\s*:\s*thin\b/)
  })

  it('keeps composer-bounds free of layout/paint containment so chat scrollbar drags composite', () => {
    const src = fs.readFileSync(path.join(SRC_ROOT, 'app/chat/index.tsx'), 'utf8')
    const match = src.match(/<div[\s\S]{0,400}data-slot="composer-bounds"/)
    expect(match).not.toBeNull()
    expect(match![0]).not.toMatch(/contain-\[[^\]]*(?:layout|paint)/)
  })

  it('does not combine border-radius with overflow clip/hidden on layout-tree or page glass-raised', () => {
    const css = stripCssComments(fs.readFileSync(path.join(SRC_ROOT, 'app/redesign/portal-shell.css'), 'utf8'))
    const ltMatch = css.match(/:root\[data-shell='portal'\]\s+\[data-slot='layout-tree'\]\s*\{([^}]*)\}/)
    expect(ltMatch).not.toBeNull()
    expect(ltMatch![1]).not.toMatch(/overflow\s*:\s*(?:clip|hidden)\b/)

    const grMatch = css.match(
      /:root\[data-shell='portal'\]\s+\[data-overlay-surface\]\[data-page-surface\]\s+\[data-glass-raised\]\s*\{([^}]*)\}/
    )
    expect(grMatch).not.toBeNull()
    expect(grMatch![1]).not.toMatch(/overflow\s*:\s*(?:clip|hidden)\b/)
  })

  it('uses --artwork-over-pos for offset artwork background-position lists and matches multi-layer --artwork-over counts', () => {
    const artwork = stripCssComments(fs.readFileSync(path.join(SRC_ROOT, 'app/redesign/portal-artwork.css'), 'utf8'))
    const discovery = stripCssComments(fs.readFileSync(path.join(SRC_ROOT, 'app/discovery/discovery.css'), 'utf8'))
    for (const css of [artwork, discovery]) {
      for (const m of css.matchAll(/background-position\s*:([^;]*--artwork-pos-x[^;]*);/g)) {
        expect(m[1]).toContain('var(--artwork-over-pos)')
      }
    }
    expect(artwork).toMatch(/--artwork-over-pos\s*:\s*0 0\s*;/)
    expect(artwork).toMatch(/--artwork-over-pos\s*:\s*0 0,\s*0 0\s*;/)
    expect(artwork).toMatch(/--artwork-over-pos\s*:\s*0 0,\s*0 0,\s*0 0\s*;/)
    expect(artwork).not.toMatch(/var\(--portal-sidebar-width,\s*0px\)/)
    expect(discovery).not.toMatch(/var\(--portal-sidebar-width,\s*0px\)/)
    expect(discovery).toContain('var(--workspace-left')
  })
})
