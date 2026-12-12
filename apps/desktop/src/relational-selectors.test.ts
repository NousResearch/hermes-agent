/**
 * Guard against the `:has()` shapes that made every keystroke restyle a long thread.
 *
 * A `:has()` that is followed by a combinator (`A:has(B) C`) and anchored on an ancestor of the
 * composer's editor makes Blink re-check that ancestor on DOM mutations below it, then restyle
 * the ancestor's subtree. The chat surface is the chat-stage size container, so the restyle runs
 * as a whole-document container-query layout: on a 350-message thread it measured 31-36 ms of
 * style + layout per keystroke, against 1.3 ms with every `:has()` rule disabled. A negated
 * `:not(:has())` on the chat surface was the worst single rule (+20 ms per key on its own). Tailwind's `group-has-*` / `peer-has-*` compile to the same
 * shape with a universal descendant (#154748).
 *
 * Anchor the relation on a small element that is not an ancestor of the editor (a sibling, a
 * row, a toggle), or mirror the state onto a data attribute from the component that knows it.
 */
import { readdirSync, readFileSync } from 'node:fs'
import { dirname, join, relative } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SRC = dirname(fileURLToPath(import.meta.url))

// Elements that contain the composer's editor (or the whole chat surface). A `:has()` anchored on
// one of these and followed by a combinator restyles their subtree as you type.
const EDITOR_ANCESTORS = [
  '[data-chat-surface]',
  '[data-chat-landing',
  "[data-slot='thread']",
  "[data-slot='composer-dock']",
  '[data-redesigned-composer]',
  "[data-slot='composer-root']",
  '[data-portal-composer]',
  "[data-slot='composer-surface']",
  '[data-pane-shell]',
  '[data-tree-group]'
]

// Existing relational rules on editor ancestors whose argument cannot match anything the editor
// mutates; each was measured at no per-key cost (within 0.5 ms) on a 350-message thread. Shrink
// this list, never grow it.
const MEASURED_CHEAP = new Set([
  "app/redesign/portal-composer.css :root[data-shell='portal'] [data-redesigned-composer] [data-slot='composer-root']:not([data-popped-out]):has(> [data-slot='composer-drag-region']) [data-slot='composer-drag-region']:is(:hover, [data-dragging])",
  "app/redesign/portal-composer.css :root[data-shell='portal'] [data-redesigned-composer]:has([data-portal-composer] [data-slot='composer-surface']:focus-within) [data-slot='composer-status-stack'] > div",
  "app/redesign/portal-composer.css :root[data-shell='portal'] [data-redesigned-composer]:has(> [data-portal-composer]) [data-slot='composer-status-stack'] > div",
  'styles.css [data-pane-shell]:has([data-suppress-pane-reveal]:hover) [data-pane-reveal-trigger]',
  "styles.css [data-pane-shell]:has([data-pane-side='left'] [data-suppress-pane-reveal-side]:hover) [data-pane-side='left'] [data-pane-reveal-trigger]",
  "styles.css [data-pane-shell]:has([data-pane-side='right'] [data-suppress-pane-reveal-side]:hover) [data-pane-side='right'] [data-pane-reveal-trigger]"
])

function cssFiles(dir: string): string[] {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter(entry => entry.isFile() && entry.name.endsWith('.css'))
    .map(entry => join(entry.parentPath, entry.name))
}

function splitTop(text: string, sep: (ch: string) => boolean): string[] {
  const parts: string[] = []
  let depth = 0
  let current = ''

  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!

    if (ch === '\\') {
      current += ch + (text[i + 1] ?? '')
      i++

      continue
    }

    if (ch === '(' || ch === '[') {
      depth++
    } else if (ch === ')' || ch === ']') {
      depth--
    }

    if (depth === 0 && sep(ch)) {
      parts.push(current)
      current = ''
    } else {
      current += ch
    }
  }

  parts.push(current)

  return parts
}

/** Every complex selector in a stylesheet, whitespace-normalised. */
function selectorsOf(css: string): string[] {
  const out: string[] = []
  const text = css.replace(/\/\*[\s\S]*?\*\//g, '')
  let prelude = ''

  for (const ch of text) {
    if (ch === '{') {
      const head = prelude.trim()

      if (head && !head.startsWith('@')) {
        out.push(...splitTop(head, c => c === ',').map(s => s.replace(/\s+/g, ' ').trim()))
      }

      prelude = ''
    } else if (ch === '}' || ch === ';') {
      prelude = ''
    } else {
      prelude += ch
    }
  }

  return out
}

/** Each compound holding a `:has(` that a combinator follows (the relation is not the subject). */
function relationalHas(selector: string): string[] {
  const found: string[] = []
  const compounds = splitTop(selector.replace(/\s*([>+~])\s*/g, ' $1 '), c => c === ' ').filter(Boolean)

  compounds.forEach((compound, index) => {
    const rest = compounds.slice(index + 1)
    const followed = rest.some(part => !/^[>+~]$/.test(part))

    if (compound.includes(':has(') && followed) {
      found.push(compound)
    }
  })

  return found
}

function violations(): string[] {
  const out: string[] = []

  for (const file of cssFiles(SRC)) {
    const name = relative(SRC, file).split('\\').join('/')

    for (const selector of selectorsOf(readFileSync(file, 'utf8'))) {
      const costly = relationalHas(selector).some(compound => EDITOR_ANCESTORS.some(hook => compound.includes(hook)))

      if (costly && !MEASURED_CHEAP.has(`${name} ${selector}`)) {
        out.push(`${name} ${selector}`)
      }
    }
  }

  return out
}

describe('relational selectors stay off the editor’s ancestors', () => {
  it('flags the shape that restyled the whole thread per keystroke', () => {
    expect(
      relationalHas("[data-chat-landing='true']:where(:not(:has([data-chat-empty-host]:not(:empty)))) .dock")
    ).toEqual(["[data-chat-landing='true']:where(:not(:has([data-chat-empty-host]:not(:empty))))"])
    expect(relationalHas('.row:has(> .badge)')).toEqual([])
    expect(relationalHas('.drawer:has(.stack) ~ .root')).toHaveLength(1)
  })

  it('has no new :has() relation anchored on an ancestor of the composer editor', () => {
    expect(violations()).toEqual([])
  })

  it('keeps the measured-cheap allowlist honest', () => {
    const live = new Set(
      cssFiles(SRC).flatMap(file =>
        selectorsOf(readFileSync(file, 'utf8')).map(s => `${relative(SRC, file).split('\\').join('/')} ${s}`)
      )
    )

    expect([...MEASURED_CHEAP].filter(entry => !live.has(entry))).toEqual([])
  })

  it('uses no Tailwind group-has-* or peer-has-* variant', () => {
    const files = readdirSync(SRC, { recursive: true, withFileTypes: true })
      .filter(entry => entry.isFile() && /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name))
      .map(entry => join(entry.parentPath, entry.name))

    const hits = files.flatMap(file =>
      (readFileSync(file, 'utf8').match(/\b(?:group|peer)-has-\S+/g) ?? []).map(
        token => `${relative(SRC, file)} ${token}`
      )
    )

    expect(hits).toEqual([])
  })
})
