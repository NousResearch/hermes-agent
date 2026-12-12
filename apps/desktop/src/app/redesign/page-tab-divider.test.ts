import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SRC = resolve(process.cwd(), 'src')
const read = (path: string) => readFileSync(resolve(SRC, path), 'utf8')

/** Every innermost `selector { body }` rule of a stylesheet, comments stripped. */
function rules(css: string): { body: string; selector: string }[] {
  const clean = css.replace(/\/\*[\s\S]*?\*\//g, '')

  return [...clean.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(match => ({
    body: match[2] ?? '',
    selector: (match[1] ?? '').replace(/\s+/g, ' ').trim()
  }))
}

const declaration = (body: string, property: string) =>
  body.match(new RegExp(`(?:^|;)\\s*${property}\\s*:\\s*([^;]+)`))?.[1]?.trim() ?? null

// Every stylesheet that lays a page tab bar (PageStickyBar) or a box that holds one.
const TAB_BAR_SHEETS = [
  'app/redesign/portal-page-header.css',
  'app/page-search-shell.css',
  'app/library/library.css',
  'app/agent-settings/agent-settings.css'
]

describe('the divider under a page tab bar', () => {
  it('is never a border on the bar or its row, which only spans whatever box the page hangs the bar in', () => {
    // Connections' bar spans the stage, Library's sits in its stage padding and the agent page's
    // bleeds only the inset, so a border drew three different widths (HADESK-732).
    const painted: string[] = []

    for (const sheet of TAB_BAR_SHEETS) {
      for (const { body, selector } of rules(read(sheet))) {
        if (!/portal-page-sticky-(bar|row)(?![\w-])/.test(selector) || /::?(before|after)/.test(selector)) {
          continue
        }

        for (const property of ['border-bottom', 'border-bottom-color', 'border-block-end', 'border-block-end-color']) {
          const value = declaration(body, property)

          if (value && !/^(0|none|transparent)\b|\btransparent\b/.test(value)) {
            painted.push(`${sheet}: ${selector} { ${property}: ${value} }`)
          }
        }
      }
    }

    expect(painted).toEqual([])
  })

  it('is one hairline for both bar shapes that reaches past the bar to the scroller that clips it', () => {
    const hairlines = rules(read('app/redesign/portal-page-header.css')).filter(
      ({ body, selector }) =>
        /::after/.test(selector) && /--portal-page-bar-divider/.test(declaration(body, 'background') ?? '')
    )

    expect(hairlines).toHaveLength(1)
    const [{ body, selector }] = hairlines

    // The plain bar draws it at its own bottom; the bar with a tools row draws it under the tab row.
    expect(selector).toMatch(/\.portal-page-sticky-bar:not\(\[data-secondary\]\)::after/)
    expect(selector).toMatch(/\.portal-page-sticky-bar\[data-secondary\] > \.portal-page-sticky-row:first-child::after/)
    // A spread shadow runs it out past both ends without adding scrollable overflow, cut back to
    // the hairline's own height; the scroller's padding box is what ends it at the stage's edges.
    expect(declaration(body, 'box-shadow')).toMatch(/^0 0 0 100vw var\(--portal-page-bar-divider\)$/)
    expect(declaration(body, 'clip-path')).toBe('inset(0 -100vw)')
    expect(declaration(body, 'height')).toBe('1px')
  })
})
