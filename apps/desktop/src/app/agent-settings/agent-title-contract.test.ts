import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const AGENT_CSS = readFileSync(resolve(process.cwd(), 'src/app/agent-settings/agent-settings.css'), 'utf8')
const HEADER_CSS = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-page-header.css'), 'utf8')
const TYPOGRAPHY_CSS = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-typography.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(css: string, selector: string) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = css.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start).toBeGreaterThan(-1)

  const open = css.indexOf('{', start)

  return css.slice(open + 1, css.indexOf('}', open))
}

// The agent name is the page H1: Oswald at 2.5rem on a 1.1 line. Its glyph box is taller than that
// line (the descenders of g, j, p, q and y reach past it), so the ellipsis clamp must never be a
// plain `overflow: hidden` on either the H1 or the switcher's label. Clip the inline axis only.
describe('agent title descender contract', () => {
  it('rides the H1 display line through the switcher', () => {
    expect(ruleBody(AGENT_CSS, '.agent-title-switch')).toMatch(/(^|\n)\s*font:\s*inherit;/)
    expect(ruleBody(TYPOGRAPHY_CSS, ":root[data-shell='portal'] [data-page-surface] h1")).toMatch(
      /(^|\n)\s*line-height:\s*1\.1;/
    )
  })

  it('leaves the label’s vertical ink visible past the tight line box', () => {
    const label = ruleBody(AGENT_CSS, '.agent-title-switch > span')

    expect(label).toMatch(/(^|\n)\s*overflow-x:\s*clip;/)
    expect(label).toMatch(/(^|\n)\s*overflow-y:\s*visible;/)
    expect(label).not.toMatch(/(^|\n)\s*overflow:\s*(hidden|clip);/)
    expect(label).not.toMatch(/(^|\n)\s*height:/)
  })

  it('keeps long names ellipsizing inside the switcher row', () => {
    const label = ruleBody(AGENT_CSS, '.agent-title-switch > span')

    expect(label).toMatch(/(^|\n)\s*min-width:\s*0;/)
    expect(label).toMatch(/(^|\n)\s*text-overflow:\s*ellipsis;/)
    expect(label).toMatch(/(^|\n)\s*white-space:\s*nowrap;/)
  })

  it('keeps the H1 itself clipping only its inline axis', () => {
    const h1 = ruleBody(
      HEADER_CSS,
      ':where(:root[data-shell=\'portal\']) :is(.portal-page-header-title, .portal-page-header-name) > h1'
    )

    expect(h1).toMatch(/(^|\n)\s*overflow-x:\s*clip;/)
    expect(h1).toMatch(/(^|\n)\s*overflow-y:\s*visible;/)
    expect(h1).not.toMatch(/(^|\n)\s*overflow:\s*(hidden|clip);/)
  })
})
