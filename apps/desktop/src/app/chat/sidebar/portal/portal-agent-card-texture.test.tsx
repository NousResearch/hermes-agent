import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const SIDEBAR_CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'portal-sidebar.css'), 'utf8')

/** The declarations of one rule, found by its exact selector. */
function ruleBody(selector: string) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const start = SIDEBAR_CSS.search(new RegExp(`(^|\\n)${escaped} \\{`))

  expect(start).toBeGreaterThan(-1)

  const open = SIDEBAR_CSS.indexOf('{', start)

  return SIDEBAR_CSS.slice(open + 1, SIDEBAR_CSS.indexOf('}', open))
}

const TEXTURE = ruleBody(".portal-sidebar [data-slot='agent-heading']::before")
const HEADING = ruleBody(".portal-sidebar [data-slot='agent-heading']")

describe('the agent card CRT texture', () => {
  it('dodges inside its own paint, never through a compositor backdrop', () => {
    // The dodge and the ground it dodges into are both this pseudo's backgrounds, so a layer the
    // compositor composites on its own (a collapse/expand promotion) has no backdrop to lose and
    // no frame paints the raw dark texture.
    expect(TEXTURE).toMatch(/(^|\n)\s*background-blend-mode:\s*color-dodge, normal, normal, normal;/)
    expect(TEXTURE).toContain("url('../../../../assets/sidebar-agent-crt.avif')")
    expect(TEXTURE).toContain('var(--portal-agent-card-ground)')

    // `mix-blend-mode` would hand the dodge to the compositor, whose backdrop the card's isolated
    // group does not guarantee while its caret, outline and height animate.
    expect(TEXTURE).not.toMatch(/mix-blend-mode/)
  })

  it('paints the card\u2019s 1px rule above the texture, whatever its collapse history', () => {
    // The texture pseudo sits over the heading's own box-shadow, so an inset ring there is covered on
    // all four sides; an inset outline paints over the card's content and stays visible (HADESK-554).
    expect(HEADING).not.toMatch(/inset 0 0 0 1px/)
    expect(HEADING).toContain('outline: 1px solid var(--portal-agent-card-rule);')
    expect(HEADING).toContain('outline-offset: -1px;')
  })

  it('copies the card\u2019s own ground into the pseudo, at the texture token\u2019s opacity', () => {
    expect(HEADING).toMatch(/--portal-agent-card-ground:\s*linear-gradient\(var\(--portal-agent-card-hover\)/)
    expect(HEADING).toMatch(/--portal-agent-card-ground:[\s\S]*linear-gradient\(var\(--portal-agent-card-fill\)/)
    expect(HEADING).toMatch(/--portal-agent-card-ground:[\s\S]*var\(--portal-sidebar-background\);/)
    expect(HEADING).toMatch(/(^|\n)\s*background:\s*var\(--portal-agent-card-ground\);/)

    // Light's .9 and dark's .05 stay the tokens' own, as does the fill they dodge into.
    expect(TEXTURE).toContain('opacity: var(--portal-sidebar-agent-texture-opacity);')
    expect(HEADING).toContain('var(--portal-sidebar-agent-fill)')
  })
})
