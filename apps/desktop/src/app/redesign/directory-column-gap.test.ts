import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const SRC = resolve(process.cwd(), 'src')
const read = (path: string) => readFileSync(resolve(SRC, path), 'utf8')
const stripComments = (css: string) => css.replace(/\/\*[\s\S]*?\*\//g, '')
const normalize = (text: string) => stripComments(text).replace(/\s+/g, ' ').trim()

/** Top-level CSS rules outside `@...` at-rule blocks. */
function topLevelRules(css: string): { body: string; prelude: string }[] {
  const clean = stripComments(css)
  let out = ''
  let i = 0

  while (i < clean.length) {
    const at = clean.indexOf('@', i)

    if (at < 0) {
      out += clean.slice(i)
      break
    }

    out += clean.slice(i, at)
    const semicolon = clean.indexOf(';', at)
    let j = clean.indexOf('{', at)

    if (semicolon >= 0 && (j < 0 || semicolon < j)) {
      i = semicolon + 1
      continue
    }

    let depth = 0

    for (; j < clean.length; j++) {
      depth += clean[j] === '{' ? 1 : clean[j] === '}' ? -1 : 0

      if (depth === 0) {
        break
      }
    }

    i = j + 1
  }

  return [...out.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map(match => ({
    body: match[2] ?? '',
    prelude: normalize(match[1] ?? '')
  }))
}

/** Body of the first `@media` or `@container` block whose header matches `header`. */
function atRuleBody(css: string, header: string): string {
  const clean = stripComments(css)
  const want = header.replace(/\s+/g, ' ').trim()

  for (const match of clean.matchAll(/@(?:media|container)[^{]+\{/g)) {
    const prelude = match[0].slice(0, -1).replace(/\s+/g, ' ').trim()

    if (prelude !== want) {
      continue
    }

    let depth = 0
    const start = match.index + match[0].length

    for (let i = start - 1; i < clean.length; i++) {
      depth += clean[i] === '{' ? 1 : clean[i] === '}' ? -1 : 0

      if (depth === 0) {
        return clean.slice(start, i)
      }
    }
  }

  throw new Error(`Missing at-rule: ${header}`)
}

function declMap(body: string): Map<string, string> {
  const map = new Map<string, string>()

  for (const part of body.split(';')) {
    const colon = part.indexOf(':')

    if (colon > 0) {
      map.set(part.slice(0, colon).trim().toLowerCase(), normalize(part.slice(colon + 1)))
    }
  }

  return map
}

function findRule(rules: { body: string; prelude: string }[], prelude: string): Map<string, string> {
  const matches = rules.filter(rule => rule.prelude === prelude)

  expect(matches, `Expected exactly one rule for ${prelude}`).toHaveLength(1)

  return declMap(matches[0]!.body)
}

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

const spaceCss = read('app/redesign/tokens/space.css')
const shapeCss = read('app/redesign/tokens/shape.css')
const colorCss = read('app/redesign/tokens/color.css')
const pageSectionCss = read('app/redesign/page-section.css')
const connectionsCss = read('app/capabilities/connectors/redesign/connections.css')
const messagingCss = read('app/messaging/messaging.css')
const agentSettingsCss = read('app/agent-settings/agent-settings.css')

const spaceTokens = findRule(topLevelRules(spaceCss), ":root[data-shell='portal']")
const shapeTokens = findRule(topLevelRules(shapeCss), ":root[data-shell='portal']")
const colorTokens = findRule(topLevelRules(colorCss), ":root[data-shell='portal']")

describe('HADESK-605 responsive directory column-gap across Agents and Connections', () => {
  it('defines a shared cqw-based column-gap token hitting 24px @ 640, 40px @ 800, 64px @ 1040+', () => {
    const gap = spaceTokens.get('--portal-directory-column-gap')

    expect(gap).toBeDefined()
    expect(gap).toContain('cqw')
    expect(gap).not.toContain('vw')
    expect(evalColumnGapClamp(gap!, 500)).toBe(24)
    expect(evalColumnGapClamp(gap!, 640)).toBe(24)
    expect(evalColumnGapClamp(gap!, 800)).toBe(40)
    expect(evalColumnGapClamp(gap!, 1040)).toBe(64)
    expect(evalColumnGapClamp(gap!, 1200)).toBe(64)
  })

  it('wires Connections -> Apps and Messaging grids to the shared token inside the .conn-sections query container', () => {
    const connRules = topLevelRules(connectionsCss)
    const connSections = findRule(connRules, ":root[data-shell='portal'] .conn-sections")
    const connGrid = findRule(connRules, ":root[data-shell='portal'] .conn-grid")

    expect(connSections.get('container')).toBe('conn-sections / inline-size')
    expect(connGrid.get('grid-template-columns')).toBe('repeat(2, minmax(0, 1fr))')
    expect(connGrid.get('column-gap')).toBe('var(--portal-directory-column-gap)')
    expect(connGrid.get('row-gap')).toBe('0.25rem')
    // A container cannot query its own cqw; container-type must live on the wrapper, not the grid.
    expect(connGrid.has('container')).toBe(false)
    expect(connGrid.has('container-type')).toBe(false)

    // Preserve outer padding on .conn-page > *
    const connPageChildren = findRule(connRules, ":root[data-shell='portal'] .conn-page > *")
    expect(connPageChildren.get('padding-inline')).toBe('var(--page-content-inset)')

    // Preserve single-column breakpoints and clear horizontal gutter when stacked.
    const narrowContainer = atRuleBody(connectionsCss, '@container conn-sections (width < 40rem)')
    const narrowContainerGrid = findRule(topLevelRules(narrowContainer), ":root[data-shell='portal'] .conn-grid")
    expect(narrowContainerGrid.get('grid-template-columns')).toBe('minmax(0, 1fr)')
    expect(narrowContainerGrid.get('column-gap')).toBe('0')

    const compactMedia = atRuleBody(connectionsCss, '@media (max-width: 639.98px)')
    const compactMediaGrid = findRule(topLevelRules(compactMedia), ":root[data-shell='portal'] .conn-grid")
    expect(compactMediaGrid.get('grid-template-columns')).toBe('minmax(0, 1fr)')
    expect(compactMediaGrid.get('column-gap')).toBe('0')
  })

  it('wires Agents directory grid to the shared token inside an inline-size query container on .agent-directory-sections', () => {
    const agentRules = topLevelRules(agentSettingsCss)
    const agentSections = findRule(agentRules, '.agent-directory-sections')
    const agentGrid = findRule(agentRules, '.agent-directory-grid')

    expect(agentSections.get('container')).toBe('agent-directory-sections / inline-size')
    expect(agentGrid.get('grid-template-columns')).toBe('repeat(2, minmax(0, 1fr))')
    expect(agentGrid.get('column-gap')).toBe('var(--portal-directory-column-gap)')
    expect(agentGrid.get('row-gap')).toBe('0.25rem')
    expect(agentGrid.has('container')).toBe(false)
    expect(agentGrid.has('container-type')).toBe(false)

    // Preserve outer stage padding on .agent-directory-scroll and single-column breakpoint at 639.98px.
    const agentScroll = findRule(
      agentRules,
      ":root[data-shell='portal'] [data-page-surface] .management-panel.agent-directory.page-stage > .agent-directory-scroll"
    )
    expect(agentScroll.get('padding-inline')).toBe('var(--page-stage-pad-start) var(--page-stage-pad-end)')

    const agentCompact = atRuleBody(agentSettingsCss, '@media (max-width: 639.98px)')
    const agentCompactGrid = findRule(topLevelRules(agentCompact), '.agent-directory-grid')
    expect(agentCompactGrid.get('grid-template-columns')).toBe('minmax(0, 1fr)')
    expect(agentCompactGrid.get('column-gap')).toBe('0')
  })

  it('keeps every directory grid nested inside its query container wrapper in TSX', () => {
    for (const file of [
      'app/capabilities/connectors/redesign/connections-directory.tsx',
      'app/capabilities/connectors/redesign/category-detail.tsx',
      'app/messaging/portal-list.tsx',
      'app/messaging/sheets.tsx'
    ]) {
      const tsx = read(file)
      expect(tsx, file).toContain('conn-sections')
      expect(tsx, file).toContain('conn-grid')
    }

    const agentsTsx = read('app/agent-settings/directory.tsx')
    expect(agentsTsx).toContain('agent-directory-sections')
    expect(agentsTsx).toContain('agent-directory-grid')
  })
})

describe('HADESK-605 Connections -> Messaging vertical parity & 9px rounded row highlights', () => {
  it('reuses Apps row padding (12px), grid row-gap (4px), 50px tiles, and card padding (8px) for 78px vertical pitch', () => {
    const connRules = topLevelRules(connectionsCss)
    const msgRules = topLevelRules(messagingCss)
    const cardRule = findRule(topLevelRules(pageSectionCss), ":root[data-shell='portal'] .portal-card")

    // Messaging must not override .conn-grid's responsive column-gap or 4px row-gap.
    const msgGridRules = msgRules.filter(rule => rule.prelude === ":root[data-shell='portal'] .conn-grid.msg-grid")
    expect(msgGridRules).toEqual([])

    // Messaging rows must not zero out Apps' 12px top/bottom row padding.
    const msgRow = findRule(msgRules, ":root[data-shell='portal'] .conn-app-row.msg-app-row")
    expect(msgRow.has('padding-block')).toBe(false)
    expect(msgRow.has('padding')).toBe(false)

    // Apps' inherited geometry: 50px tile + 2*12px row pad + 4px row-gap = 78px pitch; 8px card pad + 12px row pad = 20px breathing room.
    const connRow = findRule(connRules, ":root[data-shell='portal'] .conn-app-row")
    const logoTile = findRule(connRules, ":root[data-shell='portal'] .conn-logo-tile")

    expect(connRow.get('padding')).toBe('var(--portal-settings-row-pad) 0')
    expect(spaceTokens.get('--portal-settings-row-pad')).toBe('0.75rem')
    expect(spaceTokens.get('--portal-card-pad-block')).toBe('0.5rem')
    expect(cardRule.get('padding')).toMatch(/^var\(--portal-card-pad-block\)\s+var\(--portal-[a-z-]+\)$/)
    expect(logoTile.get('width')).toBe('3.125rem')
    expect(logoTile.get('height')).toBe('3.125rem')

    // Compact Messaging media rule preserves 1-column fold with 0 horizontal gutter.
    const msgCompact = atRuleBody(messagingCss, '@media (max-width: 639.98px)')
    const msgCompactGrid = findRule(topLevelRules(msgCompact), ":root[data-shell='portal'] .conn-grid.msg-grid")
    expect(msgCompactGrid.get('grid-template-columns')).toBe('minmax(0, 1fr)')
    expect(msgCompactGrid.get('column-gap')).toBe('0')
  })

  it('rounds the full Messaging row highlight to 9px on hover & press with stronger active fill and intact focus-visible', () => {
    const connRules = topLevelRules(connectionsCss)
    const msgRules = topLevelRules(messagingCss)
    const cardRule = findRule(topLevelRules(pageSectionCss), ":root[data-shell='portal'] .portal-card")

    // Outer card stays 15px (--portal-radius-frame); row highlight uses 9px (--portal-radius-settings-nav-row).
    expect(shapeTokens.get('--portal-radius-frame')).toBe('15px')
    expect(shapeTokens.get('--portal-radius-settings-card')).toBe('var(--portal-radius-frame)')
    expect(cardRule.get('border-radius')).toBe('var(--portal-radius-settings-card)')
    expect(shapeTokens.get('--portal-radius-settings-nav-row')).toBe('9px')

    // Messaging row ::before inherits Apps' 4px/-8px inset and rounds to 9px.
    const connBefore = findRule(connRules, ":root[data-shell='portal'] .conn-app-row::before")
    const msgBefore = findRule(msgRules, ":root[data-shell='portal'] .conn-app-row.msg-app-row::before")
    expect(connBefore.get('inset')).toBe('0.25rem -0.5rem')
    expect(msgBefore.has('inset')).toBe(false)
    expect(msgBefore.get('border-radius')).toBe('var(--portal-radius-settings-nav-row)')

    // Pressed (:active) uses a stronger fill (10% ink vs 7% hover) without changing radius or bounds.
    const connHover = findRule(connRules, ":root[data-shell='portal'] .conn-app-row:hover::before")
    const msgActive = findRule(
      msgRules,
      ":root[data-shell='portal'] .conn-app-row.msg-app-row:not(.conn-skeleton-row):active::before"
    )
    expect(connHover.get('background')).toBe('var(--portal-surface-row-hover)')
    expect(colorTokens.get('--portal-surface-row-hover')).toBe('var(--portal-raw-ink-7)')
    expect(msgActive.get('background')).toBe('var(--portal-surface-selected)')
    expect(colorTokens.get('--portal-surface-selected')).toBe('var(--portal-raw-ink-10)')
    expect(msgActive.has('border-radius')).toBe(false)
    expect(msgActive.has('inset')).toBe(false)

    // Logo tile (12px) and Set up button (2px) keep their own radii.
    const logoTile = findRule(connRules, ":root[data-shell='portal'] .conn-logo-tile")
    const ctaBtn = findRule(
      connRules,
      ":root[data-shell='portal'] .conn-cta-btn, :root[data-shell='portal'] :is(button, a)[data-size][data-variant][data-variant='secondary'].conn-cta-btn"
    )
    expect(logoTile.get('border-radius')).toBe('var(--portal-radius-tile)')
    expect(ctaBtn.get('border-radius')).toBe('var(--portal-radius-chip)')

    // Focus rings remain visible on both the row trigger and the Set up action button.
    const triggerFocus = findRule(connRules, ":root[data-shell='portal'] .conn-app-trigger:focus-visible")
    const ctaFocus = findRule(msgRules, ":root[data-shell='portal'] .conn-cta-btn.msg-row-action:focus-visible")
    expect(triggerFocus.get('outline')).toBe('var(--portal-focus-ring-width) solid var(--portal-focus-ring-color)')
    expect(ctaFocus.get('outline')).toBe('var(--portal-focus-ring-width) solid var(--portal-focus-ring-color)')
  })
})
