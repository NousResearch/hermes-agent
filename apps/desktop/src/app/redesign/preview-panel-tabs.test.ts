import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// Static cascade contract for side-panel PAGE tabs: a preview tab keeps a
// permanent close in the trailing lane, and the hover lead-swap rules (which
// paint the × over the leading tool icon) must exclude it. Selector text is
// asserted because jsdom does not run the portal cascade.
const CSS = readFileSync(resolve(process.cwd(), 'src/app/redesign/portal-shell.css'), 'utf8')

const PREVIEW_SCOPE = ":not([data-tree-tab^='preview-tile:'])"

function ruleAt(open: number) {
  const previous = CSS.lastIndexOf('}', open)

  return {
    block: CSS.slice(open + 1, CSS.indexOf('}', open)),
    selector: CSS.slice(previous + 1, open).replace(/\s+/g, ' ').trim()
  }
}

/** Every rule whose selector matches `predicate`. */
function rules(predicate: (selector: string) => boolean) {
  return [...CSS.matchAll(/\{/g)]
    .map(match => ruleAt(match.index!))
    .filter(rule => predicate(rule.selector))
}

/** The (nested) rule that holds `declaration`. */
function ruleAround(declaration: string) {
  const at = CSS.indexOf(declaration)

  expect(at, `missing declaration: ${declaration}`).toBeGreaterThanOrEqual(0)

  return ruleAt(CSS.lastIndexOf('{', at))
}

describe('side panel preview tab close', () => {
  it('excludes preview tabs from the leading close swap', () => {
    const swap = ruleAround('inset-inline: 0.375rem auto')

    expect(swap.selector).toContain(PREVIEW_SCOPE)
    expect(swap.block).toContain('width: 1.125rem')

    const leadFade = rules(
      selector => selector.includes(PREVIEW_SCOPE) && selector.includes('span:first-child:not(:last-child)')
    )

    expect(leadFade).toHaveLength(1)
    expect(leadFade[0]!.block).toContain('opacity: 0')
  })

  it('keeps the preview close in the trailing lane and always visible', () => {
    const close = ruleAround('inset-inline: auto 0.375rem')

    // Matched to the side-panel block's shape so the lead-swap cannot win on
    // specificity, and scoped away from vertical rails (they have no lane).
    expect(close.selector).toContain('[data-tree-group] > [data-panel-header]')
    expect(close.selector).toContain(':not([data-vertical])')
    expect(close.selector).toContain("[data-tree-tab^='preview-tile:']")
    expect(close.block).toContain('opacity: 1')
    expect(close.block).toContain('pointer-events: auto')
  })

  it('never fades the leading icon under a preview tab', () => {
    const previewIcon = rules(
      selector =>
        !selector.includes(PREVIEW_SCOPE) &&
        selector.includes("[data-tree-tab^='preview-tile:']") &&
        selector.includes('span:first-child')
    )

    expect(previewIcon).toHaveLength(1)
    expect(previewIcon[0]!.block).toContain('opacity: 1')
  })
})
