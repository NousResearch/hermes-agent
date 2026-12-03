import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { render } from '@testing-library/react'
import { createElement } from 'react'
import { describe, expect, it } from 'vitest'

import { DisclosureRow } from '@/components/chat/disclosure-row'

// The portal redesign painted tool labels under `max-width: 70%`, measured
// against a disclosure button sized to its content (`max-w-fit`). At any
// window width that resolved to roughly 107px, so a label with 650px of free
// space still ended in an ellipsis (#163445). The label is the row's identity:
// it takes the remaining width and only ellipsizes once the row is genuinely
// narrow, while counts and durations yield to it.
const REDESIGN = readFileSync(resolve(process.cwd(), 'src/components/assistant-ui/thread/redesign.css'), 'utf8')

function ruleBody(pattern: RegExp): string {
  const body = pattern.exec(REDESIGN)?.[1]

  if (!body) {
    throw new Error(`redesign.css has no rule matching ${String(pattern)}`)
  }

  return body
}

describe('portal tool labels claim the free width', () => {
  it('lets the run-summary title grow instead of capping it to 70% of a content-sized row', () => {
    const summaryTitle = ruleBody(/\.tool-summary-title\s*\{([^}]*)\}/)

    expect(summaryTitle).toMatch(/flex:\s*1 1 auto/)
    expect(summaryTitle).toMatch(/min-width:\s*0/)
    expect(summaryTitle).not.toMatch(/max-width:\s*70%/)
    expect(summaryTitle).not.toMatch(/flex-shrink:\s*0/)
  })

  it('lets an expanded step title grow and keeps its ellipsis for a truly narrow row', () => {
    const stepTitle = ruleBody(/\[data-slot='tool-title'\]\s*\{([^}]*)\}/)

    expect(stepTitle).toMatch(/flex:\s*1 1 auto/)
    expect(stepTitle).toMatch(/min-width:\s*0/)
    expect(stepTitle).not.toMatch(/max-width:\s*70%/)
    expect(REDESIGN).not.toMatch(/max-width:\s*70%/)
  })

  it('spans the step-row toggle across the disclosure row instead of hugging its content', () => {
    const toggle = ruleBody(
      /\[data-tool-row\]\s*>\s*div\s*>\s*\[data-slot='disclosure-row'\]\s*>\s*\[data-slot='disclosure-row-toggle'\]\s*\{([^}]*)\}/
    )

    expect(toggle).toMatch(/width:\s*100%/)
    expect(toggle).toMatch(/max-width:\s*none/)
    expect(toggle).toMatch(/flex:\s*1 1 auto/)
  })

  it('reaches the toggle through DisclosureRow, never as a direct child of the block wrapper', () => {
    // DisclosureRow renders `row > wrapper > disclosure-row > toggle`; a
    // `> div > button` chain silently matched nothing and left `max-w-fit` in
    // place, which is what put the duration mid-card with empty space after it.
    expect(REDESIGN).not.toMatch(/>\s*div\s*>\s*button\s*\{/)
    expect(REDESIGN).toMatch(/\[data-slot='disclosure-row'\][\s\S]*?\[data-slot='disclosure-row-toggle'\]/)
  })

  it('right-aligns the step duration and applies the header layout to open rows too', () => {
    const duration = ruleBody(/\[data-slot='tool-duration'\]\s*\{([^}]*)\}/)

    expect(duration).toMatch(/margin-inline-start:\s*auto/)
    expect(duration).toMatch(/flex-shrink:\s*0/)
    expect(REDESIGN).not.toMatch(
      /\[data-tool-row\]:not\(\[data-tool-open\]\)\s*\[data-slot='tool-(title|glyph|meta|duration)'\]/
    )
  })

  it('renders the toggle one level under the row wrapper inside its own slot', () => {
    // The width rules above are keyed to `data-slot="disclosure-row"` because
    // DisclosureRow inserts that container between the block wrapper and the
    // toggle. If it ever flattens, those rules stop matching without any
    // TypeScript error — so pin the shape the selectors rely on.
    const { container } = render(createElement(DisclosureRow, { open: false, children: 'Running 2 commands' }))
    const row = container.querySelector('[data-slot="disclosure-row"]')

    expect(row).not.toBeNull()
    expect(row?.querySelector(':scope > [data-slot="disclosure-row-toggle"]')).not.toBeNull()
  })
})
