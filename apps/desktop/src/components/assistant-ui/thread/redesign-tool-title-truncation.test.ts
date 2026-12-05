// @vitest-environment jsdom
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

  it('expands a standalone row’s title wrapper so its label and duration share the card', () => {
    // Single tool calls use the same card as a step row, but their toggle's
    // first span is a `min-w-0` flex column: without the expansion pair it
    // hugs its content and the duration/caret stop mid-card (#163623).
    const label = ruleBody(
      /\[data-tool-count='1'\]\s*\[data-tool-row\][\s\S]*?\[data-slot='disclosure-row-toggle'\]\s*>\s*span:first-child\s*\{([^}]*)\}/
    )

    const labelContent = ruleBody(
      /\[data-tool-count='1'\]\s*\[data-tool-row\][\s\S]*?\[data-slot='disclosure-row-toggle'\]\s*>\s*span:first-child\s*>\s*span\s*\{([^}]*)\}/
    )

    expect(label).toMatch(/flex:\s*1 1 auto/)
    expect(label).toMatch(/min-width:\s*0/)
    expect(labelContent).toMatch(/width:\s*100%/)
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

// The live run line is a direct child of the card, not a step row, so it gets
// no step padding and sat flush against the card border (#163635). It is also
// a fixed one-line clip window (`styles.css` translates the reel by
// `--conversation-line-height`), so the inset must not add block padding.
describe('portal live tool ticker sits inside the run card', () => {
  it('insets the ticker horizontally and lifts it off the card edge without shrinking its window', () => {
    const ticker = ruleBody(/\[data-tool-group\][^{]*>\s*\[data-tool-ticker\]\s*\{([^}]*)\}/)

    expect(ticker).toMatch(/padding-inline:\s*1rem/)
    expect(ticker).toMatch(/margin-block:\s*0\.5rem/)
    // One meta line (1rem at the Default text size, riding the chat text scale with the font).
    expect(ticker).toMatch(/--conversation-line-height:\s*var\(--portal-conversation-meta-line\)/)
    expect(ticker).not.toMatch(/padding-block|padding-(top|bottom)/)
    expect(ticker).not.toMatch(/(?:^|\s)height:/)
  })

  it('pins the live row duration to the right edge like an expanded step row', () => {
    const duration = ruleBody(/\[data-tool-ticker\][\s\S]*?\[data-slot='tool-duration'\]\s*\{([^}]*)\}/)

    expect(duration).toMatch(/margin-inline-start:\s*auto/)
    expect(duration).toMatch(/flex-shrink:\s*0/)
  })
})

// The live activity row is the last line of a run, but it is not another card:
// under the tool card it inherited the classic surface's 4px scaffold gap and
// sat flush at x=0 while the card's glyph column starts at 1rem, so the purple
// pixel crowded the 12px corner and broke the icon/prose axis (#163635).
describe('portal activity row seats cleanly under prose and tool cards', () => {
  const STATUS = readFileSync(resolve(process.cwd(), 'src/components/assistant-ui/thread/status.tsx'), 'utf8')

  it('takes the paragraph gap below anything but the first line of the reply', () => {
    const gap = ruleBody(
      /\[data-slot='aui_assistant-message-content'\]\s*>\s*:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\):not\(\.sr-only\):not\(:first-child\)\s*\{([^}]*)\}/
    )

    expect(gap).toMatch(/margin-top:\s*var\(--paragraph-gap\)/)
  })

  it('pads to the card’s 1rem icon inset only when it directly follows a tool block', () => {
    const seat = ruleBody(
      />\s*:is\(\[data-tool-group\], \[data-tool-row\]\)\s*\+\s*:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\):not\(\.sr-only\)\s*\{([^}]*)\}/
    )

    expect(seat).toMatch(/padding-inline-start:\s*1rem/)
    // A standalone or post-prose row must not inherit the indent: the indent
    // sits in the tool-card sibling rule above, never in the base row rule.
    const base = ruleBody(
      /:root\[data-shell='portal'\]\s+:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\)\s*\{([^}]*)\}/
    )

    expect(base).not.toMatch(/padding-inline|margin-inline|padding-left/)
  })

  it('centres the 12px brand pixel in the card’s 16px glyph column, 8px from the label', () => {
    const base = ruleBody(
      /:root\[data-shell='portal'\]\s+:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\)\s*\{([^}]*)\}/
    )

    expect(base).toMatch(/align-items:\s*center/)
    expect(base).toMatch(/gap:\s*0\.5rem/)

    // 12px box + 2px inline margins = the tool glyph's 16px cell, so the
    // pixel's centre and the label's left edge (16 + 16 + 8 = 40px) match a
    // tool row exactly.
    const pixel = ruleBody(
      />\s*:is\(\[data-tool-group\], \[data-tool-row\]\)\s*\+\s*:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\):not\(\.sr-only\)[\s\S]*?\.dither\s*\{([^}]*)\}/
    )

    expect(pixel).toMatch(/margin-inline:\s*0\.125rem/)
  })

  it('keeps the idle row sr-only so neither rule reserves space for it', () => {
    // The row's idle state is a class on the same node (status.tsx), and both
    // placement rules exclude it; an idle tail must stay out of layout while
    // remaining an exposed live region.
    expect(STATUS).toMatch(/cn\(!active && 'sr-only'\)/)
    expect(
      REDESIGN.match(
        /:is\(\[data-slot='aui_turn-activity'\], \[data-slot='aui_response-loading'\]\):not\(\.sr-only\):not\(:first-child\)/g
      )
    ).toHaveLength(1)
    expect(REDESIGN).not.toMatch(/\[data-slot='aui_turn-activity'\][^{]*\{[^}]*display:\s*none/)
  })
})
