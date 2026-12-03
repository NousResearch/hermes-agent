import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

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
})
