import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

const CSS = readFileSync(resolve(process.cwd(), 'src/app/settings/global-overviews.css'), 'utf8').replace(
  /\/\*[\s\S]*?\*\//g,
  ''
)

/** Declarations of the first top-level rule whose selector is exactly `selector`. */
function ruleBody(selector: string): string {
  const match = CSS.match(new RegExp(`(?:^|})\\s*${selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\{([^}]*)\\}`))

  return (match?.[1] ?? '').replace(/\s+/g, ' ')
}

describe('settings page stacks', () => {
  // A settings page stacks its sections in a one-column grid. An implicit `auto` column sizes to the
  // widest child's min-content, so one long unbroken line in a child (the System log viewer showing an
  // errors.log traceback) widened every card on the page past the window. jsdom has no layout; the
  // live geometry is in the PR, and this pins the bound that keeps the column at the page's width.
  it.each([
    '.global-settings-overview',
    '.global-settings-section',
    '.global-settings-disclosure-body',
    '.model-settings-stack'
  ])('%s never grows past its page', selector => {
    expect(ruleBody(selector)).toContain('grid-template-columns: minmax(0, 1fr)')
  })
})
