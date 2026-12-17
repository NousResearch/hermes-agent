import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const CSS = readFileSync(join(dirname(fileURLToPath(import.meta.url)), 'portal-sidebar.css'), 'utf8')
  .replace(/\/\*[\s\S]*?\*\//g, '')
  .replace(/\s+/g, ' ')

/** Every style rule (top level or inside an at-rule) as [selector, body]. */
const RULES: Array<[string, string]> = [...CSS.matchAll(/(?<=^|[{}])\s*([^{}@]+?)\s*\{([^{}]*)\}/g)].map(match => [
  match[1]!.trim(),
  match[2]!
])

/** The rules that style the Desktop group chat row's member count. */
const META_RULES = RULES.filter(([selector]) => selector.includes("[data-slot='group-chat-meta']"))

describe('a Desktop group chat row yields its member count to the row ellipsis', () => {
  it('fades the count out on hover, keyboard focus or an open menu, in the shared row swap', () => {
    const swapped = META_RULES.filter(([, body]) => body.includes('opacity: 0'))

    expect(swapped).toHaveLength(1)

    const [selector] = swapped[0]!

    // The one shared rule every chat row's trailing slot crossfades on, so the group row can never
    // drift into its own copy: pointer, keyboard focus and an open action menu all reach it.
    expect(selector).toContain('.portal-session-item[data-actions]')
    expect(selector).toContain(':hover')
    expect(selector).toContain(':has(:focus-visible)')
    expect(selector).toContain("[data-state='open']")
    expect(selector).toContain(":has(.portal-row-action[data-state='open'])")
    expect(selector).toContain('.portal-session-meta > :not(.portal-session-source-badge)')
    expect(selector).toContain("[data-slot='canonical-group-meta']")
  })

  it('keeps the count readable on touch, where the action never yields the slot', () => {
    const kept = META_RULES.filter(([, body]) => body.includes('opacity: 1'))

    expect(kept).toHaveLength(1)
    expect(kept[0]![0]).toContain('.portal-session-item[data-actions]')
  })
})
