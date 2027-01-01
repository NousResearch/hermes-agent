// @vitest-environment node
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

import { compile } from '@tailwindcss/node'
import { describe, expect, it } from 'vitest'

import styles from './styles.css?inline'

const SRC = dirname(fileURLToPath(import.meta.url))

const CANDIDATES = ['hover:opacity-100', 'group-hover/attachment:opacity-100', 'group-hover/code:opacity-100']

async function utilitiesFor(css: string): Promise<string> {
  const { build } = await compile(css, { base: SRC, onDependency() {} })
  const out = build(CANDIDATES)
  const start = out.indexOf('@layer utilities {')
  expect(start).toBeGreaterThanOrEqual(0)

  return out.slice(start)
}

function gatesHoverOnCapabilityQuery(css: string): boolean {
  return /@media\s*\(\s*hover\s*:\s*hover\s*\)/.test(css)
}

describe('hover variant (Windows hover-reveal)', () => {
  it('still wraps hover utilities in the capability query without an override', async () => {
    const utilities = await utilitiesFor('@import "tailwindcss";\n')

    expect(utilities).toContain('group-hover')
    expect(gatesHoverOnCapabilityQuery(utilities)).toBe(true)
  })

  it('does not wrap the app stylesheet hover utilities in the capability query', async () => {
    const utilities = await utilitiesFor('@import "./styles.css";\n')

    expect(utilities).toContain('.group-hover\\/attachment\\:opacity-100')
    expect(utilities).toContain('.group-hover\\/code\\:opacity-100')
    expect(utilities).toContain('.hover\\:opacity-100')
    expect(gatesHoverOnCapabilityQuery(utilities)).toBe(false)
  })
})

it('emits sidebar hover utilities without universal descendant matches for relational groups', () => {
  // Blink can restyle unrelated panes even when the group has no mounted rows.
  // Check the emitted selector since Tailwind supplies the descendant combinator.
  expect(styles).toContain('.group-hover\\/workspace\\:opacity-0')
  expect(styles.match(/:is\(:where\([^)]+\):has\([^{}]*?\)\s+\*\)/g) ?? []).toEqual([])
})
