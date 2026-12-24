import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const HERE = dirname(fileURLToPath(import.meta.url))
const CSS = readFileSync(join(HERE, 'portal-artwork.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

describe('portal-artwork.css docked-sidebar veil scoping', () => {
  it('never writes a custom property directly on :root for data-sessions-docked or data-route-covered', () => {
    for (const match of CSS.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
      const selectorList = match[1]!.split(',').map(part => part.replace(/\s+/g, ' ').trim())
      const body = match[2]!

      if (!/--[\w-]+\s*:/.test(body)) {
        continue
      }

      for (const selector of selectorList) {
        if (!selector.includes('data-sessions-docked') && !selector.includes('data-route-covered')) {
          continue
        }

        // A bare :root[...] selector has no descendant/child combinator before the block.
        expect(selector, `Root-scoped dynamic custom property in ${selector}`).toMatch(/\s/)
      }
    }
  })

  it('keeps the 90% light Ascend docked veil scoped to stage-veil surfaces including .light-setup', () => {
    expect(CSS).toMatch(/\[data-artwork-light='ascend'\][\s\S]*?--portal-surface-stage-veil:\s*color-mix\([^;]*90%/)
    expect(CSS).toMatch(/\[data-artwork-light='ascend'\][\s\S]*?\.light-setup[\s\S]*?--portal-surface-stage-veil:\s*color-mix\([^;]*90%/)
    expect(CSS).not.toContain('--artwork-sidebar-docked')
  })
})
