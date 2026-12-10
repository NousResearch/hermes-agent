import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { describe, expect, it } from 'vitest'

// CSS cascade contract for ChatIdentityChip below the wide breakpoint (jsdom does not
// evaluate @media queries or layout geometry).

const read = (path: string) => readFileSync(resolve(process.cwd(), 'src', path), 'utf8')
const stripComments = (source: string) => source.replace(/\/\*[\s\S]*?\*\//g, '')

describe('ChatIdentityChip narrow-viewport layout', () => {
  const css = stripComments(read('components/chat-identity-chip.css'))

  it('keeps the floating anchor out of overlay flow below the wide breakpoint so it never covers the top message', () => {
    expect(css).toMatch(
      /@media \(max-width:\s*1023\.98px\)\s*\{[\s\S]*?:root\[data-shell='portal'\]\s+\.chat-agent-chip-anchor\[data-placement='floating'\]\s*\{[\s\S]*?position:\s*static;[\s\S]*?inset:\s*auto;[\s\S]*?flex-shrink:\s*0;[\s\S]*?padding-block:\s*var\(--portal-space-compact\)\s+var\(--portal-space-tight\);[\s\S]*?padding-inline:\s*var\(--portal-space-tight\);/
    )
  })

  it('preserves absolute overlay placement on wide viewports and static band placement in Simple mode', () => {
    expect(css).toMatch(/:root\[data-shell='portal'\]\s+\.chat-agent-chip-anchor\s*\{[\s\S]*?position:\s*absolute;/)
    expect(css).toMatch(
      /:root\[data-shell='portal'\]\s+\.chat-agent-chip-anchor\[data-placement='band'\]\s*\{[\s\S]*?position:\s*static;[\s\S]*?inset:\s*auto;/
    )
  })

  it('mounts ChatIdentityChip in the chat surface flex column before the thread container', () => {
    const surface = read('app/chat/index.tsx')
    const chipIndex = surface.indexOf('<ChatIdentityChip />')
    const threadHostIndex = surface.indexOf('data-slot="composer-bounds"')

    expect(chipIndex).toBeGreaterThan(-1)
    expect(threadHostIndex).toBeGreaterThan(chipIndex)
  })
})
