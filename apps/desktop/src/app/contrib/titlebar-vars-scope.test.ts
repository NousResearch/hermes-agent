import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const HERE = dirname(fileURLToPath(import.meta.url))

describe('ContribWiring dynamic titlebar CSS variable scoping', () => {
  it('does not attach dynamic tool-width CSS vars to the outer wrapper around children', () => {
    const wiring = readFileSync(join(HERE, 'wiring.tsx'), 'utf8')
    const outerMatch = /data-band-end=\{[\s\S]*?style=\{\s*\{([\s\S]*?)\}\s*as CSSProperties\s*\}/.exec(wiring)

    expect(outerMatch).not.toBeNull()
    expect(outerMatch![1]).not.toContain('--titlebar-controls-width')
    expect(outerMatch![1]).not.toContain('--titlebar-tools-width')
    expect(outerMatch![1]).not.toContain('--shell-preview-toolbar-gap')
    expect(wiring).toContain('<TitlebarToolsWidthContext.Provider value={titlebarToolsWidth}>')
  })
})
