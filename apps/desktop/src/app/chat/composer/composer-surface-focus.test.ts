import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { describe, expect, it } from 'vitest'

const HERE = dirname(fileURLToPath(import.meta.url))
const CSS = readFileSync(join(HERE, '../../redesign/portal-composer.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')

describe('portal-composer dock focus selector', () => {
  it('avoids :has(:focus-within) on [data-redesigned-composer]', () => {
    expect(CSS).not.toMatch(/\[data-redesigned-composer\]:has\([^)]*:focus-within/)
    expect(CSS).toContain('[data-redesigned-composer][data-surface-focused]')
  })
})
