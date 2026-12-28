import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

import { expect, it } from 'vitest'

const styles = readFileSync(resolve(process.cwd(), 'src', 'styles.css'), 'utf8')

it('disables every CSS transition and animation while the renderer is paused', () => {
  const start = styles.indexOf(':root[data-renderer-animations-paused] *,')
  expect(start).toBeGreaterThan(-1)

  const block = styles.slice(start, styles.indexOf('}', start))
  expect(block).toMatch(/animation:\s*none\s*!important/)
  expect(block).toMatch(/transition:\s*none\s*!important/)
})
