import assert from 'node:assert/strict'
import { createRequire } from 'node:module'
import { test } from 'vitest'

const require = createRequire(import.meta.url)

test('the pack script pins an explicit publish policy', () => {
  const pack = require('../package.json').scripts.pack
  assert.match(pack, /--dir\b/)
  assert.match(pack, /--publish\s+never\b/)
})
