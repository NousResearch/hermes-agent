import { readFileSync } from 'node:fs'

import { expect, it } from 'vitest'

import { transferDestination } from './transfer-destination'

const corpus: [string, string][] = JSON.parse(
  readFileSync(new URL('../../../tests/fixtures/transfer-destinations.json', import.meta.url), 'utf8')
)

it.each(corpus)('canonicalizes the shared transfer route %s', (input, expected) => {
  expect(transferDestination(input)).toBe(expected)
})