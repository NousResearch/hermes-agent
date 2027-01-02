import { expect, it } from 'vitest'

import { missingRoute, needsNewerHermes } from './gateway-support'

it.each([
  ['>=0.19.0', '0.18.9', true],
  ['>=0.19.0', '0.19.0', false],
  ['>=0.19.0', '0.19.0.dev3+gabc', false],
  ['>0.19.0', '0.19.0', true],
  ['>=0.2,<2', '0.10.0', false],
  ['0.20', 'v0.19.4', true],
  ['>=0.19.0', undefined, false],
  ['>=0.19.0', 'unknown', false],
  ['nightly', '0.1.0', false]
])('reads %s against Hermes %s', (range, version, newer) => {
  expect(needsNewerHermes(range, version)).toBe(newer)
})

it('tells a missing route from an answer about one agent', () => {
  expect(missingRoute(new Error('404: {"detail":"Not Found"}'))).toBe(true)
  expect(missingRoute(new Error('405: Method Not Allowed'))).toBe(true)
  expect(missingRoute(new Error('404: {"detail":"Agent not found in catalog."}'))).toBe(false)
  expect(missingRoute(null)).toBe(false)
})
