import { readFileSync } from 'node:fs'

import { expect, it } from 'vitest'

import {
  checkRouteTransferSource,
  routeTransferSource,
  transferDestination,
  TransferDestinationMismatch
} from './transfer-destination'

const corpus: [string, string][] = JSON.parse(
  readFileSync(new URL('../../../tests/fixtures/transfer-destinations.json', import.meta.url), 'utf8')
)

it.each(corpus)('canonicalizes the shared transfer route %s', (input, expected) => {
  expect(transferDestination(input)).toBe(expected)
})
it('names what a source without a saved connection resolves to, and refuses it once that changes', () => {
  const ssh = { kind: 'ssh', ssh: { host: 'box', port: 22, user: 'me' } }
  expect(routeTransferSource(null)).toBe('local')
  expect(routeTransferSource({ kind: 'remote', url: 'https://one.example/' })).toBe(
    transferDestination('https://one.example')
  )
  expect(routeTransferSource(ssh)).not.toBe(routeTransferSource({ ...ssh, ssh: { ...ssh.ssh, host: 'other' } }))
  expect(() => checkRouteTransferSource('local', null)).not.toThrow()
  expect(() => checkRouteTransferSource('local', { kind: 'remote', url: 'https://one.example' })).toThrow(
    TransferDestinationMismatch
  )
  expect(() => checkRouteTransferSource(undefined, ssh)).not.toThrow()
})
