// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { marketSkipKey } from '@/lib/market-skip-prefs'

import { dropTilesForProfile, migrateTilesForProfile } from './session-states'

afterEach(() => window.localStorage.clear())

it('moves local market skips on rename and drops only the resolved copy on removal', async () => {
  const old = marketSkipKey('local', 'research')
  const renamed = marketSkipKey('local', 'renamed')
  const remote = marketSkipKey('office', 'research')
  const storage = window.localStorage
  storage.setItem(old, '{"art":"local"}')
  storage.setItem(renamed, '{"art":"obsolete"}')
  storage.setItem(remote, '{"art":"remote"}')
  await migrateTilesForProfile('research', 'renamed')
  expect(storage.getItem(old)).toBeNull()
  expect(storage.getItem(renamed)).toBe('{"art":"local"}')
  expect(storage.getItem(remote)).toBe('{"art":"remote"}')

  storage.setItem(old, '{"art":"replacement"}')
  dropTilesForProfile('alias', { connectionId: 'office', profile: 'alias', targetProfile: 'research' })
  expect(storage.getItem(remote)).toBeNull()
  expect(storage.getItem(old)).toBe('{"art":"replacement"}')
  expect(storage.getItem(renamed)).toBe('{"art":"local"}')
  await migrateTilesForProfile('unskipped', 'renamed')
  expect(storage.getItem(renamed)).toBeNull()
})
