import { describe, expect, it } from 'vitest'

import { filterVaultItems } from './vault-filter'

const items = [
  { id: '1', kind: 'login', label: 'Work repo', origin: 'https://git.example.com', identifier: 'Sam@example.org' },
  { id: '2', kind: 'payment', label: 'Travel card', origin: 'https://shop.example.com', identifier: null },
  { id: '3', kind: 'address', label: 'Home', origin: null }
]

const ids = (...args: [string, Parameters<typeof filterVaultItems>[2]]) =>
  filterVaultItems(items, ...args).map(item => item.id)

describe('filterVaultItems', () => {
  it('matches label, identifier and site in any case', () => {
    expect(ids('WORK', 'all')).toEqual(['1'])
    expect(ids('sam@', 'all')).toEqual(['1'])
    expect(ids('shop.example', 'all')).toEqual(['2'])
    expect(ids('  ', 'all')).toEqual(['1', '2', '3'])
  })

  it('applies kind and search together', () => {
    expect(ids('', 'address')).toEqual(['3'])
    expect(ids('work', 'payment')).toEqual([])
  })
})
