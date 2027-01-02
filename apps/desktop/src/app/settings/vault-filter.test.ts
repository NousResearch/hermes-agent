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

  it('finds a login by any of its websites, the first one included', () => {
    const shop = {
      kind: 'login',
      label: 'Shop',
      origin: 'https://shop.example.com',
      allowed_origins: ['https://shop.example.com', 'https://shop.example.co.uk']
    }

    expect(filterVaultItems([shop], 'CO.UK', 'all')).toEqual([shop])
    expect(filterVaultItems([shop], 'example.com', 'all')).toEqual([shop])
    expect(filterVaultItems([shop], 'co.uk', 'payment')).toEqual([])
  })

  it('applies kind and search together', () => {
    expect(ids('', 'address')).toEqual(['3'])
    expect(ids('work', 'payment')).toEqual([])
  })
})
