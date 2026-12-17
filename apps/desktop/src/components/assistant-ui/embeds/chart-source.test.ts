import { describe, expect, it } from 'vitest'

import { checkSourceFile, MAX_SOURCE_CHECK_BYTES, sha256Hex } from './chart-source'

const ABC = 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'

const file = (text: string, name = 'in.csv') => new File([text], name)

describe('checkSourceFile', () => {
  it('hashes bytes as SHA-256 hex', async () => {
    expect(await sha256Hex(new TextEncoder().encode('abc').buffer as ArrayBuffer)).toBe(ABC)
  })

  it('matches the stated hash regardless of case and stamps the check time', async () => {
    expect(await checkSourceFile(file('abc'), ABC.toUpperCase(), () => 42)).toEqual({
      at: 42,
      fileName: 'in.csv',
      state: 'match'
    })
  })

  it('marks different bytes stale', async () => {
    expect((await checkSourceFile(file('abc '), ABC)).state).toBe('stale')
  })

  it('does not read a file past the size bound', async () => {
    const big = {
      arrayBuffer: () => Promise.reject(new Error('read')),
      name: 'big.bin',
      size: MAX_SOURCE_CHECK_BYTES + 1
    }

    expect(await checkSourceFile(big as unknown as File, ABC)).toEqual({
      fileName: 'big.bin',
      state: 'too-large'
    })
  })

  it('reports an unreadable file as an error, not a match', async () => {
    const broken = {
      arrayBuffer: () => Promise.reject(new Error('gone')),
      name: 'gone.csv',
      size: 3
    }

    expect(await checkSourceFile(broken as unknown as File, ABC)).toEqual({
      fileName: 'gone.csv',
      state: 'error'
    })
  })
})
