import { expect, test, vi } from 'vitest'

import { signDirectory } from './sign-pm-directory.mjs'

const CONFIGURED_ENV = {
  AZURE_SIGN_ENDPOINT: 'https://eus.codesigning.azure.net',
  AZURE_SIGN_ACCOUNT: 'nous-signing',
  AZURE_SIGN_PROFILE: 'nous-profile',
  AZURE_SIGN_PUBLISHER: 'CN=Nous Research Inc.'
}

test('refuses to run when Azure signing configuration or publisher is missing', async () => {
  for (const key of Object.keys(CONFIGURED_ENV)) {
    const env = { ...CONFIGURED_ENV, [key]: '' }
    await expect(signDirectory('/tmp/fake', { env })).rejects.toThrow(/AZURE_SIGN/i)
  }
})

test('refuses when the extracted archive contains no signable binaries', async () => {
  const sanitize = vi.fn(() => ({ scanned: 0, repaired: [] }))
  await expect(
    signDirectory('/tmp/fake', {
      env: CONFIGURED_ENV,
      sanitize,
      collectBinaries: () => []
    })
  ).rejects.toThrow(/no signable binaries/i)
  expect(sanitize).toHaveBeenCalledWith('/tmp/fake')
})

test('sanitizes, signs without cache, and verifies every binary', async () => {
  const order = []
  const files = ['/tmp/fake/ggml.dll', '/tmp/fake/llama-server.exe']
  const result = await signDirectory('/tmp/fake', {
    env: CONFIGURED_ENV,
    sanitize: () => {
      order.push('sanitize')
      return { scanned: 2, repaired: ['/tmp/fake/ggml.dll'] }
    },
    collectBinaries: () => {
      order.push('collect')
      return files
    },
    ensureTools: async () => {
      order.push('tools')
      return { signtool: 'signtool.exe', dlib: 'dlib.dll', dotnetRoot: 'C:\\dotnet' }
    },
    batchSign: async (targets, opts) => {
      order.push('sign')
      expect(targets).toEqual(files)
      expect(opts.cache).toBeNull()
      expect(opts.signtool).toBe('signtool.exe')
      return { signed: 2, chunks: 1, skipped: false }
    },
    verify: async (targets, publisher, signtool) => {
      order.push('verify')
      expect(targets).toEqual(files)
      expect(publisher).toBe(CONFIGURED_ENV.AZURE_SIGN_PUBLISHER)
      expect(signtool).toBe('signtool.exe')
      return new Set(files)
    }
  })
  expect(order).toEqual(['sanitize', 'collect', 'tools', 'sign', 'verify'])
  expect(result).toEqual({ scanned: 2, repaired: 1, signed: 2 })
})

test('fails closed when batchSign skips or verification rejects any binary', async () => {
  const files = ['/tmp/fake/a.dll', '/tmp/fake/b.exe']
  const base = {
    env: CONFIGURED_ENV,
    sanitize: () => ({ scanned: 2, repaired: [] }),
    collectBinaries: () => files,
    ensureTools: async () => ({ signtool: 'signtool.exe', dlib: 'dlib.dll', dotnetRoot: null })
  }
  await expect(
    signDirectory('/tmp/fake', { ...base, batchSign: async () => ({ signed: 0, chunks: 0, skipped: true }) })
  ).rejects.toThrow(/skipped/i)
  await expect(
    signDirectory('/tmp/fake', {
      ...base,
      batchSign: async () => ({ signed: 2, chunks: 1, skipped: false }),
      verify: async () => new Set(['/tmp/fake/a.dll'])
    })
  ).rejects.toThrow(/b\.exe/)
})
