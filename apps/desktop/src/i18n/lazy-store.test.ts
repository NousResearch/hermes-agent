import { expect, it, vi } from 'vitest'

import { createLazyLocaleStore, type LazyLocaleLoaders } from './lazy-store'

// Electron answers a module address that failed once with that same failure until the window
// reloads. The original address here never recovers; only a new one reads the (real) module.
it('asks a fresh address after a failed import, on the automatic retry and after a reset', async () => {
  const address = 'data:text/javascript,export%20const%20fr=import.meta.url//'
  const original = vi.fn(async (): Promise<{ fr: string }> => {
    throw new TypeError(`Failed to fetch dynamically imported module: ${address}`)
  })
  let healthy = false

  const store = createLazyLocaleStore<string>({
    english: 'en',
    loaders: {
      fr: async load => {
        const { fr } = await load(original)

        if (!healthy) {
          throw new TypeError(`Failed to fetch dynamically imported module: ${fr}`)
        }

        return fr
      }
    } as LazyLocaleLoaders<string>
  })

  await expect(store.load('fr')).resolves.toBeUndefined()
  expect(store.isFailed('fr')).toBe(true)

  healthy = true
  store.reset()
  await expect(store.load('fr')).resolves.toBe(`${address}?retry=2`)
  expect(original).toHaveBeenCalledTimes(1)
})
