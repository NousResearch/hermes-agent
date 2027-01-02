import { expect, it, vi } from 'vitest'

// The Webapp's first request (this machine's preferences) runs before the app: anything its module
// graph drags in is downloaded and parsed ahead of that request, and the catalogs are the largest.
it('loads the preferences reader without evaluating the translations', async () => {
  const evaluated: string[] = []
  vi.resetModules()
  vi.doMock('@/i18n/en', async importOriginal => {
    evaluated.push('en')

    return importOriginal()
  })

  await import('./boot')
  expect(evaluated).toEqual([])

  // The control: the app itself does evaluate them.
  await import('@/i18n/catalog')
  expect(evaluated).toEqual(['en'])
})
