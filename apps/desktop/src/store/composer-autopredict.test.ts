// @vitest-environment jsdom
import { beforeEach, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.composerAutopredict.v1'

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
})

it('defaults to on when nothing has been stored', async () => {
  const { $composerAutopredict } = await import('./composer-autopredict')

  expect($composerAutopredict.get()).toBe(true)
  expect(localStorage.getItem(KEY)).toBeNull()
})

it('keeps an explicit off across a reload and turning it back on', async () => {
  const first = await import('./composer-autopredict')

  first.setComposerAutopredict(false)
  expect(first.$composerAutopredict.get()).toBe(false)
  expect(localStorage.getItem(KEY)).toBe('false')

  vi.resetModules()
  const restored = await import('./composer-autopredict')
  expect(restored.$composerAutopredict.get()).toBe(false)

  restored.setComposerAutopredict(true)
  expect(localStorage.getItem(KEY)).toBe('true')

  vi.resetModules()
  const reEnabled = await import('./composer-autopredict')
  expect(reEnabled.$composerAutopredict.get()).toBe(true)
})
