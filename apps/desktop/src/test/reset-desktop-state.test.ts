import { afterEach, expect, it, vi } from 'vitest'

import { resetDesktopSharedGlobals } from './reset-desktop-state'

const baselineCreateObjectURL = Object.getOwnPropertyDescriptor(URL, 'createObjectURL')

afterEach(() => {
  vi.unstubAllGlobals()
})

it('hands later files the pristine URL statics, not a mock a finished file assigned', () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:leaked') })
  URL.createObjectURL(new Blob(['x']))

  resetDesktopSharedGlobals()

  expect(Object.getOwnPropertyDescriptor(URL, 'createObjectURL')).toEqual(baselineCreateObjectURL)
  expect(vi.isMockFunction(URL.createObjectURL)).toBe(false)
})
