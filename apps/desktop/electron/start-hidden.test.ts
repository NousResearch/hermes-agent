import { expect, test } from 'vitest'

import { createStartHiddenLatch, hasStartHiddenFlag, withoutStartHiddenFlag } from './start-hidden'

test('only an exact --start-hidden argument starts in the tray', () => {
  expect(hasStartHiddenFlag(['Hermes.exe', '--start-hidden'])).toBe(true)
  expect(hasStartHiddenFlag(['Hermes.exe'])).toBe(false)
  expect(hasStartHiddenFlag(['Hermes.exe', 'hermes://open?x=--start-hidden'])).toBe(false)
})

test('only the first window of the launch starts hidden', () => {
  const claim = createStartHiddenLatch(['Hermes.exe', '--start-hidden'])

  expect([claim(), claim()]).toEqual([true, false])
  expect(createStartHiddenLatch(['Hermes.exe'])()).toBe(false)
})

test('a user-requested relaunch drops the flag and keeps the rest', () => {
  expect(withoutStartHiddenFlag(['--start-hidden', '--no-sandbox'])).toEqual(['--no-sandbox'])
})
