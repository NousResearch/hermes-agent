import { expect, test } from 'vitest'
import { boundedHeapMb } from '../scripts/build/web.mjs'

test.each([
  ['a cgroup limit still wins over host memory', { cgroupLimitMb: 2048, hostAvailableMb: 64 * 1024 }, 1536],
  ['an uncontained small host gets 60% of its available memory', { cgroupLimitMb: null, hostAvailableMb: 2048 }, 1228],
  ['nothing available gets the floor', { cgroupLimitMb: null, hostAvailableMb: 0 }, 1024],
  ['a large host keeps the ceiling', { cgroupLimitMb: null, hostAvailableMb: 64 * 1024 }, 4096],
  ['no host reading keeps the ceiling', { cgroupLimitMb: null, hostAvailableMb: null }, 4096]
])('%s', (_name, input, expected) => {
  expect(boundedHeapMb(input)).toBe(expected)
})
