// @vitest-environment node
import { expect, test } from 'vitest'

import { ATTACH_REQUEST_TIMEOUT_CAP_MS, attachRequestTimeoutMs } from './client'

// The attach verbs stream the whole file as one base64 frame, so a flat 30 s ack deadline loses
// the race with the WAN transfer on a ~5 Mbps uplink: the gateway stages the file, the client
// times out, and the delivered ack dies with the socket (the #55024 class, attach verbs). The
// deadline must scale with the wire payload while keeping fast-fail and a hard cap.
test('keeps the 30 s default for byte-free payloads (path-only / staged upload)', () => {
  expect(attachRequestTimeoutMs(0)).toBe(30_000)
  // ~100 KB on the wire (~75 KB file): the 15 s headroom term still lands under the floor.
  expect(attachRequestTimeoutMs(100_000)).toBe(30_000)
})

test('scales linearly with the base64 frame size', () => {
  // ~1 MB file is ~1.33 M chars on the wire: 45 s of transfer floor + 15 s headroom.
  expect(attachRequestTimeoutMs(1_330_000)).toBe(60_000)
  // ~4 MB file (~5.3 M chars) clears the 30 s wall with room to spare.
  expect(attachRequestTimeoutMs(5_300_000)).toBeGreaterThan(190_000)
})

test('a 12 MB PDF (~16.9 M wire chars) gets the full cap, not the 30 s wall', () => {
  expect(attachRequestTimeoutMs(16_900_000)).toBe(ATTACH_REQUEST_TIMEOUT_CAP_MS)
})

test('never below the default floor, never above the cap, and monotonic', () => {
  let prev = 0

  for (let chars = 0; chars <= 40_000_000; chars += 50_000) {
    const ms = attachRequestTimeoutMs(chars)

    expect(ms).toBeGreaterThanOrEqual(30_000)
    expect(ms).toBeLessThanOrEqual(ATTACH_REQUEST_TIMEOUT_CAP_MS)
    expect(ms).toBeGreaterThanOrEqual(prev)
    prev = ms
  }
})
