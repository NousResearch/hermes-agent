import { vi } from 'vitest'

// Run only callbacks queued at the start of a frame, honoring cancellation.
export function installManualFrames() {
  let nextId = 1
  const pending = new Map<number, FrameRequestCallback>()

  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    const id = nextId++
    pending.set(id, callback)

    return id
  })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => {
    pending.delete(id)
  })

  return {
    flush() {
      for (const id of [...pending.keys()]) {
        const callback = pending.get(id)

        if (callback) {
          pending.delete(id)
          callback(0)
        }
      }
    },
    pending: () => pending.size
  }
}
