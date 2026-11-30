import { afterEach, describe, expect, it, vi } from 'vitest'

const originalPlatform = process.platform

async function importTextInput(platform: NodeJS.Platform) {
  vi.resetModules()
  Object.defineProperty(process, 'platform', { value: platform })

  return import('../components/textInput.js')
}

afterEach(() => {
  Object.defineProperty(process, 'platform', { value: originalPlatform })
  vi.resetModules()
})

describe('shouldInsertNewlineOnReturn', () => {
  const plainKey = { ctrl: false, meta: false }

  it('inserts a newline for a bare LF (Ctrl+J) on Linux', async () => {
    const { shouldInsertNewlineOnReturn } = await importTextInput('linux')

    expect(shouldInsertNewlineOnReturn(plainKey, '\n')).toBe(true)
  })

  it('submits on plain Enter (CR) on Linux', async () => {
    const { shouldInsertNewlineOnReturn } = await importTextInput('linux')

    expect(shouldInsertNewlineOnReturn(plainKey, '\r')).toBe(false)
  })
})
