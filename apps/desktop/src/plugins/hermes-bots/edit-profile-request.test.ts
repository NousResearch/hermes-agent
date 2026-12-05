/**
 * The request bus that lets any plugin open Bot Mode's real profile editor.
 *
 * The editor is core: `edit-profile-dialog.tsx` writes the bot's look, description
 * and advanced settings through the same RPCs the roster uses. A second
 * implementation elsewhere drifts from it by construction — same fields, different
 * validation, different advanced panel. So the editor stays put and the REQUEST
 * travels over `window`, the one crossing point every plugin in the renderer shares.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { BOT_PROFILE_EDIT_EVENT, onBotProfileEditRequest, requestBotProfileEditor } from './edit-profile-request'

describe('bot profile editor requests', () => {
  const unsubs: Array<() => void> = []

  afterEach(() => {
    while (unsubs.length) {
      unsubs.pop()?.()
    }

    vi.restoreAllMocks()
  })

  const listen = (handler: (name: string) => void) => {
    const off = onBotProfileEditRequest(handler)

    unsubs.push(off)

    return off
  }

  it('carries the profile name to whoever owns the dialog', () => {
    const seen: string[] = []

    listen(name => seen.push(name))

    expect(requestBotProfileEditor('bill-burr')).toBe(true)
    expect(seen).toEqual(['bill-burr'])
  })

  it('trims the name and refuses an empty one instead of opening nothing', () => {
    const seen: string[] = []

    listen(name => seen.push(name))

    expect(requestBotProfileEditor('  zulu  ')).toBe(true)
    expect(requestBotProfileEditor('   ')).toBe(false)
    expect(seen).toEqual(['zulu'])
  })

  it('stops delivering once the listener is gone — a closed pane opens no dialog', () => {
    const handler = vi.fn()
    const off = listen(handler)

    off()
    off()

    requestBotProfileEditor('zephyr')

    expect(handler).not.toHaveBeenCalled()
  })

  it('ignores a payload that carries no name', () => {
    const handler = vi.fn()

    listen(handler)
    window.dispatchEvent(new CustomEvent(BOT_PROFILE_EDIT_EVENT, { detail: {} }))

    expect(handler).not.toHaveBeenCalled()
  })

  it('reports that it could not dispatch when there is no window (a server render)', () => {
    const original = globalThis.window
    // @ts-expect-error — deliberately removing the window for this case.
    delete globalThis.window

    try {
      expect(requestBotProfileEditor('bill-burr')).toBe(false)
    } finally {
      globalThis.window = original
    }
  })
})
