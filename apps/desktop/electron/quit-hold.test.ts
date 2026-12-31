import type { BrowserWindow } from 'electron'
import { expect, it, vi } from 'vitest'

import { NO_ACTIVE_WORK } from './quit-guard'
import { createQuitHold } from './quit-hold'

vi.mock('electron', () => ({ webContents: { getAllWebContents: () => [] } }))
vi.mock('./preview-guest-throttle', () => ({ isPreviewGuestSession: () => true }))

/** An app whose pages all ask to stay; `quit` is one press of Cmd-Q. */
function app({ insists = false, mustGo = false } = {}) {
  let known: null | string[] = null
  let answer!: (reply: { response: number }) => void
  const asked = vi.fn(() => new Promise<{ response: number }>(resolve => (answer = resolve)))
  let hasQuit = false

  const hold = createQuitHold({
    mustGo: () => mustGo,
    ownsBackend: () => false,
    pages: {
      any: () => true,
      hold: again => {
        if (known) {
          return false
        }

        known = ['Form', 'Report']
        queueMicrotask(again)

        return true
      },
      insists: () => insists,
      take: () => {
        const titles = known ?? []
        known = null

        return titles
      }
    },
    parent: () => ({ isDestroyed: () => false }) as BrowserWindow,
    prompts: { showMessageBox: asked } as never,
    quit: () => quit(),
    work: () => NO_ACTIVE_WORK
  })

  const quit = () => {
    hasQuit = !hold.hold({ preventDefault: () => undefined })
  }

  return { answer: (response: number) => answer({ response }), asked, hasQuit: () => hasQuit, hold, quit }
}

it('asks once for all pages, stays on Stay and quits on Quit', async () => {
  const { answer, asked, hasQuit, quit } = app()

  for (const response of [0, 1]) {
    asked.mockClear()
    quit()
    await vi.waitFor(() => expect(asked).toHaveBeenCalledOnce())
    quit()
    expect(asked).toHaveBeenCalledOnce()
    expect(hasQuit()).toBe(false)
    answer(response)
    await new Promise(resolve => setTimeout(resolve))
    expect(hasQuit()).toBe(response === 1)
  }
})

it('quits on a second press while a page that always asks to stay is still asking', async () => {
  const { asked, hasQuit, quit } = app({ insists: true })

  quit()
  await vi.waitFor(() => expect(asked).toHaveBeenCalledOnce())
  quit()
  expect(hasQuit()).toBe(true)
})

it('does not hold up an update restart or the end of the session', () => {
  const update = app({ mustGo: true })
  update.quit()
  expect(update.hasQuit()).toBe(true)

  const shutdown = app()
  shutdown.hold.confirm()
  shutdown.quit()
  expect(shutdown.hasQuit()).toBe(true)
  expect(shutdown.asked).not.toHaveBeenCalled()
})
