import type { WebContents } from 'electron'
import { expect, it, vi } from 'vitest'

import { readPreviewGuestFrame } from './preview-guest-frames'

const session = {}

vi.mock('./preview-guest-throttle', () => ({ isPreviewGuestSession: (given: unknown) => given === session }))

const owner = {} as WebContents

function guestWith(frames: unknown[], over: object = {}) {
  return {
    getType: () => 'webview',
    hostWebContents: owner,
    isDestroyed: () => false,
    mainFrame: { frames },
    session,
    ...over
  } as unknown as WebContents
}

function frame(origin: string, executeJavaScript = vi.fn(async () => ['words'])) {
  return { executeJavaScript, frames: [], isDestroyed: () => false, origin }
}

it('reads the frame the hops lead to and names its site', async () => {
  const pay = frame('https://pay.example')
  const guest = guestWith([frame('https://ads.example'), pay])

  expect(await readPreviewGuestFrame(owner, guest, [{ at: 1, of: 2 }], 'code')).toEqual({
    parts: ['words'],
    site: 'https://pay.example'
  })
  expect(pay.executeJavaScript).toHaveBeenCalledWith('code')
})

it('refuses a guest of another window and an ordinary window', async () => {
  const pay = frame('https://pay.example')

  for (const over of [{ hostWebContents: {} }, { getType: () => 'window' }, { session: {} }]) {
    await expect(readPreviewGuestFrame(owner, guestWith([pay], over), [{ at: 0, of: 1 }], 'code')).rejects.toThrow(
      'does not belong to this window'
    )
  }

  expect(pay.executeJavaScript).not.toHaveBeenCalled()
})

it('reads nothing when the frames do not line up with what the page counted', async () => {
  const pay = frame('https://pay.example')

  expect(await readPreviewGuestFrame(owner, guestWith([pay]), [{ at: 0, of: 2 }], 'code')).toBeNull()
  expect(pay.executeJavaScript).not.toHaveBeenCalled()
})
