import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import type { WebContents } from 'electron'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { uploadIntoPreviewGuest } from './preview-guest-upload'

const session = {}

vi.mock('./preview-guest-throttle', () => ({ isPreviewGuestSession: (given: unknown) => given === session }))

// What a real page does with this is in preview-upload-native.test.mjs.
const owner = {} as WebContents
const origin = 'https://play.example'
let dir: string
let approved: { path: string; sha256: string }

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'preview-upload-'))
  approved = { path: join(dir, 'icon.png'), sha256: createHash('sha256').update('icon').digest('hex') }
  writeFileSync(approved.path, 'icon')
})

afterEach(() => rmSync(dir, { force: true, recursive: true }))

/** A guest whose page holds `node`. `onCommand` sees each command first and may answer it. */
function guestWith(node: object, onCommand: (method: string, guest: any) => unknown = () => undefined) {
  let attached = false

  const answers: Record<string, unknown> = {
    'DOM.describeNode': { node },
    'Page.getFrameTree': {
      frameTree: {
        childFrames: [{ frame: { id: 'ad', securityOrigin: 'https://ads.example' } }],
        frame: { id: 'top', securityOrigin: origin }
      }
    },
    'Runtime.evaluate': { result: { objectId: 'aimed', subtype: 'node' } }
  }

  const guest: any = {
    debugger: Object.assign(new EventEmitter(), {
      attach: () => void (attached = true),
      detach: () => void (attached = false),
      isAttached: () => attached,
      sendCommand: vi.fn(async (method: string) => (await onCommand(method, guest)) ?? answers[method] ?? {})
    }),
    getType: () => 'webview',
    hostWebContents: owner,
    isDestroyed: () => false,
    mainFrame: { origin },
    session
  }

  return guest
}

const FIELD = { attributes: ['type', 'file'], backendNodeId: 7, localName: 'input' }
const BUTTON = { attributes: [], backendNodeId: 8, localName: 'button' }

const given = (guest: any) =>
  guest.debugger.sendCommand.mock.calls.filter(([method]: [string]) => method === 'DOM.setFileInputFiles')

const opens = (frameId: string) => (method: string, guest: any) => {
  if (method === 'Runtime.callFunctionOn') {
    guest.debugger.emit('message', {}, 'Page.fileChooserOpened', { backendNodeId: 9, frameId, mode: 'selectSingle' })
  }
}

it('gives the approved file to the field and lets go of the page', async () => {
  const guest = guestWith(FIELD)

  expect(await uploadIntoPreviewGuest(owner, guest, { files: [approved], origin })).toEqual({})
  expect(given(guest)).toEqual([['DOM.setFileInputFiles', { backendNodeId: 7, files: [approved.path] }]])
  expect(guest.debugger.isAttached()).toBe(false)
})

it('answers the chooser a button opens, but not one of another site in the page', async () => {
  const own = guestWith(BUTTON, opens('top'))
  const ad = guestWith(BUTTON, opens('ad'))

  expect(await uploadIntoPreviewGuest(owner, own, { files: [approved], origin })).toEqual({})
  expect(given(own)[0][1].backendNodeId).toBe(9)
  expect((await uploadIntoPreviewGuest(owner, ad, { files: [approved], origin })).error).toContain('another site')
  expect(given(ad)).toEqual([])
})

it('gives nothing when the page or the file changes while the field is being found', async () => {
  const left = guestWith(FIELD, (method, guest) => {
    if (method === 'DOM.describeNode') {
      guest.mainFrame.origin = 'https://elsewhere.example'
    }
  })

  const swapped = guestWith(FIELD, method => {
    if (method === 'DOM.describeNode') {
      writeFileSync(approved.path, 'something else')
    }
  })

  expect((await uploadIntoPreviewGuest(owner, left, { files: [approved], origin })).error).toContain('no longer on')
  expect((await uploadIntoPreviewGuest(owner, swapped, { files: [approved], origin })).error).toContain('changed')
  expect([...given(left), ...given(swapped)]).toEqual([])
})

it('refuses a guest of another window', async () => {
  const guest = guestWith(FIELD)

  await expect(uploadIntoPreviewGuest({} as WebContents, guest, { files: [approved], origin })).rejects.toThrow(
    'does not belong to this window'
  )
  expect(guest.debugger.sendCommand).not.toHaveBeenCalled()
})
