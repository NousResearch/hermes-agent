import { describe, expect, it, vi } from 'vitest'

import { createScreenshotCapture } from './command-screenshot-capture'
import { createQuickEntryWindowPicker, type QuickEntryRegion } from './quick-entry-window-picker'
import type { EnumeratedWindow } from './window-below'

const SELF = 100
const png = new Uint8Array([137, 80, 78, 71])
const bounds = { x: 0, y: 0, width: 800, height: 600 }

const win = (id: number, app: string, title: string, pid: number, size = bounds): EnumeratedWindow => ({
  app,
  bounds: size,
  id,
  pid,
  title
})

const screenWindows = [
  win(1, 'Hermes', 'Quick Entry', SELF),
  win(11, 'Preview', 'Invoice 2041.pdf', 201),
  win(12, 'Mail', 'Invoice 2041.pdf', 202),
  win(13, 'Preview', 'Invoice 2041.pdf', 201),
  win(14, 'Dock', '', 203),
  win(15, 'Ghost', 'Offscreen', 204, { x: 0, y: 0, width: 0, height: 0 })
]

const source = (id: string) => ({ id, thumbnail: { isEmpty: () => false, toPNG: () => png } })

function setup(sources = [source('window:11:0'), source('window:12:0'), source('window:13:0')]) {
  let clock = 1_000
  const windows = screenWindows.map(w => ({ ...w }))
  const getSources = vi.fn(async () => sources)
  const save = vi.fn(async (_png: Uint8Array) => '/composer-images/window.png')
  // A window on a 2x display: 800x600 points captured as 1600x1200 device pixels.
  const cropped = new Uint8Array([1, 2, 3])
  const crop = vi.fn((_png: Uint8Array, _rect: QuickEntryRegion) => cropped)

  const picker = createQuickEntryWindowPicker({
    capture: createScreenshotCapture({ getSources, hasScreenPermission: () => true }),
    crop,
    enumerate: async () => windows.map(w => ({ ...w })),
    now: () => clock,
    preview: () => 'data:image/png;base64,AA==',
    save,
    selfPid: SELF,
    size: data => (data === png ? { height: 1200, width: 1600 } : { height: 300, width: 400 })
  })

  return { advance: (ms: number) => (clock += ms), crop, cropped, getSources, picker, save, windows }
}

describe('Quick Entry window picker', () => {
  it('never offers an unverifiable owner, even if an XID, app and title all match', async () => {
    const { getSources, picker, windows } = setup()
    const invalid = [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 32]
    windows.splice(1, windows.length, ...invalid.map((pid, i) => win(10 + i, 'Xmessage', 'Untitled', pid)))

    expect(await picker.list(7)).toEqual({ ok: false, reason: 'owner-unavailable' })
    windows.push(win(25, 'Mail', 'Inbox', 202))
    const listed = await picker.list(7)
    expect(listed.ok && listed.windows.map(w => w.app)).toEqual(['Mail'])
    expect(getSources).not.toHaveBeenCalled()
  })

  it('withholds unframed X11 windows, including in a mixed list with a framed choice', async () => {
    const { getSources, picker, windows } = setup()
    windows.splice(1, windows.length, { ...win(12, 'Notes', 'Untitled', 201), x11ParentId: null })
    expect(await picker.list(7)).toEqual({ ok: false, reason: 'x11-frame-unavailable' })
    windows.push({ ...win(11, 'Notes', 'Untitled', 201), x11ParentId: 500 })
    const listed = await picker.list(7)
    if (!listed.ok) {
      throw Error('list failed')
    }
    expect(listed.windows).toHaveLength(1)
    windows[2].x11ParentId = null
    expect(await picker.capture(7, listed.windows[0].id)).toEqual({ ok: false, reason: 'unavailable' })
    expect(getSources).not.toHaveBeenCalled()
  })

  it('refuses a recycled XID even within one process when the WM frame changed', async () => {
    const { getSources, picker, windows } = setup()
    Object.assign(windows[2], { x11ParentId: 500 })
    const listed = await picker.list(7)
    if (!listed.ok) {
      throw Error('list failed')
    }
    Object.assign(windows[2], { x11ParentId: 501 })
    expect(await picker.capture(7, listed.windows[1].id)).toMatchObject({ ok: false })
    expect(getSources).not.toHaveBeenCalled()
  })

  it.each(['before', 'during', 'owner lost'])('refuses a window replaced %s capture', async timing => {
    const { getSources, picker, save, windows } = setup()
    const listed = await picker.list(7)
    if (!listed.ok) {
      throw Error('list failed')
    }
    if (timing === 'before') {
      windows[2].pid = 999
    } else {
      getSources.mockImplementationOnce(async () => {
        if (timing === 'owner lost') {
          windows[2].pid = 0
        } else {
          windows[2].title = 'Private Journal'
        }
        return [source('window:12:0')]
      })
    }
    expect(await picker.capture(7, listed.windows[1].id)).toMatchObject({ ok: false })
    expect(getSources).toHaveBeenCalledTimes(timing === 'before' ? 0 : 1)
    expect(save).not.toHaveBeenCalled()
  })

  it('invalidates pending captures when the owner hides, navigates or exits', async () => {
    const { getSources, picker, save } = setup()
    const listed = await picker.list(7)
    if (!listed.ok) {
      throw Error('list failed')
    }
    getSources.mockImplementationOnce(async () => {
      picker.clear(7)
      return [source('window:12:0')]
    })
    expect(await picker.capture(7, listed.windows[1].id)).toMatchObject({ ok: false })
    expect(save).not.toHaveBeenCalled()
  })

  it('never persists a released, dismissed or expired preview', async () => {
    const { advance, picker, save } = setup()
    for (const action of ['release', 'clear', 'expire']) {
      const listed = await picker.list(7)
      if (!listed.ok) {
        throw Error('list failed')
      }
      const shot = await picker.capture(7, listed.windows[1].id)
      if (!shot.ok) {
        throw Error('capture failed')
      }
      if (action === 'release') {
        picker.release(7, shot.attachmentId)
      }
      if (action === 'clear') {
        picker.clear(7)
      }
      if (action === 'expire') {
        advance(600_000)
      }
      expect(await picker.claim(7, shot.attachmentId)).toBeNull()
    }
    expect(save).not.toHaveBeenCalled()
  })

  it('names each window by app, binds a pick to its renderer and window, and hands the image to one submit', async () => {
    const { advance, getSources, picker } = setup()
    const listed = await picker.list(7)

    expect(listed.ok && listed.windows.map(w => w.label)).toEqual([
      'Preview \u2014 Invoice 2041.pdf (1)',
      'Mail \u2014 Invoice 2041.pdf',
      'Preview \u2014 Invoice 2041.pdf (2)'
    ])

    const [, mail, preview2] = listed.ok ? listed.windows : []

    // Another renderer cannot spend this renderer's pick.
    expect(await picker.capture(8, mail.id)).toEqual({ ok: false, reason: 'expired' })
    expect(getSources).not.toHaveBeenCalled()

    const shot = await picker.capture(7, mail.id)
    expect(shot).toMatchObject({ label: 'Mail \u2014 Invoice 2041.pdf', ok: true })
    expect(await picker.capture(7, mail.id)).toEqual({ ok: false, reason: 'expired' })

    const attachmentId = shot.ok ? shot.attachmentId : ''
    expect(await picker.claim(8, attachmentId)).toBeNull()
    expect(await picker.claim(7, attachmentId)).toEqual({
      label: 'Mail \u2014 Invoice 2041.pdf',
      path: '/composer-images/window.png'
    })
    expect(await picker.claim(7, attachmentId)).toBeNull()

    advance(61_000)
    expect(await picker.capture(7, preview2.id)).toEqual({ ok: false, reason: 'expired' })
  })

  it('fails a closed window without falling back to a display or a same-titled window', async () => {
    // Window 12 closed after listing; a display and the other "Invoice" windows remain.
    const { picker, save } = setup([source('screen:0:0'), source('window:11:0'), source('window:13:0')])
    const listed = await picker.list(7)
    const mail = listed.ok ? listed.windows.find(w => w.app === 'Mail')! : null

    expect(await picker.capture(7, mail?.id)).toEqual({ ok: false, reason: 'unavailable' })
    expect(save).not.toHaveBeenCalled()
  })

  it('sends only the selected rectangle, cut in captured pixels, and retires the full window', async () => {
    const { crop, cropped, picker, save } = setup()
    const listed = await picker.list(7)
    const shot = listed.ok ? await picker.capture(7, listed.windows[1].id) : null
    if (!shot?.ok) {
      throw Error('capture failed')
    }

    // Malformed, out-of-bounds or stray-click selections change nothing.
    for (const region of [
      null,
      { x: 0.5, y: 0.5, width: 0.6, height: 0.1 },
      { x: 0, y: 0, width: 0.001, height: 0.5 }
    ]) {
      expect(picker.crop(7, shot.attachmentId, region)).toEqual({ ok: false, reason: 'unavailable' })
    }
    // Another renderer cannot crop this renderer's capture.
    expect(picker.crop(8, shot.attachmentId, { x: 0, y: 0, width: 1, height: 1 })).toEqual({
      ok: false,
      reason: 'expired'
    })
    expect(crop).not.toHaveBeenCalled()

    const region = picker.crop(7, shot.attachmentId, { x: 0.25, y: 0.5, width: 0.5, height: 0.25 })
    expect(region).toMatchObject({
      label: 'Mail \u2014 Invoice 2041.pdf',
      ok: true,
      region: { width: 800, height: 300 }
    })
    expect(crop).toHaveBeenCalledWith(png, { x: 400, y: 600, width: 800, height: 300 })

    // The full-window handle is dead; only the region goes with the submit, once.
    expect(await picker.claim(7, shot.attachmentId)).toBeNull()
    expect(await picker.claim(7, region.ok ? region.attachmentId : '')).toMatchObject({
      path: '/composer-images/window.png'
    })
    expect(save).toHaveBeenCalledTimes(1)
    expect(save).toHaveBeenCalledWith(cropped)
  })
})
