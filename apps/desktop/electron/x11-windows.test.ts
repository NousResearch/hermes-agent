/**
 * The X11 provider must report each window's own X id (what desktopCapturer
 * matches), not the app's WM_CLIENT_LEADER, so two windows of one GTK app stay
 * two capturable windows.
 */

import { describe, expect, it } from 'vitest'

import { parseX11Window, readX11Windows } from './x11-windows'

// What xprop/xwininfo print for an Evince and a gedit window, plus a legacy Xt
// window with no _NET_WM_PID. Both GTK windows name their client leader, which
// is the id get-windows would have reported for them.
const XPROP: Record<string, string> = {
  '-root': '_NET_CLIENT_LIST_STACKING(WINDOW): window id # 0x1200008, 0x1400049, 0x1600004\n',
  '0x1200008':
    '_NET_WM_PID(CARDINAL) = 4100\nWM_CLASS(STRING) = "evince", "Evince"\n_NET_WM_NAME(UTF8_STRING) = "Invoice 2041.pdf"\n',
  '0x1400049': '_NET_WM_PID:  not found.\nWM_CLASS(STRING) = "xedit", "Xedit"\nWM_NAME(STRING) = "notes \\"q1\\""\n',
  '0x1600004':
    '_NET_WM_PID(CARDINAL) = 4200\nWM_CLASS(STRING) = "gedit", "Gedit"\n_NET_WM_NAME(UTF8_STRING) = "Caf\\303\\251 r\\303\\251sum\\303\\251"\n'
}

const geometry = (x: number) =>
  `  Root window id: 0x1ff (the root window)\n  Parent window id: 0x8302 (has no name)\n  Absolute upper-left X:  ${x}\n  Absolute upper-left Y:  20\n  Width: 400\n  Height: 300\n`

function fakeExec(closed: Set<string> = new Set()) {
  return async (command: string, args: string[]) => {
    const key = args[0] === '-root' ? '-root' : args[1]

    if (closed.has(key)) {
      return null
    }

    return command === 'xwininfo' ? geometry(Number.parseInt(key, 16) % 1000) : (XPROP[key] ?? null)
  }
}

describe('readX11Windows', () => {
  it('does not treat the shared X11 root or unverifiable metadata as an independent frame', () => {
    const framed = geometry(0)
    for (const info of [
      framed.replace('0x8302', '0x1ff'),
      framed.replace('Root window id', 'Missing'),
      framed.replace('Parent window id', 'Missing'),
      framed.replace('0x8302', '0x8302junk'),
      framed.replace('0x8302', '0x1600004'),
      framed + framed.replace('0x8302', '0x1ff')
    ]) {
      expect(parseX11Window(0x1600004, XPROP['0x1600004'], info).x11ParentId).toBeNull()
    }
  })

  it('does not interpret a malformed PID property as a process identity', () => {
    for (const raw of ['4200, 999', '123abc', '4.2', '-2', '4294967296']) {
      expect(parseX11Window(1, `_NET_WM_PID(CARDINAL) = ${raw}`, geometry(0)).pid).toBe(0)
    }
  })

  it('distinguishes an empty window list from unavailable X11 helpers', async () => {
    const env = { DISPLAY: ':0' }
    const noGeometry = async (command: string, args: string[]) =>
      command === 'xwininfo' ? null : fakeExec()(command, args)

    expect.soft(await readX11Windows(env, 'linux', noGeometry)).toBeNull()
    expect
      .soft(await readX11Windows(env, 'linux', async () => '_NET_CLIENT_LIST_STACKING(WINDOW): window id # '))
      .toEqual([])
    expect(await readX11Windows(env, 'linux', async () => '_NET_CLIENT_LIST_STACKING: not found.')).toBeNull()
  })

  it('lists managed windows front-to-back under their own X ids', async () => {
    const windows = await readX11Windows({ DISPLAY: ':0' }, 'linux', fakeExec())

    expect(windows?.map(w => [w.id, w.app, w.title, w.pid])).toEqual([
      [0x1600004, 'Gedit', 'Café résumé', 4200],
      [0x1400049, 'Xedit', 'notes "q1"', 0],
      [0x1200008, 'Evince', 'Invoice 2041.pdf', 4100]
    ])
    expect(windows?.[0].x11ParentId).toBe(0x8302)
    expect(windows?.[0].bounds).toEqual({ height: 300, width: 400, x: 0x1600004 % 1000, y: 20 })
  })

  it('drops a window closed between the list and its read, and stays out of non-X11 sessions', async () => {
    const windows = await readX11Windows({ DISPLAY: ':0' }, 'linux', fakeExec(new Set(['0x1400049'])))

    expect(windows?.map(w => w.id)).toEqual([0x1600004, 0x1200008])
    expect(await readX11Windows({}, 'linux', fakeExec())).toBeNull()
    expect(await readX11Windows({ DISPLAY: ':0' }, 'darwin', fakeExec())).toBeNull()
    expect(await readX11Windows({ DISPLAY: ':0' }, 'linux', fakeExec(new Set(['-root'])))).toBeNull()
  })
})
