// x11-windows.ts — window enumeration on an X11 desktop, with each window's
// REAL X window id.
//
// `get-windows` reads the same EWMH properties through `xprop`, but on Linux it
// reports a window's `WM_CLIENT_LEADER` in place of its own id whenever the
// app sets one, which every GTK and Qt app does. That leader is a hidden
// window: capturing it finds no source, and two windows of one app share it.
// The Quick Entry window picker captures by exact id and must never fall back
// to a similarly titled window, so it needs the managed window's own id.
// This provider reads `_NET_CLIENT_LIST_STACKING` and keeps those ids; the
// picking logic stays in quick-entry-window-picker.ts.

import { execFile } from 'node:child_process'

import type { EnumeratedWindow } from './window-below'

const COMMAND_TIMEOUT_MS = 1500

type Run = (command: string, args: string[]) => Promise<null | string>

const run: Run = (command, args) =>
  new Promise(resolve => {
    execFile(command, args, { encoding: 'utf8', timeout: COMMAND_TIMEOUT_MS }, (error, stdout) =>
      resolve(error ? null : stdout)
    )
  })

/** `xprop -root _NET_CLIENT_LIST_STACKING` → window ids, bottom-to-top as EWMH defines it. */
export function parseClientList(stdout: string): number[] {
  const value = stdout.split('#')[1] ?? ''

  return value
    .split(',')
    .map(part => Number.parseInt(part.trim(), 16))
    .filter(id => Number.isInteger(id) && id > 0)
}

/** xprop escapes a non-ASCII byte as `\ooo` outside a UTF-8 locale: rebuild the bytes, then decode. */
function unescapeXprop(raw: string): string {
  const bytes: number[] = []

  for (const [, octal, escaped, plain] of raw.matchAll(/\\([0-7]{3})|\\(.)|([^\\]+)/gs)) {
    if (octal) {
      bytes.push(Number.parseInt(octal, 8))
    } else {
      bytes.push(...Buffer.from(escaped ?? plain ?? '', 'utf8'))
    }
  }

  return Buffer.from(bytes).toString('utf8')
}

/** Every quoted string in one xprop value. */
function quotedStrings(value: string): string[] {
  return [...value.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map(match => unescapeXprop(match[1]))
}

function properties(stdout: string): Map<string, string> {
  const props = new Map<string, string>()

  for (const line of stdout.split('\n')) {
    const at = line.indexOf(' = ')

    if (at > 0) {
      props.set(line.slice(0, at).replace(/\(.*\)$/, ''), line.slice(at + 3))
    }
  }

  return props
}

// A client can reconnect with the same PID, XID, title and class. On a
// non-reparenting WM (e.g. bspwm) every top-level window has the same root
// parent, so there is no independent frame to bind a choice to. Keep the row
// for the unavailable explanation, but never issue a choice for it.
function frameId(id: number, geometry: string): number | null {
  const roots = [...geometry.matchAll(/^[ \t]*Root window id:[ \t]+(0x[\da-f]{1,8})(?=\s|$)/gim)]
  const parents = [...geometry.matchAll(/^[ \t]*Parent window id:[ \t]+(0x[\da-f]{1,8})(?=\s|$)/gim)]
  if (roots.length !== 1 || parents.length !== 1) {
    return null
  }

  const root = Number(roots[0][1])
  const parent = Number(parents[0][1])
  return root && parent && parent !== root && parent !== id && root !== id ? parent : null
}

/**
 * One window from `xprop -id <id>` and `xwininfo -id <id>`. The app is the
 * WM_CLASS class name (what the X11 path of get-windows reports too); a window
 * without `_NET_WM_PID` keeps pid 0 rather than vanishing.
 */
export function parseX11Window(id: number, propsStdout: string, geometryStdout: string): EnumeratedWindow {
  const props = properties(propsStdout)
  // xprop may report a missing field, a different type, or multiple values.
  // Do not turn a valid-looking prefix into a process identity.
  const pid = Number(/^_NET_WM_PID\(CARDINAL\) = (\d+)$/m.exec(propsStdout)?.[1])
  const geometry = (label: string) =>
    Number.parseInt(geometryStdout.match(new RegExp(`${label}:\\s+(-?\\d+)`))?.[1] ?? '0', 10)
  const title = quotedStrings(props.get('_NET_WM_NAME') ?? props.get('WM_NAME') ?? '')[0] ?? ''

  return {
    app: quotedStrings(props.get('WM_CLASS') ?? '').at(-1) ?? '',
    bounds: {
      x: geometry('Absolute upper-left X'),
      y: geometry('Absolute upper-left Y'),
      width: geometry('Width'),
      height: geometry('Height')
    },
    id,
    pid: pid > 0 && pid <= 0xffffffff ? pid : 0,
    title,
    x11ParentId: frameId(id, geometryStdout)
  }
}

/**
 * Every managed window front-to-back with its own X id, or null when this is
 * not an X11 session or no managed X windows can be enumerated. Never
 * substitute compositor addresses or client leader ids for capture.
 */
export async function readX11Windows(
  env: NodeJS.ProcessEnv = process.env,
  platform: NodeJS.Platform = process.platform,
  exec: Run = run
): Promise<EnumeratedWindow[] | null> {
  if (platform !== 'linux' || !env.DISPLAY) {
    return null
  }

  const list = await exec('xprop', ['-root', '_NET_CLIENT_LIST_STACKING'])
  if (!list?.includes('#')) {
    return null
  }

  const ids = parseClientList(list)

  if (ids.length === 0) {
    return []
  }

  const windows = await Promise.all(
    ids.map(async id => {
      const hex = `0x${id.toString(16)}`
      const [props, geometry] = await Promise.all([
        exec('xprop', ['-id', hex, '_NET_WM_PID', 'WM_CLASS', '_NET_WM_NAME', 'WM_NAME']),
        exec('xwininfo', ['-id', hex, '-stats', '-children'])
      ])

      // A window that closed between the list and this read is simply gone.
      return props && geometry ? parseX11Window(id, props, geometry) : null
    })
  )

  const readable = windows.filter((w): w is EnumeratedWindow => w !== null)

  // A single window may have closed. No readable rows at all can indicate
  // missing X11 utilities; don't turn that failure into a successful search.
  return readable.length ? readable.reverse() : null
}
