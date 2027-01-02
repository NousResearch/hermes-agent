import { EventEmitter } from 'node:events'

import { expect, it, vi } from 'vitest'

import { installDragAreaMenu } from './window-context-menu'

/** Whether the OS window menu still opens for a right-click on a drag area. */
function osMenuOpens(platform: string, env: NodeJS.ProcessEnv, argv: string[] = []): boolean {
  const win = new EventEmitter()
  const event = { preventDefault: vi.fn() }

  installDragAreaMenu(win, platform, env, argv)
  win.emit('system-context-menu', event)

  return event.preventDefault.mock.calls.length === 0
}

it('keeps the window manager menu away on X11 only (#174168)', () => {
  expect(osMenuOpens('linux', { DISPLAY: ':0', XDG_SESSION_TYPE: 'x11' })).toBe(false)
  // The app can be put on X11 inside a Wayland session.
  expect(osMenuOpens('linux', { XDG_SESSION_TYPE: 'wayland' }, ['--ozone-platform=x11'])).toBe(false)

  expect(osMenuOpens('linux', { XDG_SESSION_TYPE: 'wayland' })).toBe(true)
  expect(osMenuOpens('win32', {})).toBe(true)
  expect(osMenuOpens('darwin', {})).toBe(true)
})
