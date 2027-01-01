import { describe, expect, it } from 'vitest'

import { linuxOzoneBackend } from './hud-windowing'
import { readDesktopLaunchConfig } from './renderer-heap-flags'
import { wslgLaunchArgs } from './wslg-launch'

const env = { WSL_DISTRO_NAME: 'Ubuntu', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }

describe('WSLg launch arguments', () => {
  it('honors a packaged desktop hint after explicit flags and the environment', () => {
    const config = readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: "x11" # prefer XWayland')
    const hint = config.ozonePlatformHint

    expect(wslgLaunchArgs([], env, 'linux', [], false, hint)).toEqual(['--ozone-platform=x11'])
    expect(wslgLaunchArgs([], { ...env, ELECTRON_OZONE_PLATFORM_HINT: 'wayland' }, 'linux', [], false, hint)).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs([], env, 'linux', ['--ozone-platform=wayland'], false, hint)).toEqual([
      '--ozone-platform=wayland'
    ])
  })

  it('never forces X11 on a session without an X server unless the platform flag says so', () => {
    const noX = { XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0' }
    const wayland = ['--ozone-platform=wayland']

    expect(wslgLaunchArgs([], noX, 'linux', [], false, 'x11')).toEqual(wayland)
    expect(wslgLaunchArgs([], { ...noX, ELECTRON_OZONE_PLATFORM_HINT: 'x11' }, 'linux')).toEqual(wayland)
    expect(wslgLaunchArgs([], noX, 'linux', [], true)).toEqual(wayland)
    expect(wslgLaunchArgs([], noX, 'linux', ['--ozone-platform=x11'])).toEqual(['--ozone-platform=x11'])
    expect(wslgLaunchArgs(['--ozone-platform=x11'], noX, 'linux')).toBeNull()
  })

  it('keeps the driver default for auto or invalid hints and accepts a Wayland override', () => {
    for (const value of ['auto', 'invalid', 'wayland']) {
      const config = readDesktopLaunchConfig(`desktop:\n  ozone_platform_hint: ${value}`)
      const args = wslgLaunchArgs([], env, 'linux', [], true, config.ozonePlatformHint)

      expect(args).toEqual([value === 'wayland' ? '--ozone-platform=wayland' : '--ozone-platform=x11'])
    }
  })

  it('preserves the invocation and restarts only once with native Wayland', () => {
    const args = ['.', '--inspect=9229', 'hermes://session/example']
    const next = wslgLaunchArgs(args, env, 'linux')!

    expect(next).toEqual([...args, '--ozone-platform=wayland'])
    expect(wslgLaunchArgs(next, env, 'linux')).toBeNull()
    expect(args).toEqual(['.', '--inspect=9229', 'hermes://session/example'])
  })

  it('respects explicit backends and the existing config-bridged X11 hint', () => {
    for (const args of [['--ozone-platform=x11'], ['--ozone-platform', 'x11']]) {
      expect(wslgLaunchArgs(args, env, 'linux')).toBeNull()
    }

    expect(wslgLaunchArgs(['--ozone-platform-hint=x11'], env, 'linux')).toEqual([
      '--ozone-platform-hint=x11',
      '--ozone-platform=x11'
    ])
    expect(wslgLaunchArgs([], { ...env, HERMES_DESKTOP_DISABLE_GPU: 'true' }, 'linux')).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs([], { ...env, ELECTRON_OZONE_PLATFORM_HINT: 'x11' }, 'linux')).toEqual([
      '--ozone-platform=x11'
    ])
  })

  it('leaves other platforms, missing Wayland displays and forwarded sessions alone', () => {
    expect(wslgLaunchArgs([], env, 'win32')).toBeNull()
    expect(wslgLaunchArgs([], env, 'darwin')).toBeNull()
    expect(wslgLaunchArgs([], { DISPLAY: ':0' }, 'linux')).toBeNull()
    expect(wslgLaunchArgs([], { WSL_DISTRO_NAME: 'Ubuntu' }, 'linux')).toBeNull()
    expect(wslgLaunchArgs([], { ...env, SSH_CONNECTION: 'remote' }, 'linux')).toBeNull()
    expect(wslgLaunchArgs([], { ...env, DISPLAY: 'localhost:10.0' }, 'linux')).toBeNull()
  })

  // main.ts keys the WSL GPU-blocklist override off linuxOzoneBackend: forcing GPU
  // compositing on WSLg's Wayland ozone segfaults the GPU process (no DRM render node).
  it('is the backend main.ts sees after the relaunch', () => {
    expect(linuxOzoneBackend(env, wslgLaunchArgs([], env, 'linux')!)).toBe('wayland')

    const x11 = { ...env, ELECTRON_OZONE_PLATFORM_HINT: 'x11' }
    expect(linuxOzoneBackend(x11, wslgLaunchArgs([], x11, 'linux')!)).toBe('x11')
  })
})

const nativeWayland = { XDG_SESSION_TYPE: 'wayland', WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }

describe('native Wayland launch arguments', () => {
  it('appends wayland on a native Linux Wayland session when the user did not choose a platform', () => {
    expect(wslgLaunchArgs(['.'], nativeWayland, 'linux')).toEqual(['.', '--ozone-platform=wayland'])
    expect(wslgLaunchArgs([], { WAYLAND_DISPLAY: 'wayland-0', DISPLAY: ':0' }, 'linux')).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs([], { XDG_SESSION_TYPE: 'wayland', DISPLAY: ':0' }, 'linux')).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs(['--ozone-platform=wayland'], nativeWayland, 'linux')).toBeNull()
  })

  it('lets desktop.electron_flags choose the ozone platform instead of forcing wayland', () => {
    expect(wslgLaunchArgs([], nativeWayland, 'linux', ['--ozone-platform=x11'])).toEqual(['--ozone-platform=x11'])
    expect(wslgLaunchArgs(['.'], nativeWayland, 'linux', ['--disable-gpu'])).toEqual(['.', '--ozone-platform=wayland'])
    expect(wslgLaunchArgs([], { XDG_SESSION_TYPE: 'x11', DISPLAY: ':0' }, 'linux')).toBeNull()
    expect(wslgLaunchArgs([], { ...nativeWayland, SSH_CONNECTION: 'remote' }, 'linux')).toBeNull()
  })

  // #126013: the NVIDIA proprietary driver's GPU process dies on Wayland ozone.
  it('defaults the NVIDIA proprietary driver to x11 unless the user chose wayland', () => {
    expect(wslgLaunchArgs(['.'], nativeWayland, 'linux', [], true)).toEqual(['.', '--ozone-platform=x11'])
    expect(wslgLaunchArgs([], { ...nativeWayland, ELECTRON_OZONE_PLATFORM_HINT: 'auto' }, 'linux', [], true)).toEqual([
      '--ozone-platform=x11'
    ])

    expect(
      wslgLaunchArgs([], { ...nativeWayland, ELECTRON_OZONE_PLATFORM_HINT: 'wayland' }, 'linux', [], true)
    ).toEqual(['--ozone-platform=wayland'])
    expect(wslgLaunchArgs([], nativeWayland, 'linux', ['--ozone-platform-hint=wayland'], true)).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs([], nativeWayland, 'linux', ['--ozone-platform=wayland'], true)).toEqual([
      '--ozone-platform=wayland'
    ])
    expect(wslgLaunchArgs(['--ozone-platform=wayland'], nativeWayland, 'linux', [], true)).toBeNull()
    expect(wslgLaunchArgs([], { XDG_SESSION_TYPE: 'x11', DISPLAY: ':0' }, 'linux', [], true)).toBeNull()
  })
})
