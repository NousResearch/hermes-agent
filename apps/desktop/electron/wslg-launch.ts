import { readFileSync } from 'node:fs'

import { detectRemoteDisplay } from './bootstrap-platform.ts'

// Ozone is selected before application JavaScript. Never appendSwitch here:
// that leaves the browser on X11 while GPU children receive Wayland.
export function wslgLaunchArgs(
  argv: readonly string[],
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
  electronFlags: readonly string[] = [],
  nvidiaProprietaryDriver = false,
  configuredHint?: string
): string[] | null {
  const displayEnv = { ...env, HERMES_DESKTOP_DISABLE_GPU: undefined }

  // Remote/forwarded displays stay on the software-rendering path. A local
  // Wayland session — native Linux or WSLg — otherwise defaults to XWayland
  // unless the platform is on argv before application JavaScript.
  if (platform !== 'linux' || detectRemoteDisplay({ env: displayEnv, platform })) {
    return null
  }

  // WSLg always exports WAYLAND_DISPLAY, so it is covered by the same check.
  const wayland = env.XDG_SESSION_TYPE === 'wayland' || Boolean(env.WAYLAND_DISPLAY)

  if (!wayland || hasOzonePlatform(argv)) {
    return null
  }

  // desktop.electron_flags are not always on argv yet (.desktop entry, source
  // launches). An explicit platform there wins over the automatic default, and
  // must be on the relaunch command line or appendSwitch applies it too late.
  const flagged = explicitOzonePlatform(electronFlags)

  if (flagged !== null) {
    return flagged ? [...argv, `--ozone-platform=${flagged}`] : null
  }

  const hintArg = findOzoneHint(argv) ?? findOzoneHint(electronFlags)
  const hint = hintArg ?? env.ELECTRON_OZONE_PLATFORM_HINT ?? configuredHint
  // Without an X server X11 cannot open a window. Only an explicit --ozone-platform may still ask for it.
  const backend = env.DISPLAY ? defaultBackend(hint, nvidiaProprietaryDriver) : 'wayland'

  return [...argv, `--ozone-platform=${backend}`]
}

const SELECTED_OZONE = '--hermes-selected-ozone='

/**
 * `wslgLaunchArgs` for every way the app starts. In-app restarts and updates replay argv, so a platform picked
 * here travels with a marker: the next start drops the pair and picks again from the current settings. A platform
 * without the marker is the user's and stays.
 */
export function ozoneLaunchArgs(
  argv: readonly string[],
  env: NodeJS.ProcessEnv,
  platform: NodeJS.Platform,
  electronFlags: readonly string[] | undefined,
  nvidiaProprietaryDriver: boolean,
  configuredHint: string | undefined
): string[] | null {
  const marker = argv.find(arg => arg.startsWith(SELECTED_OZONE))
  const previous = marker && `--ozone-platform=${marker.slice(SELECTED_OZONE.length)}`
  const replayed = previous && argv.includes(previous)
  const own = replayed ? argv.filter(arg => arg !== marker && arg !== previous) : argv
  const args = wslgLaunchArgs(own, env, platform, electronFlags, nvidiaProprietaryDriver, configuredHint)
  const selected = args?.at(-1)

  return args && selected && !(replayed && selected === previous)
    ? [...args, SELECTED_OZONE + selected.slice('--ozone-platform='.length)]
    : null
}

// An explicit x11/wayland hint always wins. Without one, the NVIDIA proprietary
// driver stays on XWayland: its GPU process dies on Wayland ozone under the
// bundled Chromium (615.x, #126013) while x11 launches. Everyone else gets
// native Wayland (#83578).
function defaultBackend(hint: string | undefined, nvidiaProprietaryDriver: boolean): 'wayland' | 'x11' {
  if (hint === 'x11' || hint === 'wayland') {
    return hint
  }

  return nvidiaProprietaryDriver ? 'x11' : 'wayland'
}

function hasOzonePlatform(args: readonly string[]): boolean {
  return args.some(arg => arg === '--ozone-platform' || arg.startsWith('--ozone-platform='))
}

function explicitOzonePlatform(args: readonly string[]): string | null {
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] ?? ''

    if (arg === '--ozone-platform') {
      const next = args[i + 1]

      return next && !next.startsWith('-') ? next : ''
    }

    if (arg.startsWith('--ozone-platform=')) {
      return arg.slice('--ozone-platform='.length)
    }
  }

  return null
}

function findOzoneHint(args: readonly string[]): string | undefined {
  const hintArg = args.findLast(arg => arg.startsWith('--ozone-platform-hint='))

  return hintArg?.slice('--ozone-platform-hint='.length)
}

// True only when the NVIDIA proprietary kernel module is loaded
// (not nouveau, not the open kernel module, not WSL's dxg passthrough).
export function hasNvidiaProprietaryDriver() {
  if (process.platform !== 'linux') {
    return false
  }

  try {
    const version = readFileSync('/proc/driver/nvidia/version', 'utf8') || ''

    return !/Open Kernel Module/.test(version)
  } catch {
    return false // no nvidia driver on this box
  }
}
