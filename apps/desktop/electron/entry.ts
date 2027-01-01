import { readFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { app } from 'electron'

import { resolveDesktopHermesHome } from './data-paths'
import { desktopLaunchProfile } from './launch-profile'
import { localProfileIsLive } from './local-profile-liveness'
import { releasePackagedWorkingDirectory } from './packaged-working-directory'
import { desktopUserDataPath, PRODUCT_IDENTITY } from './product-identity'
import { readDesktopLaunchConfig } from './renderer-heap-flags'
import { restoreUserProxyEnv } from './updater/system-proxy-env'
import { hasNvidiaProprietaryDriver, ozoneLaunchArgs } from './wslg-launch'
import { dropConfigHint, spawnWslgLaunch, takeWslgLaunched } from './wslg-launch-process'

// Resolve minified dev stack traces back to TypeScript source locations.
// Packaged builds rely on keepNames without shipping 2+ MB of .map files.
if (!app.isPackaged && !process.env.HERMES_DESKTOP_IS_PACKAGED) {
  process.setSourceMapsEnabled?.(true)
}

// A Desktop relaunched by an update (any rung: hand-off script, staged updater,
// Start-Process) must not keep the system proxy the update's children were given.
restoreUserProxyEnv(process.env)

// `hermes desktop` asks this binary whether Chromium's namespace sandbox starts under the host's
// AppArmor policy (#130177). Chromium creates its sandboxed zygote before any JS runs, so reaching
// this line answers yes; exit before any window, single-instance lock, backend or relaunch.
if (process.argv.includes('--hermes-sandbox-probe')) {
  process.exit(0)
}

// Run before main creates windows/IME integrations or spawns resident helpers.
// Closing Hermes cannot release a CWD inherited by an out-of-tree process.
releasePackagedWorkingDirectory(app.isPackaged || Boolean(process.env.HERMES_DESKTOP_IS_PACKAGED))

const readText = (...file: string[]) => {
  try {
    return readFileSync(path.join(...file), 'utf8')
  } catch {
    return ''
  }
}

const readConfig = (dir: string) => readDesktopLaunchConfig(readText(dir, 'config.yaml'))

/** The administrator's hint, else that of the profile Desktop is about to open. */
function configuredOzoneHint(root: string, env: NodeJS.ProcessEnv) {
  const configPath = path.join(desktopUserDataPath(app, PRODUCT_IDENTITY, env), 'active-profile.json')
  const profile = desktopLaunchProfile(process.argv, configPath, root, env)
  // main starts as default when the remembered profile is gone.
  const home = profile !== 'default' && localProfileIsLive(root, profile) ? path.join(root, 'profiles', profile) : root

  // `hermes desktop` read its own profile's setting, which need not be the one Desktop opens.
  if (path.resolve(env.HERMES_HOME || root) !== path.resolve(home)) {
    dropConfigHint(env)
  }

  return (
    readConfig(env.HERMES_MANAGED_DIR?.trim() || '/etc/hermes').ozonePlatformHint ?? readConfig(home).ozonePlatformHint
  )
}

function configuredLaunch(env: NodeJS.ProcessEnv) {
  // Resolve the home exactly like main.ts does, through the shared resolver:
  // HERMES_DATA_DIR_SUFFIX channel installs and profiles/-rooted HERMES_HOME
  // values must pick the same config.yaml before the relaunch and inside the
  // app, or desktop.electron_flags silently never reaches the relaunch.
  const home = resolveDesktopHermesHome({
    home: os.homedir(),
    env,
    // Linux-only pre-launch path; the win32 legacy-migration probe is never
    // consulted on posix, so its directoryExists callback is not needed here.
    directoryExists: () => false,
    readWindowsHome: () => null
  })

  return { electronFlags: readConfig(home).electronFlags, ozonePlatformHint: configuredOzoneHint(home, env) }
}

const launchConfig =
  process.platform === 'linux' && !takeWslgLaunched(process.env) ? configuredLaunch(process.env) : undefined

const args =
  launchConfig &&
  ozoneLaunchArgs(
    process.argv.slice(1),
    process.env,
    process.platform,
    launchConfig.electronFlags,
    hasNvidiaProprietaryDriver(),
    launchConfig.ozonePlatformHint
  )

if (args) {
  // Keep the launcher alive until the child exits: the dev script's concurrently must not
  // tear down Vite during this handoff. No backend, windows or single-instance
  // lock are created in this parent. The child knows it was launched here,
  // so it goes straight into main on its first pass.
  const child = spawnWslgLaunch(args)

  child.once('error', error => {
    console.error('[hermes] Wayland ozone launch failed:', error)
    app.exit(1)
  })
  child.once('exit', code => app.exit(code ?? 1))

  // Only once ready: until then Electron still installs its own handlers, which quit this process and leave the app open.
  void app.whenReady().then(() => {
    for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP'] as const) {
      process.on(signal, () => child.kill(signal))
    }
  })
} else {
  await import('./main')
}
