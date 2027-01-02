import path from 'node:path'

import { localAgentSupported } from './install-stamp'
import { resolveSourceInstallationBackend, type SourceBackend } from './source-backend'
import { readPayloadInstallStamp } from './stable-bundle-guard'
import { discoverUserLauncherInstall, type UserLauncherDiscovery } from './updater-process'

export type InstalledRuntimeGate = ReturnType<typeof createInstalledRuntimeGate>

/** Light borrows a bundled payload as one, after checking it. Its CLI link must not bring it back as source. */
function isPayloadLightJudges(root: string): boolean {
  const payload = path.dirname(root)

  return (
    localAgentSupported() &&
    path.basename(payload) === 'agent-payload' &&
    readPayloadInstallStamp(payload)?.payload === 'bundled'
  )
}

interface PublishedLauncherRungOptions {
  activeRoot: string
  hermesHome: string
  isWindows: boolean
  log: (message: string) => void
}

/**
 * A source install outside ACTIVE_HERMES_ROOT (install.sh --dir, a setup-hermes.sh
 * clone), found through the launcher it published at a fixed user-bin location: a
 * Finder/Dock launch inherits a PATH without ~/.local/bin. The reported root is
 * resolved and probed like any installed runtime; a probe that times out anywhere
 * on this rung is refused (Retry), never returned as "no install" (#79087).
 */
export async function resolvePublishedLauncherInstall(
  gate: InstalledRuntimeGate,
  backendArgs: string[],
  { activeRoot, hermesHome, isWindows, log }: PublishedLauncherRungOptions
): Promise<SourceBackend | null> {
  const discovery: UserLauncherDiscovery = discoverUserLauncherInstall(isWindows, hermesHome, isPayloadLightJudges)
  const userInstall: UserLauncherDiscovery['found'] = discovery.found

  if (!userInstall) {
    gate.refuseUnconfirmed(discovery.timedOut)
    log(`[bootstrap] no usable Hermes install at ${activeRoot} and no published user-bin launcher`)

    return null
  }

  const userBackend: SourceBackend | null = await gate.resolve(userInstall.root, () =>
    resolveSourceInstallationBackend(userInstall.root, backendArgs, { hermesHome, onProbeTimeout: 'accept', log })
  )

  log(
    userBackend
      ? `[boot] Using Hermes install at ${userInstall.root} (published launcher ${userInstall.launcher})`
      : `[bootstrap] Hermes install at ${userInstall.root} (from ${userInstall.launcher}) is not usable`
  )

  return userBackend
}

/**
 * HERMES_DESKTOP_IGNORE_EXISTING=1 (`hermes desktop --ignore-existing`) keeps
 * Desktop off installed runtimes (ACTIVE_HERMES_ROOT, or the install a
 * published user-bin launcher reports). Backend resolution
 * then falls through to bootstrap-needed, which shows the first-run choice
 * (connect a remote, or install) instead of starting a local serve.
 *
 * The bundled payload, HERMES_DESKTOP_HERMES_ROOT, an unpackaged checkout and
 * HERMES_DESKTOP_HERMES resolve before this rung and are not affected.
 *
 * A runtime this launch installed is always used. Skipping it would send the
 * post-install re-resolve (and every later resolve) back to the installer.
 */
export function createInstalledRuntimeGate(env: NodeJS.ProcessEnv, log: (message: string) => void) {
  let installedThisLaunch = false
  const skipsInstalled = () => env.HERMES_DESKTOP_IGNORE_EXISTING === '1' && !installedThisLaunch

  return {
    /** The ACTIVE_HERMES_ROOT rung: probe the installed runtime unless the flag skips it. */
    async resolve<T>(root: string, probe: () => Promise<T | null>): Promise<T | null> {
      if (skipsInstalled()) {
        log(`[bootstrap] HERMES_DESKTOP_IGNORE_EXISTING=1; skipping the installed runtime at ${root}`)

        return null
      }

      return probe()
    },

    /**
     * A published launcher that exists but did not report its install in time is
     * unknown, not absent: refuse to fall through to the first-run install card
     * (#79087). The flag still asks for that card on purpose.
     */
    refuseUnconfirmed(launcher: string | null): void {
      if (launcher && !skipsInstalled()) {
        throw new Error(`Hermes at ${launcher} did not answer in time. Retry the gateway connection.`)
      }
    },

    /** Re-resolve after a successful bootstrap; the new runtime is exempt from the flag. */
    afterInstall<T>(resolveBackend: () => Promise<T>): Promise<T> {
      installedThisLaunch = true

      return resolveBackend()
    }
  }
}
