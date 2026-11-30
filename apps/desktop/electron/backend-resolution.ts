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
