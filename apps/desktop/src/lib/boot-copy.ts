import { translateNow, type Translations } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'

/**
 * Boot/loading copy for where this renderer runs.
 *
 * The Webapp (a browser tab the gateway serves) runs the same cold-boot flow as native Desktop
 * but is not the Desktop app, so its loading steps and ready message never name one — it takes
 * `boot.webapp`. Native Desktop (Electron) keeps the shipped `boot.steps`/`boot.ready` copy.
 *
 * Read per call (never cached): the browser bridge writes the host marker after some modules
 * evaluate, so `hostHas` must be asked at the moment the step is produced.
 */

/** Main can only send text across invoke(). Translate the cooldown line alone:
 *  the gateway's own reason and recovery instructions follow it verbatim. */
export function sshAttachMessage(message: string): string {
  return message.replace(/^Retry paused for (\d+) s\.(?=\n)/, (_, seconds) =>
    translateNow('settings.gateway.sshRetryPaused', Number(seconds))
  )
}

type BootStepKey = 'startingDesktopConnection' | 'startingHermesDesktop'

/** The Webapp step that replaces each native step (see `boot.webapp.steps`). */
const WEBAPP_STEP: Record<BootStepKey, string> = {
  startingDesktopConnection: 'boot.webapp.steps.startingConnection',
  startingHermesDesktop: 'boot.webapp.steps.startingHermes'
}

export function bootStepCopy(key: BootStepKey): string {
  return hostHas('webappCopy') ? translateNow(WEBAPP_STEP[key]) : translateNow(`boot.steps.${key}`)
}

export function bootReadyCopy(): string {
  return hostHas('webappCopy') ? translateNow('boot.webapp.ready') : translateNow('boot.ready')
}

/**
 * The loading screen's lead line: the Webapp names itself, native Desktop names the Desktop app.
 * A caller that already holds the catalog (a component's `useI18n()`) passes it in; otherwise the
 * current locale answers here. `hostHas` is read per call either way, never cached.
 */
export function bootLoadingHeadline(t?: Translations): string {
  return hostHas('webappCopy')
    ? (t?.boot.webapp.loadingHeadline ?? translateNow('boot.webapp.loadingHeadline'))
    : (t?.boot.loadingDesktopHeadline ?? translateNow('boot.loadingDesktopHeadline'))
}
