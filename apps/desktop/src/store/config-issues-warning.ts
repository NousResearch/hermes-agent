import { getConfigIssues } from '@/hermes'
import { translateNow } from '@/i18n'
import { $activeConnectionId } from '@/store/connections'
import { dismissNotification, notify, RECOVERY_ACTIONS } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { warnIfTerminalBackendUnavailable } from '@/store/terminal-backend-warning'

/**
 * Proactive warning when config.yaml has structure problems (a custom provider
 * missing its URL, a bad timezone, a section at the wrong indentation). The
 * gateway prints these to its own stderr at launch, which no Desktop user
 * sees, so the setting is silently ignored. One toast per boot or agent switch,
 * listing every issue with its hint, and silent when the request fails (an
 * older backend without the route).
 */

const TOAST_ID = 'config-issues'

// Each check targets the gateway/profile that is current when it starts. A newer
// check (the user picked another agent) owns the toast, so an older answer that
// lands late is dropped instead of painting the previous agent's problems.
let latestCheck = 0
// The backend + profile whose problems the visible toast lists. Warning toasts
// never expire, so a switch to an agent whose check fails (an older backend
// without the route) must still take the previous agent's warning down.
let toastOwner: null | string = null

const currentOwner = () => `${$activeConnectionId.get() ?? ''}\0${$activeGatewayProfile.get()}`

function dismissWarning() {
  dismissNotification(TOAST_ID)
  toastOwner = null
}

export async function warnIfConfigIssues(): Promise<boolean> {
  const check = ++latestCheck
  const owner = currentOwner()
  let issues

  try {
    issues = (await getConfigIssues()).issues
  } catch {
    // Unknown for this agent: keep its own warning, drop another agent's.
    if (check === latestCheck && toastOwner !== null && toastOwner !== owner) {
      dismissWarning()
    }

    return false
  }

  if (check !== latestCheck) {
    return false
  }

  if (!issues?.length) {
    // A healthy agent clears the warning a broken one raised before the switch.
    dismissWarning()

    return false
  }

  toastOwner = owner

  notify({
    id: TOAST_ID,
    kind: issues.some(issue => issue.severity === 'error') ? 'error' : 'warning',
    title: translateNow('notifications.configIssues.title'),
    message: translateNow('notifications.configIssues.message', issues.length),
    // Every problem first (the detail box shows ~8 lines before it scrolls), then each fix.
    detail: [
      ...issues.map(issue => `• ${issue.message}`),
      ...issues.filter(issue => issue.hint).map((issue, index) => `${index ? '' : '\n'}→ ${issue.hint}`)
    ].join('\n'),
    action: RECOVERY_ACTIONS.openMaintenance()
  })

  return true
}

/** Every proactive backend warning a boot or agent switch raises: a terminal backend that fails
 * its probe, and config.yaml problems the gateway only printed to its own stderr. */
export function warnIfBackendNeedsAttention(): void {
  void warnIfTerminalBackendUnavailable()
  void warnIfConfigIssues()
}
