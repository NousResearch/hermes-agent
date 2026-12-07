import { getConfigIssues } from '@/hermes'
import { translateNow } from '@/i18n'
import { dismissNotification, notify, RECOVERY_ACTIONS } from '@/store/notifications'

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

export async function warnIfConfigIssues(): Promise<boolean> {
  const check = ++latestCheck
  let issues

  try {
    issues = (await getConfigIssues()).issues
  } catch {
    return false
  }

  if (check !== latestCheck) {
    return false
  }

  if (!issues?.length) {
    // A healthy agent clears the warning a broken one raised before the switch.
    dismissNotification(TOAST_ID)

    return false
  }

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
