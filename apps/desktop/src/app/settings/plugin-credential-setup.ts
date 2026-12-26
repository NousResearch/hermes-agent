import { pluginSettingsRouteHref } from '@/contrib/settings-pages'
import type { AgentPluginRow, GatewayRequest } from '@/store/agent-plugins'

type SettingsRow = Pick<AgentPluginRow, 'key' | 'name' | 'settings_schema'>

interface CredentialSetupDeps {
  navigate: (to: string) => void
  onMachine: () => boolean
  requestGateway: GatewayRequest
}

/** Prefer the installed plugin's own form only if it contains all the missing
 * credential fields. Ambiguous or legacy rows retain the existing key route. */
export function pluginCredentialRoute(
  rows: readonly SettingsRow[],
  pluginName: string | undefined,
  missingEnv: readonly string[],
  profile: string
): string | undefined {
  const first = missingEnv[0]

  if (!first) {
    return undefined
  }

  const matches = pluginName ? rows.filter(row => row.key === pluginName || row.name === pluginName) : []
  const row = matches.length === 1 ? matches[0] : undefined

  if (
    row?.key &&
    missingEnv.every(env => row.settings_schema?.some(field => field.type === 'secret' && field.env === env))
  ) {
    return pluginSettingsRouteHref({ agent: row.key }, profile)
  }

  return `/settings?tab=keys&key=${encodeURIComponent(first)}`
}

/** Resolve at click time: install may have only just completed or been sent to
 * the background. Read the installed inventory for the original profile, never
 * from the ambient cache (which may belong to a different profile/machine). */
export async function openPluginCredentialSettings(
  pluginName: string | undefined,
  missingEnv: readonly string[],
  profile: string,
  deps: CredentialSetupDeps
): Promise<void> {
  if (!missingEnv[0] || !deps.onMachine()) {
    return
  }

  let rows: SettingsRow[] = []

  if (pluginName) {
    try {
      const result = await deps.requestGateway<{ plugins?: SettingsRow[] }>('plugins.manage', {
        action: 'list',
        profile
      })

      rows = result?.plugins ?? []
    } catch {
      // Older or unavailable backends retain the existing credential route.
    }
  }

  if (deps.onMachine()) {
    const route = pluginCredentialRoute(rows, pluginName, missingEnv, profile)

    if (route) {
      deps.navigate(route)
    }
  }
}
