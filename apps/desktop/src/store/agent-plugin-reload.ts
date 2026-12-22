import {
  $agentPluginBusy,
  $agentPlugins,
  agentPluginLoadGeneration,
  type AgentPluginLoadState,
  type AgentPluginRow,
  type GatewayRequest,
  isCurrentAgentPluginRequest,
  loadAgentPlugins,
  mergeRefreshedRow,
  ownsAgentPluginList,
  withProfile
} from '@/store/agent-plugins'
import { notifyError } from '@/store/notifications'

interface ReloadReply {
  ok?: boolean
  plugin?: AgentPluginRow | null
  restart_required?: boolean | null
}

export interface AgentPluginReloadResult {
  ok: boolean
  /** The refreshed row's `load_state`, read by the backend after the load: only `current` is verified. */
  loadState?: AgentPluginLoadState | null
  loadError?: string | null
  /** No running gateway took the reload (none answered, or it cannot import the plugin's dependencies):
   *  this backend runs the files on disk, the gateway's messaging chats keep the old code until it restarts. */
  restartRequired: boolean
}

/** Load a plugin's files as they are on disk now (`plugins.manage reload`): no reinstall, no restart.
 *  Patches the row from the reply, so the badge clears only when the backend reads the new code back. */
export async function reloadAgentPlugin(
  request: GatewayRequest,
  key: string,
  failMessage: string,
  profile?: string | null
): Promise<AgentPluginReloadResult> {
  $agentPluginBusy.set(key)
  const generation = agentPluginLoadGeneration()

  try {
    const result = await request<ReloadReply>('plugins.manage', withProfile({ action: 'reload', key }, profile))

    if (!result?.ok) {
      throw new Error(failMessage)
    }

    const refreshed = result.plugin ?? null

    if (ownsAgentPluginList(request, generation, profile ?? null)) {
      if (refreshed) {
        $agentPlugins.set($agentPlugins.get().map(row => (row.key === key ? mergeRefreshedRow(row, refreshed) : row)))
      } else {
        await loadAgentPlugins(request, profile)
      }
    }

    return {
      ok: true,
      loadState: refreshed?.load_state,
      loadError: refreshed?.load_error,
      restartRequired: Boolean(result.restart_required)
    }
  } catch (e) {
    notifyError(e, failMessage)

    return { ok: false, restartRequired: false }
  } finally {
    if (isCurrentAgentPluginRequest(request) && $agentPluginBusy.get() === key) {
      $agentPluginBusy.set(null)
    }
  }
}
