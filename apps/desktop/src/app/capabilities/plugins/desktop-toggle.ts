import { useCallback } from 'react'

import { getToolsets, setToolsetEnabled } from '@/api/toolsets'
import { type PluginRecord, setPluginEnabled } from '@/contrib/plugins-store'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { DESKTOP_PLUGIN_TOOLSETS } from '@/lib/desktop-toolsets'
import { queryClient } from '@/lib/query-client'
import { notify, notifyError } from '@/store/notifications'

import { TOOLSETS_QUERY_KEY } from '../toolsets/toolsets-data'

/** The one desktop-plugin switch, shared by the Plugins inventory, the agent's
 *  Plugins page and its Add-ons collection. #96969: when the feature's
 *  agent-side tools live in a toolset (the built-in Kanban board has no
 *  agent-plugin half), the switch flips that per-profile opt-in with the panel,
 *  through the same PUT /api/tools/toolsets/{name} the Toolsets tab uses. The
 *  backend write goes first and the panel follows what the backend actually
 *  holds, so a failed write can't leave the two halves disagreeing. A rejected
 *  PUT may still have committed (a timeout leaves it unknown), so re-read
 *  instead of assuming a rollback; if even that fails the panel stays put and
 *  the switch is live again for a retry. Both shells: an agent's own Tools page
 *  still overrides the toolset per agent. */
export function useDesktopPluginToggle() {
  const { t } = useI18n()
  const p = t.skills.plugins

  return useCallback(
    async (record: PluginRecord, on: boolean, profile: ProfileScope, scopeLabel: string) => {
      const toolset = DESKTOP_PLUGIN_TOOLSETS[record.id]

      if (!toolset) {
        await setPluginEnabled(record.id, on)

        return
      }

      let toolsetOn: boolean | undefined

      try {
        await setToolsetEnabled(toolset, on, profile)
        toolsetOn = on
      } catch (err) {
        toolsetOn = await getToolsets(profile).then(
          list => list.find(row => row.name === toolset)?.enabled,
          () => undefined
        )

        if (toolsetOn !== on) {
          notifyError(err, p.toolsetToggleFailed(record.name))
        }
      }

      void queryClient.invalidateQueries({ queryKey: TOOLSETS_QUERY_KEY })

      if (toolsetOn === on) {
        await setPluginEnabled(record.id, on)
        notify({
          kind: 'success',
          message: on ? p.toolsetOn(record.name, scopeLabel) : p.toolsetOff(record.name, scopeLabel)
        })
      }
    },
    [p]
  )
}
