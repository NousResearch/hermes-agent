import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { $apiRequestScope, freezeCapabilityScope, profileScopeKey, type ProfileScope } from '@/api/client'
import { getToolsets, setToolsetEnabled } from '@/api/toolsets'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import { notify, notifyError } from '@/store/notifications'

import { toolsetsQueryKey } from '../toolsets/toolsets-data'

/** App panel visibility and a profile's explicit agent toolset opt-in are independent.
 * Use the ordinary Tools API and its owner scope; never infer opt-in from UI state. */
export function KanbanToolsetControl({ profile, scopeLabel }: { profile: ProfileScope; scopeLabel: string }) {
  // Re-render when the ambient request scope changes; explicit owner pins stay literal.
  useStore($apiRequestScope)
  const scope = freezeCapabilityScope(profile)
  const key = toolsetsQueryKey(scope)
  const scopeKey = profileScopeKey(scope)
  const { t } = useI18n()
  const p = t.skills.plugins
  const [pending, setPending] = useState(false)
  const query = useQuery({ queryKey: key, queryFn: () => getToolsets(scope), retry: false, staleTime: 0 }, queryClient)
  const row = query.data?.find(toolset => toolset.name === 'kanban')

  async function toggle(enabled: boolean) {
    // Don't apply a stale control from a prior profile. The synchronous API invocation
    // is pinned before any await. The captured key settles only that profile's cache.
    if (
      pending ||
      !row ||
      query.isFetching ||
      query.isError ||
      profileScopeKey(freezeCapabilityScope(profile)) !== scopeKey
    ) {
      return
    }
    setPending(true)
    try {
      const result = await setToolsetEnabled('kanban', enabled, scope)
      if (!result.ok || result.name !== 'kanban' || result.enabled !== enabled) {
        throw new Error(t.skills.failedToUpdate('Kanban'))
      }
      notify({
        kind: 'success',
        message: enabled ? p.toolsetOn('Kanban', scopeLabel) : p.toolsetOff('Kanban', scopeLabel)
      })
    } catch (error) {
      notifyError(error, t.skills.failedToUpdate('Kanban'))
    } finally {
      // A rejected write may already have committed; read backend truth rather than guessing.
      await queryClient.invalidateQueries({ queryKey: key, exact: true })
      invalidateSlashCompletions()
      setPending(false)
    }
  }

  return (
    <>
      <Switch
        aria-label={`${p.halfAgentIn(scopeLabel)}: Kanban`}
        checked={row?.enabled ?? false}
        disabled={!row || pending || query.isFetching || query.isError}
        onCheckedChange={enabled => void toggle(enabled)}
      />
      {query.isError && (
        <Button onClick={() => void query.refetch()} size="xs" variant="ghost">
          {t.common.retry}
        </Button>
      )}
    </>
  )
}
