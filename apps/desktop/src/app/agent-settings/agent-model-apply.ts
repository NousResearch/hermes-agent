import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { useCallback } from 'react'

import { type Translations, useI18n } from '@/i18n'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { queryClient } from '@/lib/query-client'
import { notify, notifyError } from '@/store/notifications'
import { adoptProfileRoute, refreshProfiles } from '@/store/profile'
import type { ModelAssignmentResponse } from '@/types/hermes'

import type { MainModelApply, MainModelRoute } from '../settings/use-main-model-apply'

import type { AgentRouteOwner } from './data'

const ownerKey = (owner: AgentRouteOwner) => JSON.stringify([owner.connectionId, owner.profile])

/** Agents with an Apply in flight. Module state, not the picker's: the picker closes and remounts,
 *  the write and what follows it do not. */
const $applying = atom<ReadonlySet<string>>(new Set())

function markApplying(key: string, on: boolean) {
  const next = new Set($applying.get())

  if (on) {
    next.add(key)
  } else {
    next.delete(key)
  }

  $applying.set(next)
}

/** The card reads the profile list: the receipt goes into that agent's row (the store then drops
 *  any list read begun before it), and the list is re-read. */
async function adoptReceipt(owner: AgentRouteOwner, route: { model: string; provider: string }) {
  adoptProfileRoute(owner.connectionId, owner.profile, route)
  await refreshProfiles().catch(() => undefined)
}

/** The agent's profile-default catalog (the one a new chat reads), not a live session's key. */
function invalidateOwnerCatalog(owner: AgentRouteOwner) {
  return queryClient.invalidateQueries({
    exact: true,
    queryKey: modelOptionsQueryKey(owner.profile, null, owner.connectionId)
  })
}

async function afterApply(
  owner: AgentRouteOwner,
  { model, provider }: MainModelRoute,
  result: ModelAssignmentResponse,
  t: Translations
) {
  // The agent's default for NEW chats only: the composer and open chats keep their model, even on
  // the active agent (Settings → Model is where the live composer follows a default).
  // The Apply stays pending (the picker locked) until both re-reads have settled.
  await Promise.all([invalidateOwnerCatalog(owner), adoptReceipt(owner, { model, provider })])

  notify({
    kind: 'success',
    title: t.settings.model.mainAppliedTitle,
    message: t.settings.model.mainAppliedMessage(model)
  })

  if (result.stale_aux?.length) {
    notify({ kind: 'warning', title: t.settings.model.mainAppliedTitle, message: t.profiles.agentModel.staleAux })
  }
}

/** Keep one Apply per agent, including its scoped defaults write and the roster refresh. */
export async function applyAgentModel(
  owner: AgentRouteOwner,
  apply: MainModelApply,
  t: Translations
): Promise<MainModelRoute | null> {
  const key = ownerKey(owner)

  if ($applying.get().has(key)) {
    return null
  }

  markApplying(key, true)

  try {
    return await apply((receipt, result) => afterApply(owner, receipt, result, t))
  } catch (err) {
    notifyError(err, t.profiles.agentModel.saveFailed)

    return null
  } finally {
    markApplying(key, false)
  }
}

/** The pill's handle on that Apply: whether one is in flight for this agent, and how to start one. */
export function useAgentModelApply(owner: AgentRouteOwner) {
  const { t } = useI18n()
  const pending = useStore($applying).has(ownerKey(owner))
  const apply = useCallback((draft: MainModelApply) => applyAgentModel(owner, draft, t), [owner, t])

  return { apply, pending }
}
