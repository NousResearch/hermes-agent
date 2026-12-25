import { useEffect, useEffectEvent } from 'react'

import { recordGrant } from '@/store/desktop-metrics'

import {
  accessLevel,
  type Account,
  type Agent,
  type Edit,
  effectiveProfile,
  none,
  type Overview,
  type Permissions,
  sameAccess
} from './model'

type Surface = Parameters<typeof recordGrant>[1]
function level(permissions: Permissions) {
  const value = accessLevel(permissions)
  return value === 'readWrite' ? 'read_write' : value
}

function summary(values: Permissions[]) {
  const levels = new Set(values.map(level))
  levels.delete('none')
  return levels.size > 1 ? 'mixed' : (levels.values().next().value ?? 'none')
}
export function useAccessOpened(surface: Surface, agents: Agent[], accounts: Account[], ready: boolean) {
  const opened = useEffectEvent(() =>
    recordGrant(
      'opened',
      surface,
      summary(agents.flatMap(agent => accounts.map(account => agent.accounts[account.id] ?? none)))
    )
  )
  useEffect(() => {
    if (ready) {
      opened()
    }
  }, [ready])
}

export function recordSaved(surface: Surface, data: Overview, edit: Edit) {
  const agent = data.agents.find(row => row.id === edit.agentId)
  if (!agent) {
    return
  }
  if (!('permissions' in edit)) {
    const { accounts } = effectiveProfile(data, agent, 'default')
    recordGrant('followed', surface, summary(Object.values(accounts)))
    return
  }
  const before = effectiveProfile(data, agent, edit.profile).accounts[edit.accountId] ?? none
  if (sameAccess(before, edit.permissions)) {
    return // Try again sends what is already saved.
  }
  const next = level(edit.permissions)
  if (next === 'none') {
    recordGrant('taken_away', surface, level(before))
  } else {
    recordGrant(level(before) === 'none' ? 'given' : 'changed', surface, next)
  }
}
