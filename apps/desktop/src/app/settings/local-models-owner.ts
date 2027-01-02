import { useStore } from '@nanostores/react'
import { createContext, useContext } from 'react'

import { useI18n } from '@/i18n'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import type { LocalModelsOwner } from '@/store/local-runtime-jobs'

// The pane remounts per owner and every request inside it must stay pinned to
// the owner it mounted with; re-deriving from the live stores in a child
// could retarget an in-flight action at the next connection or profile.
const LocalModelsOwnerContext = createContext<LocalModelsOwner | null>(null)

export const LocalModelsOwnerProvider = LocalModelsOwnerContext.Provider

export function useScopedLocalModelsOwner(): LocalModelsOwner {
  const owner: LocalModelsOwner | null = useContext(LocalModelsOwnerContext)

  if (!owner) {
    throw new Error('useScopedLocalModelsOwner must be used inside LocalModelsOwnerProvider')
  }

  return owner
}

/** The name of the machine these models run on when it is not the computer in front of the user, else null. In the
 *  Webapp every machine is one, the serving host included: the browser may be anywhere. */
export function useOtherMachine(connectionId: null | string): null | string {
  const { t } = useI18n()
  const registry = useStore($connectionsRegistry)
  const row = registry?.connections.find(connection => connection.id === connectionId)

  return connectionId && (isBrowserHostedDesktop() || (row && row.kind !== 'local'))
    ? row?.label.trim() || t.settings.gateway.webappHostTitle
    : null
}

/** What installing the engine does, naming the machine it lands on when that is another one. */
export function useInstallDetail(connectionId: null | string): string {
  const copy = useI18n().t.settings.localModels
  const machine = useOtherMachine(connectionId)

  return machine ? copy.installDetailOn(machine) : copy.installDetail
}
