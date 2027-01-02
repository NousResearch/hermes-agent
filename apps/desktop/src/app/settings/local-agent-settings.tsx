import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { startSimplifiedAgentSession } from '@/app/chat/sidebar/simplified-new-session-model'
import { NEW_CHAT_ROUTE } from '@/app/routes'
import { LocalAgentCard } from '@/components/local-agent/local-agent-card'
import { isShown } from '@/components/local-agent/local-agent-view'
import { useLocalAgent } from '@/components/local-agent/use-local-agent'
import type { DesktopConnectionsRegistry } from '@/global'
import { useI18n } from '@/i18n'
import { isLocalGatewayTarget } from '@/lib/gateway-autostart'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $pendingConnectionId, refreshConnectionsRegistry, selectConnection } from '@/store/connections'
import { $localAgentUnopened, localAgentBridge } from '@/store/local-agent'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { currentUserSessionOpen } from '@/store/session-open-intent'
import { usePortalShell } from '@/store/shell-variant'

import { useGatewayAutostartShown } from './gateway-autostart-setting'
import type { GatewayMode } from './gateway-mode-section'
import { SettingsCard } from './settings-card'

const listed = () =>
  Boolean($connectionsRegistry.get()?.connections.some(connection => connection.id === LOCAL_CONNECTION_ID))

// selectConnection ignores a machine this window has not read yet.
const ensureListed = async () => {
  if (!listed()) {
    await refreshConnectionsRegistry()
  }
}

async function openLocalAgent(): Promise<void> {
  const from = window.location.hash
  const userOpenSince = currentUserSessionOpen()
  let superseded = false
  await ensureListed()

  const off = $pendingConnectionId.listen(id => {
    superseded ||= id !== null && id !== LOCAL_CONNECTION_ID
  })

  try {
    await selectConnection(LOCAL_CONNECTION_ID, { preserveRoute: true, profile: 'default', userOpenSince })

    if ($connection.get()?.connectionId === LOCAL_CONNECTION_ID) {
      $localAgentUnopened.set(false)
    }
  } catch (error) {
    $localAgentUnopened.set(true)

    throw error
  } finally {
    off()
  }

  // selectConnection also resolves when a newer pick or chat took over.
  if (
    superseded ||
    $connection.get()?.connectionId !== LOCAL_CONNECTION_ID ||
    $pendingConnectionId.get() !== null ||
    currentUserSessionOpen() !== userOpenSince ||
    window.location.hash !== from
  ) {
    return
  }

  window.location.hash = `#${NEW_CHAT_ROUTE}`
  startSimplifiedAgentSession({ connectionId: LOCAL_CONNECTION_ID, profile: 'default' })
}

function LocalAgentSettingsCard() {
  const { t } = useI18n()
  const state = useLocalAgent()
  const connection = useStore($connection)
  const [opening, setOpening] = useState(false)
  const shownAbove = useGatewayAutostartShown()
  const redesign = usePortalShell()
  const ready = state?.status === 'ready'
  const here = connection?.connectionId === LOCAL_CONNECTION_ID || isLocalGatewayTarget(connection)

  useEffect(() => {
    if (here) {
      $localAgentUnopened.set(false)
    }
  }, [here])

  useEffect(() => {
    if (ready) {
      ensureListed().catch(error => console.warn('[local-agent] Could not read the list of machines', error))
    }
  }, [ready])

  if (!isShown(state)) {
    return null
  }

  const open = async () => {
    setOpening(true)

    try {
      await openLocalAgent()
    } catch (error) {
      notifyError(error, t.settings.gateway.applyFailed)
    } finally {
      setOpening(false)
    }
  }

  return (
    <SettingsCard classicClassName="mt-5">
      <LocalAgentCard
        hideAutostart={shownAbove && !redesign}
        onOpen={here ? undefined : () => void open()}
        opening={opening}
        surface="settings"
      />
    </SettingsCard>
  )
}

export function useGatewayForm<Form extends { mode: GatewayMode }>(
  empty: Form,
  registry: DesktopConnectionsRegistry | null
) {
  const [state, setState] = useState(empty)
  const [savedLocal, setSavedLocal] = useState(false)

  const local =
    savedLocal &&
    Boolean(localAgentBridge()) &&
    registry?.primary === LOCAL_CONNECTION_ID &&
    registry.connections.some(connection => connection.id === LOCAL_CONNECTION_ID)

  const accept = (saved: string, next: Form) => {
    setSavedLocal(saved === 'local')
    setState(next)
  }

  const choose = (mode: GatewayMode) => {
    setSavedLocal(false)
    setState(current => ({ ...current, mode }))
  }

  return { accept, choose, chosen: local ? null : state.mode, setState, state }
}

export function LocalAgentSettings() {
  return localAgentBridge() ? <LocalAgentSettingsCard /> : null
}
