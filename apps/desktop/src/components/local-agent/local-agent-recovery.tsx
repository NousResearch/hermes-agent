import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { $opening, $openingProfile } from '@/app/gateway/hooks/follow-saved-gateways'
import { routeSessionId } from '@/app/routes'
import { isRemoteConfig } from '@/components/boot-failure-reauth'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { profileRunsElsewhere } from '@/lib/profile-override'
import { $localAgent, isLocalAgentInstalled, isLocalAgentWorking, localAgentBridge } from '@/store/local-agent'
import { restartOnConnection, windowProfileOverride } from '@/store/windows'

import { LocalAgentCard } from './local-agent-card'
import { useLocalAgent } from './use-local-agent'

export function useLocalAgentHeld(): boolean {
  const state = useStore($localAgent)

  return isLocalAgentInstalled(state) || (state !== null && isLocalAgentWorking(state))
}

async function dialedRemote(): Promise<boolean> {
  const desktop = window.hermesDesktop
  // Without a profile Electron answers from the route it recorded for this window.
  const target = $opening.get() ?? (await desktop?.getConnectionTarget?.(windowProfileOverride()))

  if (target && target !== LOCAL_CONNECTION_ID) {
    return true
  }

  // A profile's own override outranks This device.
  const named = $openingProfile.get() ?? windowProfileOverride()

  if (await profileRunsElsewhere(named ?? (await desktop?.profile?.get?.())?.profile)) {
    return true
  }

  return !target && isRemoteConfig(await desktop?.getConnectionConfig?.())
}

function useRemoteFailure(): boolean | null {
  const [remote, setRemote] = useState<boolean | null>(null)

  useEffect(() => {
    let current = true
    void dialedRemote()
      .catch(() => false)
      .then(found => current && setRemote(found))

    return () => {
      current = false
    }
  }, [])

  return remote
}

function openInstead(): void {
  if (routeSessionId(window.location.hash.slice(1))) {
    window.history.replaceState(null, '', '#/')
  }

  restartOnConnection(LOCAL_CONNECTION_ID)
}

function Recovery({ onRecovered }: { onRecovered: () => void }) {
  useLocalAgent()
  const installed = useLocalAgentHeld()
  const remote = useRemoteFailure()
  const [shown, setShown] = useState(installed)

  // Stays through a repair's download and its failure.
  if (installed && !shown) {
    setShown(true)
  }

  if (!shown || remote === null) {
    return null
  }

  // The failure screen unmounts whenever the boot retries by itself.
  return (
    <LocalAgentCard
      detached
      onDone={onRecovered}
      onOpen={remote ? openInstead : undefined}
      surface={remote ? 'fallback' : 'recovery'}
    />
  )
}

export function LocalAgentRecovery({ onRecovered }: { onRecovered: () => void }) {
  return localAgentBridge() ? <Recovery onRecovered={onRecovered} /> : null
}

function FallbackButton({ disabled }: { disabled: boolean }) {
  const { t } = useI18n()
  const state = useLocalAgent()

  return state?.status === 'ready' ? (
    <Button disabled={disabled} onClick={openInstead} size="sm" variant="secondary">
      {t.boot.failure.useLocalGateway}
    </Button>
  ) : null
}

export function LocalAgentFallback({ disabled }: { disabled: boolean }) {
  return localAgentBridge() ? <FallbackButton disabled={disabled} /> : null
}
