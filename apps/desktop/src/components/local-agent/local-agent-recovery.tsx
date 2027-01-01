import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { $localAgent, isLocalAgentInstalled, isLocalAgentWorking, localAgentBridge } from '@/store/local-agent'

import { LocalAgentCard } from './local-agent-card'
import { useLocalAgent } from './use-local-agent'

export function useLocalAgentHeld(): boolean {
  const state = useStore($localAgent)

  return isLocalAgentInstalled(state) || (state !== null && isLocalAgentWorking(state))
}

function Recovery({ onRecovered }: { onRecovered: () => void }) {
  useLocalAgent()
  const installed = useLocalAgentHeld()
  const [shown, setShown] = useState(installed)

  // Stays through a repair's download and its failure.
  if (installed && !shown) {
    setShown(true)
  }

  // The failure screen unmounts whenever the boot retries by itself.
  return shown ? <LocalAgentCard detached onDone={onRecovered} surface="recovery" /> : null
}

export function LocalAgentRecovery({ onRecovered }: { onRecovered: () => void }) {
  return localAgentBridge() ? <Recovery onRecovered={onRecovered} /> : null
}
