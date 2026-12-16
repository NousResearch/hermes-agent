import { useEffect, useRef, useState } from 'react'

import type { GatewayClient } from '../gatewayClient.js'
import { ownerPromptHistory } from '../lib/ownerPromptHistory.js'

export function useInputHistory(gw: GatewayClient) {
  const history = ownerPromptHistory(gw)
  const historyRef = useRef<string[]>(history.ring)
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')

  // Mounted when the TUI is already attached to its owner: ask now. Otherwise `gateway.ready` asks
  // (`handleReady` in createGatewayEventHandler), through this same per-gateway object.
  useEffect(() => void history.load(), [history])

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, pushHistory: history.push }
}
