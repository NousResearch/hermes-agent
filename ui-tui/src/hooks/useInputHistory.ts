import * as inputHistory from '@hermes/shared/prompt-history'
import { useCallback, useRef, useState } from 'react'

import type { GatewayClient } from '../gatewayClient.js'

export function useInputHistory(gw: Pick<GatewayClient, 'isCanonical' | 'request'>) {
  const historyRef = useRef<string[]>(inputHistory.load())
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')

  const pushHistory = useCallback(
    (line: string) => {
      // HERMES_TUI_GATEWAY_URL may be another machine: a cleared, unsent draft never goes there.
      const local = gw.isCanonical && !process.env.HERMES_TUI_GATEWAY_URL?.trim()
      inputHistory.append(line, local ? text => gw.request('prompt.history.add', { text }) : undefined)
    },
    [gw]
  )

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, pushHistory }
}
