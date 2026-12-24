import * as inputHistory from '@hermes/shared/prompt-history'
import { useCallback, useRef, useState } from 'react'

import type { GatewayClient } from '../gatewayClient.js'

export function useInputHistory(gw: Pick<GatewayClient, 'request'>) {
  const historyRef = useRef<string[]>(inputHistory.load())
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')

  const pushHistory = useCallback(
    (line: string) =>
      void inputHistory.append(line, async text => {
        const result = await gw.request<{ remembered: boolean }>('prompt.history.add', { text })

        return result.remembered
      }),
    [gw]
  )

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, pushHistory }
}
