import * as inputHistory from '@hermes/shared/prompt-history'
import { useCallback, useRef, useState } from 'react'

import { DASHBOARD_TUI_MODE } from '../config/env.js'
import type { GatewayClient } from '../gatewayClient.js'
import { savePromptsLocally } from '../localGatewayBootstrap.js'

export function useInputHistory(gw: Pick<GatewayClient, 'request'>) {
  const historyRef = useRef<string[]>(inputHistory.load())
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')

  const pushHistory = useCallback(
    (line: string) => {
      // HERMES_TUI_GATEWAY_URL may be another machine: a cleared, unsent draft never goes there. The
      // dashboard sets it for its own chat, whose gateway is the dashboard on this machine.
      const local = DASHBOARD_TUI_MODE || !process.env.HERMES_TUI_GATEWAY_URL?.trim()

      inputHistory.append(
        line,
        local ? { gateway: text => gw.request('prompt.history.add', { text }), local: savePromptsLocally } : undefined
      )
    },
    [gw]
  )

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, pushHistory }
}
