import * as inputHistory from '@hermes/shared/prompt-history'
import { looksLikeSlashCommand } from '@hermes/shared/slash'
import { useCallback, useRef, useState } from 'react'

import { DASHBOARD_TUI_MODE } from '../config/env.js'
import type { GatewayClient } from '../gatewayClient.js'
import { savePromptsLocally } from '../localGatewayBootstrap.js'

/** Whether Enter runs *line* as a slash or shell command instead of sending it. */
export const runsOnEnter = (line: string) => looksLikeSlashCommand(line) || line.startsWith('!')

/** What Up brings back for a line *typed* and sent as *sent*. A space in front of `/` or `!` made it text;
 *  without that space, Enter would run it. */
export const recallText = (typed: string, sent: string) =>
  /^\s/.test(typed) && runsOnEnter(sent) ? ` ${sent}` : sent

export function useInputHistory(gw: Pick<GatewayClient, 'request'>) {
  const historyRef = useRef<string[]>(inputHistory.load())
  const [historyIdx, setHistoryIdx] = useState<number | null>(null)
  const historyDraftRef = useRef('')
  const historyDraftCursorRef = useRef<number | null>(null)

  const pushHistory = useCallback(
    (line: string) => {
      // The history file drops the space of ` !text`, and `!text` would run: recall that one in this session only.
      if (!runsOnEnter(line) && runsOnEnter(line.trim())) {
        if (historyRef.current.at(-1) !== line) {
          historyRef.current.push(line)
        }

        return
      }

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

  return { historyRef, historyIdx, setHistoryIdx, historyDraftRef, historyDraftCursorRef, pushHistory }
}
