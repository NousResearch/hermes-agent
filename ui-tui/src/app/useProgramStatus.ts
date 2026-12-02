import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'

import {
  $programStatusEnabled,
  $turnOutcome,
  deriveProgramStatus,
  encodeProgramStatus,
  encodeProgramStatusClear,
  helperStatusReports,
  markProgramStatusReported
} from '../lib/programStatus.js'

import { useAgentRoster } from './agentRoster.js'
import { $connectionOperation } from './connectionOperationStore.js'
import { $overlayState } from './overlayStore.js'
import { $uiState } from './uiStore.js'

// Turn bookkeeping drops `busy` for a tick between submit and message.start; a report has to
// outlive that to reach the terminal, or every turn would flash working → idle → working.
const SETTLE_MS = 150

// Derives the OSC 7501 state from the stores every surface already updates (busy flag, prompt
// overlays, turn outcome), so no answer path has to remember to report "working" again.
// Each live helper gets a record of its own, cleared when it leaves the roster.
export function useProgramStatus(stdout: NodeJS.WriteStream | undefined): void {
  const busy = useStore($uiState).busy
  const overlay = useStore($overlayState)
  const outcome = useStore($turnOutcome)
  const enabled = useStore($programStatusEnabled)
  const connectionTargets = useStore($connectionOperation)?.targets
  const helpers = helperStatusReports(useAgentRoster())
  // Progress events re-render the roster many times a second; only a changed report may restart
  // the settle timer, or a busy helper could hold back every report.
  const helperKey = [...helpers.values()].join('')
  const last = useRef('')
  const lastHelpers = useRef(new Map<string, string>())

  useEffect(() => {
    if (enabled !== true || !stdout?.isTTY) {
      return
    }

    const { kind, msg, state } = deriveProgramStatus(busy, overlay, outcome, connectionTargets)
    const seq = encodeProgramStatus(state, kind, msg)

    const timer = setTimeout(() => {
      const writes = seq === last.current ? [] : [seq]

      for (const [id, report] of helpers) {
        if (lastHelpers.current.get(id) !== report) {
          writes.push(report)
        }
      }

      for (const id of lastHelpers.current.keys()) {
        if (!helpers.has(id)) {
          writes.push(encodeProgramStatusClear(id))
        }
      }

      last.current = seq
      lastHelpers.current = helpers

      if (writes.length) {
        stdout.write(writes.join(''))
        markProgramStatusReported()
      }
    }, SETTLE_MS)

    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps -- keyed by helperKey; helpers is rebuilt every render
  }, [busy, connectionTargets, enabled, helperKey, outcome, overlay, stdout])
}
