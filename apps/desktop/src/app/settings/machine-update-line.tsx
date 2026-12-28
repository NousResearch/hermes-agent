import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useEffect, useId, useMemo, useState } from 'react'

import { formatElapsed, useElapsedSeconds } from '@/components/chat/activity-timer'
import { PortalStatusGlyph } from '@/components/ui/portal-status-glyph'
import type { DesktopRegistryConnection } from '@/global'
import { isLive, type MachineUpdateRun } from '@/lib/machine-update-rules'
import { $machineUpdateMessages, $machineUpdateRuns, clearSettledMachineUpdates } from '@/store/machine-update-progress'
import { $machineVersions } from '@/store/machine-versions'

import { type MachineUpdateFacts, machineUpdateView, useMachineUpdateCopy } from './machine-update-copy'

/** One machine's run. Another machine's progress does not redraw the row that reads this. */
export function useMachineUpdateRun(connectionId: string): MachineUpdateRun | undefined {
  return useStore(useMemo(() => computed($machineUpdateRuns, runs => runs[connectionId]), [connectionId]))
}

/** Only this ticks: nothing else in the row is drawn again each second. */
function Elapsed({ run }: { run: MachineUpdateRun }) {
  return (
    <span className="tabular-nums">{formatElapsed(useElapsedSeconds(true, `update:${run.runId}`, run.startedAt))}</span>
  )
}

/** A machine's update in its row, in place of the row's description. */
export function MachineUpdateLine({ facts, run }: { facts: MachineUpdateFacts; run: MachineUpdateRun }) {
  const { mark, step, text } = machineUpdateView(run, useMachineUpdateCopy(), facts)

  return (
    <span className="flex min-w-0 items-center gap-2" data-slot="machine-update-line">
      {mark && <PortalStatusGlyph className="shrink-0" state={mark} />}
      <span className="min-w-0 break-words">{step ? `${text} ${step}` : text}</span>
      {isLive(run) && (
        <span className="flex shrink-0 items-center gap-2">
          <span aria-hidden>·</span>
          <Elapsed run={run} />
        </span>
      )}
    </span>
  )
}

/** The line with what the app knows about the machine filled in. */
export function ConnectedMachineUpdateLine({ run }: { run: MachineUpdateRun }) {
  const message = useStore($machineUpdateMessages)[run.runId]
  const version = useStore($machineVersions)[run.connectionId]

  // Right after the update the version on file is still the one from before it.
  return (
    <MachineUpdateLine
      facts={{ message, version: version?.state === 'known' && !version.behind ? version.current : null }}
      run={run}
    />
  )
}

const listsOnScreen = new Set<string>()

/** For the page that lists the machines: tells a screen reader each machine's new step, once, and
 *  forgets the finished updates once the page is left. */
export function MachineUpdateAnnouncer({ connections }: { connections: readonly DesktopRegistryConnection[] }) {
  const copy = useMachineUpdateCopy()
  const [spoken, setSpoken] = useState('')
  const list = useId()

  useEffect(
    () =>
      $machineUpdateRuns.listen((runs, previous) => {
        const news = connections.flatMap(({ id, label }) => {
          const run = runs[id]
          const before = previous[id]

          if (!run || run === before) {
            return []
          }

          const message = $machineUpdateMessages.get()[run.runId]
          const text = machineUpdateView(run, copy, { message }).text

          return !before || text !== machineUpdateView(before, copy).text ? [`${label}: ${text}`] : []
        })

        if (news.length) {
          setSpoken(news.join('. '))
        }
      }),
    [connections, copy]
  )

  useEffect(() => {
    listsOnScreen.add(list)

    return () => {
      listsOnScreen.delete(list)
      // Not when React only remounts it.
      queueMicrotask(() => listsOnScreen.has(list) || clearSettledMachineUpdates())
    }
  }, [list])

  return (
    <span className="sr-only" role="status">
      {spoken}
    </span>
  )
}
