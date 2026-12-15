import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { reachesOtherMachine } from '@/api/client'
import { Button } from '@/components/ui/button'
import { getLocalTopProcesses } from '@/hermes'
import { useI18n } from '@/i18n'
import { isMacPlatform, isWindowsPlatform } from '@/lib/platform'
import { $connection } from '@/store/session'
import type { LocalProcessGroup, LocalProcessMetric, LocalTopProcesses } from '@/types/hermes'

// The processes behind one expanded System Resources meter. Mounted only while
// its meter is open, so the read (a PDH sample, a psutil walk or nvidia-smi on
// the backend) runs only while someone is looking, at the bar's own cadence.
const POLL_MS = 5_000

export function formatProcessValue(value: number, unit: LocalTopProcesses['unit']): string {
  if (unit === 'percent') {
    return `${Math.round(value)}%`
  }

  return value >= 1 << 30 ? `${(value / (1 << 30)).toFixed(1)} GB` : `${Math.round(value / (1 << 20))} MB`
}

type ProcessesState = { error: true } | { error: false; data: LocalTopProcesses | null }

function useTopProcesses(metric: LocalProcessMetric): ProcessesState {
  const [state, setState] = useState<ProcessesState>({ data: null, error: false })

  useEffect(() => {
    let cancelled = false
    let timer: number | null = null

    setState({ data: null, error: false })

    const poll = async () => {
      if (typeof document !== 'undefined' && document.hidden) {
        return
      }

      try {
        const data = await getLocalTopProcesses(metric)

        if (!cancelled) {
          setState({ data, error: false })
        }
      } catch {
        if (!cancelled) {
          setState({ error: true })
        }
      }

      if (!cancelled) {
        timer = window.setTimeout(() => void poll(), POLL_MS)
      }
    }

    const onVisibilityChange = () => {
      if (!document.hidden && !cancelled) {
        if (timer !== null) {
          window.clearTimeout(timer)
          timer = null
        }

        void poll()
      }
    }

    document.addEventListener('visibilitychange', onVisibilityChange)
    void poll()

    return () => {
      cancelled = true
      document.removeEventListener('visibilitychange', onVisibilityChange)

      if (timer !== null) {
        window.clearTimeout(timer)
      }
    }
  }, [metric])

  return state
}

function ProcessRow({ group, unit }: { group: LocalProcessGroup; unit: LocalTopProcesses['unit'] }) {
  return (
    <li className="flex min-w-0 items-baseline justify-between gap-2">
      <span className="flex min-w-0 items-baseline gap-1">
        <span className="truncate text-foreground">{group.name}</span>
        {group.count > 1 && <span className="shrink-0 tabular-nums text-muted-foreground">×{group.count}</span>}
      </span>
      <span className="shrink-0 whitespace-nowrap tabular-nums text-muted-foreground">
        {formatProcessValue(group.value, unit)}
      </span>
    </li>
  )
}

export function SystemResourcesProcessList({ metric }: { metric: LocalProcessMetric }) {
  const { t } = useI18n()
  const copy = t.shell.statusbar.systemResources
  const state = useTopProcesses(metric)

  if (state.error) {
    return <p className="text-[0.6875rem] text-muted-foreground">{copy.processesError}</p>
  }

  if (!state.data) {
    return <p className="text-[0.6875rem] text-muted-foreground">{copy.processesLoading}</p>
  }

  if (!state.data.processes.length) {
    return <p className="text-[0.6875rem] text-muted-foreground">{copy.processesEmpty}</p>
  }

  return (
    <ul className="grid gap-0.5 text-[0.6875rem]" data-slot="system-resources-processes">
      {state.data.processes.map(group => (
        <ProcessRow group={group} key={group.name} unit={state.data!.unit} />
      ))}
    </ul>
  )
}

/** Opens this machine's own process manager, where ending a process belongs.
 *  Hidden against a remote backend (the lists describe another machine) and
 *  in the browser-hosted build (no Electron bridge to spawn anything). */
export function SystemMonitorButton() {
  const { t } = useI18n()
  const copy = t.shell.statusbar.systemResources
  const connection = useStore($connection)
  const open = typeof window !== 'undefined' ? window.hermesDesktop?.openSystemMonitor : undefined

  if (!open || (connection && reachesOtherMachine(connection))) {
    return null
  }

  const label = isWindowsPlatform()
    ? copy.openTaskManager
    : isMacPlatform()
      ? copy.openActivityMonitor
      : copy.openSystemMonitor

  return (
    <Button
      className="w-full"
      data-slot="system-resources-open-monitor"
      onClick={() => void open()}
      size="xs"
      type="button"
      variant="outline"
    >
      {label}
    </Button>
  )
}
