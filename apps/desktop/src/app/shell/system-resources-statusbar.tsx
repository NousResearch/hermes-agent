import { useStore } from '@nanostores/react'
import { type ReactNode, useEffect, useState } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { SystemMonitorButton, SystemResourcesProcessList } from '@/app/shell/system-resources-processes'
import { getLocalHardware } from '@/hermes'
import { useI18n } from '@/i18n'
import { Activity, ChevronRight } from '@/lib/icons'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import type { LocalHardware, LocalProcessMetric } from '@/types/hermes'

// Live host-resource readout for the bottom bar: GPU utilization + VRAM +
// RAM, fed by /api/local-models/hardware. Hidden by default (an item most
// users don't watch); the poll runs ONLY while the item is shown, so the
// hidden default costs nothing. 5s cadence — resource numbers, not a
// heartbeat.
const POLL_MS = 5_000

function gb(bytes: number | null | undefined): string {
  return bytes ? `${(bytes / (1 << 30)).toFixed(0)}G` : '—'
}

function gbLong(bytes: number | null | undefined): string {
  return bytes ? `${(bytes / (1 << 30)).toFixed(1)} GB` : '—'
}

interface MeterRowProps {
  label: string
  percent: number | null
  value: string
  expanded: boolean
  onToggle: () => void
  /** The processes behind this meter; rendered (and fetched) only while expanded. */
  children: ReactNode
}

// Each meter is a disclosure: clicking it lists the processes driving that
// number. One open at a time (the parent owns which), so the panel stays short.
function MeterRow({ children, expanded, label, onToggle, percent, value }: MeterRowProps) {
  return (
    <div className="grid gap-1.5">
      <button
        aria-expanded={expanded}
        className="-mx-1 grid gap-1 rounded-sm px-1 py-0.5 text-left transition-colors hover:bg-(--chrome-action-hover)"
        onClick={onToggle}
        type="button"
      >
        <span className="flex items-baseline justify-between gap-2">
          {/* Label yields, value never does: if anything ever narrows the row
              again, a truncated label beats a clipped number — "15.2 GB" losing
              its tail reads as a wrong number, not a cut one. */}
          <span className="flex min-w-0 items-center gap-1 text-muted-foreground">
            <ChevronRight
              className={`size-3 shrink-0 transition-transform duration-150 ${expanded ? 'rotate-90' : ''}`}
            />
            <span className="truncate">{label}</span>
          </span>

          <span className="shrink-0 whitespace-nowrap tabular-nums text-foreground">{value}</span>
        </span>

        {percent !== null && (
          <span className="block h-1.5 w-full overflow-hidden rounded-full bg-(--ui-bg-tertiary)">
            <span
              className="block h-full rounded-full bg-primary transition-[width] duration-500"
              style={{ width: `${Math.max(1, Math.min(100, percent))}%` }}
            />
          </span>
        )}
      </button>

      {expanded && <div className="pl-4">{children}</div>}
    </div>
  )
}

export function useSystemResourcesStatusbarItem(): StatusbarItem {
  const { t } = useI18n()
  const copy = t.shell.statusbar.systemResources
  const hiddenIds = useStore($statusbarHiddenIds)
  // Behind the --local launch flag: without it the item is absent from the
  // bar AND from the customize menu (no toggleLabel), and never polls.
  const enabled = $localModelsEnabled.get()
  const shown = enabled && !hiddenIds.includes('system-resources')
  const [hardware, setHardware] = useState<LocalHardware | null>(null)
  const [expanded, setExpanded] = useState<LocalProcessMetric | null>(null)
  const meter = (metric: LocalProcessMetric) => ({
    children: <SystemResourcesProcessList metric={metric} />,
    expanded: expanded === metric,
    onToggle: () => setExpanded(current => (current === metric ? null : metric))
  })

  useEffect(() => {
    if (!shown) {
      return
    }

    let cancelled = false
    let timer: number | null = null

    const poll = async () => {
      // Hidden window = nobody watching; resume on visibilitychange instead of
      // burning a backend spawn per 5s tick in the background (#120262).
      if (typeof document !== 'undefined' && document.hidden) {
        return
      }

      try {
        const next = await getLocalHardware()

        if (!cancelled) {
          setHardware(next)
        }
      } catch {
        if (!cancelled) {
          setHardware(null)
        }
      }

      if (!cancelled) {
        timer = window.setTimeout(() => void poll(), POLL_MS)
      }
    }

    const onVisibilityChange = () => {
      if (typeof document !== 'undefined' && !document.hidden && !cancelled) {
        if (timer !== null) {
          window.clearTimeout(timer)
          timer = null
        }

        void poll()
      }
    }

    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', onVisibilityChange)
    }

    void poll()

    return () => {
      cancelled = true

      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', onVisibilityChange)
      }

      if (timer !== null) {
        window.clearTimeout(timer)
      }
    }
  }, [shown])

  const hasGpu = Boolean(hardware?.gpu_name)

  const vramPercent =
    hardware?.vram_used_bytes != null && hardware.vram_total_bytes
      ? Math.round((hardware.vram_used_bytes / hardware.vram_total_bytes) * 100)
      : null

  const ramUsed = hardware ? hardware.ram_total_bytes - hardware.ram_available_bytes : null

  const ramPercent =
    hardware?.ram_total_bytes && ramUsed != null ? Math.round((ramUsed / hardware.ram_total_bytes) * 100) : null

  // Compact bar label: the numbers a local-inference user glances at.
  // "GPU 34% · 18G/32G" with a GPU; "RAM 41G/256G" without.
  const label = hardware
    ? hasGpu
      ? `GPU ${hardware.gpu_util_percent ?? 0}%${
          hardware.vram_used_bytes != null ? ` · ${gb(hardware.vram_used_bytes)}/${gb(hardware.vram_total_bytes)}` : ''
        }`
      : `RAM ${gb(ramUsed)}/${gb(hardware.ram_total_bytes)}`
    : copy.loading

  return {
    detail: undefined,
    hidden: !enabled,
    icon: <Activity className="size-3" />,
    id: 'system-resources',
    label,
    menuAlign: 'end',
    menuClassName: 'w-64 p-0',
    menuContent: (
      <div className="grid grid-cols-[minmax(0,1fr)] gap-3 p-3 text-[0.75rem]" data-slot="system-resources-panel">
        {/* min-w-0 everywhere a flex/grid child must shrink: grid items
            default min-width:auto, so a long GPU name's nowrap min-content
            props the track open past the w-64 box and overflow-x:hidden
            shears off every right-aligned value. With the track clamped,
            `truncate` can finally act. */}
        <div className="flex min-w-0 items-baseline justify-between gap-2">
          <p className="shrink-0 font-medium text-foreground">{copy.title}</p>

          {hardware?.gpu_name && (
            <span className="min-w-0 truncate text-[0.6875rem] text-muted-foreground">{hardware.gpu_name}</span>
          )}
        </div>

        {hasGpu && (
          <MeterRow
            {...meter('gpu_util')}
            label={copy.gpuUtilization}
            percent={hardware?.gpu_util_percent ?? null}
            value={`${hardware?.gpu_util_percent ?? 0}%`}
          />
        )}

        {hasGpu && (
          <MeterRow
            {...meter('vram')}
            label={copy.gpuMemory}
            percent={vramPercent}
            value={`${gbLong(hardware?.vram_used_bytes)} / ${gbLong(hardware?.vram_total_bytes)}`}
          />
        )}

        <MeterRow
          {...meter('ram')}
          label={copy.ram}
          percent={ramPercent}
          value={`${gbLong(ramUsed)} / ${gbLong(hardware?.ram_total_bytes)}`}
        />

        {hardware?.uma && <p className="text-[0.6875rem] text-muted-foreground">{copy.unifiedNote}</p>}

        <SystemMonitorButton />
      </div>
    ),
    toggleLabel: enabled ? copy.toggle : undefined,
    variant: 'menu'
  }
}
