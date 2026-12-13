import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { getLocalHardware } from '@/hermes'
import { useI18n } from '@/i18n'
import { Activity } from '@/lib/icons'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import type { LocalHardware, LocalHardwareGpu } from '@/types/hermes'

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

function MeterRow({ label, percent, value }: { label: string; percent: number | null; value: string }) {
  return (
    <div className="grid gap-1">
      <div className="flex items-baseline justify-between gap-2">
        {/* Label yields, value never does: if anything ever narrows the row
            again, a truncated label beats a clipped number — "15.2 GB" losing
            its tail reads as a wrong number, not a cut one. */}
        <span className="truncate text-muted-foreground">{label}</span>

        <span className="shrink-0 whitespace-nowrap tabular-nums text-foreground">{value}</span>
      </div>

      {percent !== null && (
        <div className="h-1.5 w-full overflow-hidden rounded-full bg-(--ui-bg-tertiary)">
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-500"
            style={{ width: `${Math.max(1, Math.min(100, percent))}%` }}
          />
        </div>
      )}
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

  // Per-card readouts: the backend's list when it sends one (multi-GPU hosts get
  // a block per card); the flat fields otherwise — one card, or an older backend.
  const gpus: LocalHardwareGpu[] =
    hardware?.gpus?.length
      ? hardware.gpus
      : hardware?.gpu_name
        ? [
            {
              name: hardware.gpu_name,
              util_percent: hardware.gpu_util_percent,
              vram_total_bytes: hardware.vram_total_bytes,
              vram_used_bytes: hardware.vram_used_bytes
            }
          ]
        : []

  const vramPercentOf = (gpu: LocalHardwareGpu) =>
    gpu.vram_used_bytes != null && gpu.vram_total_bytes
      ? Math.round((gpu.vram_used_bytes / gpu.vram_total_bytes) * 100)
      : null

  const ramUsed = hardware ? hardware.ram_total_bytes - hardware.ram_available_bytes : null

  const ramPercent =
    hardware?.ram_total_bytes && ramUsed != null ? Math.round((ramUsed / hardware.ram_total_bytes) * 100) : null

  // Compact bar label: the numbers a local-inference user glances at.
  // One card: "GPU 34% · 18G/32G". Several: every card's utilization in
  // nvidia-smi order over the summed memory — "GPU 34% | 12% · 26G/56G" —
  // the pipe separates cards so '/' stays unambiguous as the used/total
  // pair; the per-card breakdown lives in the menu. No GPU: "RAM 41G/256G".
  const gpuVramUsed = gpus.reduce((sum, gpu) => sum + (gpu.vram_used_bytes ?? 0), 0)
  const gpuVramTotal = gpus.reduce((sum, gpu) => sum + (gpu.vram_total_bytes ?? 0), 0)

  const label = hardware
    ? gpus.length > 1
      ? `GPU ${gpus.map(gpu => gpu.util_percent ?? 0).join('% | ')}% · ${gb(gpuVramUsed)}/${gb(gpuVramTotal)}`
      : gpus.length === 1
        ? `GPU ${gpus[0].util_percent ?? 0}%${
            gpus[0].vram_used_bytes != null ? ` · ${gb(gpus[0].vram_used_bytes)}/${gb(gpus[0].vram_total_bytes)}` : ''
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

          {/* Wrap, never truncate: a card name is identification, and "NVIDIA
              GeForce RTX 50…" loses more than it saves. min-w-0 lets the flex
              child shrink; break-words also splits a name with no break point. */}
          {gpus.length === 1 && gpus[0].name && (
            <span className="min-w-0 break-words text-right text-[0.6875rem] text-muted-foreground">{gpus[0].name}</span>
          )}
        </div>

        {/* One section per card, RAM below: every top-level section carries the
            same top-border + padding idiom the context-usage panel's footer
            uses, and rows inside a section stay tighter (gap-2) than the
            gap-3 between sections — the line plus the rhythm is what makes
            GPU 0 / GPU 1 / RAM read as separate groups. The indexed name line
            only shows when there are several cards (it ties the section to the
            bar label's utilization order; identical cards stay
            distinguishable); a single card keeps its name in the header row
            instead — the layout this panel shipped with. */}
        {gpus.map((gpu, index) => (
          <div className="grid gap-2 border-t border-(--ui-stroke-tertiary) pt-2.5" key={`${index}:${gpu.name ?? ''}`}>
            {gpus.length > 1 && (
              <p className="min-w-0 break-words text-[0.6875rem] font-medium text-foreground">
                {`GPU ${index}${gpu.name ? ` · ${gpu.name}` : ''}`}
              </p>
            )}

            <MeterRow
              label={copy.gpuUtilization}
              percent={gpu.util_percent}
              value={`${gpu.util_percent ?? 0}%`}
            />

            <MeterRow
              label={copy.gpuMemory}
              percent={vramPercentOf(gpu)}
              value={`${gbLong(gpu.vram_used_bytes)} / ${gbLong(gpu.vram_total_bytes)}`}
            />
          </div>
        ))}

        <div className="border-t border-(--ui-stroke-tertiary) pt-2.5">
          <MeterRow
            label={copy.ram}
            percent={ramPercent}
            value={`${gbLong(ramUsed)} / ${gbLong(hardware?.ram_total_bytes)}`}
          />
        </div>

        {hardware?.uma && <p className="text-[0.6875rem] text-muted-foreground">{copy.unifiedNote}</p>}
      </div>
    ),
    toggleLabel: enabled ? copy.toggle : undefined,
    variant: 'menu'
  }
}
