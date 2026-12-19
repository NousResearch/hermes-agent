import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import { getLocalHardware } from '@/hermes'
import { useI18n } from '@/i18n'
import { Activity } from '@/lib/icons'
import { $localModelsEnabled } from '@/store/local-models-flag'
import { $statusbarHiddenIds } from '@/store/statusbar-prefs'
import type { LocalHardware } from '@/types/hermes'
import type { LocalHardwareGpu } from '@/types/local-models'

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

function vramPercent(used: number | null | undefined, total: number | null | undefined): number | null {
  return used != null && total ? Math.round((used / total) * 100) : null
}

// Multi-card formatters live apart from gb()/gbLong(): the single-card path
// must render byte-identically to upstream, so the single-path helpers keep
// their 'G'/' GB' spellings and the aggregate chip/sections get their own.
// `bytes != null` (not truthiness) on purpose: a zero reading is a real
// number and renders 0.0, never '—'.
function gib(bytes: number | null | undefined): string {
  return bytes != null ? (bytes / (1 << 30)).toFixed(1) : '—'
}

function gibLong(bytes: number | null | undefined): string {
  return bytes != null ? `${(bytes / (1 << 30)).toFixed(1)} GiB` : '—'
}

function gpuReadings(hardware: LocalHardware | null): LocalHardwareGpu[] {
  if (hardware?.gpus && hardware.gpus.length > 0) {
    return hardware.gpus
  }

  if (!hardware?.gpu_name) {
    return []
  }

  // Older backends report only the first adapter on the top-level fields.
  return [
    {
      index: 0,
      name: hardware.gpu_name,
      util_percent: hardware.gpu_util_percent,
      vram_used_bytes: hardware.vram_used_bytes,
      vram_total_bytes: hardware.vram_total_bytes,
      vram_free_bytes: null
    }
  ]
}

// All-or-nothing projection over the per-card readings: null when there are
// no cards or any reading is missing, so an aggregate stays unknown instead
// of silently becoming a partial sum.
function allOrNothing(gpus: LocalHardwareGpu[], pick: (gpu: LocalHardwareGpu) => number | null): number[] | null {
  if (!gpus.length || gpus.some(gpu => pick(gpu) == null)) {
    return null
  }

  return gpus.map(gpu => pick(gpu) as number)
}

function meanOrNull(gpus: LocalHardwareGpu[], pick: (gpu: LocalHardwareGpu) => number | null): number | null {
  const values = allOrNothing(gpus, pick)
  return values ? Math.round(values.reduce((sum, value) => sum + value, 0) / values.length) : null
}

function sumOrNull(gpus: LocalHardwareGpu[], pick: (gpu: LocalHardwareGpu) => number | null): number | null {
  const values = allOrNothing(gpus, pick)
  return values ? values.reduce((sum, value) => sum + value, 0) : null
}

// Compact bar label: the numbers a local-inference user glances at.
// One card keeps "GPU 34% · 18G/32G" byte-identically. Several cards show
// the aggregate only — mean utilization plus the summed physical VRAM;
// the per-card detail belongs in the popover, and the tooltip says the
// VRAM total is physical memory, not pooled inference capacity.
function compactBarLabel(input: {
  loading: string
  hardware: LocalHardware | null
  multi: boolean
  hasGpu: boolean
  meanUtil: number | null
  usedVram: number | null
  totalVram: number | null
  ramUsed: number | null
}): string {
  const { hardware } = input

  if (!hardware) {
    return input.loading
  }

  if (input.multi) {
    return `Σ GPU ${input.meanUtil == null ? '—' : `${input.meanUtil}%`} · VRAM ${gib(input.usedVram)}/${gib(input.totalVram)} GiB`
  }

  if (input.hasGpu) {
    return `GPU ${hardware.gpu_util_percent ?? 0}%${hardware.vram_used_bytes != null ? ` · ${gb(hardware.vram_used_bytes)}/${gb(hardware.vram_total_bytes)}` : ''}`
  }

  return `RAM ${gb(input.ramUsed)}/${gb(hardware.ram_total_bytes)}`
}

// Popover body, split out of the hook so its branch points stay under the
// complexity cap: the per-GPU sections and the single-card rows render
// through the same primitives as before, byte-identically.
function SystemResourcesPanel({
  aggregateTitle,
  copy,
  gpus,
  hardware,
  hasGpu,
  meanUtil,
  multi,
  ramPercent,
  ramUsed,
  singleVramPercent,
  totalVram,
  usedVram
}: {
  aggregateTitle: string
  copy: { gpuMemory: string; gpuUtilization: string; ram: string; title: string; unifiedNote: string }
  gpus: LocalHardwareGpu[]
  hardware: LocalHardware | null
  hasGpu: boolean
  meanUtil: number | null
  multi: boolean
  ramPercent: number | null
  ramUsed: number | null
  singleVramPercent: number | null
  totalVram: number | null
  usedVram: number | null
}) {
  return (
    <div className="grid grid-cols-[minmax(0,1fr)] gap-3 p-3 text-[0.75rem]" data-slot="system-resources-panel">
      {/* min-w-0 everywhere a flex/grid child must shrink: grid items
          default min-width:auto, so a long GPU name's nowrap min-content
          props the track open past the menu box and overflow-x:hidden
          shears off every right-aligned value. With the track clamped,
          `truncate` can finally act. */}
      <div className="flex min-w-0 items-baseline justify-between gap-2">
        <p className="shrink-0 font-medium text-foreground">{copy.title}</p>

        {!multi && hardware?.gpu_name && (
          <span className="min-w-0 truncate text-[0.6875rem] text-muted-foreground">{hardware.gpu_name}</span>
        )}
      </div>

      {multi ? (
        <>
          {/* Grouped, bordered per-GPU sections: the card name is the
              section heading, and unknown readings show — instead of
              masquerading as 0. */}
          {gpus.map(gpu => (
            <section
              aria-label={`GPU ${gpu.index} · ${gpu.name}`}
              className="grid min-w-0 gap-2 rounded-md border border-(--ui-stroke-tertiary) bg-(--ui-bg-tertiary) p-2.5"
              key={gpu.index}
            >
              <h3 className="min-w-0 font-medium text-foreground [overflow-wrap:anywhere]" title={gpu.name}>
                GPU {gpu.index} · {gpu.name}
              </h3>

              <MultiMeterRow
                label={copy.gpuUtilization}
                percent={gpu.util_percent}
                value={gpu.util_percent == null ? '—' : `${gpu.util_percent}%`}
              />

              <MultiMeterRow
                label={copy.gpuMemory}
                percent={vramPercent(gpu.vram_used_bytes, gpu.vram_total_bytes)}
                value={`${gibLong(gpu.vram_used_bytes)} / ${gibLong(gpu.vram_total_bytes)}`}
              />
            </section>
          ))}

          {gpus.length > 1 && (
            <section aria-label="GPU aggregate" className="grid min-w-0 gap-2" title={aggregateTitle}>
              <h3 className="font-medium text-foreground">Σ All GPUs</h3>

              <MultiMeterRow
                label="Mean utilization"
                percent={meanUtil}
                value={meanUtil == null ? '—' : `${meanUtil}%`}
              />

              <MultiMeterRow
                label="Total VRAM"
                percent={null}
                value={`${gibLong(usedVram)} / ${gibLong(totalVram)}`}
              />
            </section>
          )}
        </>
      ) : hasGpu && (
        <>
          <MeterRow
            label={copy.gpuUtilization}
            percent={hardware?.gpu_util_percent ?? null}
            value={`${hardware?.gpu_util_percent ?? 0}%`}
          />

          <MeterRow
            label={copy.gpuMemory}
            percent={singleVramPercent}
            value={`${gbLong(hardware?.vram_used_bytes)} / ${gbLong(hardware?.vram_total_bytes)}`}
          />
        </>
      )}

      <MeterRow
        label={copy.ram}
        percent={ramPercent}
        value={`${gbLong(ramUsed)} / ${gbLong(hardware?.ram_total_bytes)}`}
      />

      {hardware?.uma && <p className="text-[0.6875rem] text-muted-foreground">{copy.unifiedNote}</p>}
    </div>
  )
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

// Multi-card sections use this instead of MeterRow: a zero reading is a real
// number, so its meter renders at 0 width (MeterRow clamps to 1% so a
// non-zero single card never vanishes).
function MultiMeterRow({ label, percent, value }: { label: string; percent: number | null; value: string }) {
  return (
    <div className="grid gap-1">
      <div className="flex items-baseline justify-between gap-2">
        <span className="truncate text-muted-foreground">{label}</span>

        <span className="shrink-0 whitespace-nowrap tabular-nums text-foreground">{value}</span>
      </div>

      {percent !== null && (
        <div className="h-1.5 w-full overflow-hidden rounded-full bg-(--ui-bg-tertiary)">
          <div
            className="h-full rounded-full bg-primary transition-[width] duration-500"
            style={{ width: `${Math.max(0, Math.min(100, percent))}%` }}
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

  const gpus = gpuReadings(hardware)
  const multi = (hardware?.gpus?.length ?? 0) > 1
  const hasGpu = gpus.length > 0

  const singleVramPercent = vramPercent(hardware?.vram_used_bytes, hardware?.vram_total_bytes)

  const ramUsed = hardware ? hardware.ram_total_bytes - hardware.ram_available_bytes : null

  const ramPercent =
    hardware?.ram_total_bytes && ramUsed != null ? Math.round((ramUsed / hardware.ram_total_bytes) * 100) : null

  // Aggregates across the physical cards; a missing reading keeps the
  // aggregate unknown rather than silently becoming zero or a partial sum.
  const meanUtil = meanOrNull(gpus, gpu => gpu.util_percent)
  const usedVram = sumOrNull(gpus, gpu => gpu.vram_used_bytes)
  const totalVram = sumOrNull(gpus, gpu => gpu.vram_total_bytes)

  const aggregateTitle =
    'GPU utilization: arithmetic mean across all GPUs. VRAM: sum of physical used/total memory, not pooled inference capacity. Missing readings are shown as —.'

  const label = compactBarLabel({
    loading: copy.loading,
    hardware,
    multi,
    hasGpu,
    meanUtil,
    usedVram,
    totalVram,
    ramUsed
  })

  return {
    detail: undefined,
    hidden: !enabled,
    icon: <Activity className="size-3" />,
    id: 'system-resources',
    label,
    title: multi ? aggregateTitle : undefined,
    menuAlign: 'end',
    menuClassName: multi ? 'w-80 p-0' : 'w-64 p-0',
    menuContent: (
      <SystemResourcesPanel
        aggregateTitle={aggregateTitle}
        copy={copy}
        gpus={gpus}
        hardware={hardware}
        hasGpu={hasGpu}
        meanUtil={meanUtil}
        multi={multi}
        ramPercent={ramPercent}
        ramUsed={ramUsed}
        singleVramPercent={singleVramPercent}
        totalVram={totalVram}
        usedVram={usedVram}
      />
    ),
    toggleLabel: enabled ? copy.toggle : undefined,
    variant: 'menu'
  }
}
