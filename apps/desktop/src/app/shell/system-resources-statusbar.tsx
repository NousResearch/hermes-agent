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
// the per-card detail belongs in the popover, and the info bubble says the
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

// Multi-GPU popover, v18 design: one compact row per physical card —
// threshold-colored micro-bars instead of full-width meters — plus a summary
// section that mirrors the row structure ('GPU ∑' + 'RAM'). Hover state
// lives in the components, at the narrowest scope that needs it, so the
// statusbar hook stays data-only.

// Threshold colors map onto the theme's semantic tokens (all defined in
// styles.css): green below 70%, amber 70–85%, red above 85%.
function thresholdClass(percent: number): string {
  if (percent < 70) {
    return 'bg-(--ui-green)'
  }

  if (percent <= 85) {
    return 'bg-(--ui-yellow)'
  }

  return 'bg-(--ui-red)'
}

// One 3px micro-bar. The track always renders so a missing reading still
// shows the slot; a zero reading is a real number and renders at 0 width
// (unlike the single-card MeterRow, which floors at 1% so a non-zero card
// never vanishes).
function MiniBar({ percent }: { percent: number | null }) {
  return (
    <span className="block h-[3px] w-[52px] overflow-hidden rounded-full bg-(--ui-stroke-tertiary)">
      {percent != null && (
        <span
          className={`block h-full rounded-full transition-[width] duration-500 ${thresholdClass(percent)}`}
          style={{ width: `${Math.max(0, Math.min(100, percent))}%` }}
        />
      )}
    </span>
  )
}

function MiniBadge({ active = false, children }: { active?: boolean; children: string }) {
  return (
    <span
      className={`min-w-9 rounded border px-1 text-center text-[0.6rem] font-bold leading-[1.5] ${
        active ? 'border-(--ui-stroke-secondary) text-(--ui-text-primary)' : 'border-(--ui-stroke-tertiary) text-(--ui-text-tertiary)'
      }`}
      style={{ transition: active ? 'color .1s ease, border-color .1s ease' : 'color .2s ease .05s, border-color .2s ease .05s' }}
    >
      {children}
    </span>
  )
}

// Shared row skeleton: badge, stacked bars, percentage column, memory
// column. The summary rows use the identical structure so every figure in
// the popover lines up in one percentage column.
function MiniRow({
  badge,
  badgeActive = false,
  barPercents,
  percent,
  detail
}: {
  badge: string
  badgeActive?: boolean
  barPercents: (number | null)[]
  percent: number | null
  detail: string
}) {
  return (
    <div className="flex items-center gap-2 py-[5px]">
      <MiniBadge active={badgeActive}>{badge}</MiniBadge>

      <span className="flex flex-col gap-[3px]">
        {barPercents.map((barPercent, index) => (
          <MiniBar key={index} percent={barPercent} />
        ))}
      </span>

      <span className="whitespace-nowrap text-[0.68rem] tabular-nums text-(--ui-text-primary)">
        {percent == null ? '—' : `${percent}%`}
      </span>

      <span className="whitespace-nowrap text-[0.66rem] tabular-nums text-(--ui-text-secondary)">{detail}</span>
    </div>
  )
}

// One physical card's row. Hovering reveals the full GPU name ABOVE the
// row — the row bottom stays fixed while the top expands, with asymmetric
// timing (quick in, slow out with a short delay).
function GpuMiniRow({
  gpu,
  hovered,
  onHoverChange
}: {
  gpu: LocalHardwareGpu
  hovered: boolean
  onHoverChange: (index: number | null) => void
}) {
  return (
    <section
      aria-label={`GPU ${gpu.index} · ${gpu.name}`}
      className="rounded-[10px] px-2.5 py-[9px]"
      onMouseEnter={() => onHoverChange(gpu.index)}
      onMouseLeave={() => onHoverChange(null)}
      style={{
        background: hovered ? 'var(--ui-row-hover-background)' : 'var(--ui-bg-tertiary)',
        transition: hovered ? 'background .12s ease' : 'background .28s ease .06s'
      }}
    >
      <span
        className="block overflow-hidden whitespace-nowrap text-[0.64rem] text-(--ui-text-secondary)"
        style={{
          maxHeight: hovered ? '1.5em' : '0',
          opacity: hovered ? 1 : 0,
          marginBottom: hovered ? 6 : 0,
          transition: hovered
            ? 'max-height .18s cubic-bezier(.2,0,.1,1), opacity .14s ease, margin-bottom .18s cubic-bezier(.2,0,.1,1)'
            : 'max-height .3s cubic-bezier(.33,0,.25,1) .06s, opacity .26s ease .06s, margin-bottom .3s cubic-bezier(.33,0,.25,1) .06s'
        }}
      >
        {gpu.name}
      </span>

      <MiniRow
        badge={`GPU ${gpu.index}`}
        badgeActive={hovered}
        barPercents={[gpu.util_percent, vramPercent(gpu.vram_used_bytes, gpu.vram_total_bytes)]}
        detail={`${gib(gpu.vram_used_bytes)}/${gib(gpu.vram_total_bytes)} GiB`}
        percent={gpu.util_percent}
      />
    </section>
  )
}

// Summary section: 'GPU ∑' + 'RAM' rows with the same row visual as the
// per-card rows, and the hover-triggered info bubble at the section's
// top-right. The bubble opens ABOVE the icon (one fact per line, '='
// column aligned, values wrap in-cell) and is pointer-events-none so it
// never steals the hover.
function SummarySection({
  meanUtil,
  usedVram,
  totalVram,
  ramPercent,
  ramUsed,
  ramTotal
}: {
  meanUtil: number | null
  usedVram: number | null
  totalVram: number | null
  ramPercent: number | null
  ramUsed: number | null
  ramTotal: number | null | undefined
}) {
  const [infoOpen, setInfoOpen] = useState(false)

  return (
    <section
      aria-label="GPU aggregate"
      className="relative rounded-[10px] border border-(--ui-stroke-tertiary) bg-(--ui-bg-tertiary) px-2.5 py-[9px]"
    >
      <span className="absolute right-2 top-[5px]">
        <span
          className="flex size-[17px] shrink-0 items-center justify-center rounded-full border border-(--ui-stroke-tertiary) text-[0.66rem] font-bold italic leading-none"
          onMouseEnter={() => setInfoOpen(true)}
          onMouseLeave={() => setInfoOpen(false)}
          style={{
            background: infoOpen ? 'var(--ui-control-hover-background)' : 'transparent',
            color: infoOpen ? 'var(--ui-text-primary)' : 'var(--ui-text-secondary)',
            fontFamily: "Georgia, 'Times New Roman', serif"
          }}
        >
          i
        </span>

        <span
          className="absolute right-0 z-10 grid w-56 grid-cols-[max-content_auto_1fr] items-start gap-x-[0.4em] gap-y-[3px] rounded-lg border border-(--ui-stroke-tertiary) bg-(--ui-bg-elevated) px-2.5 pb-2 pt-3 text-[0.62rem] leading-[1.2] text-(--ui-text-secondary) shadow-[0_6px_18px_rgba(0,0,0,.45)]"
          data-slot="system-resources-info-bubble"
          style={{
            bottom: 'calc(100% + 6px)',
            opacity: infoOpen ? 1 : 0,
            visibility: infoOpen ? 'visible' : 'hidden',
            transform: infoOpen ? 'translateY(0)' : 'translateY(4px)',
            transition: infoOpen
              ? 'opacity .16s ease, transform .16s ease, visibility 0s'
              : 'opacity .16s ease, transform .16s ease, visibility 0s linear .16s',
            pointerEvents: 'none'
          }}
        >
          <span className="text-right font-semibold text-(--ui-text-primary)">GPU util</span>
          <span className="text-(--ui-text-tertiary)">=</span>
          <span className="min-w-0">arithmetic mean across GPUs</span>

          <span className="text-right font-semibold text-(--ui-text-primary)">VRAM</span>
          <span className="text-(--ui-text-tertiary)">=</span>
          <span className="min-w-0">sum of physical used/total memory (not pooled inference capacity)</span>

          <span className="text-right font-semibold text-(--ui-text-primary)">—</span>
          <span className="text-(--ui-text-tertiary)">=</span>
          <span className="min-w-0">missing reading</span>
        </span>
      </span>

      <MiniRow
        badge="GPU ∑"
        barPercents={[meanUtil, vramPercent(usedVram, totalVram)]}
        detail={`${gib(usedVram)}/${gib(totalVram)} GiB`}
        percent={meanUtil}
      />

      <MiniRow badge="RAM" barPercents={[ramPercent]} detail={`${gib(ramUsed)}/${gib(ramTotal)} GB`} percent={ramPercent} />
    </section>
  )
}

// Multi-GPU popover body: the per-card rows plus the summary section.
// Owns the hover index — the narrowest scope that needs it.
function MultiGpuPopover({
  gpus,
  meanUtil,
  usedVram,
  totalVram,
  ramPercent,
  ramUsed,
  ramTotal
}: {
  gpus: LocalHardwareGpu[]
  meanUtil: number | null
  usedVram: number | null
  totalVram: number | null
  ramPercent: number | null
  ramUsed: number | null
  ramTotal: number | null | undefined
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  return (
    <>
      {gpus.map(gpu => (
        <GpuMiniRow gpu={gpu} hovered={hoverIdx === gpu.index} key={gpu.index} onHoverChange={setHoverIdx} />
      ))}

      <SummarySection
        meanUtil={meanUtil}
        ramPercent={ramPercent}
        ramTotal={ramTotal}
        ramUsed={ramUsed}
        totalVram={totalVram}
        usedVram={usedVram}
      />
    </>
  )
}

// Popover body, split out of the hook so its branch points stay under the
// complexity cap: the multi-GPU rows and the single-card rows render
// through the same primitives as before, byte-identically on the
// single-card path.
function SystemResourcesPanel({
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
        <MultiGpuPopover
          gpus={gpus}
          meanUtil={meanUtil}
          ramPercent={ramPercent}
          ramTotal={hardware?.ram_total_bytes}
          ramUsed={ramUsed}
          totalVram={totalVram}
          usedVram={usedVram}
        />
      ) : (
        <>
          {hasGpu && (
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
        </>
      )}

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
    menuAlign: 'end',
    menuClassName: multi ? 'w-72 p-0' : 'w-64 p-0',
    menuContent: (
      <SystemResourcesPanel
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