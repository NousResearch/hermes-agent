import type { LocalGpu, LocalHardware } from '@/types/hermes'

function gb(bytes: number | null | undefined): string {
  return bytes ? `${(bytes / (1 << 30)).toFixed(0)}G` : '—'
}

export function gbLong(bytes: number | null | undefined): string {
  return bytes ? `${(bytes / (1 << 30)).toFixed(1)} GB` : '—'
}

const GIB = 1 << 30
/** An idle card's 0 is a reading, not a missing one. */
const gbUsed = (bytes: number | null) => (bytes == null ? '—' : `${(bytes / GIB).toFixed(1)} GB`)

export function MeterRow({ label, percent, value }: { label: string; percent: number | null; value: string }) {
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

export const percentOf = (used: number | null | undefined, total: number | null | undefined) =>
  used != null && total ? Math.round((used / total) * 100) : null

/** One card's load and memory; a figure the card does not report reads "—", never 0. */
export function GpuCard({ gpu, labels }: { gpu: LocalGpu; labels: { gpuMemory: string; gpuUtilization: string } }) {
  const noMemory = gpu.vram_used_bytes == null && gpu.vram_total_bytes == null

  return (
    <div className="grid min-w-0 gap-2 border-t border-(--ui-stroke-tertiary) pt-2.5" data-slot="system-resources-gpu">
      <p className="truncate text-foreground">{`GPU ${gpu.index} · ${gpu.name}`}</p>
      <MeterRow
        label={labels.gpuUtilization}
        percent={gpu.util_percent}
        value={gpu.util_percent == null ? '—' : `${gpu.util_percent}%`}
      />
      <MeterRow
        label={labels.gpuMemory}
        percent={percentOf(gpu.vram_used_bytes, gpu.vram_total_bytes)}
        value={noMemory ? '—' : `${gbUsed(gpu.vram_used_bytes)} / ${gbLong(gpu.vram_total_bytes)}`}
      />
    </div>
  )
}

/** "GPU 34% | 91% · 29G/40G": every card's load, all cards' memory. The menu has each card. */
function multiGpuLabel(gpus: LocalGpu[]): string {
  const load = gpus.map(gpu => (gpu.util_percent == null ? '—' : `${gpu.util_percent}%`)).join(' | ')

  // A card that leaves a figure out makes that sum unknown, not smaller.
  const sum = (key: 'vram_total_bytes' | 'vram_used_bytes') =>
    gpus.some(gpu => gpu[key] == null)
      ? '—'
      : `${(gpus.reduce((all, gpu) => all + (gpu[key] ?? 0), 0) / GIB).toFixed(0)}G`

  const reported = gpus.some(gpu => gpu.vram_used_bytes != null || gpu.vram_total_bytes != null)
  const memory = reported ? ` · ${sum('vram_used_bytes')}/${sum('vram_total_bytes')}` : ''

  return `GPU ${load}${memory}`
}

/** Whether GPU and system share one pool. `uma` is also set when the first card's reading was incomplete and
 *  models are sized by RAM; listed cards with memory of their own show that it is not shared. */
export const sharesMemory = (hardware: LocalHardware | null, gpus: LocalGpu[] | undefined) =>
  Boolean(hardware?.uma) && (Boolean(hardware?.gpu_name) || !gpus?.some(gpu => gpu.vram_total_bytes != null))

/** Compact bar label: the numbers a local-inference user glances at.
 *  "GPU 34% · 18G/32G" with a GPU, "GPU 34% | 91% · 29G/40G" with several; "RAM 41G/256G" without. */
export function resourcesLabel(hardware: LocalHardware, gpus: LocalGpu[] | undefined): string {
  if (gpus) {
    return multiGpuLabel(gpus)
  }

  if (!hardware.gpu_name) {
    return `RAM ${gb(hardware.ram_total_bytes - hardware.ram_available_bytes)}/${gb(hardware.ram_total_bytes)}`
  }

  const memory =
    hardware.vram_used_bytes != null ? ` · ${gb(hardware.vram_used_bytes)}/${gb(hardware.vram_total_bytes)}` : ''

  return `GPU ${hardware.gpu_util_percent ?? 0}%${memory}`
}
