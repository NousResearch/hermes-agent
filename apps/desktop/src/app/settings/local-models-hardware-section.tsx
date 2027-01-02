import type { ReactElement } from 'react'

import { useI18n } from '@/i18n'
import { Cpu, Monitor, Package, Zap } from '@/lib/icons'
import type { LocalHardware } from '@/types/hermes'
import type { LocalHardwareGpu } from '@/types/local-models'

import { gbLabel } from './local-model-download-progress'
import { useOtherMachine, useScopedLocalModelsOwner } from './local-models-owner'
import { LocalModelsSectionFrame } from './local-models-section'
import { Pill } from './primitives'

export interface LocalModelsHardwareSectionProps {
  hardware: LocalHardware | undefined
}

function machineGpus(hardware: LocalHardware): LocalHardwareGpu[] {
  return hardware.gpus ?? []
}

export function LocalModelsHardwareSection({ hardware }: LocalModelsHardwareSectionProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const cards = hardware ? machineGpus(hardware) : []
  const multi = cards.length > 1
  const machine = useOtherMachine(useScopedLocalModelsOwner().connectionId)

  return (
    <LocalModelsSectionFrame icon={Monitor} title={machine ? copy.hardwareTitleOn(machine) : copy.hardwareTitle}>
      {hardware ? (
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 py-1 global-settings-card-body text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
          {multi
            ? cards.map(gpu => (
                <span
                  className="inline-flex items-center gap-1.5"
                  data-gpu-index={gpu.index}
                  data-slot="machine-gpu"
                  key={gpu.index}
                >
                  <Zap className="size-3.5" />
                  {`GPU ${gpu.index} · ${gpu.name} · ${copy.vram(gbLabel(gpu.vram_total_bytes))}`}
                </span>
              ))
            : hardware.gpu_name && (
                <span className="inline-flex items-center gap-1.5">
                  <Zap className="size-3.5" />
                  {hardware.gpu_name}
                </span>
              )}

          {!multi && (
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="size-3.5" />
              {copy.vram(gbLabel(hardware.vram_total_bytes))}
            </span>
          )}

          <span className="inline-flex items-center gap-1.5">
            <Package className="size-3.5" />
            {copy.ram(gbLabel(hardware.ram_total_bytes))}
          </span>

          {hardware.uma && <Pill>{copy.unifiedMemory}</Pill>}
        </div>
      ) : (
        <p className="py-1 global-settings-card-body text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
          {copy.hardwareLoading}
        </p>
      )}
    </LocalModelsSectionFrame>
  )
}
