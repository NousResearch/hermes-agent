import { useStore } from '@nanostores/react'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $globalNavEffectiveWidth, globalNavProgress } from '@/store/global-nav'
import type { MachineBehind } from '@/store/machine-versions'
import { $updateSignal, type UpdateSignal } from '@/store/update-signal'
import { openUpdateOverlayFor } from '@/store/updates'

import { useDiscoveryCopy } from '../discovery/discovery-copy'
import { SETTINGS_ROUTE } from '../routes'
import { type MachineVersionCopy, useMachineVersionCopy } from '../settings/machine-version-copy'

import { $widthClass } from './breakpoints'

const GLYPHS: Record<UpdateSignal['phase'], string> = {
  available: 'cloud-download',
  installing: 'sync',
  ready: 'debug-restart'
}

/** Settings ▸ Machines, where each machine an update waits on has its own Update. */
export function openMachinesSettings(): void {
  window.location.hash = `#${SETTINGS_ROUTE}?tab=gateway`
}

/** Name the one machine an update waits on; count several. */
export function machinesLabel(machines: readonly MachineBehind[], copy: MachineVersionCopy): string {
  return machines.length === 1 ? copy.machineAvailable(machines[0].label) : copy.machinesAvailable(machines.length)
}

/**
 * The rail foot's update row: there only while an update waits, downloads or installs, so the rail
 * carries no version chrome while the install is current. The status bar's version pills show the
 * same state, but only in the advanced chrome with the bar open; this row is on every rail. It opens
 * the same Updates window those pills and Settings ▸ System do, or, when the update waits on another
 * saved machine, Settings ▸ Machines.
 */
export function PortalUpdateRow() {
  const { t } = useI18n()
  const copy = useDiscoveryCopy()
  const signal = useStore($updateSignal)
  const machineCopy = useMachineVersionCopy()
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact

  if (!signal) {
    return null
  }

  const machines = signal.target === 'machines' ? signal.machines : null
  const available = machines ? machineCopy.machineUpdates : copy.updateItem.title
  const label =
    signal.phase === 'installing'
      ? t.updates.stages[signal.stage]
      : signal.phase === 'ready'
        ? t.updates.restartToUpdate
        : available

  // The rail is too narrow to name a machine in the row, so its tip names it on every width.
  const tip = machines ? machinesLabel(machines, machineCopy) : label

  return (
    <Tip disabled={!collapsed && !machines} label={tip} placement="left-rail">
      <button
        aria-label={tip}
        className="portal-nav-row"
        data-phase={signal.phase}
        data-slot="global-nav-update"
        data-target={signal.target}
        onClick={() => (signal.target === 'machines' ? openMachinesSettings() : openUpdateOverlayFor(signal.target))}
        type="button"
      >
        <span aria-hidden className="portal-nav-row-icon">
          <Codicon name={GLYPHS[signal.phase]} spinning={signal.phase === 'installing'} />
          {signal.phase !== 'installing' && <span aria-hidden data-slot="rail-alert" data-tone="news" />}
        </span>
        <span className="portal-nav-row-label">{label}</span>
      </button>
    </Tip>
  )
}
